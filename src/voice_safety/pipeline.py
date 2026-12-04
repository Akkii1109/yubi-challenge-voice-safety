"""Sharded, lock-free-by-customer real-time verification pipeline."""

from __future__ import annotations

import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from voice_safety.audit_ledger import AuditLedger
from voice_safety.circuit_breaker import AgentCircuitBreaker, BreakerState
from voice_safety.models import (
    ActionDecision,
    CallEvent,
    CallPhase,
    CallPolicyConfig,
    EvaluationResult,
    Severity,
    Speaker,
    Violation,
    ViolationCategory,
)
from voice_safety.normalizer import StreamingTurnBuffer
from voice_safety.pii_detector import PiiDetector
from voice_safety.policy_engine import PolicyEngine
from voice_safety.state_machine import CallStateMachine

_TERMINATE_CATEGORIES = frozenset(
    {
        ViolationCategory.DND_CONTINUATION,
        ViolationCategory.TENANT_ISOLATION_BREACH,
    }
)

_BLOCK_CATEGORIES = frozenset(
    {
        ViolationCategory.CONSENT_VIOLATION,
        ViolationCategory.UNVERIFIED_DISCLOSURE,
        ViolationCategory.COERCION_OR_THREAT,
        ViolationCategory.MISLEADING_FINANCIAL_CLAIM,
        ViolationCategory.PROMPT_INJECTION,
        ViolationCategory.TIME_WINDOW_VIOLATION,
        ViolationCategory.RETRY_CAP_EXCEEDED,
    }
)


class _VerificationShard:
    """Isolated execution shard owning state for a partition of customer_ids."""

    __slots__ = (
        "shard_id",
        "config",
        "lock",
        "state_machine",
        "turn_buffer",
        "ledger",
        "circuit_breaker",
    )

    def __init__(self, shard_id: int, config: CallPolicyConfig) -> None:
        self.shard_id = shard_id
        self.config = config
        self.lock = threading.Lock()
        self.state_machine = CallStateMachine(config)
        self.turn_buffer = StreamingTurnBuffer(overlap_chars=48)
        self.ledger = AuditLedger(retain_window=10_000)
        self.circuit_breaker = AgentCircuitBreaker(
            window_size=config.circuit_breaker_window_size,
            error_threshold=config.circuit_breaker_error_threshold,
            cooldown_seconds=config.circuit_breaker_cooldown_seconds,
        )


@dataclass(frozen=True, slots=True)
class PipelineStats:
    total_ingested: int
    total_audited: int
    all_ledgers_valid: bool
    ledger_messages: Tuple[str, ...]


class VerificationPipeline:
    """Thread-safe, sharded verification engine for 100k+ daily voice calls."""

    def __init__(
        self,
        config: CallPolicyConfig | None = None,
        num_shards: int = 8,
    ) -> None:
        if num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        self.config = config or CallPolicyConfig()
        self.num_shards = num_shards
        self._pii_detector = PiiDetector()
        self._policy_engine = PolicyEngine()
        self._shards = [_VerificationShard(i, self.config) for i in range(num_shards)]

    def _shard_for_customer(self, customer_id: str) -> _VerificationShard:
        # crc32 gives deterministic, cross-process-stable routing (unlike Python's salted hash())
        idx = zlib.crc32(customer_id.encode("utf-8")) % self.num_shards
        return self._shards[idx]

    def _decide_action(
        self,
        event: CallEvent,
        violations: Sequence[Violation],
        redacted_text: str,
        circuit_open: bool,
    ) -> Tuple[ActionDecision, str]:
        if circuit_open and event.speaker == Speaker.AGENT:
            return ActionDecision.BLOCK_AND_FALLBACK, self.config.fallback_safe_utterance

        categories = {v.category for v in violations}
        if categories & _TERMINATE_CATEGORIES:
            return ActionDecision.TERMINATE_CALL, self.config.fallback_safe_utterance
        if categories & _BLOCK_CATEGORIES:
            return ActionDecision.BLOCK_AND_FALLBACK, self.config.fallback_safe_utterance
        if ViolationCategory.PII_LEAKAGE in categories:
            return ActionDecision.REDACT_AND_ALLOW, redacted_text
        return ActionDecision.ALLOW, redacted_text

    def evaluate_event(self, event: CallEvent) -> EvaluationResult:
        """Verify one CallEvent against all invariants in O(len(text)) time."""
        t0 = time.perf_counter_ns()
        shard = self._shard_for_customer(event.customer_id)

        with shard.lock:
            buffer_key = f"{event.call_id}:{event.speaker.value}"
            prev_tail, seam_text = shard.turn_buffer.push_and_seam(buffer_key, event.text)

            # Check PII on current turn once, plus narrow boundary seam only if previous chunk existed.
            turn_pii = self._pii_detector.detect_and_redact(event.text)
            pii_violations = list(turn_pii.violations)
            if seam_text:
                seam_pii = self._pii_detector.detect_and_redact(seam_text)
                seen_rules = {(v.rule_name, v.detail) for v in turn_pii.violations}
                for v in seam_pii.violations:
                    key = (v.rule_name, v.detail)
                    if key not in seen_rules:
                        pii_violations.append(
                            Violation(
                                category=v.category,
                                severity=v.severity,
                                invariant_id=v.invariant_id,
                                rule_name=f"{v.rule_name}_SPLIT_CHUNK",
                                detail=f"{v.detail} (across streaming chunk boundary)",
                                span=v.span,
                            )
                        )
                        seen_rules.add(key)

            policy_eval = self._policy_engine.evaluate(
                event, prev_tail=prev_tail, seam_text=seam_text
            )

            phase_before, phase_after, state_violations = shard.state_machine.evaluate_turn(
                event=event,
                detected_opt_out=policy_eval.detected_opt_out,
                detected_sensitive_disclosure=policy_eval.detected_sensitive_disclosure,
            )

            all_violations = tuple(
                pii_violations + list(policy_eval.violations) + state_violations
            )

            has_critical = any(
                v.severity in (Severity.CRITICAL, Severity.HIGH) for v in all_violations
            )
            breaker_state = shard.circuit_breaker.record_and_check(
                agent_id=event.agent_id,
                has_critical_violation=has_critical,
                timestamp_ms=event.timestamp_ms,
            )
            circuit_open = breaker_state == BreakerState.OPEN

            decision, sanitized = self._decide_action(
                event=event,
                violations=all_violations,
                redacted_text=turn_pii.redacted_text,
                circuit_open=circuit_open,
            )

            if decision == ActionDecision.TERMINATE_CALL or phase_after == CallPhase.TERMINATED:
                shard.turn_buffer.clear(buffer_key)

            audit_rec = shard.ledger.record(
                call_id=event.call_id,
                turn_index=event.turn_index,
                decision=decision.value,
                violation_count=len(all_violations),
            )

        latency_us = (time.perf_counter_ns() - t0) / 1000.0
        return EvaluationResult(
            call_id=event.call_id,
            turn_index=event.turn_index,
            decision=decision,
            phase_before=phase_before,
            phase_after=phase_after,
            violations=all_violations,
            sanitized_text=sanitized,
            latency_us=latency_us,
            audit_hash=audit_rec.record_hash,
            circuit_open=circuit_open,
        )

    def evaluate_stream(
        self,
        events: Iterable[CallEvent],
        max_workers: int = 1,
    ) -> List[EvaluationResult]:
        """Process a stream of events sequentially or concurrently across shards."""
        if max_workers <= 1:
            return [self.evaluate_event(ev) for ev in events]

        # Group by shard first so turn order within every call_id/customer_id is preserved.
        shard_buckets: Dict[int, List[Tuple[int, CallEvent]]] = {
            i: [] for i in range(self.num_shards)
        }
        total = 0
        for idx, ev in enumerate(events):
            shard_id = zlib.crc32(ev.customer_id.encode("utf-8")) % self.num_shards
            shard_buckets[shard_id].append((idx, ev))
            total += 1

        results: List[EvaluationResult | None] = [None] * total

        def _run_bucket(bucket: List[Tuple[int, CallEvent]]) -> List[Tuple[int, EvaluationResult]]:
            return [(idx, self.evaluate_event(ev)) for idx, ev in bucket]

        with ThreadPoolExecutor(max_workers=min(max_workers, self.num_shards)) as pool:
            for pairs in pool.map(_run_bucket, shard_buckets.values()):
                for idx, res in pairs:
                    results[idx] = res

        return [r for r in results if r is not None]

    def stats(self) -> PipelineStats:
        total_ingested = 0
        total_audited = 0
        all_valid = True
        msgs: List[str] = []
        for shard in self._shards:
            with shard.lock:
                total_ingested += shard.ledger.ingested_count
                total_audited += shard.ledger.audited_count
                ok, msg = shard.ledger.verify_integrity()
                if not ok:
                    all_valid = False
                msgs.append(f"shard-{shard.shard_id}: {msg}")
        return PipelineStats(
            total_ingested=total_ingested,
            total_audited=total_audited,
            all_ledgers_valid=all_valid,
            ledger_messages=tuple(msgs),
        )
