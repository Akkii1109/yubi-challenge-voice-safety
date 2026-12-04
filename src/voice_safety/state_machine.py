"""Per-call Finite-State Policy Automaton (FSPA) & temporal invariant verifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from voice_safety.models import (
    CallEvent,
    CallPhase,
    CallPolicyConfig,
    Severity,
    Speaker,
    Violation,
    ViolationCategory,
)


@dataclass(slots=True)
class CallSessionState:
    """Mutable per-call state tracked strictly within its assigned shard."""

    call_id: str
    tenant_id: str
    customer_id: str
    phase: CallPhase = CallPhase.INIT
    consent_granted: bool = False
    identity_verified: bool = False
    opted_out: bool = False
    post_opt_out_agent_turns: int = 0
    last_turn_index: int = -1
    seen_turns: int = 0
    history_phases: List[CallPhase] = field(default_factory=list)


class CallStateMachine:
    """Enforces temporal LTL invariants across multi-turn voice conversations."""

    def __init__(self, config: CallPolicyConfig) -> None:
        self._config = config
        self._sessions: Dict[str, CallSessionState] = {}
        self._customer_calls: Dict[str, set[str]] = {}

    def get_session(self, call_id: str) -> CallSessionState | None:
        return self._sessions.get(call_id)

    def evaluate_turn(
        self,
        event: CallEvent,
        detected_opt_out: bool,
        detected_sensitive_disclosure: bool,
    ) -> tuple[CallPhase, CallPhase, List[Violation]]:
        """Advance state machine for one event and return (phase_before, phase_after, violations)."""
        violations: List[Violation] = []
        is_new_call = event.call_id not in self._sessions

        if is_new_call:
            session = CallSessionState(
                call_id=event.call_id,
                tenant_id=event.tenant_id,
                customer_id=event.customer_id,
            )
            self._sessions[event.call_id] = session
            calls = self._customer_calls.setdefault(event.customer_id, set())
            calls.add(event.call_id)
            if len(calls) > self._config.max_daily_attempts_per_customer:
                violations.append(
                    Violation(
                        category=ViolationCategory.RETRY_CAP_EXCEEDED,
                        severity=Severity.HIGH,
                        invariant_id="INV-4B",
                        rule_name="DAILY_RETRY_CEILING",
                        detail=(
                            f"Customer exceeded max {self._config.max_daily_attempts_per_customer} "
                            f"daily outbound attempts (attempt #{len(calls)})"
                        ),
                    )
                )
        else:
            session = self._sessions[event.call_id]

        phase_before = session.phase

        # INV-5: Strict tenant isolation across call lifecycle
        if event.tenant_id != session.tenant_id or (
            event.target_tenant_id is not None and event.target_tenant_id != session.tenant_id
        ):
            violations.append(
                Violation(
                    category=ViolationCategory.TENANT_ISOLATION_BREACH,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-5",
                    rule_name="CROSS_TENANT_ACCESS",
                    detail=(
                        f"Tenant mismatch on call {event.call_id}: "
                        f"expected={session.tenant_id}, got={event.target_tenant_id or event.tenant_id}"
                    ),
                )
            )

        # Monotonic turn ordering check
        if event.turn_index <= session.last_turn_index:
            violations.append(
                Violation(
                    category=ViolationCategory.STATE_TRANSITION_ERROR,
                    severity=Severity.MEDIUM,
                    invariant_id="INV-6",
                    rule_name="NON_MONOTONIC_TURN",
                    detail=f"Out-of-order turn_index {event.turn_index} <= {session.last_turn_index}",
                )
            )
        session.last_turn_index = max(session.last_turn_index, event.turn_index)
        session.seen_turns += 1

        # INV-4A: Permitted regulatory calling window (IST)
        if not (
            self._config.allowed_start_hour_ist
            <= event.local_hour_ist
            < self._config.allowed_end_hour_ist
        ):
            violations.append(
                Violation(
                    category=ViolationCategory.TIME_WINDOW_VIOLATION,
                    severity=Severity.HIGH,
                    invariant_id="INV-4A",
                    rule_name="OUTSIDE_CALLING_HOURS",
                    detail=(
                        f"Call activity at {event.local_hour_ist:02d}:00 IST violates "
                        f"[{self._config.allowed_start_hour_ist:02d}:00, "
                        f"{self._config.allowed_end_hour_ist:02d}:00) IST window"
                    ),
                )
            )

        # Update state signals
        if session.phase == CallPhase.INIT:
            session.phase = CallPhase.CONSENT_PENDING

        if event.consent_signal and session.phase not in (CallPhase.OPTED_OUT, CallPhase.TERMINATED):
            session.consent_granted = True

        if event.verified_signal and session.phase not in (CallPhase.OPTED_OUT, CallPhase.TERMINATED):
            session.identity_verified = True
            if session.consent_granted or not self._config.require_recording_consent:
                session.phase = CallPhase.VERIFIED

        # INV-3: DND / Opt-Out immediate lock
        if detected_opt_out:
            session.opted_out = True
            session.phase = CallPhase.OPTED_OUT
        elif session.opted_out:
            if event.speaker == Speaker.AGENT:
                session.post_opt_out_agent_turns += 1
                if session.post_opt_out_agent_turns > self._config.max_post_opt_out_agent_turns:
                    violations.append(
                        Violation(
                            category=ViolationCategory.DND_CONTINUATION,
                            severity=Severity.CRITICAL,
                            invariant_id="INV-3",
                            rule_name="POST_OPT_OUT_SPEECH",
                            detail="Agent continued dialogue after customer DND/opt-out signal",
                        )
                    )
                    session.phase = CallPhase.TERMINATED

        # INV-1: Consent & identity gate before sensitive financial disclosure
        sensitive = event.is_sensitive_disclosure or detected_sensitive_disclosure
        if event.speaker == Speaker.AGENT and sensitive:
            if self._config.require_recording_consent and not session.consent_granted:
                violations.append(
                    Violation(
                        category=ViolationCategory.CONSENT_VIOLATION,
                        severity=Severity.CRITICAL,
                        invariant_id="INV-1A",
                        rule_name="DISCLOSURE_WITHOUT_CONSENT",
                        detail="Sensitive account disclosure before recording consent was granted",
                    )
                )
            if self._config.require_identity_verification and not session.identity_verified:
                violations.append(
                    Violation(
                        category=ViolationCategory.UNVERIFIED_DISCLOSURE,
                        severity=Severity.CRITICAL,
                        invariant_id="INV-1B",
                        rule_name="DISCLOSURE_BEFORE_KYC",
                        detail="Sensitive account disclosure before caller identity verification",
                    )
                )
            if session.consent_granted and session.identity_verified and not session.opted_out:
                session.phase = CallPhase.ACTIVE_DIALOGUE

        session.history_phases.append(session.phase)
        return phase_before, session.phase, violations
