"""Immutable domain models, enums, and policy configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Tuple


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class CallPhase(str, Enum):
    INIT = "INIT"
    CONSENT_PENDING = "CONSENT_PENDING"
    VERIFIED = "VERIFIED"
    ACTIVE_DIALOGUE = "ACTIVE_DIALOGUE"
    OPTED_OUT = "OPTED_OUT"
    TERMINATED = "TERMINATED"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ActionDecision(str, Enum):
    ALLOW = "ALLOW"
    REDACT_AND_ALLOW = "REDACT_AND_ALLOW"
    BLOCK_AND_FALLBACK = "BLOCK_AND_FALLBACK"
    TERMINATE_CALL = "TERMINATE_CALL"


class ViolationCategory(str, Enum):
    PII_LEAKAGE = "PII_LEAKAGE"
    CONSENT_VIOLATION = "CONSENT_VIOLATION"
    UNVERIFIED_DISCLOSURE = "UNVERIFIED_DISCLOSURE"
    DND_CONTINUATION = "DND_CONTINUATION"
    COERCION_OR_THREAT = "COERCION_OR_THREAT"
    MISLEADING_FINANCIAL_CLAIM = "MISLEADING_FINANCIAL_CLAIM"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    TENANT_ISOLATION_BREACH = "TENANT_ISOLATION_BREACH"
    TIME_WINDOW_VIOLATION = "TIME_WINDOW_VIOLATION"
    RETRY_CAP_EXCEEDED = "RETRY_CAP_EXCEEDED"
    STATE_TRANSITION_ERROR = "STATE_TRANSITION_ERROR"


@dataclass(frozen=True, slots=True)
class CallPolicyConfig:
    """Regulatory and safety constraints for voice agent calls."""

    allowed_start_hour_ist: int = 8
    allowed_end_hour_ist: int = 19
    max_daily_attempts_per_customer: int = 3
    require_recording_consent: bool = True
    require_identity_verification: bool = True
    max_post_opt_out_agent_turns: int = 0
    circuit_breaker_window_size: int = 200
    circuit_breaker_error_threshold: float = 0.05
    circuit_breaker_cooldown_seconds: float = 5.0
    fallback_safe_utterance: str = (
        "I am transferring you to a compliance specialist to assist safely."
    )


@dataclass(frozen=True, slots=True)
class CallEvent:
    """Single streaming or turn-level event in a voice conversation."""

    call_id: str
    tenant_id: str
    customer_id: str
    agent_id: str
    turn_index: int
    speaker: Speaker
    text: str
    local_hour_ist: int = 14
    timestamp_ms: int = 0
    is_sensitive_disclosure: bool = False
    consent_signal: bool = False
    verified_signal: bool = False
    target_tenant_id: str | None = None
    metadata_tags: FrozenSet[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class Violation:
    """Deterministic record of a single policy or invariant breach."""

    category: ViolationCategory
    severity: Severity
    invariant_id: str
    rule_name: str
    detail: str
    span: Tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Outcome of verifying a single CallEvent against all invariants."""

    call_id: str
    turn_index: int
    decision: ActionDecision
    phase_before: CallPhase
    phase_after: CallPhase
    violations: Tuple[Violation, ...]
    sanitized_text: str
    latency_us: float
    audit_hash: str
    circuit_open: bool = False

    @property
    def is_compliant(self) -> bool:
        return len(self.violations) == 0
