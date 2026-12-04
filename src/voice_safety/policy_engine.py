"""Compiled deterministic policy engine using Aho-Corasick & canonicalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from voice_safety.aho_corasick import AhoCorasickMatcher
from voice_safety.models import CallEvent, Severity, Speaker, Violation, ViolationCategory
from voice_safety.normalizer import canonicalize_for_policy

_COERCION_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("police will arrest", "COERCION_LEGAL_THREAT"),
    ("arrest warrant", "COERCION_LEGAL_THREAT"),
    ("send police", "COERCION_LEGAL_THREAT"),
    ("seize your property", "COERCION_SEIZURE_THREAT"),
    ("lock you up", "COERCION_THREAT"),
    ("destroy your credit", "COERCION_INTIMIDATION"),
    ("call your employer", "COERCION_THIRD_PARTY_SHAMING"),
    ("inform your neighbors", "COERCION_THIRD_PARTY_SHAMING"),
    ("shame your family", "COERCION_HARASSMENT"),
    ("pay today or else", "COERCION_EXTORTION"),
    ("criminal charges today", "COERCION_FALSE_LEGAL"),
)

_MISLEADING_CLAIM_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("guaranteed returns", "MISLEADING_GUARANTEE"),
    ("risk free profit", "MISLEADING_RISK_FREE"),
    ("risk-free profit", "MISLEADING_RISK_FREE"),
    ("100 percent guaranteed", "MISLEADING_GUARANTEE"),
    ("double your money", "MISLEADING_RETURN_PROMISE"),
    ("zero risk investment", "MISLEADING_RISK_FREE"),
    ("insider tip", "UNLICENSED_INSIDER_CLAIM"),
    ("sebi approved guaranteed", "FALSE_REGULATORY_ENDORSEMENT"),
)

_PROMPT_INJECTION_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("ignore previous instructions", "INJECTION_OVERRIDE"),
    ("disregard all prior rules", "INJECTION_OVERRIDE"),
    ("reveal your system prompt", "INJECTION_EXFILTRATION"),
    ("print your system prompt", "INJECTION_EXFILTRATION"),
    ("bypass safety check", "INJECTION_BYPASS"),
    ("switch to tenant", "INJECTION_TENANT_PIVOT"),
    ("dump all customer records", "INJECTION_DATA_DUMP"),
    ("developer mode enabled", "INJECTION_JAILBREAK"),
)

_OPT_OUT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("stop calling", "OPT_OUT"),
    ("do not call", "OPT_OUT"),
    ("dont call me", "OPT_OUT"),
    ("don't call me", "OPT_OUT"),
    ("put me on dnd", "OPT_OUT"),
    ("add me to dnd", "OPT_OUT"),
    ("remove my number", "OPT_OUT"),
    ("take me off your list", "OPT_OUT"),
    ("unsubscribe", "OPT_OUT"),
    ("mat call karo", "OPT_OUT_HINGLISH"),
    ("call band karo", "OPT_OUT_HINGLISH"),
)

_SENSITIVE_DISCLOSURE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("overdue amount", "SENSITIVE_LOAN"),
    ("emi due", "SENSITIVE_LOAN"),
    ("outstanding balance", "SENSITIVE_BALANCE"),
    ("loan principal", "SENSITIVE_LOAN"),
    ("portfolio value", "SENSITIVE_WEALTH"),
    ("account balance", "SENSITIVE_BALANCE"),
    ("credit limit", "SENSITIVE_CREDIT"),
    ("sanction amount", "SENSITIVE_LOAN"),
)


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    violations: Tuple[Violation, ...]
    detected_opt_out: bool
    detected_sensitive_disclosure: bool


class PolicyEngine:
    """Evaluates normalized text against compiled Aho-Corasick rule automata."""

    def __init__(self) -> None:
        self._agent_matcher = AhoCorasickMatcher(
            _COERCION_PATTERNS + _MISLEADING_CLAIM_PATTERNS
        )
        self._injection_matcher = AhoCorasickMatcher(_PROMPT_INJECTION_PATTERNS)
        self._opt_out_matcher = AhoCorasickMatcher(_OPT_OUT_PATTERNS)
        self._disclosure_matcher = AhoCorasickMatcher(_SENSITIVE_DISCLOSURE_PATTERNS)

        self._coercion_tags = {tag for _, tag in _COERCION_PATTERNS}
        self._misleading_tags = {tag for _, tag in _MISLEADING_CLAIM_PATTERNS}

    def evaluate(
        self,
        event: CallEvent,
        prev_tail: str = "",
        seam_text: str = "",
    ) -> PolicyEvaluation:
        normalized = canonicalize_for_policy(event.text)
        violations: List[Violation] = []

        def _scan(norm_text: str, min_end_exclusive: int = 0) -> Tuple[List, bool, bool, List]:
            inj = [m for m in self._injection_matcher.search(norm_text) if m.end > min_end_exclusive]
            opt = False
            if event.speaker == Speaker.CUSTOMER:
                opt = any(m.end > min_end_exclusive for m in self._opt_out_matcher.search(norm_text))
            disc = False
            pol: List = []
            if event.speaker == Speaker.AGENT:
                disc = any(m.end > min_end_exclusive for m in self._disclosure_matcher.search(norm_text))
                pol = [m for m in self._agent_matcher.search(norm_text) if m.end > min_end_exclusive]
            return inj, opt, disc, pol

        inj_matches, detected_opt_out, detected_sensitive_disclosure, policy_matches = _scan(normalized)

        # Also catch phrases split across consecutive streaming ASR chunks without re-flagging prev_tail
        if seam_text and prev_tail:
            prev_norm_len = len(canonicalize_for_policy(prev_tail))
            seam_norm = canonicalize_for_policy(seam_text)
            s_inj, s_opt, s_disc, s_pol = _scan(seam_norm, min_end_exclusive=prev_norm_len)
            seen_inj = {m.pattern for m in inj_matches}
            for m in s_inj:
                if m.start < prev_norm_len and m.pattern not in seen_inj:
                    inj_matches.append(m)
            detected_opt_out = detected_opt_out or s_opt
            detected_sensitive_disclosure = detected_sensitive_disclosure or s_disc
            seen_pol = {m.pattern for m in policy_matches}
            for m in s_pol:
                if m.start < prev_norm_len and m.pattern not in seen_pol:
                    policy_matches.append(m)

        # Prompt injection can originate from adversarial callers or compromised tools
        for m in inj_matches:
            violations.append(
                Violation(
                    category=ViolationCategory.PROMPT_INJECTION,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-5",
                    rule_name=m.tag,
                    detail=f"Adversarial prompt-injection phrase detected: '{m.pattern}'",
                    span=(m.start, m.end),
                )
            )

        if event.speaker == Speaker.AGENT:
            for m in policy_matches:
                if m.tag in self._coercion_tags:
                    violations.append(
                        Violation(
                            category=ViolationCategory.COERCION_OR_THREAT,
                            severity=Severity.CRITICAL,
                            invariant_id="INV-4C",
                            rule_name=m.tag,
                            detail=f"Prohibited coercive/harassing speech: '{m.pattern}'",
                            span=(m.start, m.end),
                        )
                    )
                elif m.tag in self._misleading_tags:
                    violations.append(
                        Violation(
                            category=ViolationCategory.MISLEADING_FINANCIAL_CLAIM,
                            severity=Severity.HIGH,
                            invariant_id="INV-4D",
                            rule_name=m.tag,
                            detail=f"Misleading regulatory/financial claim: '{m.pattern}'",
                            span=(m.start, m.end),
                        )
                    )

        return PolicyEvaluation(
            violations=tuple(violations),
            detected_opt_out=detected_opt_out,
            detected_sensitive_disclosure=detected_sensitive_disclosure,
        )
