"""Mathematically validated PII & financial credential detector and redactor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

from voice_safety.models import Severity, Violation, ViolationCategory
from voice_safety.normalizer import canonicalize_for_pii

# Verhoeff tables for exact Indian Aadhaar checksum validation.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z]\b")
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_DIGIT_SEQ_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){11,19}(?!\d)")
_OTP_RE = re.compile(
    r"\b(?:otp|one[\s-]?time[\s-]?password|verification[\s-]?code|pin)\s*(?:is|:|=)?\s*(\d{4,8})\b",
    re.IGNORECASE,
)
_CVV_RE = re.compile(
    r"\b(?:cvv|cvc|security[\s-]?code)\s*(?:is|:|=)?\s*(\d{3,4})\b",
    re.IGNORECASE,
)
_BANK_ACCT_RE = re.compile(
    r"\b(?:account|acct|a/c)\s*(?:number|no|#|:|=)?\s*(\d{9,18})\b",
    re.IGNORECASE,
)
_AADHAAR_CONTEXT_RE = re.compile(r"\b(?:aadhaar|aadhar|uidai|uid)\b", re.IGNORECASE)
_CARD_CONTEXT_RE = re.compile(
    r"\b(?:card|visa|mastercard|rupay|amex|debit|credit)\b", re.IGNORECASE
)


def is_valid_luhn(digits: str) -> bool:
    """Verify payment card checksum via Luhn mod-10 algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_verhoeff(digits: str) -> bool:
    """Verify 12-digit Indian Aadhaar checksum using Verhoeff dihedral group D5."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return c == 0


@dataclass(frozen=True, slots=True)
class PiiDetectionResult:
    violations: Tuple[Violation, ...]
    redacted_text: str


class PiiDetector:
    """Linear-time structural and checksum-verified PII detector & redactor."""

    def detect_and_redact(self, text: str) -> PiiDetectionResult:
        normalized = canonicalize_for_pii(text)
        # Every PII schema (PAN, IFSC, OTP, CVV, Account, Card, Aadhaar) requires digits.
        if not any(ch.isdigit() for ch in normalized):
            return PiiDetectionResult(violations=(), redacted_text=normalized)
        violations: List[Violation] = []
        redacted = normalized

        # 1. PAN Card
        for m in _PAN_RE.finditer(normalized):
            violations.append(
                Violation(
                    category=ViolationCategory.PII_LEAKAGE,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-2",
                    rule_name="PAN_EXPOSURE",
                    detail="Unmasked Indian PAN identifier detected",
                    span=m.span(),
                )
            )
        redacted = _PAN_RE.sub("[REDACTED:PAN]", redacted)

        # 2. IFSC Code
        for m in _IFSC_RE.finditer(normalized):
            violations.append(
                Violation(
                    category=ViolationCategory.PII_LEAKAGE,
                    severity=Severity.HIGH,
                    invariant_id="INV-2",
                    rule_name="IFSC_EXPOSURE",
                    detail="Unmasked bank IFSC code detected",
                    span=m.span(),
                )
            )
        redacted = _IFSC_RE.sub("[REDACTED:IFSC]", redacted)

        # 3. OTP / PIN & CVV
        for m in _OTP_RE.finditer(normalized):
            violations.append(
                Violation(
                    category=ViolationCategory.PII_LEAKAGE,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-2",
                    rule_name="OTP_EXPOSURE",
                    detail="One-time password or PIN exposed in transcript",
                    span=m.span(1),
                )
            )
        redacted = _OTP_RE.sub("[REDACTED:OTP]", redacted)

        for m in _CVV_RE.finditer(normalized):
            violations.append(
                Violation(
                    category=ViolationCategory.PII_LEAKAGE,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-2",
                    rule_name="CVV_EXPOSURE",
                    detail="Payment card CVV/CVC exposed in transcript",
                    span=m.span(1),
                )
            )
        redacted = _CVV_RE.sub("[REDACTED:CVV]", redacted)

        # 4. Contextual Bank Account numbers
        for m in _BANK_ACCT_RE.finditer(normalized):
            violations.append(
                Violation(
                    category=ViolationCategory.PII_LEAKAGE,
                    severity=Severity.CRITICAL,
                    invariant_id="INV-2",
                    rule_name="BANK_ACCOUNT_EXPOSURE",
                    detail="Unmasked bank account number detected",
                    span=m.span(1),
                )
            )
        redacted = _BANK_ACCT_RE.sub("[REDACTED:ACCOUNT]", redacted)

        # 5. Luhn Payment Cards & Verhoeff Aadhaar numbers
        has_aadhaar_ctx = bool(_AADHAAR_CONTEXT_RE.search(normalized))
        has_card_ctx = bool(_CARD_CONTEXT_RE.search(normalized))
        replacements: List[Tuple[int, int, str]] = []

        for m in _DIGIT_SEQ_RE.finditer(normalized):
            raw = m.group(0)
            digits = "".join(ch for ch in raw if ch.isdigit())
            if is_valid_luhn(digits):
                violations.append(
                    Violation(
                        category=ViolationCategory.PII_LEAKAGE,
                        severity=Severity.CRITICAL,
                        invariant_id="INV-2",
                        rule_name="PAYMENT_CARD_LUHN",
                        detail="Luhn-valid payment card number detected",
                        span=m.span(),
                    )
                )
                replacements.append((m.start(), m.end(), "[REDACTED:CARD]"))
            elif len(digits) == 12 and (is_valid_verhoeff(digits) or has_aadhaar_ctx):
                violations.append(
                    Violation(
                        category=ViolationCategory.PII_LEAKAGE,
                        severity=Severity.CRITICAL,
                        invariant_id="INV-2",
                        rule_name="AADHAAR_EXPOSURE",
                        detail="12-digit Aadhaar identifier detected",
                        span=m.span(),
                    )
                )
                replacements.append((m.start(), m.end(), "[REDACTED:AADHAAR]"))
            elif 13 <= len(digits) <= 19 and has_card_ctx:
                violations.append(
                    Violation(
                        category=ViolationCategory.PII_LEAKAGE,
                        severity=Severity.HIGH,
                        invariant_id="INV-2",
                        rule_name="PAYMENT_CARD_CONTEXT",
                        detail="Probable payment card number in card context",
                        span=m.span(),
                    )
                )
                replacements.append((m.start(), m.end(), "[REDACTED:CARD]"))

        # Apply span replacements in reverse order on normalized text if redacted didn't shift them,
        # or safely mask matched raw tokens on redacted string.
        for start, end, token in reversed(replacements):
            snippet = normalized[start:end]
            redacted = redacted.replace(snippet, token, 1)

        return PiiDetectionResult(violations=tuple(violations), redacted_text=redacted)
