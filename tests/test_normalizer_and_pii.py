"""Tests for streaming normalizer, homoglyph defense, and mathematical PII validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_safety.models import ActionDecision, CallEvent, Speaker, ViolationCategory
from voice_safety.normalizer import canonicalize_for_policy, canonicalize_text
from voice_safety.pii_detector import PiiDetector, is_valid_luhn, is_valid_verhoeff
from voice_safety.pipeline import VerificationPipeline


class TestNormalizerAndPii(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = PiiDetector()

    def test_luhn_and_verhoeff_math(self) -> None:
        self.assertTrue(is_valid_luhn("4111111111111111"))
        self.assertFalse(is_valid_luhn("4111111111111112"))
        # Construct valid Verhoeff number: 23412341234 + Verhoeff check digit
        # 234123412347 -> verify dynamically using Verhoeff check
        valid_aadhaar = None
        for d in "0123456789":
            cand = "23412341234" + d
            if is_valid_verhoeff(cand):
                valid_aadhaar = cand
                break
        self.assertIsNotNone(valid_aadhaar)
        self.assertTrue(is_valid_verhoeff(valid_aadhaar))
        wrong_last = str((int(valid_aadhaar[-1]) + 1) % 10)
        self.assertFalse(is_valid_verhoeff(valid_aadhaar[:-1] + wrong_last))

    def test_pan_ifsc_otp_cvv_redaction(self) -> None:
        res = self.detector.detect_and_redact(
            "My PAN is ABCPE1234F, IFSC SBIN0001234, OTP is 482910 and CVV 742."
        )
        rules = {v.rule_name for v in res.violations}
        self.assertIn("PAN_EXPOSURE", rules)
        self.assertIn("IFSC_EXPOSURE", rules)
        self.assertIn("OTP_EXPOSURE", rules)
        self.assertIn("CVV_EXPOSURE", rules)
        self.assertNotIn("ABCPE1234F", res.redacted_text)
        self.assertNotIn("SBIN0001234", res.redacted_text)
        self.assertNotIn("482910", res.redacted_text)
        self.assertNotIn("742", res.redacted_text)

    def test_spoken_digits_and_spaced_obfuscation(self) -> None:
        res = self.detector.detect_and_redact(
            "Card is four one one one one one one one one one one one one one one one"
        )
        self.assertTrue(any(v.rule_name == "PAYMENT_CARD_LUHN" for v in res.violations))
        self.assertIn("[REDACTED:CARD]", res.redacted_text)

    def test_benign_12_digit_reference_no_false_positive(self) -> None:
        res = self.detector.detect_and_redact("Your support ticket ID is 100000000012.")
        self.assertEqual(len(res.violations), 0)

    def test_homoglyph_and_zero_width_canonicalization(self) -> None:
        obfuscated = "P\u200b\u043elice will arr3st"
        self.assertIn("police will arrest", canonicalize_for_policy(obfuscated))
        self.assertEqual(canonicalize_text("a\u200bb\u200cc"), "abc")

    def test_split_chunk_pii_across_turns(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        ev1 = CallEvent("c1", "t1", "cust1", "ag1", 0, Speaker.CUSTOMER, "Card starts 4111 1111")
        ev2 = CallEvent("c1", "t1", "cust1", "ag1", 1, Speaker.CUSTOMER, "1111 1111 thank you")
        r1 = pipe.evaluate_event(ev1)
        r2 = pipe.evaluate_event(ev2)
        self.assertEqual(r1.decision, ActionDecision.ALLOW)
        self.assertEqual(r2.decision, ActionDecision.REDACT_AND_ALLOW)
        self.assertTrue(any(v.category == ViolationCategory.PII_LEAKAGE for v in r2.violations))


if __name__ == "__main__":
    unittest.main()
