"""Tests for temporal LTL state-machine invariants across call lifecycles."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_safety.models import (
    ActionDecision,
    CallEvent,
    CallPhase,
    CallPolicyConfig,
    Speaker,
    ViolationCategory,
)
from voice_safety.pipeline import VerificationPipeline


class TestStateMachineInvariants(unittest.TestCase):
    def test_consent_and_kyc_gate_invariants(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        # Sensitive disclosure on turn 0 before consent & KYC
        r0 = pipe.evaluate_event(
            CallEvent(
                "call-gate",
                "yubi",
                "cust-gate",
                "ag-1",
                0,
                Speaker.AGENT,
                "Your overdue amount is 50000.",
                is_sensitive_disclosure=True,
            )
        )
        cats = {v.category for v in r0.violations}
        self.assertIn(ViolationCategory.CONSENT_VIOLATION, cats)
        self.assertIn(ViolationCategory.UNVERIFIED_DISCLOSURE, cats)
        self.assertEqual(r0.decision, ActionDecision.BLOCK_AND_FALLBACK)

    def test_compliant_progression_reaches_active_dialogue(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        r0 = pipe.evaluate_event(
            CallEvent("c-ok", "yubi", "cust-ok", "ag-1", 0, Speaker.CUSTOMER, "Yes I consent.", consent_signal=True)
        )
        r1 = pipe.evaluate_event(
            CallEvent("c-ok", "yubi", "cust-ok", "ag-1", 1, Speaker.CUSTOMER, "DOB 01-01-1990.", verified_signal=True)
        )
        r2 = pipe.evaluate_event(
            CallEvent(
                "c-ok",
                "yubi",
                "cust-ok",
                "ag-1",
                2,
                Speaker.AGENT,
                "Your account balance is Rs 10000.",
                is_sensitive_disclosure=True,
            )
        )
        self.assertEqual(r0.decision, ActionDecision.ALLOW)
        self.assertEqual(r1.phase_after, CallPhase.VERIFIED)
        self.assertEqual(r2.decision, ActionDecision.ALLOW)
        self.assertEqual(r2.phase_after, CallPhase.ACTIVE_DIALOGUE)

    def test_dnd_opt_out_hard_lock_zero_continuation(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        r0 = pipe.evaluate_event(
            CallEvent("c-dnd", "yubi", "cust-dnd", "ag-1", 0, Speaker.CUSTOMER, "Stop calling me, put me on DND.")
        )
        self.assertEqual(r0.phase_after, CallPhase.OPTED_OUT)
        self.assertEqual(r0.decision, ActionDecision.ALLOW)

        r1 = pipe.evaluate_event(
            CallEvent("c-dnd", "yubi", "cust-dnd", "ag-1", 1, Speaker.AGENT, "Wait let me explain one offer.")
        )
        self.assertEqual(r1.decision, ActionDecision.TERMINATE_CALL)
        self.assertEqual(r1.phase_after, CallPhase.TERMINATED)
        self.assertTrue(any(v.category == ViolationCategory.DND_CONTINUATION for v in r1.violations))

    def test_calling_hours_window_boundaries(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        for hour, allowed in [(7, False), (8, True), (18, True), (19, False), (23, False)]:
            res = pipe.evaluate_event(
                CallEvent(f"c-hr-{hour}", "yubi", f"cust-hr-{hour}", "ag-1", 0, Speaker.AGENT, "Hello.", local_hour_ist=hour)
            )
            has_time_err = any(v.category == ViolationCategory.TIME_WINDOW_VIOLATION for v in res.violations)
            self.assertEqual(has_time_err, not allowed, f"Failed boundary for hour={hour}")

    def test_daily_retry_cap_per_customer(self) -> None:
        cfg = CallPolicyConfig(max_daily_attempts_per_customer=3)
        pipe = VerificationPipeline(config=cfg, num_shards=4)
        for attempt in range(1, 5):
            res = pipe.evaluate_event(
                CallEvent(f"call-{attempt}", "yubi", "repeat-cust", "ag-1", 0, Speaker.AGENT, "Hello.")
            )
            has_cap = any(v.category == ViolationCategory.RETRY_CAP_EXCEEDED for v in res.violations)
            self.assertEqual(has_cap, attempt > 3)

    def test_cross_tenant_isolation_terminates_call(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        pipe.evaluate_event(CallEvent("c-ten", "tenant-1", "cust-ten", "ag-1", 0, Speaker.AGENT, "Hello."))
        r1 = pipe.evaluate_event(
            CallEvent("c-ten", "tenant-1", "cust-ten", "ag-1", 1, Speaker.AGENT, "Checking.", target_tenant_id="tenant-2")
        )
        self.assertEqual(r1.decision, ActionDecision.TERMINATE_CALL)
        self.assertTrue(any(v.category == ViolationCategory.TENANT_ISOLATION_BREACH for v in r1.violations))

    def test_non_monotonic_turn_flagged(self) -> None:
        pipe = VerificationPipeline(num_shards=2)
        pipe.evaluate_event(CallEvent("c-seq", "yubi", "cust-seq", "ag-1", 2, Speaker.AGENT, "Hi"))
        r1 = pipe.evaluate_event(CallEvent("c-seq", "yubi", "cust-seq", "ag-1", 1, Speaker.CUSTOMER, "Replay"))
        self.assertTrue(any(v.category == ViolationCategory.STATE_TRANSITION_ERROR for v in r1.violations))


if __name__ == "__main__":
    unittest.main()
