"""Tests for cryptographic SHA-256 audit ledger and sliding-window circuit breaker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_safety.audit_ledger import AuditLedger, AuditRecord
from voice_safety.circuit_breaker import AgentCircuitBreaker, BreakerState


class TestAuditAndCircuitBreaker(unittest.TestCase):
    def test_audit_ledger_hash_chain_and_tamper_detection(self) -> None:
        ledger = AuditLedger(retain_window=100)
        for i in range(10):
            ledger.record(call_id=f"c-{i}", turn_index=i, decision="ALLOW", violation_count=0)

        ok, _ = ledger.verify_integrity()
        self.assertTrue(ok)
        self.assertEqual(ledger.ingested_count, 10)
        self.assertEqual(ledger.audited_count, 10)

        # Simulate record tampering inside retained buffer
        orig = ledger._recent_records[3]
        ledger._recent_records[3] = AuditRecord(
            sequence=orig.sequence,
            call_id=orig.call_id,
            turn_index=orig.turn_index,
            decision="TAMPERED",
            violation_count=orig.violation_count,
            prev_hash=orig.prev_hash,
            record_hash=orig.record_hash,
        )
        ok_after, msg = ledger.verify_integrity()
        self.assertFalse(ok_after)
        self.assertIn("Tampered", msg)

    def test_circuit_breaker_trips_and_recovers(self) -> None:
        cb = AgentCircuitBreaker(
            window_size=40,
            error_threshold=0.10,
            cooldown_seconds=2.0,
            min_samples=20,
        )
        # 18 clean + 3 violations = 3/21 = 14.3% > 10%
        for i in range(18):
            st = cb.record_and_check("agent-x", has_critical_violation=False, timestamp_ms=i * 100)
            self.assertEqual(st, BreakerState.CLOSED)
        for i in range(18, 21):
            st = cb.record_and_check("agent-x", has_critical_violation=True, timestamp_ms=i * 100)
        self.assertEqual(cb.state_of("agent-x"), BreakerState.OPEN)

        # During cooldown remains OPEN
        st_cool = cb.record_and_check("agent-x", has_critical_violation=False, timestamp_ms=2500)
        self.assertEqual(st_cool, BreakerState.OPEN)

        # After cooldown (2000ms after 2000ms), transitions to HALF_OPEN then CLOSED on clean sample
        st_rec = cb.record_and_check("agent-x", has_critical_violation=False, timestamp_ms=4500)
        self.assertEqual(st_rec, BreakerState.CLOSED)


if __name__ == "__main__":
    unittest.main()
