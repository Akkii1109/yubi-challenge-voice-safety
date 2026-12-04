"""Tests for multi-shard concurrency, zero-drop audit completeness, and latency SLA."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_safety.simulator import run_100k_scale_simulation


class TestScaleAndConcurrency(unittest.TestCase):
    def test_sharded_stream_10k_calls_zero_drops_and_sub_ms_p99(self) -> None:
        report = run_100k_scale_simulation(
            num_calls=10_000,
            turns_per_call=6,
            num_shards=8,
            max_workers=1,
            seed=7,
        )
        self.assertEqual(report.total_turns, 60_000)
        self.assertEqual(report.ingested_turns, 60_000)
        self.assertEqual(report.audited_turns, 60_000)
        self.assertTrue(report.all_ledgers_valid)
        self.assertLess(report.p99_latency_us, 1000.0)
        total_detected_violations = sum(report.violation_counts.values())
        self.assertGreaterEqual(total_detected_violations, 40)

    def test_multithreaded_sharded_stream_preserves_zero_drop_and_order(self) -> None:
        report = run_100k_scale_simulation(
            num_calls=2_000,
            turns_per_call=6,
            num_shards=8,
            max_workers=4,
            seed=11,
        )
        self.assertEqual(report.ingested_turns, 12_000)
        self.assertEqual(report.audited_turns, 12_000)
        self.assertTrue(report.all_ledgers_valid)
        self.assertNotIn("STATE_TRANSITION_ERROR", report.violation_counts)


if __name__ == "__main__":
    unittest.main()
