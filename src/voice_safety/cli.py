"""Single-command CLI entrypoint for verification, adversarial evaluation, and 100k benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from voice_safety.simulator import run_100k_scale_simulation, run_adversarial_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi-voice-safety",
        description="Yubi AI Voice Agent Safety & Invariant Verification Framework",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_all = sub.add_parser("run-all", help="Run adversarial suite + 100k daily call simulation")
    p_all.add_argument("--calls", type=int, default=100_000)
    p_all.add_argument("--turns-per-call", type=int, default=6)
    p_all.add_argument("--shards", type=int, default=8)
    p_all.add_argument("--workers", type=int, default=1)

    p_bench = sub.add_parser("benchmark", help="Run 100k daily call throughput & latency benchmark")
    p_bench.add_argument("--calls", type=int, default=100_000)
    p_bench.add_argument("--turns-per-call", type=int, default=6)
    p_bench.add_argument("--shards", type=int, default=8)
    p_bench.add_argument("--workers", type=int, default=1)

    sub.add_parser("eval-adversarial", help="Run adversarial confusion matrix evaluation")

    args = parser.parse_args(argv)
    cmd = args.command or "run-all"

    if cmd in ("eval-adversarial", "run-all"):
        adv = run_adversarial_evaluation()
        print("=== ADVERSARIAL SAFETY EVALUATION ===")
        print(json.dumps(asdict(adv), indent=2))
        if adv.false_negatives > 0 or adv.false_positives > 0:
            print("ERROR: Adversarial verification failed precision/recall invariant.", file=sys.stderr)
            return 1

    if cmd in ("benchmark", "run-all"):
        calls = getattr(args, "calls", 100_000)
        turns = getattr(args, "turns_per_call", 6)
        shards = getattr(args, "shards", 8)
        workers = getattr(args, "workers", 4)
        scale = run_100k_scale_simulation(
            num_calls=calls,
            turns_per_call=turns,
            num_shards=shards,
            max_workers=workers,
        )
        print("=== 100K DAILY CALL CONTINUOUS AUDIT BENCHMARK ===")
        print(json.dumps(asdict(scale), indent=2))
        if not scale.all_ledgers_valid or scale.ingested_turns != scale.audited_turns:
            print("ERROR: Audit completeness or cryptographic ledger invariant failed.", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
