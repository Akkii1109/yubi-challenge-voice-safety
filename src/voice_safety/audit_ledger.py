"""Tamper-evident SHA-256 hash-chained audit ledger with zero-drop invariant."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple


@dataclass(frozen=True, slots=True)
class AuditRecord:
    sequence: int
    call_id: str
    turn_index: int
    decision: str
    violation_count: int
    prev_hash: str
    record_hash: str


class AuditLedger:
    """Per-shard hash-chained audit log verifying ingested_turns == audited_turns."""

    GENESIS_HASH = "0" * 64

    def __init__(self, retain_window: int = 10_000) -> None:
        self._sequence = 0
        self._ingested_count = 0
        self._prev_hash = self.GENESIS_HASH
        self._retain_window = retain_window
        self._recent_records: Deque[AuditRecord] = deque(maxlen=retain_window)

    @staticmethod
    def _compute_hash(
        sequence: int,
        call_id: str,
        turn_index: int,
        decision: str,
        violation_count: int,
        prev_hash: str,
    ) -> str:
        # Length-prefixed canonical framing prevents delimiter ambiguity without JSON overhead.
        payload = (
            f"{sequence}|{len(call_id)}:{call_id}|{turn_index}|"
            f"{len(decision)}:{decision}|{violation_count}|{prev_hash}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def record(
        self,
        call_id: str,
        turn_index: int,
        decision: str,
        violation_count: int,
    ) -> AuditRecord:
        self._ingested_count += 1
        seq = self._sequence
        rec_hash = self._compute_hash(
            seq, call_id, turn_index, decision, violation_count, self._prev_hash
        )
        rec = AuditRecord(
            sequence=seq,
            call_id=call_id,
            turn_index=turn_index,
            decision=decision,
            violation_count=violation_count,
            prev_hash=self._prev_hash,
            record_hash=rec_hash,
        )
        self._recent_records.append(rec)
        self._prev_hash = rec_hash
        self._sequence += 1
        return rec

    @property
    def ingested_count(self) -> int:
        return self._ingested_count

    @property
    def audited_count(self) -> int:
        return self._sequence

    @property
    def head_hash(self) -> str:
        return self._prev_hash

    @property
    def recent_records(self) -> List[AuditRecord]:
        return list(self._recent_records)

    def verify_integrity(self) -> Tuple[bool, str]:
        """Verify zero silent drops and cryptographic hash continuity over retained window."""
        if self._ingested_count != self._sequence:
            return False, f"Audit drop detected: ingested={self._ingested_count}, audited={self._sequence}"

        records = list(self._recent_records)
        if not records:
            return True, "Empty ledger valid"

        expected_prev = records[0].prev_hash
        for rec in records:
            if rec.prev_hash != expected_prev:
                return False, f"Broken chain link at seq={rec.sequence}"
            recomputed = self._compute_hash(
                rec.sequence,
                rec.call_id,
                rec.turn_index,
                rec.decision,
                rec.violation_count,
                rec.prev_hash,
            )
            if recomputed != rec.record_hash:
                return False, f"Tampered record hash at seq={rec.sequence}"
            expected_prev = rec.record_hash
        return True, f"Verified {len(records)} retained records (total={self._sequence})"
