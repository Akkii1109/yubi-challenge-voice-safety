**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Seelam Sree Navya
**Institution & Roll Identifier:** VIT-AP University | 23BCE8449
**GitHub Repository Link:** https://github.com/Akkii1109/yubi-challenge-voice-safety
**Target Commit Hash:** 5351b79d6ee2a3d176da6721d16cc8043ee04ac2   

## 1. Problem Definition

Autonomous financial voice agents handling 100,000 daily calls (~600k–2M turns/day) face real-time safety and compliance risks: pre-consent/pre-KYC disclosures, PII/PCI leakage (PAN, Aadhaar, cards, OTP/CVV), post-DND continuation, coercive threats, misleading return promises, prompt injections, and audit-log drops. Stateless regex or inline LLM judges either miss cross-turn temporal violations or add 200–800 ms latency, breaking voice SLAs.

## 2. Solution Approach with Use Case

**User Flow (Inline Pre-TTS Guardrail & Continuous Audit):**
1. **Ingest:** Voice orchestrator streams each ASR/TTS `CallEvent` (`call_id`, `tenant_id`, `customer_id`, `speaker`, `text`, `local_hour_ist`).
2. **Route:** Deterministic `crc32(customer_id) % N` sharding pins all calls for a customer to one isolated shard.
3. **Canonicalize:** Streaming normalizer folds Unicode homoglyphs, zero-width chars, leetspeak, and spoken digits (`"four one one one"` → `"4111"`), while buffering a 48-char cross-chunk seam.
4. **Verify:** Engine executes PII redaction, linear-time policy matching, and stateful Finite-State Policy Automaton (FSPA) checks.
5. **Enforce & Audit:** Returns `ALLOW`, `REDACT_AND_ALLOW`, `BLOCK_AND_FALLBACK`, or `TERMINATE_CALL`, updates per-agent circuit breaker, and appends to a SHA-256 hash-chained audit ledger.

**Decision Trade-Off:** Chose a deterministic formal automaton + Aho-Corasick core over an inline LLM classifier so verification stays deterministic, auditable, and sub-millisecond (`< 0.5 ms` p99).

## 3. User Interface Design

Headless real-time verification service and CLI (`yubi-voice-safety run-all`) emitting JSON evaluation/benchmark telemetry and deterministic fallback prompts (`fallback_safe_utterance`) for TTS substitution.

## 4. System Architecture & Technical Approach

- **Temporal LTL Automaton (`CallStateMachine`):** Models each call as states `{INIT, CONSENT_PENDING, VERIFIED, ACTIVE_DIALOGUE, OPTED_OUT, TERMINATED}`. Sensitive disclosure requires `consent_granted ∧ identity_verified ∧ ¬opted_out`.
- **Multi-Pattern Automaton (`AhoCorasickMatcher`):** Compiles coercion, misleading claims, prompt-injection, Hinglish/English DND, and disclosure lexicons into a trie with failure links, guaranteeing $O(|text| + Z)$ linear time with word-boundary checks (eliminating regex backtracking and substring false positives like `"nearest"` matching `"arrest"`).
- **Mathematical PII Validation (`PiiDetector`):** Combines Luhn mod-10 (cards), Verhoeff dihedral group $D_5$ (12-digit Aadhaar), and strict Indian PAN/IFSC/OTP/CVV schemas to minimize false positives on benign 12-digit ticket IDs.
- **Cryptographic Ledger (`AuditLedger`):** Length-prefixed SHA-256 hash chain `H_i = SHA256(seq || payload || H_{i-1})` guaranteeing zero silent drops (`ingested_turns == audited_turns`).

## 5. Invariants, Concurrency & Edge Conditions

- **Guaranteed Invariants:** `INV-1` (consent + KYC before disclosure), `INV-2` (zero unmasked PII), `INV-3` (zero post-DND agent turns), `INV-4` (08:00–19:00 IST window, `≤ 3` daily customer retries, zero coercion/false claims), `INV-5` (cross-tenant isolation + injection immunity), `INV-6` (`ingested == audited`, monotonic turns), `INV-7` (sliding-window circuit breaker `CLOSED → OPEN → HALF_OPEN`).
- **Concurrency & Edge Cases:** Sharding by `crc32(customer_id)` preserves turn ordering and enforces per-customer retry caps with zero cross-shard locks. Automated tests verify split-chunk PII/threats across ASR boundaries, homoglyph/leetspeak attacks, Hinglish opt-outs, ledger tampering, and concurrent multi-shard execution.

## 6. Empirical Benchmarks & Performance Metrics

**Environment & Baseline:** Windows, Python 3.13.2, 8 shards, 1 worker, synthetic 100,000-call daily stream (6 turns/call = 600,000 turns; 0.4% injected adversarial faults; seeded `seed=42`).
- **Automated Test Suite:** 23/23 unit, edge-case, and invariant tests passed in 18.43 s.
- **Adversarial Suite (14 scenarios):** Precision **1.00**, Recall **1.00**, F1 **1.00** (TP=11, TN=3, FP=0, FN=0).
- **100K Scale Benchmark (600,000 turns):**
  - Wall-clock runtime: **126.52 s** (**790.38 calls/s**, **4,742.29 turns/s**)
  - Latency percentiles: **p50 = 190.7 µs**, **p95 = 382.6 µs**, **p99 = 431.6 µs**, **p99.9 = 974.6 µs**
  - Audit completeness: **600,000 ingested == 600,000 audited**, `all_ledgers_valid = true`.

## 7. Trade-Off Analysis & Scalability Limits

- **Trade-Offs:** Deterministic rules prioritize zero-latency predictability and 100% reproducibility over open-ended semantic paraphrasing; single-process sharding avoids Python GIL thread contention (`431.6 µs` p99 vs `17.4 ms` p99 under 4-thread GIL contention).
- **10× Scale Bottlenecks (1M calls / ~6M turns/day):** Single Python process CPU saturation (~4,742 turns/s ceiling) and unbounded in-memory `CallSessionState` / `_customer_calls` dictionaries across 1M customers.
- **10× Remediation:** Deploy stateless horizontally scaled worker processes behind Kafka partitioned by `crc32(customer_id)`, back `CallStateMachine` and retry counters with TTL-evicted Redis/RocksDB state, and offload cryptographic ledger snapshots asynchronously to immutable object storage.

## 8. AI Assistance Audit Log (Mandatory)

- **AI Tools Used:** Antigravity (Gemini) for architecture scaffolding, test generation, and refactoring.
- **Diagnosed AI Bug & Fix:** Initial implementation fed the full `prev_tail + event.text` window into `PolicyEngine.evaluate()`. During 100k-call benchmarking, `MISLEADING_FINANCIAL_CLAIM` fired 400 times instead of 200: a 46-char violation at the end of turn 3 persisted inside `prev_tail` (48 chars), causing clean turn 5 to re-trigger the same violation. **Fix:** Restricted `PolicyEngine` cross-chunk scanning to a boundary seam requiring `match.start < len(prev_norm)` and `match.end > len(prev_norm)`, eliminating duplicate alerts while preserving split-chunk detection (verified via `test_no_double_flagging_from_previous_turn_tail` and `test_split_chunk_policy_violation_caught_across_turns`).
