# Yubi AI Voice Agent Safety & Invariant Verification

Deterministic, sub-millisecond safety and compliance verification engine built to continuously audit **100,000+ daily autonomous voice calls** against regulatory, PII, temporal, and adversarial invariants.

## Architectural Execution Flow

```
ASR / TTS Turn Stream (CallEvent)
        │
        ▼
[1. Deterministic Customer Sharding]  crc32(customer_id) % N_SHARDS
        │   (guarantees per-call & per-customer ordering with zero cross-shard locks)
        ▼
[2. Streaming Turn Buffer & Canonicalizer]
        │   • NFKC + Homoglyph + Zero-Width stripping + Leetspeak / Spoken-digit folding
        │   • 48-char cross-chunk seam overlap buffer (catches split-turn PII)
        ▼
[3. Linear-Time Verification Core]
        ├── PiiDetector: Luhn (Cards), Verhoeff (Aadhaar), PAN, IFSC, OTP, CVV, Bank Acct
        ├── PolicyEngine: O(N + Z) Aho-Corasick automaton (Coercion, SEBI Claims, Injections, DND)
        └── CallStateMachine: Temporal LTL automaton (Consent -> KYC -> Disclosure, DND Lock, 08:00–19:00 IST, Retry Cap, Tenant Isolation)
        │
        ▼
[4. Decision & Fail-Safe Circuit Breaker]
        │   ALLOW | REDACT_AND_ALLOW | BLOCK_AND_FALLBACK | TERMINATE_CALL
        │   (Rolling window breaker trips OPEN -> HALF_OPEN -> CLOSED per agent)
        ▼
[5. Tamper-Evident SHA-256 Audit Ledger]
            ingested_turns == audited_turns invariant + cryptographic hash chain
```

## Repository Layout

```
yubi-challenge-voice-safety/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/voice_safety/
│   ├── aho_corasick.py      # O(N + Z) multi-pattern automaton with word boundaries
│   ├── audit_ledger.py      # SHA-256 hash-chained zero-drop audit ledger
│   ├── circuit_breaker.py   # Per-agent sliding-window fail-safe breaker
│   ├── cli.py               # Single-command evaluation & 100k benchmark CLI
│   ├── models.py            # Immutable CallEvent, Violation, PolicyConfig models
│   ├── normalizer.py        # Homoglyph, spoken-digit, and split-chunk buffer
│   ├── pii_detector.py      # Luhn, Verhoeff, PAN/IFSC/OTP/CVV detector & redactor
│   ├── pipeline.py          # Sharded VerificationPipeline
│   ├── policy_engine.py     # Compiled RBI/SEBI/Prompt-Injection/DND rules
│   ├── simulator.py         # Adversarial suite + 100k daily call stress harness
│   └── state_machine.py     # Finite-State Policy Automaton (temporal invariants)
└── tests/
    ├── test_adversarial_and_policy.py
    ├── test_audit_and_circuit_breaker.py
    ├── test_normalizer_and_pii.py
    ├── test_scale_100k_and_concurrency.py
    └── test_state_machine_invariants.py
```

## One-Command Execution

### Local (Python >= 3.11, zero runtime dependencies)

```bash
# Run full automated test suite + adversarial eval + 100,000-call continuous audit benchmark
make run
```

Or invoke directly without `make`:

```bash
# Windows PowerShell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v; python -m voice_safety.cli run-all

# Linux / macOS
PYTHONPATH=src python -m unittest discover -s tests -v && PYTHONPATH=src python -m voice_safety.cli run-all
```

### Docker (Fully Reproducible Pinned Environment)

```bash
docker build -t yubi-voice-safety:latest .
docker run --rm yubi-voice-safety:latest
```
