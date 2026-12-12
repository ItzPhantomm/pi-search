# π-SEARCH

A low-memory (`M(L) = O(L)`) information retrieval engine and mathematical investigation using the hexadecimal digits of $\pi$ ($\pi_{16} = 3.d_1 d_2 d_3 \ldots$) as a deterministic, database-free substrate.

## Core Thesis & Scientific Findings

A naive search engine treating $\pi_{16}$ as a pre-written encyclopedia faces two fundamental barriers:

1. **The $16^L$ Complexity Barrier:** Under an idealized normal-digit model, an encoded sequence $E(X)$ of length $L$ hex digits has expected first occurrence $\mathbb{E}[P(X)] \approx 16^L$. A 100-byte English sentence ($L \approx 100\text{–}200$ hex digits) has $\mathbb{E}[P] \approx 16^{100} \approx 10^{120}$, far beyond physical computation.
2. **Epistemic Non-Verification (The Library of Babel Paradox):** Every finite sequence of bounded length appears in a normal stream with equal prior probability—true claims (`WashingtonDC CAPITAL_OF UnitedStates`) and false claims (`WashingtonDC CAPITAL_OF Mars`) are indistinguishable inside $\pi_{16}$ alone.

**π-SEARCH** addresses both barriers by moving beyond raw prose lookup to **four unified paradigms**:

1. **$\pi$ as a Deterministic Address Space (`AddressSpace`):** Every concept atom and compressed chunk has an immutable canonical coordinate $P(x) = \min\{n : \pi_{16}[n:n+L] = x\}$ verifiable in **$O(1)$ space** using Bailey–Borwein–Plouffe (BBP) and Bellard arbitrary-position extraction (`pi_bbp.c` / `pi_engine.py`).
2. **$\pi$ as a Computational Medium (`ComputationalMedium`):** Algebraic window operators (`contiguous`, `reverse_tail`, `affine_diff`, `stride_2`, `stride_3`, `xor_fold`) operate on local neighborhoods around entity anchors to extract candidate 6-hex-digit checksum-framed relational triples `[S_hi, S_lo, Rel, O_hi, O_lo, Checksum]`.
3. **$\pi$ as a Query-Transformed Universal Substrate (`QuerySubstrate`):** The parsed query $Q = (\text{Intent}, \text{Entity}, \text{Context}, \text{Output})$ generates deterministic invertible nibble transformations $T_Q^{(m)}(\pi_{16})[n] = (a_m \pi_{16}[n] + K_Q[(n+m)\bmod 64]) \bmod 16$, expanding independent candidate-sampling channels in $O(1)$ extra memory while preserving full uniform nibble entropy ($H \approx 4.000$ bits/digit).
4. **Relational Discovery + Independent Verification + Compositional Reconstruction:** Candidates discovered directly from $\pi_{16}$ are filtered by semantic relevance ($S$), retrieval integrity ($R$), decoding integrity ($D$), contextual consistency ($K$), and **Independent Factual Verification ($V$)** (`verifier.py`). Verified triples reconstruct natural-language answers dynamically, and $E(A) = \text{HEX}(\text{COMPRESS}(A))$ is compositionally chunk-located inside $\pi_{16}$ via single-pass **Aho–Corasick** streaming (`matchers.py`).

If no candidate passes independent verification ($V < 0.35$ or $C < 50$), π-SEARCH explicitly reports **failure / insufficient evidence** rather than fabricating an answer.

---

## Mathematical Model

- **Hexadecimal Representation:** $\pi_{16} = 3.d_1 d_2 d_3 \ldots = 3.\text{243f6a8885a308d3}\ldots_{16}$ (1-based index $n \ge 1$ over fractional hex digits).
- **Encoding / Decoding:** $E(X) = \text{HEX}(\text{COMPRESS}(X))$, $R(X) = \text{DECODE}(\pi_{16}[P:P+L])$.
  - Supported reversible codecs (`codec.py`): `subword` (byte-aligned general English bigram/morpheme + UTF-8 escape), `compact6` (6-bit packed ASCII + byte escape), `deflate_raw`, `zlib` (with Adler-32 checksum), and `utf8`.
- **Query Representation:** $Q = (\text{Intent}, \text{Entity}, \text{Context}, \text{Output})$.
- **Confidence Score:**
  $$C = 100(0.25 S + 0.10 R + 0.35 V + 0.15 K + 0.15 D)$$
  - `90–100`: Strongly supported
  - `75–89`: High confidence
  - `50–74`: Partially supported
  - `25–49`: Weak evidence
  - `0–24`: Insufficient evidence

---

## Project Layout

```
pi-search/
├── pi_search/
│   ├── native/pi_bbp.c      # C O(1)-memory BBP & Bellard arbitrary-pos & MT chunk extractors
│   ├── pi_engine.py         # BBP, Bellard, Chudnovsky & Gibbons base-16 spigot streamers
│   ├── matchers.py          # Incremental O(L) KMP, Aho-Corasick, Rabin-Karp, BMH matchers
│   ├── codec.py             # Reversible E(X)/R(H) codecs + canonical integrity checking
│   ├── query.py             # NL question parser -> Q = (Intent, Entity, Context, Output)
│   ├── lexicon.py           # General unlinked 256-concept + 16-relation symbol alphabet
│   ├── substrate.py         # 4-paradigm discovery + entropy/uniformity audit + chunk locator
│   ├── verifier.py          # Isolated factual & mathematical verifier (+ optional Wikipedia REST)
│   ├── confidence.py        # Weighted scoring model + anti-hallucination failure gates
│   ├── engine.py            # End-to-end orchestrator returning all 8 required output fields
│   ├── benchmarks.py        # Empirical benchmarks across generators, matchers, codecs & BBP
│   └── cli.py               # CLI entry point (`python3 -m pi_search`)
└── tests/                   # Unit & end-to-end pytest suite
```

---

## CLI Usage

Run from `/root/pi-search`:

```bash
# Query natural language (auto-checks offline KB first, falls back to Wikipedia if needed)
python3 -m pi_search query "Where is Washington DC?" -v
python3 -m pi_search query "Where is delhi" -v

# Strict offline mode or forced ANSI colors
python3 -m pi_search query "Where is Washington DC?" --offline --color always

# Force live Wikipedia REST corroboration even when offline KB matches
python3 -m pi_search query "Where is Washington DC?" --online

# Strict O(1)-memory Bellard/BBP streaming backend
python3 -m pi_search query "What is the capital of France?" --backend bellard --max-digits 12000

# Arbitrary-position O(1)-memory hex digit extraction
python3 -m pi_search extract 1000001 --length 12 --algo bellard

# Reversible encoding / decoding
python3 -m pi_search encode "Washington DC" --codec zlib
python3 -m pi_search decode 789c... --codec zlib

# Incremental O(L) pattern localization P(X)
python3 -m pi_search locate "DC" --text --codec utf8 --algo kmp

# Run full empirical benchmarks (generators, KMP/AC/RK/BMH, codecs, BBP jumps)
python3 -m pi_search investigate --digits 50000

# Train the ~150K neural ranker weights (offline KB + replay buffer + Wikipedia topics)
python3 -m pi_search train --topics "Elon Musk" "Albert Einstein" "Tokyo" --epochs 35
python3 -m pi_search train --no-wiki --epochs 35
```

## Running Tests

```bash
cd /root/pi-search
pytest -v
```
