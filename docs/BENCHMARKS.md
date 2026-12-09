# CTOK Benchmarks

This page separates two kinds of results:

| Section | Tokenizers | Status |
|---|---|---|
| [1](#1-current-lineup-cpu-ctok_16k--32k--64k-ver--4) / [2](#2-current-lineup-cuda-ctok_16k--32k--64k-ver--4) | Published models `ctok_16k`, `ctok_32k`, `ctok_64k` (`ver = 4`) | **Current.** Measured on 2026-12-09 with the harnesses in this repository. |
| [5](#5-legacy-prototype-results-historical-not-the-published-models) | Unreleased prototypes `CTOK-JA-v1 (12k, ver = 1)` and `CTOK-JA-v2 (16k-JIS2, ver = 2)` | **Historical only.** Not the published models; some numbers are known to be invalid (flagged below). |

No number from section 5 describes the published models, and no GPU-vs-GPU speedup is currently
claimed for them (see [section 4](#4-gpu-vs-gpu-baselines-rapids-blockbpe)).

---

## 1. Current lineup, CPU (`ctok_16k / 32k / 64k`, `ver = 4`)

Raw data: [`results/ctok_v4_cpu_results.json`](results/ctok_v4_cpu_results.json) ·
Harness: [`benches/fair-bench`](../benches/fair-bench/src/main.rs)

### Setup

- Machine: AMD Ryzen 9 9950X (16C/32T), Windows 11 x64. One run of the harness; no CPU pinning.
- Corpus: 100,000 Japanese Wikipedia sentences (4,621,792 chars, 12.68 MiB UTF-8), one per line.
  The file is not redistributed. **It comes from the same Wikipedia dump family that was used
  to train the CTOK vocabularies, so it is in-domain for CTOK and may overlap training text.**
  Compression on it is therefore optimistic for CTOK.
- Extra compression domains: *Pride and Prejudice* (Project Gutenberg, 2,249 lines) and the Rust
  source of this repository with blank and `//` lines removed (6,596 lines). Both are small.
- Baselines: Rust Hugging Face `tokenizers` 0.21.4 loading the published `tokenizer.json` of
  Qwen3.5-4B and Qwen2.5-3B, called as `encode_fast(text, add_special_tokens = false)`.
- CTOK is called through the lossless `encode_v2` (IDs + `<UTF8_VEC>` codepoints). Both engines
  allocate their output per call. No special tokens on either side.
- Thread scaling uses equally sized rayon pools for every engine; throughput is the median of 3
  timed runs after 1 warm-up. MiB/s = 2^20 UTF-8 input bytes per second.

### Encode-only throughput (in memory)

| Tokenizer | Vocab | 1T (MiB/s) | 4T (MiB/s) | 16T (MiB/s) | 16T (M tok/s) |
|---|---:|---:|---:|---:|---:|
| `ctok_16k` | 16,384 | 89.5 | 273.7 | 1024.5 | 236.6 |
| `ctok_32k` | 32,768 | 87.1 | 246.9 | 924.5 | 194.2 |
| `ctok_64k` | 65,536 | 79.6 | 245.4 | 849.1 | 166.8 |
| `Qwen3.5-4B` (HF Rust) | 248,070 | 5.2 | 12.7 | 34.7 | 7.8 |
| `Qwen2.5-3B` (HF Rust) | 151,665 | 5.3 | 11.5 | 36.7 | 10.0 |

### Single-sentence latency (1 thread, first 10,000 sentences) and cold load

| Tokenizer | p50 (µs) | p95 (µs) | p99 (µs) | File size (KB) | `from_file` median (ms) |
|---|---:|---:|---:|---:|---:|
| `ctok_16k` | 1.50 | 3.40 | 4.50 | 205.5 | 0.390 |
| `ctok_32k` | 1.60 | 3.40 | 4.30 | 480.8 | 1.084 |
| `ctok_64k` | 1.70 | 3.80 | 4.80 | 1,054.3 | 2.652 |
| `Qwen3.5-4B` (HF Rust) | 24.60 | 54.50 | 69.30 | 12,507.8 | 329.301 |
| `Qwen2.5-3B` (HF Rust) | 23.80 | 52.00 | 64.90 | 6,866.8 | 178.793 |

Latencies are per-call `Instant` measurements; Windows' timer resolution is 100 ns, so the CTOK
percentiles are quantized to 0.1 µs.

### Identical-pipeline JSONL → 256-token shards

Same JSONL reader, string extractor and shard writer for every engine; only the tokenizer call differs.

| Tokenizer | 1T (MiB/s of JSONL) | 16T (MiB/s of JSONL) |
|---|---:|---:|
| `ctok_16k` | 73.9 | 223.4 |
| `ctok_32k` | 69.5 | 233.1 |
| `ctok_64k` | 60.5 | 206.1 |
| `Qwen3.5-4B` (HF Rust) | 4.9 | 33.8 |
| `Qwen2.5-3B` (HF Rust) | 4.9 | 32.8 |

At 16 threads the shared I/O and serialization dominate, so the gap shrinks relative to encode-only.

### Compression (characters per token, higher = shorter sequences)

| Tokenizer | JA Wikipedia (in-domain) | EN prose | Rust source | `<UTF8_VEC>` share (JA / EN / Rust) |
|---|---:|---:|---:|---:|
| `ctok_16k` | 1.578 | 3.143 | 1.592 | 0.01% / 0.01% / 0.11% |
| `ctok_32k` | 1.735 | 3.721 | 1.729 | 0.01% / 0.01% / 0.12% |
| `ctok_64k` | 1.856 | 4.174 | 1.803 | 0.01% / 0.01% / 0.13% |
| `Qwen3.5-4B` | 1.614 | 4.516 | 2.577 | n/a (byte-level BPE) |
| `Qwen2.5-3B` | 1.339 | 4.509 | 2.573 | n/a (byte-level BPE) |

Fixed probe phrases (all reported, token counts):

| Tokenizer | `思います` | `あります` | `しました` | `という` | `について` | `ことができます` | `よろしくお願いいたします` | `﨑山髙橋齋藤` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctok_16k` | 3 | 2 | 2 | 1 | 1 | 3 | 9 | 5 |
| `ctok_32k` | 2 | 2 | 2 | 1 | 1 | 3 | 9 | 5 |
| `ctok_64k` | 2 | 2 | 2 | 1 | 1 | 3 | 8 | 5 |
| `Qwen3.5-4B` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 10 |
| `Qwen2.5-3B` | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 8 |

Reading these honestly:

- On in-domain Japanese, `ctok_64k` produces about 13% fewer tokens than Qwen3.5-4B with a
  vocabulary 3.8× smaller; `ctok_16k` is roughly on par with Qwen3.5-4B.
- On English prose and especially on source code, every CTOK size produces **more** tokens than
  the Qwen tokenizers (code: 1.6–1.8 vs 2.6 chars/token). Common Japanese phrases are often split
  into more pieces than by Qwen.
- A `<UTF8_VEC>` token counts as one token but carries its codepoint outside the ID stream
  (one extra integer per occurrence). Its share is ≤ 0.13% here, so the effect on these totals
  is negligible, but a model must still be able to consume and, for generation, predict the codepoint.
- Single-token coverage of JIS kanji is a vocabulary design property, verified directly against
  the bundled lists in `crates/ctok-train/data/`: `ctok_16k` covers JIS level 1–2
  (2,965 + 3,390) and 107 of 1,260 level-3 kanji; `ctok_32k` and `ctok_64k` cover all three levels.

### Lossless roundtrip and unpunctuated scaling

- `decode_v2(encode_v2(x)) == x` for 100,000 / 100,000 corpus sentences and 8 / 8 adversarial
  Unicode cases (NFD dakuten, IVS selectors, CJK Ext-B, CRLF/tabs, ZWJ emoji, zero-width/BOM,
  full-width forms, compatibility ideographs) for all three models.
- 8,192 characters without punctuation:

| Pattern | `ctok_16k` | `ctok_32k` | `ctok_64k` | `Qwen3.5-4B` | `Qwen2.5-3B` |
|---|---:|---:|---:|---:|---:|
| Japanese prose | 141 µs (17.2 ns/ch) | 126 µs (15.4 ns/ch) | 128 µs (15.6 ns/ch) | 3010 µs (367.5 ns/ch) | 3038 µs (370.8 ns/ch) |
| `あいうえお` repeated | 62 µs (7.5 ns/ch) | 61 µs (7.5 ns/ch) | 61 µs (7.4 ns/ch) | 2943 µs (359.3 ns/ch) | 2858 µs (348.9 ns/ch) |

The `ver = 4` pretokenizer caps every chunk at 32 characters, so BPE work per chunk is bounded
and cost grows linearly with input length.

### Fairness notes and known limitations of the CPU comparison

- **No same-vocabulary control exists for the `ver = 4` models.** `<UTF8_VEC>` has no equivalent in
  Hugging Face `tokenizers`, so the Qwen rows compare different vocabularies *and* different
  pipelines (Qwen applies NFC normalization and a regex pre-tokenizer; CTOK does neither). Speed
  ratios between the rows mix engine efficiency with tokenizer design and should be read that way.
- **Regex backend.** The harness builds `tokenizers` with `default-features = false,
  features = ["fancy-regex"]` so it compiles offline without a C toolchain. The library default
  is Oniguruma (`onig`). Re-running the Qwen rows with the default features gave the same token
  counts and throughput within about ±10% (e.g. 16T: 37.5 vs 34.7 MiB/s for Qwen3.5-4B); see
  [`results/ctok_v4_cpu_results_hf_onig.json`](results/ctok_v4_cpu_results_hf_onig.json).
- Single machine, single run of the harness, no confidence intervals for the 100k experiments
  (the optional `--large-lines` mode reports mean ± 95% CI over 5 runs).

---

## 2. Current lineup, CUDA (`ctok_16k / 32k / 64k`, `ver = 4`)

Raw data: [`results/ctok_v4_gpu_results.json`](results/ctok_v4_gpu_results.json) ·
Harness: `target/cuda/ctok_cuda_bench` built from [`cuda/ctok_cuda.cu`](../cuda/ctok_cuda.cu)

### What is measured

| Mode | Included | Excluded |
|---|---|---|
| **ordered E2E** (headline) | pinned H2D of text + line offsets; line-ordered pretokenization; Warp-BPE; on-GPU compaction to a dense token array + per-line token offsets; **D2H of all tokens and offsets**; two 4-byte readbacks the host needs to size launches/copies | device allocation (done in warm-up), copying the caller's pageable buffer into pinned memory |
| ordered GPU-resident | everything above except the H2D/D2H of bulk data | same as above |
| unordered kernels | `atomicAdd` chunk placement + Warp-BPE into padded per-chunk slots | ordering, compaction, all transfers — **not a usable token stream**, reported only as a kernel reference |

The ordered pipeline is the same code path as the public `ctok_cuda_encode_batch` API. For every
row below, the tokens returned by the last timed E2E iteration were compared with the CPU
reference for the first 5,000 lines (match), and `ctok verify-gpu` (Rust CPU vs CUDA) reported
0 mismatching lines on the same 5,000 lines plus 8 mixed JA/EN/code/emoji samples.

3 warm-ups + 20 timed iterations per mode, host wall clock with device synchronization.
GB/s = 10^9 UTF-8 input bytes per second. Corpus: the JA Wikipedia file from section 1
(×1 = 100k lines, 12.68 MiB; ×4 = the same lines repeated four times, 50.72 MiB).

### Results

| GPU | Model | Corpus | ordered E2E (GB/s) | ordered E2E (M tok/s) | ordered GPU-resident (GB/s) | unordered kernels (GB/s) |
|---|---|---|---:|---:|---:|---:|
| RTX 5070 Ti | `ctok_16k` | ×1 | 4.82 | 1,062 | 6.61 | 7.93 |
| RTX 5070 Ti | `ctok_16k` | ×4 | 4.95 | 1,090 | 6.83 | 8.28 |
| RTX 5070 Ti | `ctok_32k` | ×1 | 4.74 | 949 | 6.33 | 7.59 |
| RTX 5070 Ti | `ctok_32k` | ×4 | 4.92 | 985 | 6.58 | 7.93 |
| RTX 5070 Ti | `ctok_64k` | ×1 | 4.68 | 878 | 6.20 | 7.38 |
| RTX 5070 Ti | `ctok_64k` | ×4 | 4.86 | 910 | 6.45 | 7.72 |
| RTX 4080 | `ctok_16k` | ×1 | 3.50 | 771 | 5.85 | 6.60 |
| RTX 4080 | `ctok_16k` | ×4 | 3.89 | 856 | 6.96 | 8.08 |
| RTX 4080 | `ctok_32k` | ×1 | 3.67 | 734 | 6.32 | 7.13 |
| RTX 4080 | `ctok_32k` | ×4 | 3.82 | 766 | 6.63 | 7.83 |
| RTX 4080 | `ctok_64k` | ×1 | 3.67 | 687 | 5.91 | 6.65 |
| RTX 4080 | `ctok_64k` | ×4 | 3.86 | 724 | 6.66 | 7.58 |

Host: Ryzen 9 9950X, Windows 11, CUDA 13.3, driver 621.40. Both GPUs sit in the same machine,
so their PCIe links differ; compare GPUs with care.

Notes:

- The ×4 corpus repeats the same 100k lines. The merge table is L2-resident either way, but this
  is still a less varied input than 400k distinct lines.
- The pipeline uses one CUDA stream and does not overlap transfers with compute.
- `ptxas -v` (sm_120) for the current kernels: Warp-BPE 40 registers, 0 B stack, 0 B spill,
  **1,024 B shared memory** (initial tokens are staged in shared memory, so the BPE is not purely
  register-resident); ordered pretokenizer kernels 25 registers, 0 B spill.
- The CPU↔GPU parity statement covers the inputs listed above, not every possible input.
  Exact GPU encoding requires every pretokenized chunk to fit 32 initial tokens; this always holds
  for `ver = 4` and is checked at run time (`ctok_cuda_encode_batch` returns `-10` otherwise, which
  can only happen with legacy `ver <= 3` files).

---

## 3. `bench_ctok` micro-benchmark (what its numbers mean)

`cargo run --release --bin bench_ctok` is a smoke test. Its `hot-loop` figure re-encodes the same
14 short samples (~1.4 KB) 5,000 times on one thread, so input, scratch buffers and touched table
entries stay in L1/L2 and the branch predictor is fully trained. On the machine above it reports
277–307 MiB/s, while a single pass over 20,000 real corpus lines (`--corpus`) gives
83–101 MiB/s — about 3× lower. Quote the `--corpus` figure or section 1, never the hot loop.

The `ver = 4` whole-chunk table is a static vocabulary lookup built at load time; it does not
memoize earlier inputs, so repeating the same text does not create an extra software-cache effect
beyond the hardware caches described above.

---

## 4. GPU-vs-GPU baselines (RAPIDS, BlockBPE)

**Not re-measured for the published `ver = 4` models.** The only existing GPU-vs-GPU numbers are
the legacy ones in section 5.2, and they should not be used to claim a speedup for the current
lineup. The baseline harnesses are kept so the comparison can be redone:

- [`cuda/bench_rapids_nvtext.py`](../cuda/bench_rapids_nvtext.py) — NVIDIA RAPIDS
  `nvtext::byte_pair_encoding`. Output is a strings column of BPE pieces, not IDs; no CTOK
  pretokenization; a "same-vocabulary" run reuses a `tokenizer.json` merge list *minus* merges
  containing spaces; its E2E time includes building the cuDF column from Python and converting
  the result to Arrow.
- [`cuda/bench_blockbpe_gpu.cu`](../cuda/bench_blockbpe_gpu.cu) — our **re-implementation** of the
  BlockBPE kernel structure (not the authors' code), GPT-2 vocabulary, fixed-size byte chunks
  without pretokenization (merges never cross chunk boundaries), host-side byte→token mapping,
  merge kernel only (no transfers).

Any future comparison must state vocabulary, pretokenization, output format and which transfers
are timed for every row, as above.

---

## 5. Legacy prototype results (historical, not the published models)

These results were produced on 2026-12-08 by earlier revisions of the harnesses for two
unreleased prototypes: `CTOK-JA-v1` (12k, `ver = 1`, byte fallback) and `CTOK-JA-v2`
(16k-JIS2, `ver = 2`). Those models are not part of this repository.

### 5.1 CPU (`results/legacy/ctok_fair_results.json`)

![Legacy prototype CPU benchmark](assets/legacy_prototype_cpu_benchmark.svg)

(Rendered from the JSON with `ctok chart`; every number, including headline ratios, is computed
from the JSON.)

| Engine | Vocab | 1T (MiB/s) | 16T (MiB/s) |
|---|---:|---:|---:|
| `CTOK-JA-v1` (prototype) | 12,288 | 148.3 | 1596.0 |
| `CTOK-JA-v2` (prototype) | 16,384 | 62.0 | 687.1 |
| HF Rust, same vocabulary as `CTOK-JA-v1` | 12,288 | 10.6 | 53.1 |
| HF Rust, same vocabulary as `CTOK-JA-v2` | 16,384 | 14.2 | 76.6 |
| HF Rust `Qwen3.5-4B` | 248,070 | 5.2 | 36.4 |

Caveats specific to the legacy run:

- The prototypes were measured through the IDs-only `encode` path; `ver ≤ 2` has no `<UTF8_VEC>`.
- Same-vocabulary ID parity was 100.00% for v1 but **99.59%** for v2 (409 sentences differ,
  −416 tokens in total; mostly punctuation grouping and HF's NFC normalization), so the v2
  "same-vocabulary" speed ratio compares slightly different outputs.
- The JA corpus was the same in-domain Wikipedia source as in section 1; the English and code
  domains were private documents and source files that are not available.
- `tokenizers` was built with `fancy-regex` (see section 1).

### 5.2 GPU (`results/legacy/ctok_gpu_bench_results.json`)

**Do not quote these numbers.** The file is kept as a record and lists its defects:

- CTOK-CUDA "PCIe E2E" values (e.g. 3.66 GB/s for v2) are **invalid**: that harness copied only
  the per-chunk token *counts* back to the host, not the tokens, and used the unordered kernels.
- CTOK-CUDA "GPU-resident" values used the unordered kernels (nondeterministic chunk order,
  padded output, no compaction).
- The `nvtext::wordpiece_tokenize` rows ("CTOK beats GPU WordPiece by 2.44×") are **invalid**: the
  WordPiece vocabulary was a BPE vocabulary without `##` continuation pieces and rows were capped
  at 256 words.
- The BlockBPE and RAPIDS BPE rows have the caveats described in section 4, and all CTOK rows were
  prototypes with different vocabularies from the RAPIDS/BlockBPE rows (GPT-2 50k).

---

## 6. Reproducing

```sh
# CPU (current lineup; add --hf / --domain / --same-vocab as needed, see --help)
cargo run --release --manifest-path benches/fair-bench/Cargo.toml -- \
  --corpus <ja_sentences.txt|.jsonl> --lines 100000 --threads 1,4,16 \
  --hf "Qwen3.5-4B=<path/to/tokenizer.json>" \
  --domain "en_prose=<english.txt>" --machine "<cpu, os>" \
  --out docs/results/ctok_v4_cpu_results.json

# CUDA (Windows; see README for Linux)
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
target\cuda\ctok_cuda_bench.exe models\ctok_64k\ctok_64k.ctok <ja_sentences.txt> 1 <device>
cargo run --release --bin ctok -- verify-gpu models/ctok_64k/ctok_64k.ctok --file <ja_sentences.txt> --device <device>

# Re-render the legacy dashboard from its JSON
cargo run --release --bin ctok -- chart docs/results/legacy/ctok_fair_results.json docs/assets/legacy_prototype_cpu_benchmark.svg
```

The "Rust source" domain in section 1 was generated with
`cat crates/*/src/*.rs crates/*/src/bin/*.rs | grep -v '^\s*$' | grep -v '^\s*//'`.
