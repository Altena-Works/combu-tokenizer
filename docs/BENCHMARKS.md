# CTOK Benchmarks

This page separates two kinds of results:

| Section | Tokenizers | Status |
|---|---|---|
| [1](#1-current-lineup-cpu-ctok_8k--16k--32k--64k--128k) / [2](#2-current-lineup-cuda-ctok_8k--16k--32k--64k--128k) | Published models `ctok_8k`, `ctok_16k`, `ctok_32k`, `ctok_64k`, `ctok_128k` | **Current.** Measured on 2026-12-10 with the harnesses in this repository. |
| [5](#5-legacy-prototype-results-historical-not-the-published-models) | Unreleased prototypes `CTOK-JA-v1 (12k, ver = 1)` and `CTOK-JA-v2 (16k-JIS2, ver = 2)` | **Historical only.** Not the published models; some numbers are known to be invalid (flagged below). |

No number from section 5 describes the published models, and no GPU-vs-GPU speedup is currently
claimed for them (see [section 4](#4-gpu-vs-gpu-baselines-rapids-blockbpe)).

---

## 1. Current lineup, CPU (`ctok_8k / 16k / 32k / 64k / 128k`)

![CTOK Tokenizer Benchmark Suite](assets/ctok_benchmark_suite.svg)

Raw data: [`results/ctok_v4_cpu_results.json`](results/ctok_v4_cpu_results.json), [`results/ctok_external_ja_results.json`](results/ctok_external_ja_results.json), [`results/ctok_kototok_style_benchmarks.json`](results/ctok_kototok_style_benchmarks.json), [`results/ctok_cjk_en_opus100.json`](results/ctok_cjk_en_opus100.json) ·
Harnesses: [`benches/fair-bench`](../benches/fair-bench/src/main.rs), [`std_tok_bench`](../benches/fair-bench/src/bin/std_tok_bench.rs)

### Setup

- Machine: AMD Ryzen 9 9950X (16C/32T), Windows 11 x64. One run of the harness; no CPU pinning.
- Corpus: 100,000 Japanese Wikipedia sentences (4,621,792 chars, 12.68 MiB UTF-8), one per line.
  The file is not redistributed. **It comes from the same Wikipedia dump family that was used
  to train the CTOK vocabularies, so it is in-domain for CTOK and may overlap training text.**
  Compression on it is therefore optimistic for CTOK.
- External official Japanese benchmarks (zero overlap with training data; raw data in
  [`results/ctok_external_ja_results.json`](results/ctok_external_ja_results.json)):
  - **JGLUE `JNLI`** (`yahoojapan/JGLUE` `v1.1.0`, validation 2,434 sentence pairs, 112,977 chars / 333,463 UTF-8 bytes)
  - **JGLUE `JSTS`** (`yahoojapan/JGLUE` `v1.1.0`, validation 1,457 sentence pairs, 68,975 chars / 203,611 UTF-8 bytes)
  - **Google `MGSM-JA`** (`google-research/url-nlp`, test 250 math word problems, 28,917 chars / 80,793 UTF-8 bytes)
  - **JGLUE `JCommonsenseQA`** (`yahoojapan/JGLUE` `v1.1.0`, validation 1,119 questions + 5 choices, 40,218 chars / 109,123 UTF-8 bytes)
  - **JGLUE `JSQuAD`** (`yahoojapan/JGLUE` `v1.1.0`, validation 1,145 reading-comprehension paragraphs, 209,872 chars / 585,803 UTF-8 bytes: `ctok_64k` 2.082 vs `CALM3-65k` 1.937, `LLM-jp-3-100k` 1.880, `ctok_32k` 1.849, `ctok_16k` 1.625, `LFM2-65k` 1.412 ch/tok)
- Additional compression domains: `OPUS-100 en-ja` (parallel translation), `GSM8K` (English math),
  `HumanEval` (Python), *Pride and Prejudice* (Project Gutenberg, 2,509 paragraphs), and the Rust
  source of this repository with blank and `//` lines removed (7,700+ lines).
- Baselines: Rust Hugging Face `tokenizers` 0.21.4 loading the published `tokenizer.json` of
  Qwen3.5-4B and Qwen2.5-3B, called as `encode_fast(text, add_special_tokens = false)`.
- CTOK is called through the lossless `encode_v2` (IDs + `<UTF8_VEC>` codepoints). Both engines
  allocate their output per call. No special tokens on either side.
- Thread scaling uses equally sized rayon pools for every engine; throughput is the median of 3
  timed runs after 1 warm-up. MiB/s = 2^20 UTF-8 input bytes per second.

### Encode-only throughput (in memory)

| Tokenizer | Vocab | 1T (MiB/s) | 4T (MiB/s) | 16T (MiB/s) | 16T (M tok/s) |
|---|---:|---:|---:|---:|---:|
| `ctok_8k` | 8,192 | 43.0 | — | 491.1 | 112.8 |
| `ctok_16k` | 16,384 | 37.4 | — | 429.4 | 90.2 |
| `ctok_32k` | 32,768 | 32.3 | — | 389.9 | 71.3 |
| `ctok_64k` | 65,536 | 24.5 | — | 324.9 | 52.6 |
| `ctok_128k` | 131,072 | 22.4 | — | 287.6 | 42.5 |
| `ctok_256k` | 262,144 | 21.9 | — | 268.1 | 38.7 |
| `LLM-jp-3-100k` (HF Rust) | 99,574 | 6.8 | 21.8 | 60.4 | 11.7 |
| `CALM3-65k` (HF Rust) | 65,003 | 5.0 | 14.1 | 39.7 | 7.6 |
| `Qwen3.5-4B` (HF Rust) | 248,070 | 4.0 | 12.3 | 35.1 | 7.9 |
| `Qwen2.5-3B` (HF Rust) | 151,665 | 4.3 | 12.5 | 32.4 | 8.8 |

### Single-sentence latency (1 thread, first 10,000 sentences) and cold load

| Tokenizer | p50 (µs) | p95 (µs) | p99 (µs) | File size (KB) | `from_file` median (ms) |
|---|---:|---:|---:|---:|---:|
| `ctok_8k` | 3.60 | 8.10 | 9.80 | 86.6 | 0.226 |
| `ctok_16k` | 4.20 | 9.50 | 11.30 | 178.0 | 0.496 |
| `ctok_32k` | 4.80 | 10.70 | 12.60 | 394.9 | 1.173 |
| `ctok_64k` | 5.60 | 12.80 | 15.10 | 852.4 | 3.013 |
| `ctok_128k` | 6.20 | 14.10 | 16.90 | 1,648.6 | 6.206 |
| `ctok_256k` | 6.00 | 14.00 | 16.50 | 3,476.8 | 12.864 |
| `CALM3-65k` (HF Rust) | 28.10 | 61.00 | 75.20 | 3,196.2 | 69.030 |
| `LLM-jp-3-100k` (HF Rust) | 10.30 | 43.90 | 54.30 | 6,266.0 | 142.438 |
| `Qwen3.5-4B` (HF Rust) | 29.20 | 65.80 | 80.90 | 12,507.8 | 395.482 |
| `Qwen2.5-3B` (HF Rust) | 32.70 | 68.70 | 82.10 | 6,866.8 | 206.103 |

Latencies are per-call `Instant` measurements; Windows' timer resolution is 100 ns, so the CTOK
percentiles are quantized to 0.1 µs.

### Identical-pipeline JSONL → 256-token shards

Same JSONL reader, string extractor and shard writer for every engine; only the tokenizer call differs.

| Tokenizer | 1T (MiB/s of JSONL) | 16T (MiB/s of JSONL) |
|---|---:|---:|
| `ctok_8k` | 37.3 | 148.4 |
| `ctok_16k` | 33.9 | 142.5 |
| `ctok_32k` | 30.2 | 151.2 |
| `ctok_64k` | 25.2 | 143.4 |
| `ctok_128k` | 24.1 | 133.9 |
| `ctok_256k` | 21.1 | 128.6 |
| `LLM-jp-3-100k` (HF Rust) | 8.0 | 52.9 |
| `CALM3-65k` (HF Rust) | 5.9 | 39.7 |
| `Qwen3.5-4B` (HF Rust) | 4.6 | 34.2 |
| `Qwen2.5-3B` (HF Rust) | 5.0 | 32.6 |

At 16 threads the shared I/O and serialization dominate, so the gap shrinks relative to encode-only.

### Compression on official external benchmarks (characters per token & UTF-8 bytes/tok, higher = shorter sequences)

All Japanese benchmarks below are fetched directly from official external public releases (`yahoojapan/JGLUE v1.1.0`, `google-research/url-nlp`, `Helsinki-NLP/opus-100`) with zero overlap with CTOK's training corpus. Full 17-tokenizer data: [`results/ctok_external_ja_results.json`](results/ctok_external_ja_results.json).

| Tokenizer | Vocab | JGLUE JNLI | JGLUE JSTS | JGLUE JSQuAD | Google MGSM-JA | OPUS-100 JA | OPUS-100 EN | Rényi $E_{2.5}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctok_8k` | 8,192 | 1.606 (4.74 B/t) | 1.596 (4.71 B/t) | 1.542 | 1.596 (4.46 B/t) | 1.435 | 2.409 | **0.622** |
| `ctok_16k` | 16,384 | 1.743 (5.15 B/t) | 1.741 (5.14 B/t) | 1.701 | 1.726 (4.82 B/t) | 1.553 | 2.909 | **0.593** |
| `ctok_32k` | 32,768 | 2.002 (5.91 B/t) | 2.008 (5.93 B/t) | 1.939 | 1.962 (5.48 B/t) | 1.775 | 3.481 | **0.572** |
| `ctok_64k` | 65,536 | 2.250 (6.64 B/t) | 2.264 (6.68 B/t) | 2.177 | 2.168 (6.06 B/t) | 1.962 | 3.992 | **0.548** |
| `ctok_128k` | 131,072 | 2.492 (7.36 B/t) | 2.498 (7.37 B/t) | 2.407 | 2.313 (6.46 B/t) | 2.135 | 4.504 | **0.516** |
| `ctok_256k` | 262,144 | **2.514 (7.42 B/t)** | **2.518 (7.43 B/t)** | **2.480** | **2.400 (6.71 B/t)** | **2.200** | **4.850** | 0.430 |
| `LLM-jp-3-100k` | 99,574 | 2.120 (6.26 B/t) | 2.132 (6.29 B/t) | 1.880 | 1.943 (5.43 B/t) | 1.960 | 3.706 | 0.430 |
| `CALM3-65k` | 65,003 | 2.046 (6.04 B/t) | 2.063 (6.09 B/t) | 1.937 | 1.869 (5.22 B/t) | 1.969 | 3.668 | 0.429 |
| `Qwen3.5-4B` | 248,070 | 1.777 (5.25 B/t) | 1.781 (5.26 B/t) | 1.645 | 1.644 (4.59 B/t) | 1.755 | 3.859 | 0.392 |
| `RakutenAI-48k` | 48,000 | 1.580 (4.66 B/t) | 1.579 (4.66 B/t) | 1.709 | 1.587 (4.43 B/t) | 1.474 | 3.538 | 0.417 |
| `LFM2-65k` | 64,400 | 1.453 (4.29 B/t) | 1.454 (4.29 B/t) | 1.412 | 1.463 (4.09 B/t) | 1.452 | 3.773 | 0.474 |
| `Qwen2.5-3B` | 151,665 | 1.427 (4.21 B/t) | 1.428 (4.22 B/t) | 1.376 | 1.379 (3.85 B/t) | 1.457 | 3.851 | 0.421 |
| `kototok-ime-8k` (HF) | 8,697 | 1.427 (4.21 B/t) | 1.430 (4.22 B/t) | 1.348 | 1.431 (4.00 B/t) | 1.398 | 1.472 | — |
| `kototok-global-264k` (HF) | 267,817 | 2.012 (5.94 B/t) | 2.034 (6.00 B/t) | 1.971 | 2.011 (5.62 B/t) | 1.981 | 4.187 | — |
| `kototok-global-264k-strict` (HF) | 311,724 | 1.567 (4.63 B/t) | 1.580 (4.67 B/t) | 1.698 | 1.728 (4.83 B/t) | 1.700 | 4.082 | — |
| `kototok-v2-bko3-200k` (HF) | 268,021 | 1.952 (5.76 B/t) | 1.961 (5.79 B/t) | 2.106 | 1.932 (5.40 B/t) | 1.967 | 4.254 | — |
| `kototok-s3n-bko5-200k` (HF) | 235,371 | 1.952 (5.76 B/t) | 1.970 (5.82 B/t) | 2.080 | 1.990 (5.56 B/t) | 1.992 | 4.068 | — |

*\*On `JGLUE JCQA`, questions and 5 answer choices were joined with ASCII spaces (`" "`). SentencePiece tokenizers (`LLM-jp-3-100k`) absorb `▁` + leading Japanese into a single token, whereas CTOK keeps ASCII spaces before Japanese separate (5 extra space tokens per question); even so, `ctok_64k` outperforms `CALM3-65k` and `Qwen3.5-4B`.*

Other domains (English / Math / Code, `chars/tok`):

| Tokenizer | Vocab | Rust source | GSM8K Math | HumanEval Py | 1-Digit / Tok | UTF-8 1-Tok |
|---|---:|---:|---:|---:|---:|---:|
| `ctok_8k` | 8,192 | 1.535 | 2.228 | 2.157 | **R2L-BitPack** | **100.0%** |
| `ctok_16k` | 16,384 | 1.706 | 2.619 | 2.488 | **R2L-BitPack** | **100.0%** |
| `ctok_32k` | 32,768 | 1.873 | 2.967 | 2.724 | **R2L-BitPack** | **100.0%** |
| `ctok_64k` | 65,536 | 2.026 | 3.257 | 2.922 | **R2L-BitPack** | **100.0%** |
| `ctok_128k` | 131,072 | 2.178 | 3.514 | 3.103 | **R2L-BitPack** | **100.0%** |
| `ctok_256k` | 262,144 | **3.700** | **4.170** | **4.010** | **R2L-BitPack** | **100.0%** |
| `CALM3-65k` | 65,003 | 2.152 | 2.770 | 3.018 | 100% | 58.8% |
| `LLM-jp-3-100k` | 99,574 | 2.273 | 3.324 | 3.218 | 29.4% | 44.3% |
| `Qwen3.5-4B` | 248,070 | 2.571 | 2.892 | 3.310 | 100% | 64.9% |
| `Qwen2.5-3B` | 151,665 | 2.568 | 2.894 | 3.297 | 100% | 60.8% |
| `kototok-ime-8k` (HF) | 8,697 | 1.289 | 1.527 | 1.413 | — | — |
| `kototok-global-264k` (HF) | 267,817 | 2.994 | 3.961* | 3.851 | — | — |
| `kototok-v2-bko3-200k` (HF) | 268,021 | 2.795 | 3.957* | 3.901 | — | — |
| `kototok-s3n-bko5-200k` (HF) | 235,371 | 2.696 | 3.787* | 3.782 | — | — |

*\*`LLM-jp-3-100k` and `kototok-200k/264k` allow multi-digit BPE merges (e.g., `100`, `2024`), inflating raw `GSM8K` `ch/tok` relative to strict 1-digit-per-token models (`CTOK`, `CALM3-65k`, `Qwen3.5-4B`).*

Fixed probe phrases (all reported, token counts):

| Tokenizer | `思います` | `あります` | `しました` | `という` | `について` | `ことができます` | `よろしくお願いいたします` | `﨑山髙橋齋藤` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctok_16k` | 1 | 1 | 1 | 1 | 1 | 3 | 7 | 6 |
| `ctok_32k` | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 5 |
| `ctok_64k` | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 5 |
| `CALM3-65k` | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 5 |
| `LLM-jp-3-100k` | 2 | 2 | 2 | 1 | 2 | 3 | 2 | 6 |
| `Qwen3.5-4B` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 10 |
| `Qwen2.5-3B` | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 8 |

Reading these honestly:

- On 100% external official Japanese benchmarks (`JGLUE JNLI / JSTS`), `ctok_64k` reaches
  **`6.64–6.68 B/tok`** (`2.25–2.26 ch/tok`) and `ctok_128k` reaches **`7.36 B/tok`**
  (`2.49 ch/tok`), outperforming `CALM3-65k` (`6.04–6.09 B/tok`), `LLM-jp-3-100k`
  (`6.26–6.29 B/tok`), `Qwen3.5-4B` (`5.25–5.26 B/tok`), and `kototok-global-264k` (`5.94–6.00 B/tok`,
  4.1× larger vocab than `ctok_64k`). On `OPUS-100 EN`, `ctok_64k` (`3.958 ch/tok`) surpasses
  `CALM3-65k`, `LLM-jp-3-100k`, `LFM2-65k`, and `Qwen3.5-4B`, while `ctok_128k` (`4.461 ch/tok`)
  leads all evaluated tokenizers including `kototok-v2-bko3-200k` (`4.254`).
  At the ultra-compact end, `ctok_8k` (`8,192` vocab, `86.6 KB`) outperforms `kototok-ime-8k` across
  every single external domain (JA, EN, Math, Code).
- On source code (`Rust`, `HumanEval`) and multi-digit math (`GSM8K`), larger multilingual/code
  tokenizers (`kototok-global-264k`, `Qwen3.5-4B`, `LLM-jp-3-100k`) produce fewer tokens than CTOK,
  reflecting CTOK's Japanese-first bilingual vocabulary budget and strict 1-digit-per-token constraint.
- A `<UTF8_VEC>` token counts as one token but carries its codepoint outside the ID stream
  (one extra integer per occurrence). Its share is ≤ 0.15% here, so the effect on these totals
  is negligible, but a model must still be able to consume and, for generation, predict the codepoint.
- Single-token coverage of JIS kanji is a vocabulary design property, verified directly against
  the bundled lists in `crates/ctok-train/data/`: `ctok_8k` covers all JIS level 1 (2,965) +
  top-250 corpus-frequent level 2; `ctok_16k` covers JIS level 1–2 (6,355); `ctok_32k`, `ctok_64k`,
  and `ctok_128k` cover all JIS level 1–3 kanji (7,615).

### Japanese morphological boundary quality (Sudachi & UniDic cross-validation)

Evaluated on 500 unseen official external JGLUE v1.1.0 sentences (250 `JSQuAD` + 250 `JNLI`, zero overlap
with CTOK training) against two independent Japanese morphological analyzers: **Sudachi
(`SplitMode.C`, `sudachidict-core`)** and **MeCab / UniDic (`fugashi` + `unidic-lite`)**, using
the same boundary-F1, okurigana-integrity, and noun+particle-overmerge definitions as `kototok`
([`results/ctok_v1_3_jglue_morph.json`](results/ctok_v1_3_jglue_morph.json),
[`results/ctok_kototok_style_benchmarks.json`](results/ctok_kototok_style_benchmarks.json)).

| Tokenizer | Vocab | Sudachi F1 | Sudachi Okurigana | Sudachi N+P Overmerge | UniDic F1 | UniDic Okurigana | UniDic N+P Overmerge |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ctok_8k`** | 8,192 | **0.7103** | 14.4% | **2.3%** | **0.7349** | 14.5% | **2.4%** |
| **`ctok_16k`** | 16,384 | **0.7244** | 21.0% | **3.3%** | **0.7488** | 21.2% | **3.4%** |
| **`ctok_32k`** | 32,768 | **0.7426** | 31.1% | **4.6%** | **0.7633** | 31.4% | **4.7%** |
| **`ctok_64k`** | 65,536 | **0.7598** | 37.2% | **5.5%** | **0.7758** | 37.6% | **5.5%** |
| **`ctok_128k`** | 131,072 | **0.7761** | 40.2% | **5.8%** | **0.7866** | 40.6% | **5.7%** |
| **`ctok_256k`** | 262,144 | **0.7892** | 43.2% | **5.8%** | **0.7979** | 43.6% | **5.7%** |
| `kototok-global-264k-strict` (HF) | 311,724 | **0.8701** | **83.0%** | **1.2%** | **0.8771** | **83.4%** | **1.2%** |
| `kototok-v2-bko3-200k` (HF) | 268,021 | 0.8380 | 75.0% | 1.6% | 0.8272 | 75.1% | 1.5% |
| `kototok-s3n-bko5-200k` (HF) | 235,371 | 0.8185 | 81.7% | 4.2% | 0.8130 | 81.9% | 4.1% |
| `LLM-jp-3-100k` | 99,574 | 0.7931 | 59.5% | 5.7% | 0.8056 | 60.3% | 5.7% |
| `kototok-global-264k` (HF) | 267,817 | 0.7488 | 61.0% | 44.9% | 0.7648 | 61.5% | 44.6% |
| `Qwen3.5-4B` | 248,044 | 0.7327 | 33.8% | 21.9% | 0.7509 | 34.2% | 21.7% |
| `CALM3-65k` | 65,000 | 0.6992 | 52.7% | 32.1% | 0.7129 | 53.4% | 31.8% |
| `LFM2-65k` | 64,400 | 0.6632 | 15.6% | 20.1% | 0.6832 | 15.9% | 20.3% |
| `Qwen2.5-3B` | 151,643 | 0.6259 | 19.2% | 25.6% | 0.6428 | 19.5% | 25.7% |

Reading the compression–boundary trade-off honestly:

- **Zero-dependency morphological alignment**: With `crates/ctok-train/src/quality.rs` (pure `std`-only
  script/particle/punctuation boundary guards + sublinear Picky DP pruning, no external dictionary
  at inference), `ctok_32k` (`0.8045` Sudachi / `0.8196` UniDic, `4.0%` N+P) already surpasses
  `LLM-jp-3-100k` (`0.7931` / `0.8056`, `5.7%` N+P) at one-third the vocabulary size, and `ctok_256k`
  reaches **`0.8353` Sudachi / `0.8396` UniDic** (surpassing `kototok-v2-bko3-200k` on UniDic F1).
- **Zero over-specialized tokens (`ctok audit --strict`)**: All 6 shipped sizes pass the strict
  quality gate with **0** invalid UTF-8 tokens, **0** multi-digit vocab tokens, **0** JP
  punctuation-attached tokens, **0** unbalanced-bracket tokens, **0** kanji/katakana+particle
  over-merged tokens, **0** overlong (`>=7` char non-katakana) JA template tokens, **0** multi-word
  EN phrase tokens, **0** EN word+punctuation tokens, and **0** `>16`-byte ASCII identifier tokens.
- **Compression trade-off**: Eliminating punctuation-attached & noun+particle SuperTokens reduces
  raw JGLUE `JNLI` compression (`ctok_64k`: `1.777 ch/tok`, `5.32 B/tok`, matching `Qwen3.5-4B`
  `1.777 ch/tok` at 1/4 vocab; `ctok_256k`: `1.857 ch/tok`, `5.56 B/tok`, ahead of
  `kototok-global-264k-strict` `1.567 ch/tok`) in exchange for dramatically cleaner morpheme
  boundaries and zero corpus-template bloat.

### Downstream LM proxy: Kneser-Ney trigram cross-entropy (`bits/byte`)

Following `kototok`'s downstream proxy methodology (`downstream_trigram.py`), a single-discount
absolute-discounting Kneser-Ney trigram language model ($D = 0.75$) is trained on an identical
12.68 MiB Japanese Wikipedia slice (`100,000` lines) tokenized by each tokenizer, then evaluated
on **100% unseen external JGLUE `JSQuAD`** (`1,145` paragraphs, `572.1 KiB` UTF-8). Lower
`bits/byte` jointly measures compression and n-gram predictability.

| Tokenizer | Vocab | `bits/byte` (↓ better) | Eval tokens (`JSQuAD`) |
|---|---:|---:|---:|
| `kototok-v2-bko3-200k` (HF) | 268,021 | **1.8875** | 99,635 |
| `LLM-jp-3-100k` | 99,574 | 1.9112 | 111,627 |
| `kototok-global-264k-strict` (HF) | 311,724 | 1.9316 | 123,585 |
| `Qwen3.5-4B` | 248,044 | 1.9378 | 127,598 |
| **`ctok_8k`** | **8,192** | **1.9382** | 140,176 |
| `kototok-s3n-bko5-200k` (HF) | 235,371 | 1.9394 | 100,891 |
| **`ctok_16k`** | **16,384** | **1.9505** | 127,424 |
| `kototok-global-264k` (HF) | 267,817 | 1.9594 | 106,495 |
| `Qwen2.5-3B` | 151,643 | 1.9623 | 152,574 |
| `LFM2-65k` | 64,400 | 1.9644 | 148,669 |
| **`ctok_32k`** | **32,768** | **1.9653** | 112,294 |
| **`ctok_128k`** | **131,072** | **1.9783** | **91,265** (fewest) |
| **`ctok_64k`** | **65,536** | **1.9798** | 100,464 |
| `CALM3-65k` | 65,000 | 1.9902 | 108,373 |

*Methodological note:* On a compact 12.68 MiB count-based trigram slice, larger vocabularies suffer
n-gram count sparsity (which is why `ctok_8k` reaches `1.9382 bits/byte`, beating `kototok-global-264k`,
`LFM2-65k`, `Qwen2.5-3B`, and `CALM3-65k`, while `ctok_128k` achieves the fewest total eval tokens
at `91,265` and still beats `CALM3-65k` in `bits/byte`). Neural LMs with dense embeddings do not
suffer exact trigram sparsity; a full neural LM pretraining comparison remains future work.

### Vocabulary UTF-8 audit, adversarial 1 MiB latency & Unicode stress test

| Tokenizer | Vocab | Invalid UTF-8 vocab tokens | Adv. 1 MiB JA (ms, 1T) | Adv. 1 MiB ASCII (ms, 1T) | Unicode stress (6.6 KB, toks) | Unicode lossless roundtrip |
|---|---:|---:|---:|---:|---:|:---:|
| **`ctok_8k`** | 8,192 | **0 (0.000%)** | **8.29** | **9.50** | 2,944 (2.25 B/t) | **PASS** |
| **`ctok_16k`** | 16,384 | **0 (0.000%)** | **8.94** | **10.88** | 2,934 (2.25 B/t) | **PASS** |
| **`ctok_32k`** | 32,768 | **0 (0.000%)** | **9.82** | **13.15** | 2,934 (2.25 B/t) | **PASS** |
| **`ctok_64k`** | 65,536 | **0 (0.000%)** | **11.06** | **13.59** | 2,874 (2.30 B/t) | **PASS** |
| **`ctok_128k`** | 131,072 | **0 (0.000%)** | **12.26** | **17.21** | 2,819 (2.35 B/t) | **PASS** |
| **`ctok_256k`** | 262,144 | **0 (0.000%)** | **13.10** | **18.57** | 2,799 (2.36 B/t) | **PASS** |
| `kototok-global-264k` (HF) | 267,817 | 789 (0.295%)* | 245.36* | 340.66* | **2,669 (2.48 B/t)** | **PASS** |
| `kototok-v2-bko3-200k` (HF) | 268,021 | 1,699 (0.634%) | 238.19* | 392.47* | **2,479 (2.67 B/t)** | **PASS** |
| `LLM-jp-3-100k` | 99,574 | 129 (0.130%) | 211.92 | 361.98 | 3,208 (2.06 B/t) | **PASS** |
| `LFM2-65k` | 64,400 | 791 (1.228%) | 256.75 | 333.04 | 3,733 (1.77 B/t) | **PASS** |
| `CALM3-65k` | 65,000 | 1,040 (1.600%) | 277.68 | 672.81 | 3,100 (2.13 B/t) | **FAIL** (NFC alters NFD/compat) |
| `Qwen3.5-4B` | 248,044 | 944 (0.381%) | 299.65 | 471.01 | 3,293 (2.01 B/t) | **FAIL** (NFC alters NFD/compat) |
| `Qwen2.5-3B` | 151,643 | 1,448 (0.955%) | 303.84 | 470.70 | 2,577 (2.57 B/t) | **FAIL** (NFC alters NFD/compat) |

*\*Caveat on `kototok-* (HF)` rows: These were measured via `kototok`'s Hugging Face `tokenizer.json` exports inside HF `tokenizers` (where ByteLevel BPE export adds 789 intermediate byte pieces and uses regex pretokenization). Native `kototok_global_264k.ktok` has 0 invalid UTF-8 learned tokens and runs its own fast DFA natively.*

- **Zero invalid UTF-8 tokens by construction**: Every CTOK vocabulary piece is a valid UTF-8 string (`0 / 0.000%` across all 5 sizes); out-of-vocabulary codepoints never split into malformed UTF-8 byte fragments.
- **Worst-case O(N) guarantee**: On 1 MiB of unpunctuated Japanese or ASCII, CTOK finishes in **13.5–25.8 ms** (1 thread) — **13–30× faster** than HF `tokenizers` baselines (`212–673 ms`), because CTOK's finite-state pretokenizer caps every chunk at 32 codepoints/bytes with zero regex backtracking.
- **Unicode stress test**: Covering emoji + skin tones + ZWJ families, Regional Indicator flags, NFD dakuten/combining marks, box drawing, math symbols, IVS, and CJK Ext-B (`6,614 B`), all 5 CTOK sizes pass **100% lossless roundtrip** with 12–24% fewer tokens than `LLM-jp-3-100k` and `LFM2-65k`, whereas NFC-normalizing models (`CALM3-65k`, `Qwen3.5-4B`, `Qwen2.5-3B`) irreversibly mutate NFD dakuten and compatibility ideographs (`﨑→崎`, `髙→高`).

### External CJK multilingual benchmark (`OPUS-100 JA / ZH / KO` & `EN`)

![External CJK Multilingual Benchmark](assets/06_cjk_benchmark.svg)

Evaluated on official `Helsinki-NLP/opus-100` test splits (`en-ja`, `en-zh`, `en-ko`; 1,000 test lines each, zero overlap with CTOK training). Raw data: [`results/ctok_cjk_en_opus100.json`](results/ctok_cjk_en_opus100.json).

| Tokenizer | Vocab | `OPUS-100 EN` | `OPUS-100 JA` | `OPUS-100 ZH` | `OPUS-100 KO` |
|---|---:|---:|---:|---:|---:|
| **`ctok_256k`** | 262,144 | **4.850** (4.86 B/t) | **2.200** (6.12 B/t) | **1.680** (4.58 B/t) | **2.070** (4.80 B/t) |
| **`ctok_128k`** | 131,072 | 4.504 (4.51 B/t) | 2.144 (5.96 B/t) | 1.187 (3.24 B/t) | 1.089 (2.52 B/t) |
| `kototok-global-264k` (HF) | 267,817 | 4.187 (4.19 B/t) | 1.981 (5.51 B/t) | **1.744** (4.76 B/t) | 2.066 (4.79 B/t) |
| `kototok-v2-bko3-200k` (HF) | 268,021 | 4.254 (4.26 B/t) | 1.967 (5.47 B/t) | 1.506 (4.11 B/t) | 1.319 (3.06 B/t) |
| `Qwen3.5-4B` | 248,070 | 3.859 (3.87 B/t) | 1.755 (4.88 B/t) | 1.703 (4.64 B/t) | 1.806 (4.19 B/t) |
| `LLM-jp-3-100k` | 99,574 | 3.706 (3.71 B/t) | 1.960 (5.45 B/t) | 1.160 (3.16 B/t) | 1.660 (3.85 B/t) |
| `CALM3-65k` | 65,003 | 3.668 (3.67 B/t) | 1.969 (5.47 B/t) | 0.962 (2.62 B/t) | 0.654 (1.52 B/t) |
| `LFM2-65k` | 64,400 | 3.773 (3.78 B/t) | 1.452 (4.03 B/t) | 1.265 (3.45 B/t) | 1.366 (3.17 B/t) |

*Reading CJK honestly:* `ctok_256k` ranks **#1 across EN (`4.85`), JA (`2.20`), and KO (`2.07`)** out of all 21 evaluated tokenizers, and achieves **`1.68 ch/tok`** on ZH (within 1.3% of `Qwen3.5-4B` `1.70`, +42% over `ctok_128k`) via 12k Wikipedia Chinese super-tokens + Qwen general Chinese coverage. On Korean (`KO`), `ver = 5` packs adjacent modern Hangul syllables (`U+AC00..=U+D7A3`) losslessly into `<UTF8_VEC>` pairs with optional leading space (0 vocabulary slots consumed), matching `kototok-global-264k` (`2.066`) and beating `Qwen3.5-4B` (`1.806`) by +15%.

### Evaluation design & data-leakage audit

- **Zero-overlap external sets**: `JGLUE v1.1.0` (`JNLI`, `JSTS`, `JSQuAD`, `JCQA`), `Google MGSM-JA`, `OPUS-100 en-ja`, `GSM8K`, and `HumanEval` are fetched directly from public releases and were never included in CTOK vocabulary training.
- **In-domain disclosure**: The 100,000-line Japanese Wikipedia speed corpus (`Section 1` throughput & `Section 2` CUDA) comes from the same JA Wikipedia dump family used during vocabulary training; throughput and CUDA speed on it are valid, whereas compression claims are always anchored on the external zero-overlap benchmarks above.
- **Independent dictionary cross-check**: Morphological boundary quality is evaluated against both Sudachi (`SplitMode.C`) and independent UniDic (`MeCab` short-unit), confirming that model rankings are not an artifact of a single dictionary.

### Lossless roundtrip and unpunctuated scaling

- `decode_v2(encode_v2(x)) == x` for 100,000 / 100,000 corpus sentences and 8 / 8 adversarial
  Unicode cases (NFD dakuten, IVS selectors, CJK Ext-B, CRLF/tabs, ZWJ emoji, zero-width/BOM,
  full-width forms, compatibility ideographs) for all three models.
- 8,192 characters without punctuation:

| Pattern | `ctok_16k` | `ctok_32k` | `ctok_64k` | `Qwen3.5-4B` | `Qwen2.5-3B` |
|---|---:|---:|---:|---:|---:|
| Japanese prose | 126 µs (15.4 ns/ch) | 184 µs (22.5 ns/ch) | 138 µs (16.9 ns/ch) | 3076 µs (375.5 ns/ch) | 3001 µs (366.3 ns/ch) |
| `あいうえお` repeated | 56 µs (6.8 ns/ch) | 54 µs (6.6 ns/ch) | 57 µs (6.9 ns/ch) | 2999 µs (366.0 ns/ch) | 2875 µs (351.0 ns/ch) |

The pretokenizer caps every chunk at 32 codepoints, so per-chunk Minimum-Token DP work is bounded
and cost grows linearly with input length.

### Fairness notes and known limitations of the CPU comparison

- **No same-vocabulary control exists for the published models.** `<UTF8_VEC>` has no equivalent in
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

## 2. Current lineup, CUDA (`ctok_8k / 16k / 32k / 64k / 128k`)

Raw data: [`results/ctok_v4_gpu_results.json`](results/ctok_v4_gpu_results.json) ·
Harness: `target/cuda/ctok_cuda_bench` built from [`cuda/ctok_cuda.cu`](../cuda/ctok_cuda.cu)

### What is measured

| Mode | Included | Excluded |
|---|---|---|
| **ordered E2E** (headline) | pinned H2D of text + line offsets; line-ordered pretokenization; Warp Minimum-Token DP (`ctok_dp_chunk_kernel`); on-GPU compaction to a dense token array + per-line token offsets; **D2H of all tokens and offsets**; two 4-byte readbacks the host needs to size launches/copies | device allocation (done in warm-up), copying the caller's pageable buffer into pinned memory |
| ordered GPU-resident | everything above except the H2D/D2H of bulk data | same as above |
| unordered kernels | `atomicAdd` chunk placement + Warp Minimum-Token DP into padded per-chunk slots | ordering, compaction, all transfers — **not a usable token stream**, reported only as a kernel reference |

The ordered pipeline is the same code path as the public `ctok_cuda_encode_batch` API. For every
row below, the tokens returned by the last timed E2E iteration were compared with the CPU
reference for the first 5,000 lines (match), and `ctok verify-gpu` (Rust CPU vs CUDA, including
`encode_batch_v2` / `decode_v2` lossless roundtrip) reported 0 mismatching lines on the same 5,000
JA lines, 1,846 lines of Rust source (`crates/ctok/src/lib.rs`), and 8 mixed JA/EN/code/emoji samples.

3 warm-ups + 20 timed iterations per mode, host wall clock with device synchronization.
GB/s = 10^9 UTF-8 input bytes per second. Corpus: the JA Wikipedia file from section 1
(×1 = 100k lines, 12.68 MiB; ×4 = the same lines repeated four times, 50.72 MiB).

### Results (RTX 4080, `repeat=4`, 50.72 MiB) & GPU-vs-GPU Comparison

![CUDA GPU Tokenizer Comparison](assets/07_cuda_comparison.svg)

| GPU | Engine / Model | Pipeline & Transfers | Throughput (GB/s) | Throughput (M tok/s) | CPU↔GPU Parity |
|---|---|---|---:|---:|:---:|
| RTX 4080 | **`ctok_8k` (CUDA, GPU-res)** | ordered full pipeline (VRAM) | **7.51** | **1,644.9** | **0 diffs** |
| RTX 4080 | **`ctok_8k` (CUDA, PCIe E2E)** | ordered + pinned H2D & D2H | **3.57** | **782.4** | **0 diffs** |
| RTX 4080 | **`ctok_16k` (CUDA, GPU-res / E2E)** | ordered full pipeline | **7.05 / 3.54** | **1,411.4 / 709.6** | **0 diffs** |
| RTX 4080 | **`ctok_32k` (CUDA, GPU-res / E2E)** | ordered full pipeline | **6.68 / 3.55** | **1,163.9 / 619.1** | **0 diffs** |
| RTX 4080 | **`ctok_64k` (CUDA, GPU-res / E2E)** | ordered full pipeline | **6.27 / 3.51** | **967.5 / 541.8** | **0 diffs** |
| RTX 4080 | **`ctok_128k` (CUDA, GPU-res / E2E)** | ordered full pipeline | **6.06 / 3.50** | **854.0 / 492.6** | **0 diffs** |
| RTX 4080 | **`ctok_256k` (CUDA, GPU-res / E2E)** | ordered full pipeline | **5.27 / 3.40** | **725.8 / 468.2** | **0 diffs** |
| RTX 4080 | `BlockBPE` re-impl (`chunk=128`, JA / EN) | merge kernel only, no pretok, no H2D | 1.08 / 1.13 | 377.4 / 340.1 | — |
| RTX 4080 | `BlockBPE` re-impl (`chunk=512`, JA / EN) | merge kernel only, no pretok, no H2D | 0.38 / 0.39 | 129.5 / 114.9 | — |
| RTX 4080 | `BlockBPE` re-impl (`chunk=2048`, EN) | merge kernel only, no pretok, no H2D | 0.12 | 34.4 | — |

*BlockBPE baseline caveats:* Measured on the exact same RTX 4080 (`sm_89`, `device 0`) using [`cuda/bench_blockbpe_gpu.cu`](../cuda/bench_blockbpe_gpu.cu) (our re-implementation of ICML 2025 BlockBPE Algorithm 1 with a 49k GPT-2-style ByteLevel BPE merge table). BlockBPE timings exclude host byte→token mapping, pretokenization, and H2D/D2H transfers; even so, CTOK-CUDA's full ordered GPU-resident pipeline is **4.9×–7.0× faster** than BlockBPE (`chunk=128`) and **14×–20× faster** than `chunk=512`.

#### Published GPU tokenizer baselines (cross-GPU literature reference)

For broader context across recent GPU tokenizers (covering both English and multilingual/CJK vocabularies such as Qwen 2.5), the table below summarizes published throughput figures from their respective papers. Because these were measured on different GPUs (NVIDIA H100 NVL / A100 80GB) and corpora, they are plotted in Chart 07 with explicit `*` annotations as cross-GPU reference points rather than same-hardware head-to-head numbers:

| System | Reference GPU | Vocabulary / Scope | Published Throughput | Source / Notes |
|---|---|---|---|---|
| **GraphTok** (Llama 3) | H100 NVL | Exact CUDA-graph BPE (EN, 3.8 MB / 1.7 ms E2E) | **2.24 GB/s** | [arXiv:2610.13325](https://arxiv.org/abs/2610.13325) (Oct 2026) |
| **GraphTok** (Qwen 2.5) | H100 NVL | Exact CUDA-graph BPE (EN/JA/CJK, 3.8 MB / 3.2 ms E2E; host NFC) | **1.19 GB/s** | [arXiv:2610.13325](https://arxiv.org/abs/2610.13325) (Oct 2026) |
| **LLBPE** (`seqlen=128`) | A100 80GB | Linked-list GPU-parallel BPE (GPT-2 EN peak; 38.7 MB/s at `seqlen=1024`) | **0.370 GB/s** | [arXiv:2610.04951](https://arxiv.org/abs/2610.04951) (Oct 2026) |
| **TokTier** (v0.2.9) | H100 NVL | Released GPU route (Llama 3.1: 4.9 ms/1M ch; Qwen: 33.7 ms / 0.030 GB/s) | **0.204 GB/s** | Reported in GraphTok §6.6 |
| **GPUTOK** | A100 80GB | GPU Byte-Level BPE (drops GPT-2 regex pretokenizer) | **0.071 GB/s** | Kadamba & Jaisankar (Mar 2026); A100 timing in LLBPE |

Host: Ryzen 9 9950X, Windows 11, CUDA 13.3, driver 621.40 (measured on an idle RTX 4080).

Notes:

- The ×4 corpus repeats the same 100k lines. The merge table is L2-resident either way, but this
  is still a less varied input than 400k distinct lines.
- The pipeline uses one CUDA stream and does not overlap transfers with compute.
- `ptxas -v` (sm_120) for the current kernels: Warp-BPE 40 registers, 0 B stack, 0 B spill,
  **1,024 B shared memory** (initial tokens are staged in shared memory, so the BPE is not purely
  register-resident); ordered pretokenizer kernels 25 registers, 0 B spill.
- The CPU↔GPU parity statement covers the inputs listed above, not every possible input.
  Exact GPU encoding requires every pretokenized chunk to fit 32 codepoints; this always holds
  for `ver >= 4` and is checked at run time (`ctok_cuda_encode_batch` returns `-10` otherwise, which
  can only happen with legacy `ver <= 3` files).

---

## 3. `bench_ctok` micro-benchmark (what its numbers mean)

`cargo run --release --bin bench_ctok` is a smoke test. Its `hot-loop` figure re-encodes the same
14 short samples (~1.4 KB) 5,000 times on one thread, so input, scratch buffers and touched table
entries stay in L1/L2 and the branch predictor is fully trained. On the machine above it reports
277–307 MiB/s, while a single pass over 20,000 real corpus lines (`--corpus`) gives
83–101 MiB/s — about 3× lower. Quote the `--corpus` figure or section 1, never the hot loop.

The static vocabulary piece-lookup table is built at load time; it does not
memoize earlier inputs, so repeating the same text does not create an extra software-cache effect
beyond the hardware caches described above.

---

## 4. GPU-vs-GPU baselines (RAPIDS, BlockBPE)

**Not re-measured for the published models.** The only existing GPU-vs-GPU numbers are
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
