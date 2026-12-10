# Changelog

All notable changes to `combu-tokenizer` (`CTOK`) are documented in this file.

## [1.2.0] - 2026-12-10

- **Lossless bit-packed Hangul pairs & SWAR digit packing (`ver = 5`)**:
  - Adjacent modern Hangul syllables (`U+AC00..=U+D7A3`, 11,172 codepoints) with optional leading space pack losslessly into `<UTF8_VEC>` side-channel payloads (0 vocab slots consumed; `OPUS-100 KO` rises from `1.09` to **`2.07 ch/tok`**).
  - Updated `ctok_256k` vocabulary (`3.38 MB`) with 12k Chinese Wikipedia super-tokens, Qwen general Chinese coverage, and Rust/Python/JSON code idioms (`EN 4.85`, `JA 2.20`, `ZH 1.68`, `KO 2.07`, `GSM8K 4.17`, `HumanEval Py 4.01`, `Rust 3.70`).
  - Added strict `try_decode_v2` in Rust (`crates/ctok`), fixed `utf8_codepoint_to_vec` Hangul `flags` handling, and unified `is_hangul_cp` (`U+AC00..=U+D7A3`) across all crates and CUDA.
- **GPU-native lossless side-channel API (`ctok_cuda_encode_batch_v2`)**:
  - Added `ctok_cuda_encode_batch_v2` outputting both ordered token IDs and `<UTF8_VEC>` side-channel payloads directly on GPU (`0 diffs` vs CPU `encode_v2` across all 6 models on RTX 4080).
  - Persisted `OrderedBufs` on `CtokCudaEngine` (eliminating per-batch `cudaMalloc`/`cudaFree`) and skipped side-channel compaction when `total_cps == 0`.
  - Updated `ctok verify-gpu` to verify v2 IDs + side-channel `cps` + `try_decode_v2` roundtrip + IDs-only parity.
- **Benchmarks & charts**:
  - Updated `02_ja_pareto`, `03_en_pareto`, `04_multidomain`, `06_cjk_benchmark`, and `07_cuda_comparison` (SVG + PNG), adding published GPU tokenizer baselines (`GraphTok`, `LLBPE`, `TokTier`, `GPUTOK`) alongside same-GPU `BlockBPE` on RTX 4080.

## [1.0.0] - 2026-12-10

### Added
- **Picky-SuperToken + Minimum-Token DP engine** (`ver = 5`, `flags = 3`, `n_merges = 0`) in
  dependency-free (`std`-only) Rust (`crates/ctok`) and bit-identical CUDA (`cuda/ctok_cuda.cu`,
  `ctok_dp_chunk_kernel`).
- **Prebuilt 16k / 32k / 64k lineup** (`models/ctok_{16k,32k,64k}/`):
  - Single-token coverage of JIS level 1–2 kanji (`16k`) and level 1–3 kanji (`32k`, `64k`).
  - Lossless `<UTF8_VEC>` side-channel (`encode_v2` / `decode_v2`) with zero byte fallback.
  - 100% 1-digit-per-token consistency and 100% UTF-8 single-character integrity.
  - Optional 32-dim per-token direction basis (`.glyph`, `KGLY` format).
- **CLI & training tools** (`crates/ctok-train`, `crates/ctok-cli`): `ctok` (`info`, `encode`,
  `decode`, `train`, `export`, `glyph`, `chart`, `gpu-info`, `verify-gpu`, `gpu-bench`),
  `pack_corpus_ctok`, and `bench_ctok`.
- **Official external Japanese benchmarks** (`docs/BENCHMARKS.md`,
  `docs/results/ctok_external_ja_results.json`, `docs/assets/ctok_benchmark_suite.{svg,png}`):
  18 tokenizers compared across `JGLUE (JNLI, JSTS, JCommonsenseQA)`, `Google MGSM-JA`,
  `OPUS-100 en-ja`, `GSM8K`, `HumanEval`, Rényi Efficiency ($E_{2.5}$), and TokEval structural
  metrics.
- **Data provenance & release notices** (`models/NOTICE.md`).
