# Changelog

All notable changes to `combu-tokenizer` (`CTOK`) are documented in this file.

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
