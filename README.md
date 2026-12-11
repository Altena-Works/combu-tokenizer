<h1 align="center">combu-tokenizer (<code>CTOK</code>)</h1>

<p align="center">
  <a href="https://github.com/Altena-Works/combu-tokenizer/releases/tag/v1.2.0"><img alt="Version v1.2.0" src="https://img.shields.io/badge/version-v1.2.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <img alt="Rust std-only" src="https://img.shields.io/badge/Rust-std--only-35505B?style=for-the-badge&labelColor=182D36&logo=rust&logoColor=white">
  <img alt="CUDA 13.3" src="https://img.shields.io/badge/CUDA-13.3-35505B?style=for-the-badge&labelColor=182D36&logo=nvidia&logoColor=white">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-35505B?style=for-the-badge&labelColor=182D36&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <a href="https://github.com/Altena-Works/combu-tokenizer/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Altena-Works/combu-tokenizer/ci.yml?branch=main&style=for-the-badge&labelColor=182D36&color=35505B&label=CI&logo=githubactions&logoColor=white"></a>
  <a href="docs/BENCHMARKS.md"><img alt="Docs Benchmarks" src="https://img.shields.io/badge/Docs-Benchmarks-35505B?style=for-the-badge&labelColor=182D36&logo=readthedocs&logoColor=white"></a>
  <a href="https://github.com/Altena-Works/combu-tokenizer/commits/main/"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Altena-Works/combu-tokenizer/main?style=for-the-badge&labelColor=182D36&color=35505B"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-35505B?style=for-the-badge&labelColor=182D36&logo=githubsponsors&logoColor=white"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.ja.md" lang="ja">日本語</a>
</p>

A Japanese-first bilingual Picky-SuperToken + Minimum-Token DP tokenizer with a dependency-free
(`std`-only) Rust implementation, a bit-identical CUDA implementation, and Python / Hugging Face
bindings, shipped in six vocabulary sizes: **8k**, **16k**, **32k**, **64k**, **128k**, **256k**.

- Zero-regex finite-state pretokenizer with bilingual SuperToken runs (Japanese clause punctuation +
  English prose phrases, contractions, and trailing sentence punctuation); every chunk is at most
  32 codepoints/bytes (code identifiers, digits, and operators stay isolated).
- Exact Minimum-Token DP encoder (zero intermediate BPE stepping-stone waste, frequency-ordered tie-breaking).
- Lossless without byte fallback: out-of-vocabulary codepoints and contiguous 2–7 ASCII digit
  runs (SWAR bit-parallel scan, R2L nibble-packed in bit 31 of the `u32` side-channel, **0 extra
  vocab slots**) become a single `<UTF8_VEC>` token (`encode_v2` / `decode_v2`).
- Strict vocabulary quality & morphological-alignment gate (`ctok audit --strict`): **0** invalid UTF-8 tokens, **0** multi-digit vocab tokens, **0** unbalanced-bracket / noun-punct tokens, **0** kanji/katakana+particle over-merged tokens, and **0** over-specialized long templates across all 6 sizes — while holding the **#1 Japanese Pareto frontier** on unseen JGLUE (`ctok_128k` `2.14` / `ctok_256k` `2.18 ch/tok`, Sudachi F1 `0.710–0.789` / UniDic F1 `0.735–0.798`, Noun+Particle over-merge `2.3%–5.8%`).
- Single-token coverage of JIS level 1–2 kanji (16k) or level 1–3 kanji (32k–256k), 0 multi-digit vocab tokens (2–7 digit runs handled losslessly via `ver = 5` SWAR R2L-BitPack on `<UTF8_VEC>`), and 100% UTF-8 character integrity.
- Optional 32-dimensional per-token direction basis (`.glyph`, format `KGLY`).

> **Intended use:** CTOK is designed for **new Japanese/bilingual LLM pretraining, edge/IME models,
> and high-throughput corpus preprocessing** (it is not a drop-in tokenizer replacement for existing
> pretrained weights such as Qwen). See [`models/NOTICE.md`](models/NOTICE.md) for vocabulary data
> provenance and [`CHANGELOG.md`](CHANGELOG.md) for release notes.

## Models

| Model | Vocab | `.ctok` (in repo) | `.glyph` (GitHub Release) | Single-token kanji / CJK coverage |
|---|---:|---:|---:|---|
| `models/ctok_8k/` | 8,192 | 79 KiB | 1.0 MiB | JIS 1 (2,965 / 2,965) + top-250 JIS 2 |
| `models/ctok_16k/` | 16,384 | 161 KiB | 2.0 MiB | JIS 1–2 (6,355 / 6,355) |
| `models/ctok_32k/` | 32,768 | 364 KiB | 4.0 MiB | JIS 1–3 (7,615 / 7,615) |
| `models/ctok_64k/` | 65,536 | 801 KiB | 8.0 MiB | JIS 1–3 (7,615 / 7,615) |
| `models/ctok_128k/` | 131,072 | 1.62 MiB | 16.0 MiB | JIS 1–3 (7,615 / 7,615) |
| `models/ctok_256k/` | 262,144 | 3.14 MiB | 32.0 MiB | JIS 1–3 + CJK (ZH/KO) + Code |

Optional `.glyph` (`KGLY` 32-dim direction basis) files for all six sizes are distributed as
[GitHub Release assets](https://github.com/Altena-Works/combu-tokenizer/releases) rather than
checked into git. Vocabularies were built from Japanese Wikipedia, Mozc dictionary data, and
reference vocabularies; see [models/NOTICE.md](models/NOTICE.md) and
[the release specification](docs/CTOK_V1_RELEASE_SPEC.md).

## Performance at a glance

Measured on a Ryzen 9 9950X / RTX 4080 across 22 tokenizers (identical Rust harness & CUDA RTX 4080 harness).
Full tables, setup, and caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 01 · CPU Encode Throughput (1T & 16T)
![CPU Encode Throughput](docs/assets/01_cpu_throughput.svg)

### 02 · External Japanese Pareto Frontier (`JGLUE JNLI / JSTS`)
![Japanese Pareto Frontier](docs/assets/02_ja_pareto.svg)

### 03 · External English Pareto Frontier (`OPUS-100 EN`)
![English Pareto Frontier](docs/assets/03_en_pareto.svg)

### 04 · Multi-Domain Compression (EN · JA · Math · Code)
![Multi-Domain Compression](docs/assets/04_multidomain.svg)

### 05 · Academic Intrinsic & Structural Integrity
![Intrinsic and Structural Integrity](docs/assets/05_intrinsic_integrity.svg)

### 06 · External CJK Multilingual Benchmark (`OPUS-100 JA / ZH / KO`)
![CJK Multilingual Benchmark](docs/assets/06_cjk_benchmark.svg)

### 07 · CUDA GPU Tokenizer Comparison (RTX 4080)
![CUDA GPU Tokenizer Comparison](docs/assets/07_cuda_comparison.svg)

| | `ctok_8k` | `ctok_16k` | `ctok_32k` | `ctok_64k` | `ctok_128k` | `ctok_256k` | `CALM3-65k` | `Qwen3.5-4B` (248k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU encode, 1T / 16T (MiB/s) | **43.0 / 491** | 37.4 / 429 | 32.3 / 390 | 24.5 / 325 | 22.4 / 288 | 21.9 / 268 | 5.0 / 39.7 | 4.0 / 35.1 |
| Single sentence p50 (µs) | **3.6** | 4.2 | 4.8 | 5.6 | 6.2 | 6.0 | 28.1 | 29.2 |
| Load from file (ms) | **0.23** | 0.50 | 1.17 | 3.01 | 6.21 | 12.86 | 69.0 | 395.5 |
| JGLUE JNLI / JSTS avg (ch/t · B/t) | 1.60 · 4.73 | 1.74 · 5.14 | 2.00 · 5.92 | 2.26 · 6.66 | 2.49 · 7.36 | **2.52 · 7.43** | 2.05 · 6.06 | 1.78 · 5.25 |
| Google MGSM-JA (ch/t · B/t) | 1.60 · 4.46 | 1.73 · 4.82 | 1.96 · 5.48 | 2.17 · 6.06 | 2.31 · 6.46 | **2.40 · 6.71** | 1.87 · 5.22 | 1.64 · 4.59 |
| OPUS-100 EN parallel (ch/tok) | 2.41 | 2.91 | 3.48 | 3.99 | 4.50 | **4.85** | 3.67 | 3.86 |
| OPUS-100 JA parallel (ch/tok) | 1.44 | 1.55 | 1.78 | 1.96 | 2.14 | **2.20** | 1.97 | 1.76 |
| OPUS-100 ZH / KO (ch/tok) | — | — | — | — | 1.19 / 1.09 | **1.68 / 2.07** | 0.96 / 0.65 | 1.70 / 1.81 |
| GSM8K Math (ch/tok) | 2.23 | 2.62 | 2.97 | 3.26 | 3.51 | **4.17** | 2.77 | 2.89 |
| HumanEval Py / Rust (ch/tok) | 2.16 / 1.54 | 2.49 / 1.71 | 2.72 / 1.87 | 2.92 / 2.03 | 3.10 / 2.18 | **4.01 / 3.70** | 3.02 / 2.15 | 3.31 / 2.57 |
| Invalid UTF-8 vocab tokens | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | 1,040 (1.60%) | 944 (0.38%) |
| Adversarial 1 MiB JA / ASCII (ms, 1T) | **8.3 / 9.5** | **8.9 / 10.9** | **9.8 / 13.2** | **11.1 / 13.6** | **12.3 / 17.2** | **13.1 / 18.6** | 277.7 / 672.8 | 299.7 / 471.0 |
| Unicode stress (6.6 KB toks · lossless) | **2,944 · PASS** | **2,934 · PASS** | **2,934 · PASS** | **2,874 · PASS** | **2,819 · PASS** | **2,799 · PASS** | 3,100 · FAIL | 3,293 · FAIL |
| CUDA RTX 4080, ordered E2E (GB/s, ×4) | **3.57** | 3.54 | 3.55 | 3.51 | 3.50 | 3.40 | — | — |
| CUDA RTX 4080, GPU-resident (GB/s, ×4) | **7.51** | 7.05 | 6.68 | 6.27 | 6.06 | 5.27 | — | — |

Full multi-axis tables — including direct comparisons against `kototok` (`8k / 200k / 264k`),
Sudachi + UniDic morphological boundary cross-validation, Kneser-Ney trigram-LM `bits/byte`,
adversarial 1 MiB latency, Unicode stress tests, GPU-vs-GPU baselines (`BlockBPE`, `GraphTok`,
`LLBPE`, `TokTier`, `GPUTOK`), and data-leakage audit — are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

The HF rows use different vocabularies and pipelines (normalizer + regex pre-tokenizer), so speed
ratios mix engine efficiency with tokenizer design. Smaller CTOK models (`8k–64k`) prioritize
Japanese efficiency and Rényi balance, while `ctok_256k` extends coverage across EN, JA, ZH, KO
(bit-packed Hangul pairs), Math (SWAR digit packing), and Python/Rust code.

## Repository layout

```text
combu-tokenizer/
├── crates/
│   ├── ctok/          # CPU tokenizer (std only): CombuTok, CtokDirBasis
│   ├── ctok-cuda/     # runtime loader for ctok_cuda.dll / libctok_cuda.so (std only)
│   ├── ctok-train/    # vocabulary builder, .ctok / tokenizer.json export, KGLY builder, SVG chart
│   └── ctok-cli/      # binaries: ctok, pack_corpus_ctok, bench_ctok
├── cuda/
│   ├── ctok_cuda.h / ctok_cuda.cu   # CUDA engine (C ABI) + ctok_cuda_bench
│   ├── build_cuda.ps1               # Windows build -> target/cuda/
│   ├── bench_blockbpe_gpu.cu        # BlockBPE re-implementation (baseline harness)
│   └── bench_rapids_nvtext.py       # RAPIDS nvtext BPE (baseline harness)
├── benches/fair-bench/              # CPU benchmark vs Rust HF tokenizers (separate crate, not in the workspace)
├── python/                          # Python bindings (PyO3/maturin) + Hugging Face PreTrainedTokenizer wrapper
├── models/ctok_{8k,16k,32k,64k,128k,256k}/ # .ctok + .glyph + NOTICE.md
└── docs/
    ├── BENCHMARKS.md
    ├── CTOK_V1_RELEASE_SPEC.md
    ├── results/                     # current results; results/legacy/ = unreleased prototypes
    └── assets/
```

## Quick start

### CPU (no external crates)

```sh
cargo test --workspace
cargo build --release --workspace

cargo run --release --bin ctok -- info   models/ctok_64k/ctok_64k.ctok models/ctok_64k/ctok_64k.glyph
cargo run --release --bin ctok -- encode models/ctok_64k/ctok_64k.ctok "日本のmeetingで🦀を処理します。"
```

```rust
use ctok::CombuTok;

let tok = CombuTok::load("models/ctok_64k/ctok_64k.ctok")?;
let enc = tok.encode_v2("𰻞𰻞亭で🦀");      // ids + <UTF8_VEC> codepoints
assert_eq!(tok.decode_v2(&enc), "𰻞𰻞亭で🦀"); // lossless
```

Use `encode_v2` / `decode_v2` with the shipped models (`ver >= 4`). The IDs-only `encode` drops
the codepoint of every `<UTF8_VEC>` token.

### Python & Hugging Face (`transformers`)

```sh
pip install ./python
# Optional: Hugging Face PreTrainedTokenizer wrapper
pip install "./python[hf]"
```

```python
import ctok

tok = ctok.load("64k")                          # '16k' | '32k' | '64k' | path/to/model.ctok
ids = tok.encode("日本語のテキスト")              # tiktoken / HF style int list
text = tok.decode(ids)

enc = tok.encode_v2("𰻞𰻞亭で🦀")                # lossless (preserves <UTF8_VEC> codepoints)
assert tok.decode_v2(enc) == "𰻞𰻞亭で🦀"

batch = tok.encode_batch(["文1", "文2"])         # parallel Rust Rayon (GIL released)
out = tok(["短い", "少し長めの文です。"], padding=True)  # {"input_ids": ..., "attention_mask": ...}
```

With Hugging Face `transformers`:

```python
from ctok.hf import CtokHFTokenizer

tok = CtokHFTokenizer.from_pretrained("models/ctok_64k")
batch = tok(["日本語の文章です。", "CTOK is fast."], padding=True, return_tensors="pt")
```

### CUDA

Requires the CUDA toolkit (tested with 13.3 on Windows with MSVC).

```powershell
# Windows: builds target/cuda/ctok_cuda.dll and target/cuda/ctok_cuda_bench.exe
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

```sh
# Linux (untested): shared library for ctok-cuda
nvcc -O3 -std=c++17 -arch=native --use_fast_math --shared -Xcompiler -fPIC \
     -DCTOK_CUDA_EXPORTS -o target/cuda/libctok_cuda.so cuda/ctok_cuda.cu
```

The Rust loader looks for the library in `$CTOK_CUDA_LIB`, next to the executable,
`target/cuda/`, then the OS search path.

```sh
cargo run --release --bin ctok -- gpu-info
cargo run --release --bin ctok -- verify-gpu models/ctok_64k/ctok_64k.ctok [--file lines.txt] [--device N]
cargo run --release --bin ctok -- gpu-bench  models/ctok_64k/ctok_64k.ctok lines.txt [--device N]
cargo run --release --bin ctok -- encode models/ctok_64k/ctok_64k.ctok --gpu "日本語のテキスト"
```

### Training, export, packing

```sh
# Train a lineup size (a Japanese JSONL corpus with a "text"/"ex" field is required)
cargo run --release --bin ctok -- train --size 32k --wiki-jsonl corpus.jsonl \
    [--mozc-dict <dir>] [--mozc-single-kanji <dir>] [--qwen-tok <tokenizer.json>] --out-dir models/ctok_32k

# Export an HF tokenizer.json (ver 1/2 style BPE) to .ctok
cargo run --release --bin ctok -- export tokenizer.json out.ctok

# Pack a corpus into 256-token training shards
cargo run --release --bin pack_corpus_ctok -- --input corpus.jsonl \
    --ctok models/ctok_64k/ctok_64k.ctok --out-dir packed --threads 16 --dedup
```

`ctok train` auto-detects a Qwen `tokenizer.json` in the Hugging Face cache (`$HF_HUB_CACHE`,
`$HF_HOME/hub` or `~/.cache/huggingface/hub`) when `--qwen-tok` is not given.

### Benchmarks

```sh
cargo run --release --bin bench_ctok -- --corpus lines.txt   # smoke test + micro-benchmark
cargo run --release --manifest-path benches/fair-bench/Cargo.toml -- --help
```

`bench_ctok`'s `hot-loop` number re-encodes 14 cache-resident samples and is a best case;
see [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-bench_ctok-micro-benchmark-what-its-numbers-mean).

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Model files are derived from third-party data; see the
data-provenance section of the [release specification](docs/CTOK_V1_RELEASE_SPEC.md).
