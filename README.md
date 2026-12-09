# combu-tokenizer (`CTOK`)

A Japanese-first Picky-SuperToken + Minimum-Token DP tokenizer with a dependency-free (`std`-only)
Rust implementation and a bit-identical CUDA implementation, shipped in three vocabulary sizes:
**16k**, **32k**, **64k**.

- Zero-regex finite-state pretokenizer with punctuation-attached Japanese runs; every chunk is at most 32 codepoints.
- Exact Minimum-Token DP encoder (zero intermediate BPE stepping-stone waste, frequency-ordered tie-breaking).
- Lossless without byte fallback: out-of-vocabulary codepoints become a single `<UTF8_VEC>`
  token whose codepoint travels alongside the IDs (`encode_v2` / `decode_v2`).
- Single-token coverage of JIS level 1–2 kanji (16k) or level 1–3 kanji (32k, 64k), 100% 1-digit/token consistency, and 100% UTF-8 character integrity.
- Optional 32-dimensional per-token direction basis (`.glyph`, format `KGLY`).

> **Intended use:** CTOK is designed for **new Japanese/bilingual LLM pretraining, edge/IME models,
> and high-throughput corpus preprocessing** (it is not a drop-in tokenizer replacement for existing
> pretrained weights such as Qwen). See [`models/NOTICE.md`](models/NOTICE.md) for vocabulary data
> provenance and [`CHANGELOG.md`](CHANGELOG.md) for release notes.

## Models

| Model | Vocab | `.ctok` | `.glyph` | Single-token kanji coverage |
|---|---:|---:|---:|---|
| `models/ctok_16k/` | 16,384 | 177 KiB | 2.0 MiB | JIS 1–2 (6,355 / 6,355) |
| `models/ctok_32k/` | 32,768 | 395 KiB | 4.0 MiB | JIS 1–3 (7,615 / 7,615) |
| `models/ctok_64k/` | 65,536 | 885 KiB | 8.0 MiB | JIS 1–3 (7,615 / 7,615) |

Vocabularies were built from Japanese Wikipedia, Mozc dictionary data and the vocabulary of a
Qwen tokenizer; see [the release specification](docs/CTOK_V1_RELEASE_SPEC.md) for how, for the
file formats, and for data-provenance notes.

## Performance at a glance

![CTOK Tokenizer Benchmark Suite](docs/assets/ctok_benchmark_suite.svg)

Measured on a Ryzen 9 9950X / RTX 4080 across 18 tokenizers (identical Rust harness).
Full tables, setup and caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| | `ctok_16k` | `ctok_32k` | `ctok_64k` | `CALM3-65k` | `LLM-jp-3-100k` | `Qwen3.5-4B` (248k) |
|---|---:|---:|---:|---:|---:|---:|
| CPU encode, 1T / 16T (MiB/s) | 32.7 / 426 | 27.2 / 376 | 24.3 / 309 | 6.0 / 39.8 | 7.7 / 55.1 | 5.0 / 33.5 |
| Single sentence p50 (µs) | 3.7 | 4.0 | 4.8 | 21.6 | 7.6 | 25.1 |
| Load from file (ms) | 0.49 | 1.20 | 2.91 | 89.7 | 185.3 | 356.1 |
| JGLUE JNLI / JSTS avg (external, ch/t · B/t) | 1.77 · 5.24 | 2.04 · 6.02 | **2.35 · 6.92** | 2.05 · 6.06 | 2.13 · 6.28 | 1.78 · 5.25 |
| Google MGSM-JA (external, ch/t · B/t) | 1.68 · 4.68 | 1.89 · 5.28 | **2.08 · 5.82** | 1.87 · 5.22 | 1.94 · 5.43 | 1.64 · 4.59 |
| OPUS-100 JA parallel (external, ch/tok) | 1.59 | 1.82 | **2.02** | 1.97 | 1.96 | 1.76 |
| Rényi Efficiency $E_{2.5}$ (ACL 2023) | **0.580** | **0.566** | **0.550** | 0.429 | 0.430 | 0.392 |
| 1-Digit / UTF-8 1-Tok Integrity | **100% / 100%** | **100% / 100%** | **100% / 100%** | 100% / 58.8% | 29.4% / 44.3% | 100% / 64.9% |
| Rust source (ch/tok) | 1.72 | 1.90 | 2.00 | 2.15 | 2.27 | 2.57 |
| CUDA RTX 4080, ordered E2E incl. PCIe (GB/s, ×4) | 3.90 | 3.83 | 3.69 | — | — | — |
| CUDA RTX 4080, ordered GPU-resident (GB/s, ×4) | 6.90 | 6.53 | 6.01 | — | — | — |

The HF rows use different vocabularies and pipelines (normalizer + regex pre-tokenizer), so speed
ratios mix engine efficiency with tokenizer design. CTOK prioritizes Japanese efficiency, Rényi
efficiency, and structural integrity; English prose and source code produce more tokens than larger
multilingual tokenizers. No GPU-vs-GPU comparison has been run for the current lineup.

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
├── models/ctok_{16k,32k,64k}/       # .ctok + .glyph + NOTICE.md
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
let enc = tok.encode_v2("𠮷野家で🦀");      // ids + <UTF8_VEC> codepoints
assert_eq!(tok.decode_v2(&enc), "𠮷野家で🦀"); // lossless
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

enc = tok.encode_v2("𠮷野家で🦀")                # lossless (preserves <UTF8_VEC> codepoints)
assert tok.decode_v2(enc) == "𠮷野家で🦀"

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
