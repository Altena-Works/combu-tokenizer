# combu-tokenizer (`CTOK`)

A Japanese-first BPE tokenizer with a dependency-free (`std`-only) Rust implementation and a
bit-identical CUDA implementation, shipped in three vocabulary sizes: **16k**, **32k**, **64k**.

- Zero-regex finite-state pretokenizer; every chunk is at most 32 characters.
- Lossless without byte fallback: out-of-vocabulary codepoints become a single `<UTF8_VEC>`
  token whose codepoint travels alongside the IDs (`encode_v2` / `decode_v2`).
- Single-token coverage of JIS level 1–2 kanji (16k) or level 1–3 kanji (32k, 64k).
- Optional 32-dimensional per-token direction basis (`.glyph`, format `KGLY`).

## Models (`ver = 4`)

| Model | Vocab | Merges | `.ctok` | `.glyph` | Single-token kanji coverage |
|---|---:|---:|---:|---:|---|
| `models/ctok_16k/` | 16,384 | 9,325 | 205 KiB | 2.0 MiB | JIS 1–2 (6,355 / 6,355) |
| `models/ctok_32k/` | 32,768 | 24,556 | 483 KiB | 4.0 MiB | JIS 1–3 (7,615 / 7,615) |
| `models/ctok_64k/` | 65,536 | 57,324 | 1.04 MiB | 8.0 MiB | JIS 1–3 (7,615 / 7,615) |

Vocabularies were built from Japanese Wikipedia, Mozc dictionary data and the vocabulary of a
Qwen tokenizer; see [the release specification](docs/CTOK_V1_RELEASE_SPEC.md) for how, for the
file formats, and for data-provenance notes.

## Performance at a glance

Measured on a Ryzen 9 9950X / RTX 4080, Japanese Wikipedia (in-domain) and held-out general Japanese.
Full tables, setup and caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| | `ctok_16k` | `ctok_32k` | `ctok_64k` | Qwen3.5-4B (HF `tokenizers`, Rust) |
|---|---:|---:|---:|---:|
| CPU encode, 1 thread (MiB/s) | 92.8 | 86.9 | 82.2 | 5.2 |
| CPU encode, 16 threads (MiB/s) | 805 | 801 | 846 | 31.8 |
| Single sentence p50 (µs) | 1.6 | 1.6 | 1.8 | 26.4 |
| Load from file (ms) | 0.40 | 1.09 | 2.67 | 351 |
| JA Wikipedia chars/token (in-domain) | 1.57 | 1.73 | 1.85 | 1.61 |
| JA General chars/token (held-out) | 1.51 | 1.67 | 1.77 | 1.63 |
| English prose chars/token | 3.13 | 3.67 | 4.13 | 4.50 |
| Rust source chars/token | 1.84 | 2.05 | 2.18 | 2.57 |
| CUDA RTX 4080, ordered E2E incl. PCIe (GB/s, ×4) | 3.92 | 3.83 | 3.88 | — |
| CUDA RTX 4080, ordered GPU-resident (GB/s, ×4) | 7.10 | 6.83 | 6.70 | — |

The Qwen column uses a different vocabulary and pipeline (normalizer + regex pre-tokenizer), so
speed ratios mix engine efficiency with tokenizer design. CTOK compresses English and source code
worse than Qwen. No GPU-vs-GPU comparison has been run for these models.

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
├── models/ctok_{16k,32k,64k}/       # .ctok + .glyph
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

Use `encode_v2` / `decode_v2` with `ver = 4` models. The IDs-only `encode` drops the codepoint of
every `<UTF8_VEC>` token.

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
