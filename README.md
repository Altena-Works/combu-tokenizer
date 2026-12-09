# combu-tokenizer (`CTOK`)

**Zero-Dependency Pure-Rust CPU & CUDA Warp-Register BPE Tokenizer** in 3 unified vocabulary sizes: **`16k`**, **`32k`**, and **`64k`**.

![CTOK 64K Overview](docs/assets/ctok_64k_overview.png)

## Vocabulary Lineup (`ver = 4`)

All 3 bundled models share the unified `CTOK ver = 4` architecture (0-Ghost BPE closure, single-vector `<UTF8_VEC>` lossless OOV encoder, O(1) whole-chunk cache, and 32-dim 4-subspace `KGLY` semantic-directional manifold):

| Size | Vocab ($V$) | `.ctok` Size | `.glyph` (`KGLY`) | Kanji / Bilingual Scope | Model Path |
|---|---:|---:|---:|---|---|
| **`16k`** | `16,384` | `~206 KB` | `2.0 MB` (`16,384×32`) | JIS 1–2 (`100%`) + Variants + JA SuperBPE + Core EN | `models/ctok_16k/` |
| **`32k`** | `32,768` | `~481 KB` | `4.0 MB` (`32,768×32`) | JIS 1–3 (`100%`) + Variants + JA SuperBPE + Kanken-1 + Core EN | `models/ctok_32k/` |
| **`64k`** | `65,536` | `~1.05 MB` | `8.0 MB` (`65,536×32`) | JIS 1–3 (`100%`) + Variants + Full JA SuperBPE + Kanken-1 + OED EN + Code | `models/ctok_64k/` |

## Repository Layout

```text
combu-tokenizer/
├── Cargo.toml                         # Zero-dependency Rust workspace
├── crates/
│   ├── ctok/                          # Pure-Rust std-only CPU inference core (`CombuTok` / `CtokTokenizer`, `CtokDirBasis`)
│   ├── ctok-cuda/                     # Pure-Rust zero-dep runtime FFI bridge to `ctok_cuda.dll` / `libctok_cuda.so`
│   ├── ctok-train/                    # Pure-Rust std-only 16k/32k/64k BPE trainer, KGLY builder, `.ctok` exporter, SVG renderer
│   └── ctok-cli/                      # Pure-Rust CLI (`ctok`, `pack_corpus_ctok`, `bench_ctok`)
├── cuda/
│   ├── ctok_cuda.h                    # C ABI header for CTOK-CUDA engine
│   ├── ctok_cuda.cu                   # Warp-Register BPE GPU engine (`ver=1..4`, 0 B spill) + CLI benchmark
│   ├── build_cuda.ps1                 # One-command Windows `nvcc` builder (`target/cuda/ctok_cuda.dll` & `ctok_cuda_bench.exe`)
│   ├── bench_blockbpe_gpu.cu          # ICML 2025 BlockBPE GPU baseline
│   ├── bench_rapids_nvtext.py         # NVIDIA RAPIDS cuDF GPU baseline
│   └── ctok_gpu_bench_results.json
├── benches/
│   └── fair-bench/                    # Peer-review fair Pure-Rust benchmark vs HuggingFace `tokenizers`
├── models/
│   ├── ctok_16k/                      # `ctok_16k.ctok` + `ctok_16k.glyph`
│   ├── ctok_32k/                      # `ctok_32k.ctok` + `ctok_32k.glyph`
│   └── ctok_64k/                      # `ctok_64k.ctok` + `ctok_64k.glyph`
└── docs/
    ├── CTOK_V1_RELEASE_SPEC.md
    ├── BENCHMARKS.md
    ├── GPU_CUDA_UNIFICATION_PLAN.md
    ├── results/
    └── assets/
```

## Quick Start

### 1. Pure-Rust CPU Build & Test (Zero External Dependencies)

```sh
cargo test --workspace
cargo build --release --workspace
```

### 2. CUDA GPU Build & Bit-Exact Verification (`16k / 32k / 64k`)

```powershell
# Build target/cuda/ctok_cuda.dll and target/cuda/ctok_cuda_bench.exe
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1

# Inspect CUDA devices
cargo run --release --bin ctok -- gpu-info

# Verify 100.000% (0 diff) bit-exact CPU vs CUDA parity on all 3 sizes
cargo run --release --bin ctok -- verify-gpu models/ctok_16k/ctok_16k.ctok
cargo run --release --bin ctok -- verify-gpu models/ctok_32k/ctok_32k.ctok
cargo run --release --bin ctok -- verify-gpu models/ctok_64k/ctok_64k.ctok

# Encode directly on GPU or benchmark CPU+GPU lineup
cargo run --release --bin ctok -- encode models/ctok_64k/ctok_64k.ctok --gpu "日本のmeetingで🦀を処理します。"
cargo run --release --bin bench_ctok
```

### 3. Train, Export, Pack, and Render Charts (Zero Python)

```sh
# Train any lineup size (16k | 32k | 64k) in Pure Rust
cargo run --release --bin ctok -- train --size 32k --wiki-jsonl corpus.jsonl --out-dir models/ctok_32k

# Export HF tokenizer.json -> .ctok binary
cargo run --release --bin ctok -- export tokenizer.json out.ctok

# Multi-threaded corpus packing
cargo run --release --bin pack_corpus_ctok -- --input corpus.jsonl --ctok models/ctok_64k/ctok_64k.ctok --out-dir packed --threads 16 --dedup

# Re-render the peer-review benchmark SVG dashboard in Rust
cargo run --release --bin ctok -- chart docs/results/ctok_fair_results.json docs/assets/ctok_speed_compression_benchmark.svg
```

## Documentation

- [CTOK v1 Release Specification](docs/CTOK_V1_RELEASE_SPEC.md)
- [Peer-Review Fair Benchmarks (CPU & GPU)](docs/BENCHMARKS.md)
- [GPU / CUDA Unification Plan](docs/GPU_CUDA_UNIFICATION_PLAN.md)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
