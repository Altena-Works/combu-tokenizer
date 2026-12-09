# combu-tokenizer (`CTOK`)

**Zero-Dependency Pure-Rust CPU & CUDA Warp-Register BPE Tokenizer** extracted from the Combu-IME stack as a standalone repository.

![CTOK 64K Overview](docs/assets/ctok_64k_overview.png)

## Overview

`CTOK` is a zero-regex, bit-exact BPE tokenizer architecture designed for both sub-microsecond single-sentence CPU inference (Japanese IME / edge devices) and multi-GB/s CUDA Warp-Register batch tokenization:

- **Zero External Rust Dependencies (`crates/ctok`)**: Pure `std` Rust library supporting all binary format revisions (`ver = 1..=4`):
  - `ver = 1` (`CTOK-JA-v1`): Script-boundary pretokenizer + `<0x00>..<0xFF>` UTF-8 ByteFallback
  - `ver = 2` (`CTOK-JA-v2`): Punctuation-isolated `Combu-SuperBPE` (16k-JIS2)
  - `ver = 3` (`CTOK v1 64K`): Unified bilingual JA (JIS 1–3 + Kanken-1) + EN (OED core) + Code zero-regex FSM (`V = 65,536`)
  - `ver = 4` (`CTOK v2 64K`): Zero-ghost BPE closure + single-vector `<UTF8_VEC>` OOV codepoint encoder + O(1) whole-chunk cache + 32-dim semantic-directional manifold (`KGLY`)
- **Dual-Backend Architecture**: Pure-Rust CPU (`crates/ctok`) and 32-lane CUDA Warp-Register BPE (`cuda/ctok_cuda_bench.cu`, 0 B register spill, 100.000% CPU↔GPU token-ID parity).
- **Bundled 64K Prebuilt Models (`models/`)**: Ready-to-run `ctok_v1_64k` and `ctok_v2_64k` `.ctok` binaries and 32-dim `.glyph` (`KGLY`) directional bases.

## Repository Layout

```text
combu-tokenizer/
├── Cargo.toml                         # Zero-dependency Rust workspace (crates/ctok, crates/ctok-train, crates/ctok-cli)
├── crates/
│   ├── ctok/                          # Pure-Rust std-only inference core (`CombuTok` / `CtokTokenizer`, `CtokDirBasis`)
│   ├── ctok-train/                    # Pure-Rust std-only 64K BPE trainer, KGLY manifold builder, `.ctok` exporter, SVG chart renderer
│   └── ctok-cli/                      # Pure-Rust CLI (`ctok`, `pack_corpus_ctok`, `repack_ctok_v2`, `bench_ctok_v2`)
├── benches/
│   └── fair-bench/                    # Peer-review fair Pure-Rust benchmark vs HuggingFace `tokenizers`
├── cuda/                              # CUDA Warp-Register BPE kernels & GPU-vs-GPU baselines (RAPIDS / BlockBPE)
├── models/
│   ├── ctok_v1_64k/                   # `ctok_v1_64k.ctok` (~1.07 MB) + `ctok_v1_64k.glyph` (~8.39 MB)
│   └── ctok_v2_64k/                   # `ctok_v2_64k.ctok` (~1.08 MB) + `ctok_v2_64k.glyph` (~8.39 MB)
└── docs/
    ├── CTOK_V1_RELEASE_SPEC.md        # Unified 64K release specification
    ├── BENCHMARKS.md                  # Fair CPU & GPU benchmark audit report
    ├── GPU_CUDA_UNIFICATION_PLAN.md   # Full-stack CPU + CUDA GPU architecture plan
    ├── results/                       # Measured benchmark JSON datasets
    └── assets/                        # SVG / PNG architecture & benchmark figures
```

## Quick Start

### 1. Build & Test (Zero External Dependencies)

```sh
cargo test --workspace
cargo build --release --workspace
```

### 2. Inspect, Encode, and Verify Bundled Models

```sh
# Model metadata & KGLY basis check
cargo run --release --bin ctok -- info models/ctok_v2_64k/ctok_v2_64k.ctok models/ctok_v2_64k/ctok_v2_64k.glyph

# Encode mixed Japanese + English + Emoji with lossless roundtrip verification
cargo run --release --bin ctok -- encode models/ctok_v2_64k/ctok_v2_64k.ctok "日本のmeetingで🦀を処理します。"

# Run built-in roundtrip & KGLY integrity verification
cargo run --release --bin ctok -- verify models/ctok_v2_64k/ctok_v2_64k.ctok models/ctok_v2_64k/ctok_v2_64k.glyph
```

### 3. Benchmark `CTOK v1 64K` vs `CTOK v2 64K`

```sh
cargo run --release --bin bench_ctok_v2
```

### 4. Corpus Packing & Peer-Review Fair Benchmark

```sh
# Multi-threaded corpus packing (Pure Rust, zero deps)
cargo run --release --bin pack_corpus_ctok -- --input corpus.jsonl --ctok models/ctok_v2_64k/ctok_v2_64k.ctok --out-dir packed --threads 16 --dedup

# Fair Pure-Rust benchmark vs HuggingFace `tokenizers` (standalone manifest)
cargo build --release --manifest-path benches/fair-bench/Cargo.toml
```

### 5. Export, Train 64K Models, Build `KGLY`, and Render Charts (Zero Python)

```sh
# Export HF tokenizer.json -> .ctok binary
cargo run --release --bin ctok -- export tokenizer.json out.ctok

# Build standalone 32-dim KGLY glyph/radical/Gojuon basis
cargo run --release --bin ctok -- glyph tokenizer.json out.glyph

# Train CTOK v2 64K (0-ghost BPE + <UTF8_VEC> + 4-subspace KGLY)
cargo run --release --bin ctok -- train-v2 --wiki-jsonl corpus.jsonl --out-dir out/ctok_v2_64k

# Re-render the peer-review benchmark SVG dashboard directly in Rust
cargo run --release --bin ctok -- chart docs/results/ctok_fair_results.json docs/assets/ctok_speed_compression_benchmark.svg
```

## Rust Library Usage

```rust
use ctok::{CtokDirBasis, CtokScratch, CtokTokenizer};

let tok = CtokTokenizer::load("models/ctok_v2_64k/ctok_v2_64k.ctok")?;
let dir = CtokDirBasis::load("models/ctok_v2_64k/ctok_v2_64k.glyph")?;

let enc = tok.encode_v2("東京🦀");
assert_eq!(tok.decode_v2(&enc), "東京🦀");
```

## Documentation

- [CTOK v1 Release Specification](docs/CTOK_V1_RELEASE_SPEC.md)
- [Peer-Review Fair Benchmarks (CPU & GPU)](docs/BENCHMARKS.md)
- [GPU / CUDA Unification Plan](docs/GPU_CUDA_UNIFICATION_PLAN.md)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
