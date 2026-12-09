# `CTOK (v1)` Release Specification — Unified 64K Bilingual (JA + EN + Code) CPU + CUDA Tokenizer

> **Release Policy**: Intermediate internal prototypes (`12k`, `16k-JIS2`) are **NOT released publicly**.  
> **`CTOK (v1)` is declared complete and releasable ONLY when all 4 pillars below are implemented and verified end-to-end**:
> 1. **Single Unified `64K` (`V = 65,536`) Bilingual Vocabulary** (JIS Level 1–3 + Kanken Grade-1 compounds + OED core English + Code)
> 2. **Zero-Regex Branchless FSM Pretokenizer** (`O(N)` worst-case, 100% lossless UTF-8 ByteFallback)
> 3. **Dual-Backend Bit-Exact Execution**: Pure-Rust CPU (`dashi::tok`) **AND** CUDA GPU Warp-Register BPE (`cuox_ctok_encode`, 100.000% `0`-diff parity)
> 4. **Peer-Review Fair Benchmarks** (Pure-Rust CPU vs `tokenizers` / `tiktoken-rs`, CUDA GPU vs CPU & `cuOx` zero-copy training, honest multi-domain compression across JA / EN / Code / Mixed)

---

## 1. Exact `64K` (`V = 65,536`) Vocabulary Blueprint

`dashi::tok` packs every BPE merge `(a: u16, b: u16, rank: u16, ab: u16)` into one 64-bit slot (`u64::MAX` empty sentinel). Because `n_merges < 65,535`, **`V = 65,536` (`IDs 0..=65,535`)** is the exact theoretical maximum of the 64-bit flat table with zero struct bloat and zero sentinel collision (verified by `test_ctok_v3_exact_64k_capacity_no_u16_sentinel_collision`).

| ID Budget | Category | Coverage Requirement |
|---:|---|---|
| `4` | Special Tokens | `<pad>`, `<bos>`, `<rev_bos>`, `<eos>` (`0..4`) |
| `256` | Raw UTF-8 Byte Fallback | `<0x00> .. <0xFF>` — 100.00% lossless roundtrip, zero `<unk>`, zero Unicode normalization |
| `~460` | ASCII + Kana + Symbols + Code Primitives | Printable ASCII (`95`), Hiragana/Katakana (`~180`), JP/EN punct (`~140`), dedicated indents (`2/4/6/8/12/16` spaces, `\t`, `\r\n`, `\n\n`), multi-char code operators (`== != <= >= -> => :: && || += // /* */ ...`) |
| **`~8,400`** | **JIS Level 1–3 Complete Kanji + Variants** | **100% 1-token**: JIS X 0208 Level 1 (`2,965`) + Level 2 (`3,390`) + **JIS X 0213 Level 3 (`1,259`)** = `7,614` JIS 1–3 kanji + Mozc/Kanken/CJK Compatibility Variants (`~787` non-overlapping) |
| **`~25,400`** | **Japanese Subwords + Kanken Grade-1 (`漢検1級相当`) Compounds** | `~19,400` `Combu-SuperBPE` JA subwords (Kanji+Okurigana, IME everyday/news/web) + **`~6,000` Kanken Pre-1st / 1st-Grade compounds & yojijukugo** (1-token resolution) |
| **`~31,000`** | **Oxford English Dictionary (OED) Core + Tech/Code** | Core OED English vocabulary (Oxford 3000/5000 + top ~22k–25k OED headwords & inflections in `' ' + word` & bare forms, sourced cleanly from open-license lexical lists for Apache-2.0) + programming/technical terms |
| **`65,536`** | **Total (`CTOK v1` Release Binary)** | `.ctok` `~0.9 MB` (`< 1 MB`), Cold Load `~1.0–1.5 ms`, `dashi::v4` `S_NRM` latency overhead **`+0.00 ms`** ($O(1)$ in $V$) |

---

## 2. Unified Zero-Regex Pretokenizer (`dashi::tok` CPU + `cuox_ctok` CUDA Identical FSM)

1. **Line-Start Indentation Preservation**: Contiguous `[ ]{1,16}` or `[\t]{1,8}` at line start stay standalone (`"    def"` → `["    ", "def"]`).
2. **Newline Isolation**: `"\r\n"` or `"\n"{1,4}` reset `at_line_start = true` (also serves as independent GPU parallel split boundary!).
3. **ASCII-Preceded English Contractions**: `'s | 't | 'm | 'd | 're | 've | 'll` only when preceded by ASCII alpha (Rust lifetimes `'a`, `'static` stay intact).
4. **Conflict-Free Conditional Leading-Space English Attachment**: `' ' + [A-Za-z]+` attaches ONLY before ASCII letters — **0% space duplication on all 8,400 Kanji**.
5. **IME-Stable Single-Digit `\d`**: ASCII `'0'..='9'` and Fullwidth `'０'..='９'` stay 1 digit per chunk.
6. **Multi-Char Code Operator Fast-Path**: `== != <= >= -> => :: && || += -= *= /= // /* */ ** << >> ... ..= ?? ?.`
7. **Strict Chunk Bound (`≤ 32` chars)**: Guarantees $O(N)$ CPU worst-case **AND** 1-warp (32-lane) zero-spill register residency on CUDA GPUs!

---

## 3. Dual-Backend Architecture: Pure-Rust CPU + CUDA GPU (`cuOx`)

| Backend | Target Use Case | Core Implementation | Performance Target |
|---|---|---|---|
| **Pure-Rust CPU** (`dashi::tok`) | Real-time single-keystroke IME (Sweet IME / Meltype), edge CPU inference, zero-GPU environments | Zero-dep Rust, L1 `ascii_to_tok: [u16; 128]`, zero-alloc `CtokScratch`, `u64` flat merge table | `~1–2 µs p50` single sentence · `650–1,400 MB/s` (16T) · `~1.0–1.5 ms` cold load |
| **CUDA GPU** (`cuox_ctok_encode` + `cuox_bpe_train`) | Bulk corpus packing (`100M–100B` tok), on-GPU zero-copy `cuOx` training, 64K BPE training, cloud batch servers | 32-lane **Warp-Register BPE** (`__shfl_down_sync` min-rank + `__ballot_sync` compaction) + **`2.0 MB` L2-resident `merge_table`** + `__constant__` ASCII/byte LUTs | **`8–20 GB/s`** batch throughput (`12–30×` vs 16T CPU) · **0-copy** on-GPU training |

---

## 4. `CTOK (v1)` Definition of Done (Hard Release Gates)

- [x] `dashi::tok` zero-regex unified bilingual FSM (`pretokenize_v3`) + L1 `ascii_to_tok` + exact `65,536` `u16` capacity unit-tested (**22/22 PASS**).
- [x] **GPU-vs-GPU Peer-Review Baseline Measurement on RTX 5070 Ti (`sm_120`, 70 SMs, 48 MB L2)** ([`cuda/ctok_cuda_bench.cu`](../cuda/ctok_cuda_bench.cu), [`cuda/bench_blockbpe_gpu.cu`](../cuda/bench_blockbpe_gpu.cu), [`cuda/bench_rapids_nvtext.py`](../cuda/bench_rapids_nvtext.py)):
  - **CTOK-CUDA (`0 B stack / 0 B spill`, `40 regs` BPE / `19 regs` pretok, `100.000%` `0`-diff CPU↔GPU parity)**:
    - `12k (ver=1)`: JA 400k **`6.78 GB/s` (`1.48B tok/s`)** GPU-resident / **`4.28 GB/s`** PCIe E2E
    - `16k-JIS2 (ver=2)`: JA 400k **`4.69 GB/s` (`974M tok/s`)** GPU-resident / **`3.66 GB/s`** PCIe E2E · EN 14MB **`2.14 GB/s` (`1.57B tok/s`)** GPU-resident / **`1.60 GB/s`** PCIe E2E
  - **NVIDIA RAPIDS 26.10 `nvtext::wordpiece_tokenize` (GPU WordPiece ceiling, `16k`)**: JA 100k `1.40 GB/s` · JA 400k **`1.92 GB/s`** · EN 14MB **`1.75 GB/s`** → **`CTOK-CUDA` full exact BPE beats NVIDIA GPU WordPiece by `2.44×` (JA) / `1.22×` (EN)!**
  - **ICML 2025 `BlockBPE` (`gputok_blockbpe_optimized`, no-pretok block BPE, `GPT-2 50k`)**: JA 100k `1.40 GB/s` (`c=128`) / `0.45 GB/s` (`c=512`) · EN 14MB `0.97 GB/s` (`c=128`) / `0.33 GB/s` (`c=512`) / `0.06 GB/s` (`c=2048`) → **`CTOK-CUDA` is `3.4×–10.5×` faster (JA) & `2.2×–6.5×` faster (EN) while preserving exact pretokenization!**
  - **NVIDIA RAPIDS 26.10 `nvtext::byte_pair_encoding` (Official NVIDIA GPU BPE)**: Same-Vocab `16k-JIS2` JA 100k `0.24 GB/s` (`0.18 GB/s` E2E) · JA 400k **`0.25 GB/s`** (`0.19 GB/s` E2E) · `GPT-2 50k` EN 14MB **`0.13 GB/s`** (`0.11 GB/s` E2E) → **`CTOK-CUDA` is `18.8×` faster GPU-resident & `19.5×` faster E2E on the exact same `16k-JIS2` vocab & GPU!**
- [ ] **Vocabulary Build (`64K`)**: Compile JIS 1–3 (`7,614` kanji) + variants + Kanken-1 compounds + OED core wordlists & train `CTOK (v1) 64K` (using GPU `cuox_bpe_train`).
- [ ] **CUDA Engine (`cuox_ctok_encode` Production Integration)**: Port `pretokenize_v3` + 32-lane warp-register BPE into `crates/cuox-kernels` (`pack_corpus_ctok --gpu` & zero-copy `cuOx` trainer stream).
- [ ] **Bit-Exact Parity Gate**: `100.000%` (`0` diff) token-ID identity between **CPU `dashi::tok`** and **CUDA `cuox_ctok_encode`** across 100k JA + EN + Code + Mixed lines + adversarial Unicode, plus **100.00% lossless roundtrip** and **100.00% 1-token JIS 1–3** coverage.
- [ ] **Peer-Review Fair Benchmark Suite (CPU-vs-CPU & GPU-vs-GPU)**:
  - **CPU vs CPU (Same Rust Binary)**: `CTOK (v1) 64K CPU` vs `HF tokenizers v0.21` (`Qwen3.5`, `Llama-3`, `kototok`) & `tiktoken-rs` (`o200k`, `cl100k`) across `1T / 4T / 16T`, single-sentence `p50/p99`, cold load, and multi-domain compression (JA Wiki, JA IME, Kanken-1, EN Prose, Rust/Python Code, Mixed JA+EN).
  - **GPU vs GPU (Same CUDA GPU — Zero Unfair CPU-Only Claims)**:
    1. **`NVIDIA RAPIDS cuDF / nvtext::byte_pair_encoding`** (Official NVIDIA CUDA BPE baseline; tested on identical GPU via WSL2/Linux `libcudf` on matched text columns)
    2. **`BlockBPE` / `gpu-tokenizer` (`gputok_blockbpe`, ICML 2025 ES-FoMo SOTA GPU BPE)** (Academic GPU BPE baseline; directly compares throughput **AND** exact CPU↔GPU parity since `BlockBPE` drops pretokenization while `CTOK` preserves `100.000%` exact bilingual pretokenization!)
    3. **`NVIDIA nvtext::subword_tokenize`** (GPU WordPiece throughput ceiling reference)
    - All GPU benchmarks report **both** **GPU-resident (`Compute Only`)** AND **Full PCIe (`H2D + Compute + D2H`)** throughput honestly!
