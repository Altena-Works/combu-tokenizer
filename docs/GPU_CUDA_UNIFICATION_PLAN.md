# Full-Stack CPU + CUDA GPU Unification Architecture (`CTOK` · `Beyond-GD` · `dashi::v4` · `combu-lattice`)

> **Goal**: Make **every** currently CPU-only stage of the Combu / Mitsuse stack (`CTOK` tokenization, `CTOK v3 64K` BPE training, corpus packing, Shifted-PMI SVD, `.dsv4` batched inference, and lattice search) executable on **CUDA GPU (`cuOx`)** as well as Pure-Rust CPU — while explicitly documenting the real **CPU vs. GPU break-even boundary** (PCIe / launch latency vs. throughput).

---

## 1. Full Workload Matrix: CPU vs. CUDA GPU

| Stage / Workload | Current Implementation | CUDA GPU Architecture (`cuOx`) | Expected GPU Speedup | Honest Break-Even Rule |
|---|---|---|---|---|
| **1. `CTOK` Batch Tokenize & Pack** (`v1/v2/v3 64K`) | CPU Rust (`dashi::tok` + `rayon`, `687 MB/s` 16T) | **Warp-Register BPE (`cuox_ctok_encode`)**: 1 warp = 1 chunk (`≤32` tokens in 32 lane registers!), `__shfl_down_sync` min-rank reduce + L2-resident `merge_table` (`~2 MB` fits in `48–64 MB` GPU L2!) | **`8–20 GB/s`** (`12–30×` vs 16T CPU; **zero PCIe copy** when feeding `cuOx` trainer directly in VRAM!) | **GPU** for `≥ 1 MB` / batch `≥ 512` lines / on-GPU training; **CPU** for single IME keystroke (`1–2 µs` CPU vs `10–15 µs` CUDA launch+PCIe) |
| **2. `CTOK v3 64K` BPE Vocab Training** | CPU Python/Rust (`10–30 min` on multi-GB corpus) | **GPU Pair-Histogram + Parallel In-Place Merge**: radix-sort/atomic `(a<<16)\|b` counting + stream compaction merge kernel | **`15–40×`** (`1–5 GB` corpus → `< 60 s`) | **GPU always wins** for multi-GB 64K BPE training |
| **3. `Beyond-GD` Shifted-PMI Randomized SVD** (`T3-1`) | CPU Rust (`4.47 s` for 100k blocks) | GPU atomic/radix co-occurrence count + `cuBLASLt` Tensor Core HMT Randomized SVD (`Q = M Ω`, `B = Q^T M`) | **`50–100×`** (1M blocks: `~45 s` → `< 0.5 s`) | **GPU** for `≥ 100k` blocks; **CPU** fine for `≤ 32k` blocks (`< 1.5 s`) |
| **4. `BiLoop` Exact Unrolling** (`T3-2`) | CPU Rust (`138 ms` for 150M) | In-place device-to-device `cudaMemcpy` + 1 elementwise `norm_fold` kernel | **`> 100×`** (`< 1 ms`, zero D2H/H2D roundtrip!) | **GPU always wins** mid-training inside `cuOx` |
| **5. `Combu v4` / `Mitsuse-150M` Inference** | CPU Pure-Rust AVX-512 (`dashi::v4`, `1.3 ms` IME / `258–378 tok/s` 150M 1T) | Reuse existing **27 zero-spill `cuOx` forward kernels** + fused `dp4a` `Q4_0`/`Q8_0` GEMV & batched `S_NRM` scoring | **`10–50×`** on batched eval (`DEV500`/`AJIMEE`/cloud server `B=32–512`) & `150M` | **CPU** for single-user local desktop IME (`< 1 ms`, low power); **GPU** for batched eval, teacher distillation, multi-user API |
| **6. `combu-lattice` Viterbi / K-Best** | CPU Pure-Rust (`0.08–0.14 ms/query`) | 1 CUDA block per reading (parallel DP over DAG spans in shared memory, `clt` flat arrays mapped read-only in L2) | **`10–25×`** on offline dataset lattice generation (`100k–1M` sentences) | **CPU** for live single-keystroke IME; **GPU** for bulk Stage-2 dataset generation |

---

## 2. Deep Dive: Why `CTOK` Is Uniquely Ideal for CUDA GPU Tokenization

Standard LLM tokenizers (`HuggingFace tokenizers`, `tiktoken`) are notoriously hostile to GPUs because of:
1. Backtracking PCRE / `fancy-regex` pretokenizers (divergent branches, unbounded state),
2. Variable-length string hash tables (`HashMap<String, u32>`) requiring dynamic heap allocations per token,
3. Unbounded chunk lengths causing severe warp divergence.

**`CTOK` (`v1 / v2 / v3 64K`) eliminates all three bottlenecks by construction**:
- **Zero Regex**: `pretokenize_v3_next` is a pure byte-level FSM with no backtracking and `O(1)` local state (`at_line_start` resets deterministically on every `'\n'`).
- **Strict Chunk Bound (`≤ 32` chars)**: Every `CTOK v3` chunk fits inside **1 single CUDA warp (32 lanes = 1 token per thread register!)** — **ZERO shared memory spills, ZERO global scratch buffers!**
- **Flat `u64` Merge Table in GPU L2**: For `CTOK v3 64K` (`n_merges ≈ 56,000`), a 4× load-factor open-addressed table is `262,144 × 8 B = 2.0 MB` — fitting **24×–32× over** inside the `48–64 MB` L2 cache of RTX 4080 / RTX 5070 Ti!

### Exact 3-Stage `cuox_ctok_encode` CUDA Pipeline

```text
Host Pinned UTF-8 Buffer (e.g. 64 MB, double-buffered across 2 CUDA streams)
  │  Async H2D (~2.5 ms @ PCIe 4.0 x16) — or 0 ms if already on GPU!
  ▼
[Kernel 1] cuox_ctok_pretok_lines (1 thread / line or 4 KB newline-aligned tile)
  - Runs exact `pretokenize_v3_next` FSM (identical C/CUDA logic to `dashi::tok`)
  - Emits compact `ChunkDesc { uint32_t byte_off; uint16_t byte_len; uint16_t line_id; }`
  ▼
[Kernel 2] cuox_ctok_bpe_warp (1 CUDA warp [32 lanes] = 1 ChunkDesc!)
  - Lane `lane = threadIdx.x & 31` loads its initial `u16 tok` via:
      * `__constant__ uint16_t c_ascii_to_tok[128]` (1-cycle broadcast!)
      * L2 flat open-addressed `g_char_to_tok` (for UTF-8 non-ASCII / JIS 1-3 kanji)
      * `__constant__ uint16_t c_byte_to_tok[256]` (100% lossless byte fallback)
  - Loop while `chunk_len >= 2`:
      1. `uint16_t next_tok = __shfl_down_sync(0xFFFFFFFF, tok, 1);`
      2. Each active lane `0..chunk_len-2` probes L2 `g_merge_table` (1-2 probes avg) -> `(rank, ab)`
      3. 5-step warp-shuffle min-reduce finds `(best_rank, best_pair)` across all 32 lanes in ~15 cycles!
      4. If `best_rank == 0xFFFF`, break.
      5. Non-overlapping left-to-right merge via `__ballot_sync` + `__popc` prefix-compaction in registers!
  - Writes final merged `u16` tokens + per-chunk count.
  ▼
[Kernel 3] cuox_ctok_pack_blocks (Parallel prefix-sum -> 256-tok training blocks)
  - Directly outputs `packed_tokens.u16`, `packed_resets.u8`, `packed_weights.u8` in VRAM!
  - Feeds `CudaMitsuseGraphTrainer` with ZERO CPU-GPU dataloader roundtrip!
```

### Parity & Safety Guarantee
- **Bit-Exact Parity Test Gate**: A dedicated `cuox-kernels` test will run `cuox_ctok_encode` vs CPU `dashi::tok::CombuTok::encode` on 100,000 JA Wikipedia + English + Rust/Python lines + adversarial Unicode and enforce **`100.000%` (`0` diff) bit-for-bit token-ID identity** before shipping!

---

## 3. Concrete Implementation Roadmap (`cuOx` + `combu-dev`)

1. **Phase A — `cuox_ctok_encode` (`crates/cuox-kernels/src/ctok.cu`)**:
   - Port `pretokenize_v3_next` + `v1`/`v2` pretokenizers and the 32-lane warp-register BPE kernel.
   - Add `pack_corpus_ctok --gpu` CLI mode (supports both CPU `rayon` and CUDA GPU transparently!).
   - Benchmark 1M-line (`140 MB`) & 10M-line (`1.4 GB`) throughput on RTX 4080 / RTX 5070 Ti vs 16T CPU (`ctok-fair-bench`).
2. **Phase B — GPU `CTOK v3 64K` BPE Trainer (`cuox_bpe_train`)**:
   - GPU radix/atomic pair-counter + parallel merge updater to train `CTOK v3 (64K)` (JIS 1–3 + Kanken-1 + OED core) in under 1 minute on multi-GB corpora.
3. **Phase C — GPU `Beyond-GD` + Batched `dashi::v4` Inference**:
   - Add `cuox_pmi_svd` (GPU Shifted-PMI Randomized SVD) and `cuox_v4_eval` (batched GPU `.dsv4` evaluation & teacher distillation) + GPU `combu-lattice` bulk Viterbi generator.
