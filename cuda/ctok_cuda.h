#ifndef CTOK_CUDA_H
#define CTOK_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(CTOK_CUDA_EXPORTS)
    #define CTOK_CUDA_API __declspec(dllexport)
  #elif defined(CTOK_CUDA_STATIC) || defined(CTOK_CUDA_MAIN)
    #define CTOK_CUDA_API
  #else
    #define CTOK_CUDA_API __declspec(dllimport)
  #endif
#else
  #define CTOK_CUDA_API __attribute__((visibility("default")))
#endif

typedef struct CtokCudaEngine CtokCudaEngine;

CTOK_CUDA_API int ctok_cuda_device_count(void);
CTOK_CUDA_API int ctok_cuda_device_info(int device_id, char* buf, size_t buf_len);

CTOK_CUDA_API CtokCudaEngine* ctok_cuda_create(const char* ctok_path, int device_id);
CTOK_CUDA_API void ctok_cuda_destroy(CtokCudaEngine* engine);
CTOK_CUDA_API uint32_t ctok_cuda_version(const CtokCudaEngine* engine);
CTOK_CUDA_API uint32_t ctok_cuda_vocab_size(const CtokCudaEngine* engine);

/*
 * Encode a batch of UTF-8 lines deterministically in exact line order on GPU (IDs-only mode,
 * bit-exact with CPU `CombuTok::encode` — does not bit-pack digit runs or Hangul into `<UTF8_VEC>`).
 * - `line_offs` has length `n_lines + 1` with `line_offs[0] == 0` and `line_offs[n_lines] == utf8_len`.
 * - `out_line_tok_offs` has length `n_lines + 1` (optional, may be NULL).
 * - Returns 0 on success, 1 if `out_toks_cap < *out_total_toks`, negative on error.
 */
CTOK_CUDA_API int ctok_cuda_encode_batch(
    CtokCudaEngine* engine,
    const uint8_t* utf8,
    uint32_t utf8_len,
    const uint32_t* line_offs,
    uint32_t n_lines,
    uint32_t* out_toks,
    uint32_t out_toks_cap,
    uint32_t* out_line_tok_offs,
    uint32_t* out_total_toks
);

/*
 * Lossless `ver >= 4` GPU batch encoding (bit-exact with CPU `CombuTok::encode_v2`):
 * computes and compacts BOTH `out_toks` and the `<UTF8_VEC>` side-channel `out_cps`
 * (OOV codepoints, bit-packed digit runs, bit-packed Hangul) directly on GPU with zero CPU re-encode.
 * - `out_line_tok_offs` and `out_line_cp_offs` each have length `n_lines + 1` (optional, may be NULL).
 * - Returns 0 on success, 1 if either output buffer is too small (sets `*out_total_toks` and
 *   `*out_total_cps` to required sizes), negative on error.
 */
CTOK_CUDA_API int ctok_cuda_encode_batch_v2(
    CtokCudaEngine* engine,
    const uint8_t* utf8,
    uint32_t utf8_len,
    const uint32_t* line_offs,
    uint32_t n_lines,
    uint32_t* out_toks,
    uint32_t out_toks_cap,
    uint32_t* out_line_tok_offs,
    uint32_t* out_total_toks,
    uint32_t* out_cps,
    uint32_t out_cps_cap,
    uint32_t* out_line_cp_offs,
    uint32_t* out_total_cps
);

/*
 * Benchmark statistics. All throughputs use decimal units (1 GB = 1e9 UTF-8 input bytes).
 * - ordered_gpu_resident_*: text already in VRAM; full ordered pipeline (pretok in line
 *   order, Warp-BPE, compaction to a dense token array + per-line offsets) with the dense
 *   result left in VRAM. Includes two 4-byte scalar readbacks needed to size launches.
 * - ordered_e2e_*: the same pipeline plus pinned-memory H2D of text + line offsets and
 *   D2H of ALL dense tokens + per-line token offsets. This is what ctok_cuda_encode_batch
 *   does (minus device allocation and pageable->pinned staging, which are excluded).
 * - unordered_kernel_gb_s: kernel-only reference (atomicAdd chunk placement, padded output,
 *   no compaction, no transfers). Its output is NOT an ordered token stream.
 */
typedef struct CtokCudaBenchStats {
    double ordered_gpu_resident_gb_s;
    double ordered_gpu_resident_mtok_s;
    double ordered_e2e_gb_s;
    double ordered_e2e_mtok_s;
    double unordered_kernel_gb_s;
    uint64_t total_toks;
    uint32_t iters;
} CtokCudaBenchStats;

/*
 * Benchmark a batch (`iters` timed iterations per mode after 3 warmups).
 * If `out_e2e_toks` is non-NULL and `out_e2e_toks_cap >= total_toks`, the dense tokens
 * produced by the last timed E2E iteration are copied there so callers can verify them.
 */
CTOK_CUDA_API int ctok_cuda_bench_batch(
    CtokCudaEngine* engine,
    const uint8_t* utf8,
    uint32_t utf8_len,
    const uint32_t* line_offs,
    uint32_t n_lines,
    int iters,
    CtokCudaBenchStats* out_stats,
    uint32_t* out_e2e_toks,
    uint32_t out_e2e_toks_cap
);

#ifdef __cplusplus
}
#endif

#endif /* CTOK_CUDA_H */
