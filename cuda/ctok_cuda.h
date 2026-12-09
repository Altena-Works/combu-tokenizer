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
 * Encode a batch of UTF-8 lines deterministically in exact line order on GPU.
 * - `line_offs` has length `n_lines + 1` with `line_offs[0] == 0` and `line_offs[n_lines] == utf8_len`.
 * - `out_line_tok_offs` has length `n_lines + 1` (optional, may be NULL).
 * - Returns 0 on success, non-zero on error (e.g. buffer too small -> sets *out_total_toks to required size).
 */
CTOK_CUDA_API int ctok_cuda_encode_batch(
    CtokCudaEngine* engine,
    const uint8_t* utf8,
    uint32_t utf8_len,
    const uint32_t* line_offs,
    uint32_t n_lines,
    uint16_t* out_toks,
    uint32_t out_toks_cap,
    uint32_t* out_line_tok_offs,
    uint32_t* out_total_toks
);

/*
 * Benchmark GPU-resident (Pretok + Warp-BPE) and PCIe E2E throughput on a batch.
 */
CTOK_CUDA_API int ctok_cuda_bench_batch(
    CtokCudaEngine* engine,
    const uint8_t* utf8,
    uint32_t utf8_len,
    const uint32_t* line_offs,
    uint32_t n_lines,
    int iters,
    double* out_gpu_gb_s,
    double* out_pcie_gb_s,
    double* out_mtok_s,
    uint64_t* out_total_toks
);

#ifdef __cplusplus
}
#endif

#endif /* CTOK_CUDA_H */
