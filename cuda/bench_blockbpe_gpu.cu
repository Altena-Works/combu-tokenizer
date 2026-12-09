// GPU baseline: a RE-IMPLEMENTATION of the BlockBPE kernel structure (Algorithm 1 of the
// ICML 2025 ES-FoMo workshop paper; modelled on `gputok_blockbpe_optimized.cu` from
// github.com/venugopalkadamba/gpu-tokenizer). It is NOT the authors' code. Read the caveats
// before quoting any number produced by this file:
//   * Same flat u64 merge hash table as CTOK-CUDA (isolates the merge-loop algorithm, but is not
//     the original data structure).
//   * No pretokenization: the input is cut into fixed-size BYTE chunks (`chunk`), so merges never
//     cross chunk boundaries and the output differs from real GPT-2 tokenization.
//   * Byte -> initial-token mapping is done on the host and the H2D upload is excluded; only the
//     merge kernel is timed (GPU-resident). CTOK-CUDA timings include UTF-8 decoding,
//     pretokenization and initial lookup on the GPU.
//   * Vocabulary is GPT-2 (50k merges, byte-level), not a CTOK vocabulary.
//   * One merge (single best position) per pass, as in the BlockBPE paper.
//
// Build: nvcc -O3 -std=c++17 -arch=native -o target/cuda/bench_blockbpe_gpu cuda/bench_blockbpe_gpu.cu
//        (on Windows add: -Xcompiler "/utf-8,/Zc:preprocessor")
// Usage: bench_blockbpe_gpu <gpt2_merges.txt> <ja_lines.txt> <en_text.txt> [en_repeat=20] [device=0]

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <unordered_map>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

struct MergeTableHost {
    std::vector<uint64_t> table;
    uint32_t mask = 0;
    uint32_t shift = 0;
    uint32_t vocab_size = 0;
    uint16_t byte_to_tok[256];
};

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 64;
    while (p < v) p <<= 1;
    return p;
}

// Load GPT-2 merges.txt (standard BlockBPE benchmark vocabulary, ~50,000 merges)
static MergeTableHost load_gpt2_merges(const std::string& merges_path) {
    std::vector<int> bs, cs;
    auto push_r = [&](int s, int e) { for (int c = s; c <= e; ++c) { bs.push_back(c); cs.push_back(c); } };
    push_r('!', '~'); push_r(0xA1, 0xAC); push_r(0xAE, 0xFF);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
    }
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string o;
        if (cp <= 0x7F) o.push_back((char)cp);
        else if (cp <= 0x7FF) { o.push_back((char)(0xC0 | (cp >> 6))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else { o.push_back((char)(0xE0 | (cp >> 12))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        return o;
    };
    MergeTableHost m;
    std::unordered_map<std::string, uint16_t> tok2id;
    uint16_t next_id = 0;
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string sym = cp_to_utf8(cs[i]);
        tok2id[sym] = next_id;
        m.byte_to_tok[bs[i]] = next_id;
        next_id++;
    }
    std::ifstream f(merges_path);
    if (!f) { fprintf(stderr, "Failed to open %s\n", merges_path.c_str()); exit(1); }
    struct MRec { uint16_t a, b, ab; uint32_t rank; };
    std::vector<MRec> merges;
    std::string line;
    uint32_t rank = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string sa = line.substr(0, sp), sb = line.substr(sp + 1);
        auto ia = tok2id.find(sa), ib = tok2id.find(sb);
        if (ia == tok2id.end() || ib == tok2id.end()) continue;
        std::string sab = sa + sb;
        uint16_t ab_id;
        auto iab = tok2id.find(sab);
        if (iab == tok2id.end()) { ab_id = next_id++; tok2id[sab] = ab_id; }
        else ab_id = iab->second;
        merges.push_back({ia->second, ib->second, ab_id, rank++});
    }
    m.vocab_size = next_id;
    uint32_t cap = next_pow2((uint32_t)merges.size() * 4 + 64);
    m.mask = cap - 1;
    uint32_t tz = 0; { uint32_t t = cap; while ((t & 1u) == 0) { tz++; t >>= 1; } }
    m.shift = 32 - tz;
    m.table.assign(cap, UINT64_MAX);
    for (auto& r : merges) {
        uint32_t key = ((uint32_t)r.a << 16) | (uint32_t)r.b;
        uint32_t idx = (key * 0x9E3779B1u >> m.shift) & m.mask;
        while (true) {
            uint64_t cur = m.table[idx];
            if (cur == UINT64_MAX) {
                m.table[idx] = (uint64_t)key | ((uint64_t)r.rank << 32) | ((uint64_t)r.ab << 48);
                break;
            }
            if ((uint32_t)cur == key) break;
            idx = (idx + 1) & m.mask;
        }
    }
    return m;
}

__device__ static inline uint32_t lookup_merge_dev(
    uint16_t a, uint16_t b, const uint64_t* __restrict__ tbl, uint32_t mask, uint32_t shift
) {
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    uint32_t idx = (key * 0x9E3779B1u >> shift) & mask;
    while (true) {
        uint64_t e = tbl[idx];
        if (e == UINT64_MAX) return 0xFFFFu;
        if ((uint32_t)e == key) return (uint32_t)(e >> 32);
        idx = (idx + 1) & mask;
    }
}

// BlockBPE Algorithm 1 structure (1 thread block per chunk, block-wide argmin, double-buffered
// shared-memory compaction), re-implemented for this comparison.
__global__ void blockbpe_optimized_kernel(
    const uint16_t* __restrict__ d_in,
    const uint32_t* __restrict__ d_offs,
    const uint32_t* __restrict__ d_lens,
    uint32_t num_seqs,
    const uint64_t* __restrict__ merge_tbl, uint32_t merge_mask, uint32_t merge_shift,
    uint16_t* __restrict__ d_out,
    uint32_t* __restrict__ d_out_lens,
    uint32_t max_chunk
) {
    extern __shared__ uint16_t smem[];
    uint32_t seq_id = blockIdx.x;
    if (seq_id >= num_seqs) return;

    uint32_t tid = threadIdx.x;
    uint32_t offset = d_offs[seq_id];
    uint32_t len = d_lens[seq_id];
    uint16_t* buf_in = smem;
    uint16_t* buf_out = smem + max_chunk;

    for (uint32_t i = tid; i < len; i += blockDim.x) {
        buf_in[i] = d_in[offset + i];
    }
    __shared__ uint32_t s_best_packed[256]; // (rank << 16) | pos
    __shared__ uint16_t s_best_ab[256];
    __shared__ uint32_t s_len;
    if (tid == 0) s_len = len;
    __syncthreads();

    while (true) {
        uint32_t cur_len = s_len;
        if (cur_len <= 1) break;

        uint32_t my_best = 0xFFFFFFFFu;
        uint16_t my_ab = 0;
        for (uint32_t i = tid; i + 1 < cur_len; i += blockDim.x) {
            uint32_t res = lookup_merge_dev(buf_in[i], buf_in[i + 1], merge_tbl, merge_mask, merge_shift);
            uint32_t rk = res & 0xFFFFu;
            if (rk != 0xFFFFu) {
                uint32_t packed = (rk << 16) | i;
                if (packed < my_best) {
                    my_best = packed;
                    my_ab = (uint16_t)(res >> 16);
                }
            }
        }
        s_best_packed[tid] = my_best;
        s_best_ab[tid] = my_ab;
        __syncthreads();

        // Block-wide argmin reduction
        for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_best_packed[tid + stride] < s_best_packed[tid]) {
                    s_best_packed[tid] = s_best_packed[tid + stride];
                    s_best_ab[tid] = s_best_ab[tid + stride];
                }
            }
            __syncthreads();
        }
        uint32_t gbest = s_best_packed[0];
        if ((gbest >> 16) == 0xFFFFu) break;
        uint32_t best_pos = gbest & 0xFFFFu;
        uint16_t best_ab = s_best_ab[0];

        // Double-buffered compaction (same scheme as the reference implementation)
        for (uint32_t idx = tid; idx < cur_len; idx += blockDim.x) {
            if (idx == best_pos + 1) continue;
            uint16_t val = (idx == best_pos) ? best_ab : buf_in[idx];
            uint32_t dst = (idx <= best_pos) ? idx : (idx - 1);
            buf_out[dst] = val;
        }
        __syncthreads();
        if (tid == 0) s_len = cur_len - 1;
        __syncthreads();
        uint16_t* tmp = buf_in; buf_in = buf_out; buf_out = tmp;
    }

    uint32_t fin_len = s_len;
    for (uint32_t i = tid; i < fin_len; i += blockDim.x) {
        d_out[offset + i] = buf_in[i];
    }
    if (tid == 0) d_out_lens[seq_id] = fin_len;
}

static void run_case(
    const char* label, const MergeTableHost& m, const std::string& raw, uint32_t chunk_sz
) {
    std::vector<uint16_t> init_toks(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) init_toks[i] = m.byte_to_tok[(uint8_t)raw[i]];

    std::vector<uint32_t> offs, lens;
    for (size_t pos = 0; pos < init_toks.size(); pos += chunk_sz) {
        offs.push_back((uint32_t)pos);
        lens.push_back((uint32_t)std::min<size_t>(chunk_sz, init_toks.size() - pos));
    }
    uint32_t n_seqs = (uint32_t)offs.size();

    uint64_t* d_tbl = nullptr;
    uint16_t *d_in = nullptr, *d_out = nullptr;
    uint32_t *d_offs = nullptr, *d_lens = nullptr, *d_olens = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tbl, m.table.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_in, init_toks.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out, init_toks.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_offs, n_seqs * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lens, n_seqs * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_olens, n_seqs * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_tbl, m.table.data(), m.table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in, init_toks.data(), init_toks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, offs.data(), n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lens, lens.data(), n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice));

    size_t smem_bytes = (size_t)chunk_sz * 2 * sizeof(uint16_t);
    int threads = (chunk_sz <= 128) ? 128 : 256;

    // Warmup
    blockbpe_optimized_kernel<<<n_seqs, threads, smem_bytes>>>(
        d_in, d_offs, d_lens, n_seqs, d_tbl, m.mask, m.shift, d_out, d_olens, chunk_sz
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    int iters = 5;
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        blockbpe_optimized_kernel<<<n_seqs, threads, smem_bytes>>>(
            d_in, d_offs, d_lens, n_seqs, d_tbl, m.mask, m.shift, d_out, d_olens, chunk_sz
        );
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    double avg_ms = ms / iters;

    std::vector<uint32_t> h_olens(n_seqs);
    CUDA_CHECK(cudaMemcpy(h_olens.data(), d_olens, n_seqs * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint64_t tot_toks = 0;
    for (uint32_t l : h_olens) tot_toks += l;
    double mb_s = (raw.size() / 1e6) / (avg_ms / 1e3);
    double mtok_s = (tot_toks / 1e6) / (avg_ms / 1e3);
    printf("[BlockBPE-Opt | %-28s chunk=%4u] %.2f MiB | %.3f ms | %.0f MB/s (%.3f GB/s) | %.1f M tok/s | seqs=%u\n",
           label, chunk_sz, raw.size() / 1048576.0, avg_ms, mb_s, mb_s / 1000.0, mtok_s, n_seqs);

    cudaFree(d_tbl); cudaFree(d_in); cudaFree(d_out); cudaFree(d_offs); cudaFree(d_lens); cudaFree(d_olens);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <gpt2_merges.txt> <ja_lines.txt> <en_text.txt> [en_repeat=20] [device=0]\n", argv[0]);
        return 2;
    }
    int en_repeat = (argc >= 5) ? atoi(argv[4]) : 20;
    int dev = (argc >= 6) ? atoi(argv[5]) : 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("[BlockBPE re-impl] GPU=%s (sm_%d%d, %d SMs) | merge kernel only, H2D excluded, no pretokenization\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    MergeTableHost gpt2 = load_gpt2_merges(argv[1]);
    printf("[BlockBPE re-impl] Loaded GPT-2 V=%u | table=%.1f KB\n", gpt2.vocab_size, gpt2.table.size() * 8.0 / 1024.0);

    auto read_all = [](const char* p, int rep) -> std::string {
        std::ifstream f(p, std::ios::binary);
        if (!f) { fprintf(stderr, "Cannot open %s\n", p); exit(1); }
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::string out; out.reserve(s.size() * rep);
        for (int i = 0; i < rep; ++i) out += s;
        return out;
    };

    std::string ja = read_all(argv[2], 1);
    std::string en = read_all(argv[3], en_repeat);

    run_case("GPT-2 50k | JA", gpt2, ja, 128);
    run_case("GPT-2 50k | JA", gpt2, ja, 512);
    run_case("GPT-2 50k | EN", gpt2, en, 128);
    run_case("GPT-2 50k | EN", gpt2, en, 512);
    run_case("GPT-2 50k | EN", gpt2, en, 2048);
    return 0;
}
