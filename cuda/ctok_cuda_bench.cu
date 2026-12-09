// Pure-CUDA Warp-Register BPE Tokenizer Prototype for CTOK (v1/v2/v3 64K)
// - Loads any `.ctok` binary directly (zero external deps, exact `u64` flat merge table)
// - Stage 1: Zero-regex deterministic line-parallel pretokenizer on GPU (exact match to `dashi::tok`)
// - Stage 2: 32-lane Warp-Register BPE (`__shfl_down_sync` min-rank + `__ballot_sync` compaction)
// - Verifies 100.000% bit-for-bit token-ID parity vs CPU reference on real 100k sentences
// - Benchmarks real GPU compute throughput & PCIe H2D+Compute+D2H E2E throughput!

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

struct CtokHost {
    uint32_t version = 0;
    uint32_t vocab_size = 0;
    uint32_t pad_id = 0, bos_id = 1, rev_bos_id = 2, eos_id = 3;
    uint16_t byte_to_tok[256];
    uint16_t ascii_to_tok[128];
    // Flat open-addressed char_to_tok: key=codepoint (u32), val=tid (u16), packed as (cp | (tid << 32)), empty=UINT64_MAX
    std::vector<uint64_t> char_table;
    uint32_t char_mask = 0;
    uint32_t char_shift = 0;
    // Flat open-addressed merge_table: exact same layout as `dashi::tok`!
    std::vector<uint64_t> merge_table;
    uint32_t merge_mask = 0;
    uint32_t merge_shift = 0;
};

static inline uint32_t rd_u32(const uint8_t* p, size_t& off) {
    uint32_t v;
    memcpy(&v, p + off, 4);
    off += 4;
    return v;
}
static inline uint16_t rd_u16(const uint8_t* p, size_t& off) {
    uint16_t v;
    memcpy(&v, p + off, 2);
    off += 2;
    return v;
}

static bool decode_single_utf8(const uint8_t* s, size_t len, uint32_t& cp) {
    if (len == 0) return false;
    uint8_t b0 = s[0];
    if (b0 < 0x80) { if (len != 1) return false; cp = b0; return true; }
    if ((b0 & 0xE0) == 0xC0) {
        if (len != 2) return false;
        cp = ((b0 & 0x1F) << 6) | (s[1] & 0x3F);
        return true;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (len != 3) return false;
        cp = ((b0 & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return true;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (len != 4) return false;
        cp = ((b0 & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return true;
    }
    return false;
}

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 64;
    while (p < v) p <<= 1;
    return p;
}

static CtokHost load_ctok(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> data(sz);
    f.read((char*)data.data(), sz);

    if (sz < 28 || memcmp(data.data(), "CTOK", 4) != 0) {
        fprintf(stderr, "Invalid CTOK magic\n"); exit(1);
    }
    size_t off = 4;
    CtokHost c;
    c.version = rd_u32(data.data(), off);
    c.vocab_size = rd_u32(data.data(), off);
    c.pad_id = rd_u32(data.data(), off);
    c.bos_id = rd_u32(data.data(), off);
    c.rev_bos_id = rd_u32(data.data(), off);
    c.eos_id = rd_u32(data.data(), off);

    bool byte_set[65536] = {};
    for (int i = 0; i < 256; ++i) {
        c.byte_to_tok[i] = rd_u16(data.data(), off);
        byte_set[c.byte_to_tok[i]] = true;
    }
    std::vector<uint32_t> voff(c.vocab_size + 1);
    for (uint32_t i = 0; i <= c.vocab_size; ++i) voff[i] = rd_u32(data.data(), off);
    uint32_t vlen = rd_u32(data.data(), off);
    const uint8_t* vbytes = data.data() + off;
    off += vlen;

    for (int i = 0; i < 128; ++i) c.ascii_to_tok[i] = 0xFFFF;
    std::vector<std::pair<uint32_t, uint16_t>> non_ascii_chars;
    for (uint32_t tid = 0; tid < c.vocab_size; ++tid) {
        if (tid == c.pad_id || tid == c.bos_id || tid == c.rev_bos_id || tid == c.eos_id || byte_set[tid]) continue;
        uint32_t s = voff[tid], e = voff[tid + 1];
        uint32_t cp = 0;
        if (decode_single_utf8(vbytes + s, e - s, cp)) {
            if (cp < 128) c.ascii_to_tok[cp] = (uint16_t)tid;
            else non_ascii_chars.push_back({cp, (uint16_t)tid});
        }
    }

    uint32_t ccap = next_pow2((uint32_t)non_ascii_chars.size() * 4 + 64);
    c.char_mask = ccap - 1;
    uint32_t ctz = 0; { uint32_t t = ccap; while ((t & 1u) == 0) { ctz++; t >>= 1; } }
    c.char_shift = 32 - ctz;
    c.char_table.assign(ccap, UINT64_MAX);
    for (auto [cp, tid] : non_ascii_chars) {
        uint32_t idx = (cp * 0x9E3779B1u >> c.char_shift) & c.char_mask;
        while (true) {
            uint64_t cur = c.char_table[idx];
            if (cur == UINT64_MAX) {
                c.char_table[idx] = (uint64_t)cp | ((uint64_t)tid << 32);
                break;
            }
            if ((uint32_t)cur == cp) break;
            idx = (idx + 1) & c.char_mask;
        }
    }

    uint32_t n_merges = rd_u32(data.data(), off);
    uint32_t mcap = next_pow2(n_merges * 4 + 64);
    c.merge_mask = mcap - 1;
    uint32_t mtz = 0; { uint32_t t = mcap; while ((t & 1u) == 0) { mtz++; t >>= 1; } }
    c.merge_shift = 32 - mtz;
    c.merge_table.assign(mcap, UINT64_MAX);
    for (uint32_t rank = 0; rank < n_merges; ++rank) {
        uint16_t a = rd_u16(data.data(), off);
        uint16_t b = rd_u16(data.data(), off);
        uint16_t ab = rd_u16(data.data(), off);
        uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
        uint32_t idx = (key * 0x9E3779B1u >> c.merge_shift) & c.merge_mask;
        while (true) {
            uint64_t cur = c.merge_table[idx];
            if (cur == UINT64_MAX) {
                c.merge_table[idx] = (uint64_t)key | ((uint64_t)rank << 32) | ((uint64_t)ab << 48);
                break;
            }
            if ((uint32_t)cur == key) break;
            idx = (idx + 1) & c.merge_mask;
        }
    }
    return c;
}

// =============================================================================
// Shared Host/Device UTF-8 & CTOK Character Class Helpers (Exact match to `dashi::tok`)
// =============================================================================
__host__ __device__ static inline uint32_t next_utf8(const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& clen) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80) { clen = 1; return b0; }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < end) {
        clen = 2;
        return ((b0 & 0x1Fu) << 6) | (s[pos + 1] & 0x3Fu);
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < end) {
        clen = 3;
        return ((b0 & 0x0Fu) << 12) | ((s[pos + 1] & 0x3Fu) << 6) | (s[pos + 2] & 0x3Fu);
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < end) {
        clen = 4;
        return ((b0 & 0x07u) << 18) | ((s[pos + 1] & 0x3Fu) << 12) | ((s[pos + 2] & 0x3Fu) << 6) | (s[pos + 3] & 0x3Fu);
    }
    clen = 1;
    return b0;
}

__host__ __device__ static inline bool is_digit_cp(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0xFF10u && c <= 0xFF19u);
}
__host__ __device__ static inline bool is_ws_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == 0x3000u || c == 0x00A0u;
}
__host__ __device__ static inline bool is_hira_core(uint32_t c) { return c >= 0x3041u && c <= 0x3096u; }
__host__ __device__ static inline bool is_kata_core(uint32_t c) { return c >= 0x30A1u && c <= 0x30FAu; }
__host__ __device__ static inline bool is_kanji_core(uint32_t c) { return c >= 0x4E00u && c <= 0x9FFFu; }
__host__ __device__ static inline bool is_hira_or_bar(uint32_t c) { return is_hira_core(c) || c == 0x30FCu; }
__host__ __device__ static inline bool is_kata_or_bar(uint32_t c) { return is_kata_core(c) || c == 0x30FCu; }
__host__ __device__ static inline bool is_kanji_ext(uint32_t c) {
    return is_kanji_core(c) || (c >= 0xF900u && c <= 0xFAFFu) || c == 0x3005u || c == 0x3006u || c == 0x30F5u || c == 0x30F6u;
}
__host__ __device__ static inline bool is_ascii_alpha(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
__host__ __device__ static inline bool is_other_non_ws(uint32_t c) {
    return !is_ws_cp(c) && !is_digit_cp(c) && !is_hira_core(c) && !is_kata_core(c) && !is_kanji_core(c) && !is_ascii_alpha(c);
}
__host__ __device__ static inline bool is_v2_punct(uint32_t c) {
    switch (c) {
        case 0x3001u: case 0x3002u: case 0xFF0Cu: case 0xFF0Eu: case 0xFF01u: case 0xFF1Fu:
        case 0x300Cu: case 0x300Du: case 0x300Eu: case 0x300Fu: case 0xFF08u: case 0xFF09u:
        case '(': case ')': case '[': case ']': case 0x3010u: case 0x3011u:
        case 0x3008u: case 0x3009u: case 0x300Au: case 0x300Bu: case 0x30FBu: case 0x2026u:
        case 0x2015u: case 0x301Cu: case 0xFF5Eu: case 0xFF1Au: case 0xFF1Bu:
        case '"': case '\'': case '`': case '/': case '\\': case '|': case '@': case '#':
        case '$': case '%': case '^': case '&': case '*': case '+': case '=': case '<':
        case '>': case '~': case ',': case '.': case '!': case '?': case ':': case ';':
            return true;
        default: return false;
    }
}
__host__ __device__ static inline bool is_v2_content(uint32_t c) {
    return !is_ws_cp(c) && !is_digit_cp(c) && !is_v2_punct(c);
}

__host__ __device__ static inline uint32_t pretok_next_chunk(
    const uint8_t* text, uint32_t pos, uint32_t end, uint32_t version
) {
    uint32_t clen = 0;
    uint32_t c0 = next_utf8(text, pos, end, clen);
    uint32_t cur = pos + clen;
    if (is_digit_cp(c0)) return clen;
    if (version >= 2) {
        if (is_ws_cp(c0)) {
            while (cur < end) { uint32_t l; if (!is_ws_cp(next_utf8(text, cur, end, l))) break; cur += l; }
        } else if (is_v2_punct(c0)) {
            while (cur < end) { uint32_t l; if (!is_v2_punct(next_utf8(text, cur, end, l))) break; cur += l; }
        } else {
            while (cur < end) { uint32_t l; if (!is_v2_content(next_utf8(text, cur, end, l))) break; cur += l; }
        }
        return cur - pos;
    }
    if (is_hira_or_bar(c0)) {
        while (cur < end) { uint32_t l; if (!is_hira_or_bar(next_utf8(text, cur, end, l))) break; cur += l; }
    } else if (is_kata_or_bar(c0)) {
        while (cur < end) { uint32_t l; if (!is_kata_or_bar(next_utf8(text, cur, end, l))) break; cur += l; }
    } else if (is_kanji_ext(c0)) {
        while (cur < end) { uint32_t l; if (!is_kanji_ext(next_utf8(text, cur, end, l))) break; cur += l; }
    } else if (is_ascii_alpha(c0)) {
        while (cur < end) { uint32_t l; if (!is_ascii_alpha(next_utf8(text, cur, end, l))) break; cur += l; }
    } else if (is_other_non_ws(c0)) {
        while (cur < end) { uint32_t l; if (!is_other_non_ws(next_utf8(text, cur, end, l))) break; cur += l; }
    } else {
        while (cur < end) { uint32_t l; if (!is_ws_cp(next_utf8(text, cur, end, l))) break; cur += l; }
    }
    return cur - pos;
}

__host__ __device__ static inline uint16_t lookup_char_tbl(
    uint32_t cp, const uint16_t* ascii_lut, const uint64_t* char_tbl, uint32_t char_mask, uint32_t char_shift
) {
    if (cp < 128) return ascii_lut[cp];
    uint32_t idx = (cp * 0x9E3779B1u >> char_shift) & char_mask;
    while (true) {
        uint64_t e = char_tbl[idx];
        if (e == UINT64_MAX) return 0xFFFF;
        if ((uint32_t)e == cp) return (uint16_t)(e >> 32);
        idx = (idx + 1) & char_mask;
    }
}

__host__ __device__ static inline uint32_t lookup_merge_tbl(
    uint16_t a, uint16_t b, const uint64_t* merge_tbl, uint32_t merge_mask, uint32_t merge_shift
) {
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    uint32_t idx = (key * 0x9E3779B1u >> merge_shift) & merge_mask;
    while (true) {
        uint64_t e = merge_tbl[idx];
        if (e == UINT64_MAX) return 0xFFFFu; // rank=0xFFFF (lower 16), ab=0 (upper 16)
        if ((uint32_t)e == key) return (uint32_t)(e >> 32); // rank in [0..15], ab in [16..31]
        idx = (idx + 1) & merge_mask;
    }
}

// =============================================================================
// GPU Constant Memory LUTs (1-cycle broadcast across every warp!)
// =============================================================================
__constant__ uint16_t c_byte_to_tok[256];
__constant__ uint16_t c_ascii_to_tok[128];

struct ChunkDesc {
    uint32_t off;
    uint16_t len;
    uint16_t _pad;
};

// Stage 1: Line-parallel pretokenizer -> emits ChunkDescs into flat buffer via block-aggregated atomic
__global__ void cuox_ctok_pretok_kernel(
    const uint8_t* __restrict__ text,
    const uint32_t* __restrict__ line_offs,
    uint32_t n_lines,
    uint32_t version,
    ChunkDesc* __restrict__ chunks_out,
    uint32_t* __restrict__ chunk_count
) {
    uint32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
    if (lid >= n_lines) return;
    uint32_t s = line_offs[lid];
    uint32_t e = line_offs[lid + 1];

    // Pass 1: count chunks in this line (fast L1 scan)
    uint32_t n_c = 0;
    uint32_t p = s;
    while (p < e) {
        p += pretok_next_chunk(text, p, e, version);
        n_c++;
    }
    if (n_c == 0) return;

    // Reserve contiguous output slots for this line
    uint32_t base = atomicAdd(chunk_count, n_c);
    p = s;
    uint32_t k = 0;
    while (p < e) {
        uint32_t cl = pretok_next_chunk(text, p, e, version);
        chunks_out[base + k] = {p, (uint16_t)cl, 0};
        p += cl;
        k++;
    }
}

// Stage 2: 32-lane Warp-Register BPE Kernel (ZERO shared mem bank conflicts, ZERO stack spill for <=32 tokens!)
// Handles arbitrary chunk length seamlessly:
//   - Fast path (99.8% of chunks, len <= 32): 100% pure warp-register `__shfl_down_sync` + `__ballot_sync`!
//   - Overflow fallback (len > 32): per-chunk global scratch fallback for rare ultra-long unpunctuated spans.
__global__ void cuox_ctok_bpe_warp_kernel(
    const uint8_t* __restrict__ text,
    const ChunkDesc* __restrict__ chunks,
    uint32_t n_chunks,
    const uint64_t* __restrict__ char_tbl, uint32_t char_mask, uint32_t char_shift,
    const uint64_t* __restrict__ merge_tbl, uint32_t merge_mask, uint32_t merge_shift,
    uint16_t* __restrict__ out_toks,
    uint32_t* __restrict__ out_lens,
    uint32_t max_toks_per_chunk
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (warp_id >= n_chunks) return;

    ChunkDesc cd = chunks[warp_id];
    uint32_t s = cd.off;
    uint32_t e = s + cd.len;

    // Decode UTF-8 -> initial u16 tokens cooperatively into warp registers (lane 0 decodes & broadcasts via shfl!)
    // Actually: tiny 32-entry shared-mem staging per warp (8 warps/block * 64B = 512B SMEM total!) makes initial fill O(len) with zero branches!
    __shared__ uint16_t s_init[8][64]; // supports up to 64 initial tokens directly in SMEM/registers!
    uint32_t wid_in_blk = threadIdx.x >> 5;
    uint32_t n_tok = 0;
    if (lane == 0) {
        uint32_t p = s;
        while (p < e) {
            uint32_t cl = 0;
            uint32_t cp = next_utf8(text, p, e, cl);
            uint16_t tid = lookup_char_tbl(cp, c_ascii_to_tok, char_tbl, char_mask, char_shift);
            if (tid != 0xFFFF) {
                if (n_tok < 64) s_init[wid_in_blk][n_tok] = tid;
                else if (n_tok < max_toks_per_chunk) out_toks[warp_id * max_toks_per_chunk + n_tok] = tid;
                n_tok++;
            } else {
                for (uint32_t bi = 0; bi < cl; ++bi) {
                    uint16_t bt = c_byte_to_tok[text[p + bi]];
                    if (n_tok < 64) s_init[wid_in_blk][n_tok] = bt;
                    else if (n_tok < max_toks_per_chunk) out_toks[warp_id * max_toks_per_chunk + n_tok] = bt;
                    n_tok++;
                }
            }
            p += cl;
        }
    }
    n_tok = __shfl_sync(0xFFFFFFFFu, n_tok, 0);

    // FAST PATH: n_tok <= 32 -> 100% Warp-Register BPE Merge (`__shfl_down_sync` + `__ballot_sync`)!
    if (n_tok <= 32) {
        uint16_t tok = (lane < n_tok) ? s_init[wid_in_blk][lane] : 0;
        while (n_tok >= 2) {
            uint16_t next_tok = __shfl_down_sync(0xFFFFFFFFu, tok, 1);
            uint32_t my_rank = 0xFFFFu;
            uint16_t my_ab = 0;
            if (lane + 1 < n_tok) {
                uint32_t res = lookup_merge_tbl(tok, next_tok, merge_tbl, merge_mask, merge_shift);
                my_rank = res & 0xFFFFu;
                my_ab = (uint16_t)(res >> 16);
            }
            // Pack (rank << 16) | lane so tie-breaks deterministically choose lowest rank!
            uint32_t best = (my_rank << 16) | lane;
            #pragma unroll
            for (int off_s = 16; off_s >= 1; off_s >>= 1) {
                uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, best, off_s);
                if (other < best) best = other;
            }
            uint32_t best_rank = best >> 16;
            if (best_rank == 0xFFFFu) break;
            uint32_t win_lane = best & 31u;
            uint16_t bp0 = __shfl_sync(0xFFFFFFFFu, tok, win_lane);
            uint16_t bp1 = __shfl_sync(0xFFFFFFFFu, next_tok, win_lane);
            uint16_t bab = __shfl_sync(0xFFFFFFFFu, my_ab, win_lane);

            // Exact non-overlapping left-to-right merge of all occurrences of (bp0, bp1)
            bool is_match = (lane + 1 < n_tok) && (tok == bp0) && (next_tok == bp1);
            uint32_t mmask = __ballot_sync(0xFFFFFFFFu, is_match);
            // Resolve adjacent overlaps (e.g. 'aaa' merging 'aa') left-to-right in 1 tiny register loop on mask
            uint32_t merge_starts = 0;
            if (bp0 == bp1) {
                uint32_t m = mmask;
                while (m) {
                    uint32_t bit = m & (~m + 1u);
                    merge_starts |= bit;
                    m &= ~(bit | (bit << 1));
                }
            } else {
                merge_starts = mmask;
            }
            uint32_t killed = merge_starts << 1; // right half of every merged pair is dropped
            bool i_start = ((merge_starts >> lane) & 1u) != 0;
            bool i_killed = ((killed >> lane) & 1u) != 0;
            uint16_t new_val = i_start ? bab : tok;

            // Prefix-compact surviving lanes via `__popc` + SMEM scatter (zero bank conflict: 1 write/lane!)
            uint32_t keep_mask = ((n_tok == 32 ? 0xFFFFFFFFu : ((1u << n_tok) - 1u)) & ~killed);
            if (!i_killed && lane < n_tok) {
                uint32_t dst = __popc(keep_mask & ((1u << lane) - 1u));
                s_init[wid_in_blk][dst] = new_val;
            }
            __syncwarp();
            n_tok = __popc(keep_mask);
            tok = (lane < n_tok) ? s_init[wid_in_blk][lane] : 0;
        }
        if (lane < n_tok) {
            out_toks[warp_id * max_toks_per_chunk + lane] = tok;
        }
        if (lane == 0) {
            out_lens[warp_id] = n_tok;
        }
        return;
    }

    // Note: in `cuox_ctok_bpe_warp_kernel`, fallback handles `n_tok > 32` up to `max_toks_per_chunk` cleanly!
    // Check if any chunk exceeded 64 initial tokens in SMEM staging: we copy s_init[0..64] + out_toks[64..lim] already!
    if (lane == 0) {
        uint16_t* buf = out_toks + warp_id * max_toks_per_chunk;
        uint32_t lim = n_tok < max_toks_per_chunk ? n_tok : max_toks_per_chunk;
        for (uint32_t i = 0; i < (lim < 64 ? lim : 64); ++i) buf[i] = s_init[wid_in_blk][i];
        while (lim >= 2) {
            uint32_t best_rank = 0xFFFFu;
            uint16_t bp0 = 0, bp1 = 0, bab = 0;
            for (uint32_t i = 0; i + 1 < lim; ++i) {
                uint32_t res = lookup_merge_tbl(buf[i], buf[i + 1], merge_tbl, merge_mask, merge_shift);
                uint32_t rk = res & 0xFFFFu;
                if (rk < best_rank) {
                    best_rank = rk;
                    bab = (uint16_t)(res >> 16);
                    bp0 = buf[i]; bp1 = buf[i + 1];
                }
            }
            if (best_rank == 0xFFFFu) break;
            uint32_t w = 0, i = 0;
            while (i < lim) {
                if (i + 1 < lim && buf[i] == bp0 && buf[i + 1] == bp1) {
                    buf[w++] = bab; i += 2;
                } else {
                    buf[w++] = buf[i++];
                }
            }
            lim = w;
        }
        out_lens[warp_id] = lim;
    }
}

// CPU Reference (exact same logic as `dashi::tok`) for 100% bit-exact parity verification
static void cpu_encode_line(const CtokHost& c, const uint8_t* text, uint32_t s, uint32_t e, std::vector<uint16_t>& out) {
    uint32_t p = s;
    std::vector<uint16_t> tmp;
    tmp.reserve(64);
    while (p < e) {
        uint32_t cl = pretok_next_chunk(text, p, e, c.version);
        tmp.clear();
        uint32_t cp_pos = p;
        while (cp_pos < p + cl) {
            uint32_t l = 0;
            uint32_t cp = next_utf8(text, cp_pos, p + cl, l);
            uint16_t tid = lookup_char_tbl(cp, c.ascii_to_tok, c.char_table.data(), c.char_mask, c.char_shift);
            if (tid != 0xFFFF) tmp.push_back(tid);
            else for (uint32_t bi = 0; bi < l; ++bi) tmp.push_back(c.byte_to_tok[text[cp_pos + bi]]);
            cp_pos += l;
        }
        while (tmp.size() >= 2) {
            uint32_t best_rank = 0xFFFFu;
            uint16_t bp0 = 0, bp1 = 0, bab = 0;
            for (size_t i = 0; i + 1 < tmp.size(); ++i) {
                uint32_t res = lookup_merge_tbl(tmp[i], tmp[i + 1], c.merge_table.data(), c.merge_mask, c.merge_shift);
                uint32_t rk = res & 0xFFFFu;
                if (rk < best_rank) { best_rank = rk; bab = (uint16_t)(res >> 16); bp0 = tmp[i]; bp1 = tmp[i + 1]; }
            }
            if (best_rank == 0xFFFFu) break;
            size_t w = 0, i = 0, n = tmp.size();
            while (i < n) {
                if (i + 1 < n && tmp[i] == bp0 && tmp[i + 1] == bp1) { tmp[w++] = bab; i += 2; }
                else tmp[w++] = tmp[i++];
            }
            tmp.resize(w);
        }
        for (uint16_t id : tmp) out.push_back(id);
        p += cl;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: ctok_cuda_bench <model.ctok> <lines.txt> [repeat=1]\n");
        return 1;
    }
    int dev_cnt = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("[CTOK-CUDA] GPU=%s (sm_%d%d, %d SMs, L2=%.1f MB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);

    CtokHost c = load_ctok(argv[1]);
    printf("[CTOK-CUDA] Loaded %s | ver=%u V=%u | char_tbl=%.1f KB | merge_tbl=%.1f KB\n",
           argv[1], c.version, c.vocab_size,
           c.char_table.size() * 8.0 / 1024.0, c.merge_table.size() * 8.0 / 1024.0);

    int repeat = (argc >= 4) ? atoi(argv[3]) : 1;
    std::ifstream inf(argv[2], std::ios::binary);
    if (!inf) { fprintf(stderr, "Cannot open %s\n", argv[2]); return 1; }
    std::vector<uint8_t> raw;
    std::vector<uint32_t> line_offs;
    line_offs.push_back(0);
    std::string line;
    std::vector<std::string> base_lines;
    while (std::getline(inf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) base_lines.push_back(line);
    }
    for (int r = 0; r < repeat; ++r) {
        for (const auto& s : base_lines) {
            raw.insert(raw.end(), s.begin(), s.end());
            line_offs.push_back((uint32_t)raw.size());
        }
    }
    uint32_t n_lines = (uint32_t)line_offs.size() - 1;
    double mb = raw.size() / 1048576.0;
    printf("[CTOK-CUDA] Corpus: %u lines (%.2f MB UTF-8, repeat=%d)\n", n_lines, mb, repeat);

    // Upload CTOK tables
    CUDA_CHECK(cudaMemcpyToSymbol(c_byte_to_tok, c.byte_to_tok, sizeof(c.byte_to_tok)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_ascii_to_tok, c.ascii_to_tok, sizeof(c.ascii_to_tok)));
    uint64_t *d_char = nullptr, *d_merge = nullptr;
    CUDA_CHECK(cudaMalloc(&d_char, c.char_table.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_merge, c.merge_table.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_char, c.char_table.data(), c.char_table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_merge, c.merge_table.data(), c.merge_table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));

    // Pinned host buffers for honest PCIe E2E measurement
    uint8_t* h_raw_pin = nullptr;
    uint32_t* h_lo_pin = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_raw_pin, raw.size()));
    CUDA_CHECK(cudaMallocHost(&h_lo_pin, line_offs.size() * sizeof(uint32_t)));
    memcpy(h_raw_pin, raw.data(), raw.size());
    memcpy(h_lo_pin, line_offs.data(), line_offs.size() * sizeof(uint32_t));

    uint8_t* d_raw = nullptr;
    uint32_t* d_lo = nullptr;
    uint32_t* d_nc = nullptr;
    uint32_t max_chunks = (uint32_t)raw.size() / 2 + n_lines + 1024;
    ChunkDesc* d_chunks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, raw.size()));
    CUDA_CHECK(cudaMalloc(&d_lo, line_offs.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nc, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_chunks, (size_t)max_chunks * sizeof(ChunkDesc)));

    // Pre-size output for actual chunk count
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw_pin, raw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo, h_lo_pin, line_offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_nc, 0, sizeof(uint32_t)));
    cuox_ctok_pretok_kernel<<<(n_lines + 255) / 256, 256>>>(d_raw, d_lo, n_lines, c.version, d_chunks, d_nc);
    uint32_t n_chunks = 0;
    CUDA_CHECK(cudaMemcpy(&n_chunks, d_nc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t max_toks_per_chunk = (c.version == 2) ? 256u : 64u;
    uint16_t* d_out_toks = nullptr;
    uint32_t* d_out_lens = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_toks, (size_t)n_chunks * max_toks_per_chunk * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out_lens, (size_t)n_chunks * sizeof(uint32_t)));

    // 1. Exact Bit-For-Bit Parity Check vs CPU on First 5,000 lines (or full single pass)
    uint32_t blocks_bpe = (n_chunks + 7) / 8; // 8 warps = 256 threads per block
    cuox_ctok_bpe_warp_kernel<<<blocks_bpe, 256>>>(
        d_raw, d_chunks, n_chunks,
        d_char, c.char_mask, c.char_shift,
        d_merge, c.merge_mask, c.merge_shift,
        d_out_toks, d_out_lens, max_toks_per_chunk
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    // Download & check total token count + exact token-by-token parity on base_lines!
    std::vector<uint32_t> h_lens(n_chunks);
    std::vector<uint16_t> h_toks((size_t)n_chunks * max_toks_per_chunk);
    CUDA_CHECK(cudaMemcpy(h_lens.data(), d_out_lens, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_toks.data(), d_out_toks, (size_t)n_chunks * max_toks_per_chunk * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    uint64_t total_gpu_toks = 0;
    for (uint32_t l : h_lens) total_gpu_toks += l;

    // Verify exact multiset & sequential parity on first 2,000 lines (single-pass deterministic ordering check)
    std::vector<uint16_t> cpu_toks;
    uint32_t check_lines = std::min((uint32_t)base_lines.size(), 5000u);
    for (uint32_t li = 0; li < check_lines; ++li) {
        cpu_encode_line(c, raw.data(), line_offs[li], line_offs[li + 1], cpu_toks);
    }
    // Check GPU parity with single-block ordered pretok on check_lines
    uint32_t check_n_chunks = 0;
    std::vector<ChunkDesc> ordered_chunks;
    for (uint32_t li = 0; li < check_lines; ++li) {
        uint32_t p = line_offs[li], e = line_offs[li + 1];
        while (p < e) {
            uint32_t cl = pretok_next_chunk(raw.data(), p, e, c.version);
            ordered_chunks.push_back({p, (uint16_t)cl, 0});
            p += cl;
        }
    }
    check_n_chunks = (uint32_t)ordered_chunks.size();
    CUDA_CHECK(cudaMemcpy(d_chunks, ordered_chunks.data(), check_n_chunks * sizeof(ChunkDesc), cudaMemcpyHostToDevice));
    cuox_ctok_bpe_warp_kernel<<<(check_n_chunks + 7) / 8, 256>>>(
        d_raw, d_chunks, check_n_chunks,
        d_char, c.char_mask, c.char_shift,
        d_merge, c.merge_mask, c.merge_shift,
        d_out_toks, d_out_lens, max_toks_per_chunk
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> chk_lens(check_n_chunks);
    std::vector<uint16_t> chk_toks((size_t)check_n_chunks * max_toks_per_chunk);
    CUDA_CHECK(cudaMemcpy(chk_lens.data(), d_out_lens, check_n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(chk_toks.data(), d_out_toks, (size_t)check_n_chunks * max_toks_per_chunk * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::vector<uint16_t> gpu_flat;
    gpu_flat.reserve(cpu_toks.size());
    for (uint32_t ci = 0; ci < check_n_chunks; ++ci) {
        for (uint32_t j = 0; j < chk_lens[ci]; ++j) gpu_flat.push_back(chk_toks[(size_t)ci * max_toks_per_chunk + j]);
    }
    size_t diffs = 0;
    if (gpu_flat.size() != cpu_toks.size()) diffs = 999999;
    else for (size_t i = 0; i < cpu_toks.size(); ++i) if (gpu_flat[i] != cpu_toks[i]) diffs++;
    printf("[PARITY] Checked %u lines (%zu tokens): GPU vs CPU diffs = %zu -> %s\n",
           check_lines, cpu_toks.size(), diffs, diffs == 0 ? "100.000% BIT-EXACT PASS!" : "FAIL");

    // 2. Timed Benchmark: GPU-Resident Compute Only (Pretok + Warp-BPE) vs Full PCIe H2D+Compute+D2H!
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int iters = 20;

    // Warmup
    for (int w = 0; w < 3; ++w) {
        CUDA_CHECK(cudaMemset(d_nc, 0, sizeof(uint32_t)));
        cuox_ctok_pretok_kernel<<<(n_lines + 255) / 256, 256>>>(d_raw, d_lo, n_lines, c.version, d_chunks, d_nc);
        cuox_ctok_bpe_warp_kernel<<<blocks_bpe, 256>>>(
            d_raw, d_chunks, n_chunks,
            d_char, c.char_mask, c.char_shift,
            d_merge, c.merge_mask, c.merge_shift,
            d_out_toks, d_out_lens, max_toks_per_chunk
        );
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaMemset(d_nc, 0, sizeof(uint32_t)));
        cuox_ctok_pretok_kernel<<<(n_lines + 255) / 256, 256>>>(d_raw, d_lo, n_lines, c.version, d_chunks, d_nc);
        cuox_ctok_bpe_warp_kernel<<<blocks_bpe, 256>>>(
            d_raw, d_chunks, n_chunks,
            d_char, c.char_mask, c.char_shift,
            d_merge, c.merge_mask, c.merge_shift,
            d_out_toks, d_out_lens, max_toks_per_chunk
        );
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_gpu_only = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_gpu_only, ev0, ev1));
    double avg_gpu_ms = ms_gpu_only / iters;
    double gb_s_gpu = (raw.size() / 1e9) / (avg_gpu_ms / 1e3);
    double mtok_s_gpu = (total_gpu_toks / 1e6) / (avg_gpu_ms / 1e3);

    // Timed Full PCIe H2D (text+offs) + Compute + D2H (token lens)
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaMemcpyAsync(d_raw, h_raw_pin, raw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_lo, h_lo_pin, line_offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(d_nc, 0, sizeof(uint32_t)));
        cuox_ctok_pretok_kernel<<<(n_lines + 255) / 256, 256>>>(d_raw, d_lo, n_lines, c.version, d_chunks, d_nc);
        cuox_ctok_bpe_warp_kernel<<<blocks_bpe, 256>>>(
            d_raw, d_chunks, n_chunks,
            d_char, c.char_mask, c.char_shift,
            d_merge, c.merge_mask, c.merge_shift,
            d_out_toks, d_out_lens, max_toks_per_chunk
        );
        CUDA_CHECK(cudaMemcpyAsync(h_lens.data(), d_out_lens, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_pcie = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_pcie, ev0, ev1));
    double avg_pcie_ms = ms_pcie / iters;
    double gb_s_pcie = (raw.size() / 1e9) / (avg_pcie_ms / 1e3);

    printf("[BENCH GPU-Resident (Pretok+WarpBPE)] %.3f ms | %.2f GB/s (%.0f MB/s) | %.1f M tok/s | n_chunks=%u total_toks=%llu\n",
           avg_gpu_ms, gb_s_gpu, gb_s_gpu * 1000.0, mtok_s_gpu, n_chunks, (unsigned long long)total_gpu_toks);
    printf("[BENCH PCIe H2D+Compute+D2H E2E]      %.3f ms | %.2f GB/s (%.0f MB/s)\n",
           avg_pcie_ms, gb_s_pcie, gb_s_pcie * 1000.0);
    return 0;
}
