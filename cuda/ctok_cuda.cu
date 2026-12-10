// Pure-CUDA Warp-Register BPE Tokenizer Engine & Benchmark for CTOK (16k / 32k / 64k, ver=1..4)
// - Loads any `.ctok` binary directly (ver=4 `<UTF8_VEC>` + ver=1..3 byte-fallback)
// - Deterministic line-ordered zero-regex pretokenizer (`pretokenize_v4_next` bit-exact with Rust `ctok`)
// - 32-lane Warp-Register BPE (`__shfl_down_sync` + `__ballot_sync` + `__popc`, 0 B register spill)
// - Exports C ABI (`ctok_cuda.dll` / `libctok_cuda.so`) when built with `-DCTOK_CUDA_EXPORTS`
// - Builds standalone CLI/benchmark (`ctok_cuda_bench`) when built with `-DCTOK_CUDA_MAIN`
//   (its parity check uses an in-file C++ reference that shares the pretokenizer source with the
//   GPU path; the authoritative CPU-vs-GPU check is `ctok verify-gpu`, which compares against Rust).

#include "ctok_cuda.h"

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK_RET(call, ret) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        return (ret); \
    } \
} while (0)

#define CUDA_CHECK_EXIT(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

struct CtokHost {
    uint32_t version = 0;
    uint32_t vocab_size = 0;
    uint32_t pad_id = 0, bos_id = 1, rev_bos_id = 2, eos_id = 3;
    uint32_t utf8_vec_id = 0xFFFFFFFFu;
    uint32_t flags = 0;
    uint16_t byte_to_tok[256];
    uint32_t ascii_to_tok[128];
    std::vector<uint64_t> char_table;
    uint32_t char_mask = 0;
    uint32_t char_shift = 0;
    std::vector<uint64_t> merge_table;
    uint32_t merge_mask = 0;
    uint32_t merge_shift = 0;
    // ver >= 5 (DP + SuperToken)
    std::vector<uint32_t> vocab_offsets;
    std::vector<uint8_t> vocab_bytes;
    std::vector<uint64_t> chunk_table;
    uint32_t chunk_mask = 0;
    std::vector<uint8_t> first_char_max_len;
};

__host__ __device__ static inline uint32_t fnv_finalize(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    return h ^ (h >> 16);
}

__host__ __device__ static inline uint32_t hash_chunk_bytes_dev(const uint8_t* p, uint32_t len) {
    uint32_t h = 0x811C9DC5u;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 0x01000193u;
    }
    return fnv_finalize(h);
}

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

static bool load_ctok_host(const std::string& path, CtokHost& c) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> data(sz);
    f.read((char*)data.data(), sz);

    if (sz < 28 || memcmp(data.data(), "CTOK", 4) != 0) return false;
    size_t off = 4;
    c.version = rd_u32(data.data(), off);
    if (c.version < 1 || c.version > 5) return false;
    c.vocab_size = rd_u32(data.data(), off);
    c.pad_id = rd_u32(data.data(), off);
    c.bos_id = rd_u32(data.data(), off);
    c.rev_bos_id = rd_u32(data.data(), off);
    c.eos_id = rd_u32(data.data(), off);

    std::vector<uint8_t> byte_set(c.vocab_size, 0);
    if (c.version >= 4) {
        c.utf8_vec_id = rd_u32(data.data(), off);
        c.flags = rd_u32(data.data(), off);
        for (int i = 0; i < 256; ++i) c.byte_to_tok[i] = (uint16_t)c.utf8_vec_id;
    } else {
        c.utf8_vec_id = 0xFFFFFFFFu;
        c.flags = 0;
        for (int i = 0; i < 256; ++i) {
            c.byte_to_tok[i] = rd_u16(data.data(), off);
            if (c.byte_to_tok[i] < c.vocab_size) byte_set[c.byte_to_tok[i]] = 1;
        }
    }

    std::vector<uint32_t> voff(c.vocab_size + 1);
    for (uint32_t i = 0; i <= c.vocab_size; ++i) voff[i] = rd_u32(data.data(), off);
    uint32_t vlen = rd_u32(data.data(), off);
    const uint8_t* vbytes = data.data() + off;
    off += vlen;

    for (int i = 0; i < 128; ++i) c.ascii_to_tok[i] = 0xFFFFFFFFu;
    std::vector<std::pair<uint32_t, uint32_t>> non_ascii_chars;
    for (uint32_t tid = 0; tid < c.vocab_size; ++tid) {
        if (tid == c.pad_id || tid == c.bos_id || tid == c.rev_bos_id || tid == c.eos_id) continue;
        if (c.version >= 4 && tid == c.utf8_vec_id) continue;
        if (c.version < 4 && byte_set[tid]) continue;
        uint32_t s = voff[tid], e = voff[tid + 1];
        uint32_t cp = 0;
        if (decode_single_utf8(vbytes + s, e - s, cp)) {
            if (cp < 128) c.ascii_to_tok[cp] = tid;
            else non_ascii_chars.push_back({cp, tid});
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

    if (c.version >= 5) {
        c.vocab_offsets = voff;
        c.vocab_bytes.assign(vbytes, vbytes + vlen);
        c.first_char_max_len.assign(65536, 1);
        uint32_t kcap = next_pow2(c.vocab_size * 2 + 64);
        c.chunk_mask = kcap - 1;
        c.chunk_table.assign(kcap, UINT64_MAX);
        for (uint32_t tid = 0; tid < c.vocab_size; ++tid) {
            if (tid == c.pad_id || tid == c.bos_id || tid == c.rev_bos_id || tid == c.eos_id || tid == c.utf8_vec_id) continue;
            uint32_t s = voff[tid], e = voff[tid + 1];
            if (e <= s) continue;
            // Count UTF-8 codepoints and record first-char max len for BMP
            uint32_t p = s, clen = 0, first_cp = 0;
            while (p < e) {
                uint8_t b0 = vbytes[p];
                uint32_t step = 1, cp = b0;
                if (b0 < 0x80) { step = 1; cp = b0; }
                else if ((b0 & 0xE0) == 0xC0 && p + 1 < e) { step = 2; cp = ((b0 & 0x1Fu) << 6) | (vbytes[p + 1] & 0x3Fu); }
                else if ((b0 & 0xF0) == 0xE0 && p + 2 < e) { step = 3; cp = ((b0 & 0x0Fu) << 12) | ((vbytes[p + 1] & 0x3Fu) << 6) | (vbytes[p + 2] & 0x3Fu); }
                else if ((b0 & 0xF8) == 0xF0 && p + 3 < e) { step = 4; cp = ((b0 & 0x07u) << 18) | ((vbytes[p + 1] & 0x3Fu) << 12) | ((vbytes[p + 2] & 0x3Fu) << 6) | (vbytes[p + 3] & 0x3Fu); }
                if (clen == 0) first_cp = cp;
                clen++;
                p += step;
            }
            if (clen > 1 && first_cp < 65536u) {
                uint8_t clamped = (uint8_t)(clen > 32u ? 32u : clen);
                if (clamped > c.first_char_max_len[first_cp]) c.first_char_max_len[first_cp] = clamped;
            }
            uint32_t h = hash_chunk_bytes_dev(vbytes + s, e - s);
            uint32_t idx = h & c.chunk_mask;
            while (true) {
                if (c.chunk_table[idx] == UINT64_MAX) {
                    c.chunk_table[idx] = (uint64_t)h | ((uint64_t)tid << 32);
                    break;
                }
                idx = (idx + 1) & c.chunk_mask;
            }
        }
    }
    return true;
}

// =============================================================================
// Shared Host/Device UTF-8 & CTOK v1..v4 Pretokenizer (Bit-Exact with Rust `ctok`)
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
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'
        || c == 0x0085u || c == 0x00A0u || c == 0x1680u
        || (c >= 0x2000u && c <= 0x200Au) || c == 0x2028u || c == 0x2029u
        || c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
}
__host__ __device__ static inline bool is_ascii_alpha(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
__host__ __device__ static inline uint8_t to_ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}
__host__ __device__ static inline bool is_hira_core(uint32_t c) { return c >= 0x3041u && c <= 0x3096u; }
__host__ __device__ static inline bool is_kata_core(uint32_t c) { return c >= 0x30A1u && c <= 0x30FAu; }
__host__ __device__ static inline bool is_kanji_core(uint32_t c) { return c >= 0x4E00u && c <= 0x9FFFu; }
__host__ __device__ static inline bool is_hira_or_bar(uint32_t c) { return is_hira_core(c) || c == 0x30FCu; }
__host__ __device__ static inline bool is_kata_or_bar(uint32_t c) { return is_kata_core(c) || c == 0x30FCu; }
__host__ __device__ static inline bool is_kanji_ext(uint32_t c) {
    return is_kanji_core(c) || (c >= 0xF900u && c <= 0xFAFFu) || c == 0x3005u || c == 0x3006u || c == 0x30F5u || c == 0x30F6u;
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
__host__ __device__ static inline bool is_v3_ja_content(uint32_t c) {
    return c >= 128 && !is_ws_cp(c) && !is_digit_cp(c) && !is_v2_punct(c);
}
__host__ __device__ static inline bool is_v4_punct_or_symbol(uint32_t c) {
    if (is_v2_punct(c)) return true;
    switch (c) {
        case 0xFFE5u: case 0xFF05u: case 0xFF0Bu: case 0xFF0Du: case 0xFF1Du: case 0xFF0Fu:
        case 0xFF20u: case 0xFF03u: case 0xFF04u: case 0x203Bu: case 0x3012u:
        case 0x2192u: case 0x2190u: case 0x2191u: case 0x2193u: case 0x00D7u: case 0x00F7u:
        case 0x00B1u: case 0x2252u: case 0x2260u: case 0x2266u: case 0x2267u: case 0x221Eu:
        case 0x2103u: case 0x2018u: case 0x2019u: case 0x201Cu: case 0x201Du:
        case 0x25CBu: case 0x25CFu: case 0x25B3u: case 0x25B2u: case 0x25A1u: case 0x25A0u:
        case 0x25CEu: case 0x2605u: case 0x2606u: case 0x266Au:
            return true;
        default: return false;
    }
}
__host__ __device__ static inline bool is_v4_ja_script(uint32_t c) {
    return (c >= 0x3041u && c <= 0x3096u)
        || (c >= 0x30A1u && c <= 0x30FAu)
        || (c >= 0x4E00u && c <= 0x9FFFu)
        || (c >= 0x3400u && c <= 0x4DBFu)
        || (c >= 0xF900u && c <= 0xFAFFu)
        || (c >= 0x20000u && c <= 0x323AFu)
        || (c >= 0xFF66u && c <= 0xFF9Fu)
        || c == 0x30FCu || c == 0x3005u || c == 0x3006u || c == 0x30F5u || c == 0x30F6u
        || c == 0x30FDu || c == 0x30FEu || c == 0x309Du || c == 0x309Eu;
}

__host__ __device__ static inline uint32_t pretok_v3_ascii_next(
    const uint8_t* bytes, uint32_t line_start, uint32_t pos, uint32_t end, bool at_ls, bool& next_ls
) {
    uint8_t b0 = bytes[pos];
    next_ls = false;

    if (at_ls && (b0 == ' ' || b0 == '\t')) {
        uint32_t cap = (b0 == ' ') ? 16u : 8u;
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < cap && bytes[cur] == b0) cur++;
        return cur - pos;
    }
    if (b0 == '\r') {
        next_ls = true;
        return (pos + 1 < end && bytes[pos + 1] == '\n') ? 2u : 1u;
    }
    if (b0 == '\n') {
        next_ls = true;
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 4u && bytes[cur] == '\n') cur++;
        return cur - pos;
    }
    if (b0 == '\'' && pos > line_start && is_ascii_alpha(bytes[pos - 1])) {
        uint32_t rem = end - pos;
        if (rem >= 3) {
            uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
            uint8_t b2 = to_ascii_lower(bytes[pos + 2]);
            bool after_a = (rem > 3) && is_ascii_alpha(bytes[pos + 3]);
            if (!after_a && ((b1 == 'r' && b2 == 'e') || (b1 == 'v' && b2 == 'e') || (b1 == 'l' && b2 == 'l'))) {
                return 3u;
            }
        }
        if (rem >= 2) {
            uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
            bool after_a = (rem > 2) && is_ascii_alpha(bytes[pos + 2]);
            if (!after_a && (b1 == 's' || b1 == 't' || b1 == 'm' || b1 == 'd')) {
                return 2u;
            }
        }
    }
    if (b0 == ' ' && pos + 1 < end && is_ascii_alpha(bytes[pos + 1])) {
        uint32_t cur = pos + 2;
        while (cur < end && (cur - pos) < 32u && is_ascii_alpha(bytes[cur])) cur++;
        return cur - pos;
    }
    if (b0 == ' ' || b0 == '\t') {
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 16u && (bytes[cur] == ' ' || bytes[cur] == '\t')) cur++;
        if (cur - pos > 1 && bytes[cur - 1] == ' ' && cur < end && is_ascii_alpha(bytes[cur])) {
            cur--;
        }
        return cur - pos;
    }
    if (is_ascii_alpha(b0)) {
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 32u && is_ascii_alpha(bytes[cur])) cur++;
        return cur - pos;
    }
    if (b0 >= '0' && b0 <= '9') return 1u;

    uint32_t rem = end - pos;
    if (rem >= 3 && bytes[pos] == '.' && bytes[pos + 1] == '.' && (bytes[pos + 2] == '.' || bytes[pos + 2] == '=')) {
        return 3u;
    }
    if (rem >= 2) {
        uint8_t b1 = bytes[pos + 1];
        if ((b0 == '=' && (b1 == '=' || b1 == '>'))
            || (b0 == '!' && b1 == '=')
            || (b0 == '<' && (b1 == '=' || b1 == '<'))
            || (b0 == '>' && (b1 == '=' || b1 == '>'))
            || (b0 == '-' && (b1 == '>' || b1 == '='))
            || (b0 == ':' && b1 == ':')
            || (b0 == '&' && b1 == '&')
            || (b0 == '|' && b1 == '|')
            || (b0 == '+' && b1 == '=')
            || (b0 == '*' && (b1 == '=' || b1 == '/' || b1 == '*'))
            || (b0 == '/' && (b1 == '=' || b1 == '/' || b1 == '*'))
            || (b0 == '?' && (b1 == '?' || b1 == '.'))) {
            return 2u;
        }
    }
    return 1u;
}

__host__ __device__ static inline bool is_ascii_ident(uint32_t c) {
    return is_ascii_alpha(c) || c == '_';
}

__host__ __device__ static inline uint32_t pretok_v4_ascii_next(
    const uint8_t* bytes, uint32_t line_start, uint32_t pos, uint32_t end, bool at_ls, bool& next_ls
) {
    uint8_t b0 = bytes[pos];
    next_ls = false;

    if (at_ls && (b0 == ' ' || b0 == '\t')) {
        uint32_t cap = (b0 == ' ') ? 16u : 8u;
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < cap && bytes[cur] == b0) cur++;
        return cur - pos;
    }
    if (b0 == '\r') {
        next_ls = true;
        return (pos + 1 < end && bytes[pos + 1] == '\n') ? 2u : 1u;
    }
    if (b0 == '\n') {
        next_ls = true;
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 4u && bytes[cur] == '\n') cur++;
        return cur - pos;
    }
    if (b0 == '\'' && pos > line_start && is_ascii_alpha(bytes[pos - 1])) {
        uint32_t rem = end - pos;
        if (rem >= 3) {
            uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
            uint8_t b2 = to_ascii_lower(bytes[pos + 2]);
            bool after_a = (rem > 3) && is_ascii_alpha(bytes[pos + 3]);
            if (!after_a && ((b1 == 'r' && b2 == 'e') || (b1 == 'v' && b2 == 'e') || (b1 == 'l' && b2 == 'l'))) {
                return 3u;
            }
        }
        if (rem >= 2) {
            uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
            bool after_a = (rem > 2) && is_ascii_alpha(bytes[pos + 2]);
            if (!after_a && (b1 == 's' || b1 == 't' || b1 == 'm' || b1 == 'd')) {
                return 2u;
            }
        }
    }
    if (b0 == ' ' && pos + 1 < end && is_ascii_ident(bytes[pos + 1])) {
        uint32_t cur = pos + 2;
        while (cur < end && (cur - pos) < 32u && is_ascii_ident(bytes[cur])) cur++;
        return cur - pos;
    }
    if (b0 == ' ' && pos + 1 < end) {
        uint32_t rem = end - pos;
        uint8_t b1 = bytes[pos + 1];
        if (rem >= 3) {
            uint8_t b2 = bytes[pos + 2];
            if ((b1 == '=' && (b2 == '=' || b2 == '>'))
                || (b1 == '!' && b2 == '=')
                || (b1 == '<' && b2 == '=')
                || (b1 == '>' && b2 == '=')
                || (b1 == '-' && (b2 == '>' || b2 == '='))
                || (b1 == '&' && b2 == '&')
                || (b1 == '|' && b2 == '|')
                || (b1 == '+' && b2 == '=')
                || (b1 == '*' && b2 == '=')
                || (b1 == '/' && (b2 == '=' || b2 == '/' || b2 == '*'))
                || (b1 == ':' && b2 == ':')
                || (b1 == '.' && b2 == '.')
                || (b1 == '(' && b2 == ')')
                || (b1 == '[' && b2 == ']')
                || (b1 == '{' && b2 == '}')) {
                return 3u;
            }
        }
        if (b1 == '{' || b1 == '}' || b1 == '(' || b1 == ')' || b1 == '[' || b1 == ']'
            || b1 == '=' || b1 == '+' || b1 == '-' || b1 == '*' || b1 == '/'
            || b1 == '<' || b1 == '>' || b1 == '&' || b1 == '|' || b1 == '!'
            || b1 == '?' || b1 == ':' || b1 == ';' || b1 == '"' || b1 == '\''
            || b1 == '#' || b1 == '@' || b1 == '$') {
            return 2u;
        }
    }
    if (b0 == ' ' || b0 == '\t') {
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 16u && (bytes[cur] == ' ' || bytes[cur] == '\t')) cur++;
        if (cur - pos > 1 && bytes[cur - 1] == ' ' && cur < end && is_ascii_ident(bytes[cur])) {
            cur--;
        }
        return cur - pos;
    }
    if (is_ascii_ident(b0)) {
        uint32_t cur = pos + 1;
        while (cur < end && (cur - pos) < 32u && is_ascii_ident(bytes[cur])) cur++;
        return cur - pos;
    }
    if (b0 >= '0' && b0 <= '9') return 1u;

    uint32_t rem = end - pos;
    if (rem >= 3) {
        if ((bytes[pos] == '.' && bytes[pos + 1] == '.' && (bytes[pos + 2] == '.' || bytes[pos + 2] == '='))
            || (bytes[pos] == '(' && bytes[pos + 1] == ')' && bytes[pos + 2] == ';')) {
            return 3u;
        }
    }
    if (rem >= 2) {
        uint8_t b1 = bytes[pos + 1];
        if (b1 == '\n' && (b0 == ';' || b0 == ',' || b0 == '{' || b0 == '}' || b0 == ')' || b0 == ':')) {
            next_ls = true;
            return 2u;
        }
        if ((b0 == '=' && (b1 == '=' || b1 == '>'))
            || (b0 == '!' && b1 == '=')
            || (b0 == '<' && (b1 == '=' || b1 == '<'))
            || (b0 == '>' && (b1 == '=' || b1 == '>'))
            || (b0 == '-' && (b1 == '>' || b1 == '='))
            || (b0 == ':' && b1 == ':')
            || (b0 == '&' && b1 == '&')
            || (b0 == '|' && b1 == '|')
            || (b0 == '+' && b1 == '=')
            || (b0 == '*' && (b1 == '=' || b1 == '/' || b1 == '*'))
            || (b0 == '/' && (b1 == '=' || b1 == '/' || b1 == '*'))
            || (b0 == '?' && (b1 == '?' || b1 == '.'))
            || (b0 == '(' && (b1 == ')' || b1 == '"'))
            || (b0 == '[' && b1 == ']')
            || (b0 == '{' && b1 == '}')
            || (b0 == ')' && (b1 == ';' || b1 == ',' || b1 == '.' || b1 == '{'))
            || (b0 == ']' && (b1 == ';' || b1 == ',' || b1 == '.'))
            || (b0 == '}' && (b1 == ';' || b1 == ','))
            || (b0 == '"' && (b1 == ',' || b1 == ';' || b1 == ')' || b1 == ']' || b1 == '}' || b1 == ':'))) {
            return 2u;
        }
    }
    return 1u;
}

__host__ __device__ static inline bool is_v5_ja_punct(uint32_t c) {
    switch (c) {
        case 0x3001u: case 0x3002u: case 0xFF01u: case 0xFF1Fu:
        case 0x300Cu: case 0x300Du: case 0x300Eu: case 0x300Fu:
        case 0xFF08u: case 0xFF09u: case 0x3010u: case 0x3011u:
        case 0x30FBu: case 0xFF1Au:
            return true;
        default: return false;
    }
}
__host__ __device__ static inline bool is_v5_ja_run(uint32_t c) {
    return is_v4_ja_script(c) || is_v5_ja_punct(c);
}

__host__ __device__ static inline uint32_t match_v5_en_contraction(
    const uint8_t* bytes, uint32_t pos, uint32_t end
) {
    if (pos >= end || bytes[pos] != '\'') return 0u;
    uint32_t rem = end - pos;
    if (rem >= 3u) {
        uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
        uint8_t b2 = to_ascii_lower(bytes[pos + 2]);
        bool after_a = (rem > 3u) && is_ascii_alpha(bytes[pos + 3]);
        if (!after_a && ((b1 == 'r' && b2 == 'e') || (b1 == 'v' && b2 == 'e') || (b1 == 'l' && b2 == 'l'))) {
            return 3u;
        }
    }
    if (rem >= 2u) {
        uint8_t b1 = to_ascii_lower(bytes[pos + 1]);
        bool after_a = (rem > 2u) && is_ascii_alpha(bytes[pos + 2]);
        if (!after_a && (b1 == 's' || b1 == 't' || b1 == 'm' || b1 == 'd')) {
            return 2u;
        }
    }
    return 0u;
}

__host__ __device__ static inline bool is_v5_en_sentence_punct(uint8_t b) {
    return b == '.' || b == ',' || b == '?' || b == '!';
}

__host__ __device__ static inline bool is_v5_ascii_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

__host__ __device__ static inline uint32_t pretok_v5_ascii_next(
    const uint8_t* bytes, uint32_t line_start, uint32_t pos, uint32_t end, bool at_ls, bool& next_ls
) {
    uint8_t b0 = bytes[pos];
    // Bit-packed multi-digit range-run segmentation (bit-exact with Rust pretokenize_v5_ascii_next):
    // 1 digit -> single vocab token; 2..=7 -> 1 packed token; >= 8 -> R2L 6-digit chunks.
    if ((uint8_t)(b0 - (uint8_t)'0') < 10u) {
        next_ls = false;
        uint32_t cur = pos + 1u;
        while (cur < end && (uint8_t)(bytes[cur] - (uint8_t)'0') < 10u) {
            cur++;
        }
        uint32_t run_len = cur - pos;
        if (run_len <= 7u) return run_len;
        uint32_t rem = run_len % 6u;
        return (rem == 0u) ? 6u : rem;
    }
    bool starts_en = (!at_ls && b0 == ' ' && pos + 1 < end && is_ascii_alpha(bytes[pos + 1]))
        || is_ascii_alpha(b0);
    if (!starts_en) {
        return pretok_v4_ascii_next(bytes, line_start, pos, end, at_ls, next_ls);
    }
    next_ls = false;

    uint32_t cur = (b0 == ' ') ? (pos + 1) : pos;
    bool has_underscore = false;
    while (cur < end && (cur - pos) < 32u && is_ascii_ident(bytes[cur])) {
        if (bytes[cur] == '_') has_underscore = true;
        cur++;
    }
    if (has_underscore) return cur - pos;

    uint32_t clen = match_v5_en_contraction(bytes, cur, end);
    if (clen > 0u && (cur + clen - pos) <= 32u) cur += clen;

    if (cur < end && is_v5_en_sentence_punct(bytes[cur])
        && (cur + 1 == end || is_v5_ascii_ws(bytes[cur + 1]))
        && (cur + 1 - pos) <= 32u) {
        return cur + 1 - pos;
    }

    while (cur + 1 < end && bytes[cur] == ' ' && is_ascii_alpha(bytes[cur + 1])) {
        uint32_t next = cur + 1;
        bool next_has_us = false;
        while (next < end && (next - pos) <= 32u && is_ascii_ident(bytes[next])) {
            if (bytes[next] == '_') { next_has_us = true; break; }
            next++;
        }
        if (next_has_us || (next - pos) > 32u) break;
        uint32_t nclen = match_v5_en_contraction(bytes, next, end);
        if (nclen > 0u && (next + nclen - pos) <= 32u) next += nclen;
        bool stop_after = false;
        if (next < end && is_v5_en_sentence_punct(bytes[next])
            && (next + 1 == end || is_v5_ascii_ws(bytes[next + 1]))
            && (next + 1 - pos) <= 32u) {
            next++;
            stop_after = true;
        }
        cur = next;
        if (stop_after) break;
    }
    return cur - pos;
}

__host__ __device__ static inline uint32_t pretok_next_chunk(
    const uint8_t* text, uint32_t line_start, uint32_t pos, uint32_t end, uint32_t version, bool at_ls, bool& next_ls
) {
    next_ls = false;
    if (version >= 3) {
        if (text[pos] < 128) {
            if (version >= 5) {
                return pretok_v5_ascii_next(text, line_start, pos, end, at_ls, next_ls);
            }
            if (version >= 4) {
                return pretok_v4_ascii_next(text, line_start, pos, end, at_ls, next_ls);
            }
            return pretok_v3_ascii_next(text, line_start, pos, end, at_ls, next_ls);
        }
        uint32_t clen = 0;
        uint32_t c0 = next_utf8(text, pos, end, clen);
        if (version >= 5) {
            if (is_v5_ja_run(c0)) {
                uint32_t cur = pos + clen, cnt = 1;
                while (cur < end && cnt < 32) {
                    uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                    if (!is_v5_ja_run(cp)) break;
                    cur += l; cnt++;
                }
                return cur - pos;
            }
            if (is_digit_cp(c0) || is_v4_punct_or_symbol(c0)) return clen;
            if (is_ws_cp(c0)) {
                uint32_t cur = pos + clen, cnt = 1;
                while (cur < end && cnt < 8) {
                    uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                    if (cp < 128 || !is_ws_cp(cp)) break;
                    cur += l; cnt++;
                }
                return cur - pos;
            }
            return clen;
        }
        if (version >= 4) {
            if (is_digit_cp(c0) || is_v4_punct_or_symbol(c0)) return clen;
            if (is_ws_cp(c0)) {
                uint32_t cur = pos + clen, cnt = 1;
                while (cur < end && cnt < 8) {
                    uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                    if (cp < 128 || !is_ws_cp(cp)) break;
                    cur += l; cnt++;
                }
                return cur - pos;
            }
            if (is_v4_ja_script(c0)) {
                uint32_t cur = pos + clen, cnt = 1;
                while (cur < end && cnt < 32) {
                    uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                    if (!is_v4_ja_script(cp)) break;
                    cur += l; cnt++;
                }
                return cur - pos;
            }
            return clen;
        } else {
            if (is_digit_cp(c0) || is_v2_punct(c0)) return clen;
            if (is_ws_cp(c0)) {
                uint32_t cur = pos + clen, cnt = 1;
                while (cur < end && cnt < 8) {
                    uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                    if (cp < 128 || !is_ws_cp(cp)) break;
                    cur += l; cnt++;
                }
                return cur - pos;
            }
            uint32_t cur = pos + clen, cnt = 1;
            while (cur < end && cnt < 32) {
                uint32_t l = 0, cp = next_utf8(text, cur, end, l);
                if (!is_v3_ja_content(cp)) break;
                cur += l; cnt++;
            }
            return cur - pos;
        }
    }

    uint32_t clen = 0;
    uint32_t c0 = next_utf8(text, pos, end, clen);
    uint32_t cur = pos + clen;
    if (is_digit_cp(c0)) return clen;
    if (version == 2) {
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

__host__ __device__ static inline uint32_t lookup_char_tbl(
    uint32_t cp, const uint32_t* ascii_lut, const uint64_t* char_tbl, uint32_t char_mask, uint32_t char_shift
) {
    if (cp < 128) return ascii_lut[cp];
    uint32_t idx = (cp * 0x9E3779B1u >> char_shift) & char_mask;
    while (true) {
        uint64_t e = char_tbl[idx];
        if (e == UINT64_MAX) return 0xFFFFFFFFu;
        if ((uint32_t)e == cp) return (uint32_t)(e >> 32);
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
        if (e == UINT64_MAX) return 0xFFFFu;
        if ((uint32_t)e == key) return (uint32_t)(e >> 32);
        idx = (idx + 1) & merge_mask;
    }
}

// =============================================================================
// GPU Kernels (Per-Engine Device Tables — Multi-Model & Multi-GPU Safe!)
// =============================================================================
struct ChunkDesc {
    uint32_t off;
    uint16_t len;
    uint16_t _pad;
};

__global__ void ctok_pretok_count_kernel(
    const uint8_t* __restrict__ text,
    const uint32_t* __restrict__ line_offs,
    uint32_t n_lines,
    uint32_t version,
    uint32_t* __restrict__ line_chunk_counts
) {
    uint32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
    if (lid >= n_lines) return;
    uint32_t s = line_offs[lid];
    uint32_t e = line_offs[lid + 1];
    uint32_t p = s, n_c = 0;
    bool at_ls = true;
    while (p < e) {
        bool nls = false;
        p += pretok_next_chunk(text, s, p, e, version, at_ls, nls);
        at_ls = nls;
        n_c++;
    }
    line_chunk_counts[lid] = n_c;
}

__global__ void ctok_pretok_emit_ordered_kernel(
    const uint8_t* __restrict__ text,
    const uint32_t* __restrict__ line_offs,
    const uint32_t* __restrict__ line_chunk_offs,
    uint32_t n_lines,
    uint32_t version,
    ChunkDesc* __restrict__ chunks_out
) {
    uint32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
    if (lid >= n_lines) return;
    uint32_t s = line_offs[lid];
    uint32_t e = line_offs[lid + 1];
    uint32_t base = line_chunk_offs[lid];
    uint32_t p = s, k = 0;
    bool at_ls = true;
    while (p < e) {
        bool nls = false;
        uint32_t cl = pretok_next_chunk(text, s, p, e, version, at_ls, nls);
        chunks_out[base + k] = {p, (uint16_t)cl, 0};
        p += cl;
        at_ls = nls;
        k++;
    }
}

// Fast unordered single-pass pretok for pure throughput benchmark
__global__ void ctok_pretok_fast_kernel(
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
    uint32_t p = s, n_c = 0;
    bool at_ls = true;
    while (p < e) {
        bool nls = false;
        p += pretok_next_chunk(text, s, p, e, version, at_ls, nls);
        at_ls = nls;
        n_c++;
    }
    if (n_c == 0) return;
    uint32_t base = atomicAdd(chunk_count, n_c);
    p = s;
    uint32_t k = 0;
    at_ls = true;
    while (p < e) {
        bool nls = false;
        uint32_t cl = pretok_next_chunk(text, s, p, e, version, at_ls, nls);
        chunks_out[base + k] = {p, (uint16_t)cl, 0};
        p += cl;
        at_ls = nls;
        k++;
    }
}

__global__ void ctok_bpe_warp_kernel(
    const uint8_t* __restrict__ text,
    const ChunkDesc* __restrict__ chunks,
    uint32_t n_chunks,
    uint32_t version,
    uint32_t utf8_vec_id,
    const uint32_t* __restrict__ ascii_lut,
    const uint16_t* __restrict__ byte_lut,
    const uint64_t* __restrict__ char_tbl, uint32_t char_mask, uint32_t char_shift,
    const uint64_t* __restrict__ merge_tbl, uint32_t merge_mask, uint32_t merge_shift,
    uint32_t* __restrict__ out_toks,
    uint32_t* __restrict__ out_lens,
    uint32_t max_toks_per_chunk,
    uint32_t* __restrict__ overflow_flag
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (warp_id >= n_chunks) return;

    ChunkDesc cd = chunks[warp_id];
    uint32_t s = cd.off;
    uint32_t e = s + cd.len;

    __shared__ uint16_t s_init[8][64];
    uint32_t wid_in_blk = threadIdx.x >> 5;
    uint32_t n_tok = 0;
    if (lane == 0) {
        uint32_t p = s;
        while (p < e) {
            uint32_t cl = 0;
            uint32_t cp = next_utf8(text, p, e, cl);
            uint32_t tid = lookup_char_tbl(cp, ascii_lut, char_tbl, char_mask, char_shift);
            if (tid != 0xFFFFFFFFu) {
                if (n_tok < 64) s_init[wid_in_blk][n_tok] = (uint16_t)tid;
                else if (n_tok < max_toks_per_chunk) out_toks[(size_t)warp_id * max_toks_per_chunk + n_tok] = tid;
                n_tok++;
            } else if (version >= 4) {
                if (n_tok < 64) s_init[wid_in_blk][n_tok] = (uint16_t)utf8_vec_id;
                else if (n_tok < max_toks_per_chunk) out_toks[(size_t)warp_id * max_toks_per_chunk + n_tok] = utf8_vec_id;
                n_tok++;
            } else {
                for (uint32_t bi = 0; bi < cl; ++bi) {
                    uint16_t bt = byte_lut[text[p + bi]];
                    if (n_tok < 64) s_init[wid_in_blk][n_tok] = bt;
                    else if (n_tok < max_toks_per_chunk) out_toks[(size_t)warp_id * max_toks_per_chunk + n_tok] = bt;
                    n_tok++;
                }
            }
            p += cl;
        }
    }
    n_tok = __shfl_sync(0xFFFFFFFFu, n_tok, 0);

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

            bool is_match = (lane + 1 < n_tok) && (tok == bp0) && (next_tok == bp1);
            uint32_t mmask = __ballot_sync(0xFFFFFFFFu, is_match);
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
            uint32_t killed = merge_starts << 1;
            bool i_start = ((merge_starts >> lane) & 1u) != 0;
            bool i_killed = ((killed >> lane) & 1u) != 0;
            uint16_t new_val = i_start ? bab : tok;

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
            out_toks[(size_t)warp_id * max_toks_per_chunk + lane] = tok;
        }
        if (lane == 0) {
            out_lens[warp_id] = n_tok;
        }
        return;
    }

    if (lane == 0) {
        // A chunk whose initial tokens exceed the per-chunk slot cannot be encoded exactly
        // (only possible for legacy ver<=3 models). Flag it so callers fail loudly instead of
        // silently returning truncated output.
        if (n_tok > max_toks_per_chunk) atomicOr(overflow_flag, 1u);
        uint32_t* buf = out_toks + (size_t)warp_id * max_toks_per_chunk;
        uint32_t lim = n_tok < max_toks_per_chunk ? n_tok : max_toks_per_chunk;
        for (uint32_t i = 0; i < (lim < 64 ? lim : 64); ++i) buf[i] = s_init[wid_in_blk][i];
        while (lim >= 2) {
            uint32_t best_rank = 0xFFFFu;
            uint16_t bp0 = 0, bp1 = 0, bab = 0;
            for (uint32_t i = 0; i + 1 < lim; ++i) {
                uint32_t res = lookup_merge_tbl((uint16_t)buf[i], (uint16_t)buf[i + 1], merge_tbl, merge_mask, merge_shift);
                uint32_t rk = res & 0xFFFFu;
                if (rk < best_rank) {
                    best_rank = rk;
                    bab = (uint16_t)(res >> 16);
                    bp0 = (uint16_t)buf[i]; bp1 = (uint16_t)buf[i + 1];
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

__host__ __device__ static inline uint32_t lookup_piece_fnv_dev(
    const uint8_t* piece, uint32_t plen, uint32_t fnv_state,
    const uint64_t* __restrict__ chunk_tbl, uint32_t chunk_mask,
    const uint32_t* __restrict__ voff, const uint8_t* __restrict__ vbytes
) {
    uint32_t h = fnv_finalize(fnv_state);
    uint32_t idx = h & chunk_mask;
    while (true) {
        uint64_t entry = chunk_tbl[idx];
        if (entry == UINT64_MAX) return 0xFFFFFFFFu;
        if ((uint32_t)entry == h) {
            uint32_t tid = (uint32_t)(entry >> 32);
            uint32_t vs = voff[tid];
            uint32_t ve = voff[tid + 1];
            if (ve - vs == plen) {
                bool eq = true;
                for (uint32_t k = 0; k < plen; ++k) {
                    if (vbytes[vs + k] != piece[k]) { eq = false; break; }
                }
                if (eq) return tid;
            }
        }
        idx = (idx + 1u) & chunk_mask;
    }
}

__host__ __device__ static inline uint32_t encode_chunk_dp_common(
    const uint8_t* text, uint32_t s, uint32_t clen,
    uint32_t utf8_vec_id,
    const uint32_t* __restrict__ ascii_lut,
    const uint64_t* __restrict__ char_tbl, uint32_t char_mask, uint32_t char_shift,
    const uint64_t* __restrict__ chunk_tbl, uint32_t chunk_mask,
    const uint32_t* __restrict__ voff, const uint8_t* __restrict__ vbytes,
    const uint8_t* __restrict__ first_max,
    uint32_t* out_dst
) {
    if (clen == 0) return 0;
    // Fast path: O(1) bit-packed multi-digit range run (2..=7 ASCII digits -> 1 <UTF8_VEC> token)
    if (clen >= 2u && clen <= 7u && (uint8_t)(text[s] - (uint8_t)'0') < 10u) {
        bool all_digits = true;
        for (uint32_t k = 1u; k < clen; ++k) {
            if ((uint8_t)(text[s + k] - (uint8_t)'0') >= 10u) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            out_dst[0] = utf8_vec_id;
            return 1u;
        }
    }
    // Fast path: O(1) whole-chunk lookup
    {
        uint32_t h = 0x811C9DC5u;
        for (uint32_t k = 0; k < clen; ++k) {
            h ^= (uint32_t)text[s + k];
            h *= 0x01000193u;
        }
        uint32_t whole = lookup_piece_fnv_dev(text + s, clen, h, chunk_tbl, chunk_mask, voff, vbytes);
        if (whole != 0xFFFFFFFFu) {
            out_dst[0] = whole;
            return 1u;
        }
    }

    uint32_t offs[33];
    uint32_t cps[32];
    uint32_t singles[32];
    uint32_t l = 0;
    uint32_t p = 0;
    while (p < clen && l < 32u) {
        uint32_t step = 0;
        uint32_t cp = next_utf8(text, s + p, s + clen, step);
        offs[l] = p;
        cps[l] = cp;
        uint32_t tid = lookup_char_tbl(cp, ascii_lut, char_tbl, char_mask, char_shift);
        singles[l] = (tid != 0xFFFFFFFFu) ? tid : utf8_vec_id;
        l++;
        p += step;
    }
    offs[l] = clen;
    if (l == 0) return 0;
    if (l == 1) {
        out_dst[0] = singles[0];
        return 1u;
    }

    uint16_t dp_cost[33];
    uint8_t dp_len[32];
    uint32_t dp_tid[32];
    dp_cost[l] = 0;

    for (int i = (int)l - 1; i >= 0; --i) {
        uint16_t best_cost = (uint16_t)(1u + dp_cost[i + 1]);
        uint8_t best_len = 1;
        uint32_t best_tid = singles[i];

        uint32_t cp0 = cps[i];
        uint32_t max_l = (cp0 < 65536u) ? (uint32_t)first_max[cp0] : 1u;
        if (max_l > l - (uint32_t)i) max_l = l - (uint32_t)i;

        if (max_l >= 2u) {
            uint32_t fnv = 0x811C9DC5u;
            for (uint32_t b = offs[i]; b < offs[i + 1]; ++b) {
                fnv ^= (uint32_t)text[s + b];
                fnv *= 0x01000193u;
            }
            for (uint32_t len = 2u; len <= max_l; ++len) {
                uint32_t b0 = offs[i + len - 1];
                uint32_t b1 = offs[i + len];
                for (uint32_t b = b0; b < b1; ++b) {
                    fnv ^= (uint32_t)text[s + b];
                    fnv *= 0x01000193u;
                }
                uint16_t cand_cost = (uint16_t)(1u + dp_cost[i + len]);
                if (cand_cost <= best_cost) {
                    uint32_t tid = lookup_piece_fnv_dev(
                        text + s + offs[i], b1 - offs[i], fnv,
                        chunk_tbl, chunk_mask, voff, vbytes
                    );
                    if (tid != 0xFFFFFFFFu && (cand_cost < best_cost || tid < best_tid)) {
                        best_cost = cand_cost;
                        best_len = (uint8_t)len;
                        best_tid = tid;
                    }
                }
            }
        }
        dp_cost[i] = best_cost;
        dp_len[i] = best_len;
        dp_tid[i] = best_tid;
    }

    uint32_t out_n = 0;
    uint32_t idx = 0;
    while (idx < l) {
        out_dst[out_n++] = dp_tid[idx];
        idx += dp_len[idx];
    }
    return out_n;
}

__global__ void ctok_dp_chunk_kernel(
    const uint8_t* __restrict__ text,
    const ChunkDesc* __restrict__ chunks,
    uint32_t n_chunks,
    uint32_t utf8_vec_id,
    const uint32_t* __restrict__ ascii_lut,
    const uint64_t* __restrict__ char_tbl, uint32_t char_mask, uint32_t char_shift,
    const uint64_t* __restrict__ chunk_tbl, uint32_t chunk_mask,
    const uint32_t* __restrict__ voff, const uint8_t* __restrict__ vbytes,
    const uint8_t* __restrict__ first_max,
    uint32_t* __restrict__ out_toks,
    uint32_t* __restrict__ out_lens,
    uint32_t max_toks_per_chunk
) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_chunks) return;
    ChunkDesc cd = chunks[cid];
    uint32_t* dst = out_toks + (size_t)cid * max_toks_per_chunk;
    out_lens[cid] = encode_chunk_dp_common(
        text, cd.off, cd.len, utf8_vec_id,
        ascii_lut, char_tbl, char_mask, char_shift,
        chunk_tbl, chunk_mask, voff, vbytes, first_max,
        dst
    );
}

// =============================================================================
// Persistent Engine Handle & C API Implementation
// =============================================================================
struct CtokCudaEngine {
    int device_id = 0;
    CtokHost host;
    uint32_t* d_ascii = nullptr;
    uint16_t* d_byte = nullptr;
    uint64_t* d_char = nullptr;
    uint64_t* d_merge = nullptr;
    // ver >= 5 (DP mode)
    uint32_t* d_voff = nullptr;
    uint8_t* d_vbytes = nullptr;
    uint64_t* d_chunk_tbl = nullptr;
    uint8_t* d_first_max = nullptr;
};

CTOK_CUDA_API int ctok_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

CTOK_CUDA_API int ctok_cuda_device_info(int device_id, char* buf, size_t buf_len) {
    if (!buf || buf_len == 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -2;
    snprintf(buf, buf_len, "%s (sm_%d%d, %d SMs, L2=%.1f MB, VRAM=%.1f GB)",
             prop.name, prop.major, prop.minor, prop.multiProcessorCount,
             prop.l2CacheSize / 1048576.0, prop.totalGlobalMem / 1073741824.0);
    return 0;
}

CTOK_CUDA_API CtokCudaEngine* ctok_cuda_create(const char* ctok_path, int device_id) {
    if (!ctok_path) return nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    auto* eng = new CtokCudaEngine();
    eng->device_id = device_id;
    if (!load_ctok_host(ctok_path, eng->host)) {
        delete eng;
        return nullptr;
    }
    if (cudaMalloc(&eng->d_ascii, 128 * sizeof(uint32_t)) != cudaSuccess
        || cudaMalloc(&eng->d_byte, 256 * sizeof(uint16_t)) != cudaSuccess
        || cudaMalloc(&eng->d_char, eng->host.char_table.size() * sizeof(uint64_t)) != cudaSuccess
        || cudaMalloc(&eng->d_merge, eng->host.merge_table.size() * sizeof(uint64_t)) != cudaSuccess) {
        ctok_cuda_destroy(eng);
        return nullptr;
    }
    cudaMemcpy(eng->d_ascii, eng->host.ascii_to_tok, 128 * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_byte, eng->host.byte_to_tok, 256 * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_char, eng->host.char_table.data(), eng->host.char_table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_merge, eng->host.merge_table.data(), eng->host.merge_table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
    if (eng->host.version >= 5) {
        if (cudaMalloc(&eng->d_voff, eng->host.vocab_offsets.size() * sizeof(uint32_t)) != cudaSuccess
            || cudaMalloc(&eng->d_vbytes, eng->host.vocab_bytes.size() * sizeof(uint8_t)) != cudaSuccess
            || cudaMalloc(&eng->d_chunk_tbl, eng->host.chunk_table.size() * sizeof(uint64_t)) != cudaSuccess
            || cudaMalloc(&eng->d_first_max, eng->host.first_char_max_len.size() * sizeof(uint8_t)) != cudaSuccess) {
            ctok_cuda_destroy(eng);
            return nullptr;
        }
        cudaMemcpy(eng->d_voff, eng->host.vocab_offsets.data(), eng->host.vocab_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_vbytes, eng->host.vocab_bytes.data(), eng->host.vocab_bytes.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_chunk_tbl, eng->host.chunk_table.data(), eng->host.chunk_table.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_first_max, eng->host.first_char_max_len.data(), eng->host.first_char_max_len.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
    }
    return eng;
}

CTOK_CUDA_API void ctok_cuda_destroy(CtokCudaEngine* engine) {
    if (!engine) return;
    cudaSetDevice(engine->device_id);
    if (engine->d_ascii) cudaFree(engine->d_ascii);
    if (engine->d_byte) cudaFree(engine->d_byte);
    if (engine->d_char) cudaFree(engine->d_char);
    if (engine->d_merge) cudaFree(engine->d_merge);
    if (engine->d_voff) cudaFree(engine->d_voff);
    if (engine->d_vbytes) cudaFree(engine->d_vbytes);
    if (engine->d_chunk_tbl) cudaFree(engine->d_chunk_tbl);
    if (engine->d_first_max) cudaFree(engine->d_first_max);
    delete engine;
}

CTOK_CUDA_API uint32_t ctok_cuda_version(const CtokCudaEngine* engine) {
    return engine ? engine->host.version : 0;
}

CTOK_CUDA_API uint32_t ctok_cuda_vocab_size(const CtokCudaEngine* engine) {
    return engine ? engine->host.vocab_size : 0;
}

// -----------------------------------------------------------------------------
// Deterministic line-ordered device pipeline shared by `ctok_cuda_encode_batch`
// and `ctok_cuda_bench_batch`, so the benchmarked E2E path is exactly the
// public API path:
//   count chunks/line -> exclusive scan -> emit chunks in line order -> Warp-BPE
//   -> exclusive scan of per-chunk token counts -> compaction into a dense token
//   array + per-line token offsets (all on device).
// -----------------------------------------------------------------------------
__global__ void ctok_compact_kernel(
    const uint32_t* __restrict__ pad_toks,
    const uint32_t* __restrict__ chunk_lens,
    const uint32_t* __restrict__ chunk_offs,
    uint32_t n_chunks,
    uint32_t max_toks_per_chunk,
    uint32_t* __restrict__ dense
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (warp_id >= n_chunks) return;
    uint32_t len = chunk_lens[warp_id];
    uint32_t dst = chunk_offs[warp_id];
    const uint32_t* src = pad_toks + (size_t)warp_id * max_toks_per_chunk;
    for (uint32_t i = lane; i < len; i += 32) dense[dst + i] = src[i];
}

__global__ void ctok_line_tok_offs_kernel(
    const uint32_t* __restrict__ line_chunk_offs,
    const uint32_t* __restrict__ chunk_tok_offs,
    uint32_t n_lines,
    uint32_t* __restrict__ line_tok_offs
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n_lines) line_tok_offs[i] = chunk_tok_offs[line_chunk_offs[i]];
}

static uint32_t max_toks_per_chunk_for(uint32_t version) {
    return (version >= 3) ? 32u : ((version == 2) ? 256u : 64u);
}

template <typename T>
static cudaError_t grow(T*& p, size_t& cap, size_t n) {
    if (n <= cap) return cudaSuccess;
    if (p) cudaFree(p);
    p = nullptr;
    cap = 0;
    cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e == cudaSuccess) cap = n;
    return e;
}

struct OrderedBufs {
    uint8_t* raw = nullptr;        size_t raw_cap = 0;
    uint32_t* lo = nullptr;        size_t lo_cap = 0;
    uint32_t* lcnt = nullptr;      size_t lcnt_cap = 0;
    uint32_t* lcoff = nullptr;     size_t lcoff_cap = 0;
    uint32_t* line_toff = nullptr; size_t line_toff_cap = 0;
    uint32_t* dense = nullptr;     size_t dense_cap = 0;
    ChunkDesc* chunks = nullptr;   size_t chunks_cap = 0;
    uint32_t* pad = nullptr;       size_t pad_cap = 0;
    uint32_t* clens = nullptr;     size_t clens_cap = 0;
    uint32_t* coffs = nullptr;     size_t coffs_cap = 0;
    uint32_t* flag = nullptr;      size_t flag_cap = 0;
    uint8_t* scan_tmp = nullptr;   size_t scan_tmp_cap = 0;

    ~OrderedBufs() {
        cudaFree(raw); cudaFree(lo); cudaFree(lcnt); cudaFree(lcoff); cudaFree(line_toff);
        cudaFree(dense); cudaFree(chunks); cudaFree(pad); cudaFree(clens); cudaFree(coffs);
        cudaFree(flag); cudaFree(scan_tmp);
    }
};

static cudaError_t exclusive_scan(OrderedBufs& b, const uint32_t* in, uint32_t* out, uint32_t n) {
    size_t need = 0;
    cudaError_t e = cub::DeviceScan::ExclusiveSum(nullptr, need, in, out, (int)n);
    if (e != cudaSuccess) return e;
    e = grow(b.scan_tmp, b.scan_tmp_cap, need);
    if (e != cudaSuccess) return e;
    return cub::DeviceScan::ExclusiveSum(b.scan_tmp, need, in, out, (int)n);
}

/*
 * Runs the ordered pipeline.
 * - `h_raw`/`h_lo` non-NULL: H2D upload of the text + line offsets is part of the run.
 *   NULL: the previous upload in `b` is reused (GPU-resident measurement).
 * - `h_toks` non-NULL: the dense tokens and per-line offsets are copied D2H
 *   (requires `h_toks_cap >= total`, otherwise returns 1 with `*total_out` set).
 * Two 4-byte scalar readbacks (chunk count, token count + overflow flag) are always
 * performed because the host needs them to size the launches and the D2H copy.
 */
static int run_ordered(
    CtokCudaEngine* eng, OrderedBufs& b,
    const uint8_t* h_raw, const uint32_t* h_lo, uint32_t utf8_len, uint32_t n_lines,
    uint32_t* h_toks, uint32_t h_toks_cap, uint32_t* h_line_toffs, uint32_t* total_out
) {
    const uint32_t ver = eng->host.version;
    const uint32_t mtpc = max_toks_per_chunk_for(ver);

    CUDA_CHECK_RET(grow(b.raw, b.raw_cap, utf8_len), -3);
    CUDA_CHECK_RET(grow(b.lo, b.lo_cap, (size_t)n_lines + 1), -3);
    CUDA_CHECK_RET(grow(b.lcnt, b.lcnt_cap, (size_t)n_lines + 1), -3);
    CUDA_CHECK_RET(grow(b.lcoff, b.lcoff_cap, (size_t)n_lines + 1), -3);
    CUDA_CHECK_RET(grow(b.line_toff, b.line_toff_cap, (size_t)n_lines + 1), -3);
    // Every token covers >= 1 UTF-8 byte, so `utf8_len` bounds the dense output.
    CUDA_CHECK_RET(grow(b.dense, b.dense_cap, utf8_len), -3);
    CUDA_CHECK_RET(grow(b.flag, b.flag_cap, 1), -3);

    if (h_raw) {
        CUDA_CHECK_RET(cudaMemcpyAsync(b.raw, h_raw, utf8_len, cudaMemcpyHostToDevice), -4);
        CUDA_CHECK_RET(cudaMemcpyAsync(b.lo, h_lo, ((size_t)n_lines + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice), -4);
    }
    CUDA_CHECK_RET(cudaMemsetAsync(b.lcnt + n_lines, 0, sizeof(uint32_t)), -4);
    CUDA_CHECK_RET(cudaMemsetAsync(b.flag, 0, sizeof(uint32_t)), -4);

    uint32_t blk_l = (n_lines + 255) / 256;
    ctok_pretok_count_kernel<<<blk_l, 256>>>(b.raw, b.lo, n_lines, ver, b.lcnt);
    CUDA_CHECK_RET(exclusive_scan(b, b.lcnt, b.lcoff, n_lines + 1), -5);
    uint32_t n_chunks = 0;
    CUDA_CHECK_RET(cudaMemcpy(&n_chunks, b.lcoff + n_lines, sizeof(uint32_t), cudaMemcpyDeviceToHost), -5);

    CUDA_CHECK_RET(grow(b.chunks, b.chunks_cap, (size_t)n_chunks + 1), -6);
    CUDA_CHECK_RET(grow(b.pad, b.pad_cap, ((size_t)n_chunks + 1) * mtpc), -6);
    CUDA_CHECK_RET(grow(b.clens, b.clens_cap, (size_t)n_chunks + 1), -6);
    CUDA_CHECK_RET(grow(b.coffs, b.coffs_cap, (size_t)n_chunks + 1), -6);
    CUDA_CHECK_RET(cudaMemsetAsync(b.clens + n_chunks, 0, sizeof(uint32_t)), -6);

    ctok_pretok_emit_ordered_kernel<<<blk_l, 256>>>(b.raw, b.lo, b.lcoff, n_lines, ver, b.chunks);
    uint32_t blk_w = (n_chunks + 7) / 8;
    if (n_chunks > 0) {
        if (ver >= 5) {
            uint32_t blk_c = (n_chunks + 255) / 256;
            ctok_dp_chunk_kernel<<<blk_c, 256>>>(
                b.raw, b.chunks, n_chunks, eng->host.utf8_vec_id,
                eng->d_ascii,
                eng->d_char, eng->host.char_mask, eng->host.char_shift,
                eng->d_chunk_tbl, eng->host.chunk_mask,
                eng->d_voff, eng->d_vbytes, eng->d_first_max,
                b.pad, b.clens, mtpc
            );
        } else {
            ctok_bpe_warp_kernel<<<blk_w, 256>>>(
                b.raw, b.chunks, n_chunks, ver, eng->host.utf8_vec_id,
                eng->d_ascii, eng->d_byte,
                eng->d_char, eng->host.char_mask, eng->host.char_shift,
                eng->d_merge, eng->host.merge_mask, eng->host.merge_shift,
                b.pad, b.clens, mtpc, b.flag
            );
        }
    }
    CUDA_CHECK_RET(exclusive_scan(b, b.clens, b.coffs, n_chunks + 1), -7);
    if (n_chunks > 0) {
        ctok_compact_kernel<<<blk_w, 256>>>(b.pad, b.clens, b.coffs, n_chunks, mtpc, b.dense);
    }
    ctok_line_tok_offs_kernel<<<(n_lines + 1 + 255) / 256, 256>>>(b.lcoff, b.coffs, n_lines, b.line_toff);
    CUDA_CHECK_RET(cudaGetLastError(), -8);

    uint32_t total = 0, overflow = 0;
    CUDA_CHECK_RET(cudaMemcpy(&total, b.coffs + n_chunks, sizeof(uint32_t), cudaMemcpyDeviceToHost), -8);
    CUDA_CHECK_RET(cudaMemcpy(&overflow, b.flag, sizeof(uint32_t), cudaMemcpyDeviceToHost), -8);
    *total_out = total;
    if (overflow) {
        fprintf(stderr, "ctok_cuda: a pretokenized chunk exceeds %u initial tokens (legacy ver=%u model); "
                        "exact GPU encoding is not possible for this input\n", mtpc, ver);
        return -10;
    }
    if (h_toks) {
        if (h_toks_cap < total) return 1;
        CUDA_CHECK_RET(cudaMemcpy(h_toks, b.dense, (size_t)total * sizeof(uint32_t), cudaMemcpyDeviceToHost), -9);
        if (h_line_toffs) {
            CUDA_CHECK_RET(cudaMemcpy(h_line_toffs, b.line_toff, ((size_t)n_lines + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost), -9);
        }
    }
    return 0;
}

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
) {
    if (!engine || !line_offs || !out_total_toks) return -1;
    if (n_lines == 0 || utf8_len == 0) {
        *out_total_toks = 0;
        if (out_line_tok_offs) {
            for (uint32_t i = 0; i <= n_lines; ++i) out_line_tok_offs[i] = 0;
        }
        return 0;
    }
    if (!utf8) return -1;
    CUDA_CHECK_RET(cudaSetDevice(engine->device_id), -2);
    OrderedBufs b;
    if (!out_toks) {
        // Size query only.
        return run_ordered(engine, b, utf8, line_offs, utf8_len, n_lines, nullptr, 0, nullptr, out_total_toks) == 0 ? 1 : -1;
    }
    return run_ordered(engine, b, utf8, line_offs, utf8_len, n_lines,
                       out_toks, out_toks_cap, out_line_tok_offs, out_total_toks);
}

template <typename F>
static double time_ms_per_iter(int iters, F&& body, int& rc) {
    CUDA_CHECK_RET(cudaDeviceSynchronize(), 0.0);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters && rc == 0; ++it) rc = body();
    if (cudaDeviceSynchronize() != cudaSuccess && rc == 0) rc = -8;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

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
) {
    if (!engine || !utf8 || !line_offs || !out_stats || n_lines == 0 || utf8_len == 0) return -1;
    if (iters < 1) iters = 20;
    CUDA_CHECK_RET(cudaSetDevice(engine->device_id), -2);
    memset(out_stats, 0, sizeof(*out_stats));

    // Inputs and outputs are staged in pinned host memory; the pageable -> pinned
    // staging copy is NOT part of any timed region (documented in docs/BENCHMARKS.md).
    uint8_t* h_raw = nullptr;
    uint32_t* h_lo = nullptr;
    uint32_t* h_toks = nullptr;
    uint32_t* h_ltoff = nullptr;
    CUDA_CHECK_RET(cudaMallocHost(&h_raw, utf8_len), -3);
    CUDA_CHECK_RET(cudaMallocHost(&h_lo, ((size_t)n_lines + 1) * sizeof(uint32_t)), -3);
    CUDA_CHECK_RET(cudaMallocHost(&h_toks, (size_t)utf8_len * sizeof(uint32_t)), -3);
    CUDA_CHECK_RET(cudaMallocHost(&h_ltoff, ((size_t)n_lines + 1) * sizeof(uint32_t)), -3);
    memcpy(h_raw, utf8, utf8_len);
    memcpy(h_lo, line_offs, ((size_t)n_lines + 1) * sizeof(uint32_t));

    int rc = 0;
    uint32_t total = 0;
    {
        OrderedBufs b;
        // Warmup (also performs all device allocations, which are excluded from timing).
        for (int w = 0; w < 3 && rc == 0; ++w) {
            rc = run_ordered(engine, b, h_raw, h_lo, utf8_len, n_lines, h_toks, utf8_len, h_ltoff, &total);
        }
        // (A) Ordered, GPU-resident: text already in VRAM, dense ordered tokens stay in VRAM.
        double ms_res = 0.0, ms_e2e = 0.0;
        if (rc == 0) {
            ms_res = time_ms_per_iter(iters, [&] {
                return run_ordered(engine, b, nullptr, nullptr, utf8_len, n_lines, nullptr, 0, nullptr, &total);
            }, rc);
        }
        // (B) Ordered, PCIe end-to-end: pinned H2D of text + line offsets, full pipeline,
        //     D2H of ALL dense tokens + per-line token offsets.
        if (rc == 0) {
            ms_e2e = time_ms_per_iter(iters, [&] {
                return run_ordered(engine, b, h_raw, h_lo, utf8_len, n_lines, h_toks, utf8_len, h_ltoff, &total);
            }, rc);
        }
        // (C) Unordered throughput variant: single-pass pretok with atomicAdd chunk placement
        //     (chunk order is nondeterministic) + Warp-BPE into padded per-chunk slots.
        //     No compaction, no transfers -> NOT a usable token stream; reported only as a
        //     kernel-throughput reference.
        double ms_unord = 0.0;
        if (rc == 0) {
            const uint32_t ver = engine->host.version;
            const uint32_t mtpc = max_toks_per_chunk_for(ver);
            uint32_t n_chunks = 0;
            uint32_t* d_nc = nullptr;
            CUDA_CHECK_RET(cudaMalloc(&d_nc, sizeof(uint32_t)), -3);
            CUDA_CHECK_RET(cudaMemcpy(&n_chunks, b.lcoff + n_lines, sizeof(uint32_t), cudaMemcpyDeviceToHost), -5);
            uint32_t blk_w = (n_chunks + 7) / 8;
            auto launch = [&] {
                if (cudaMemsetAsync(d_nc, 0, sizeof(uint32_t)) != cudaSuccess) return -8;
                ctok_pretok_fast_kernel<<<(n_lines + 255) / 256, 256>>>(b.raw, b.lo, n_lines, ver, b.chunks, d_nc);
                if (n_chunks > 0) {
                    if (ver >= 5) {
                        uint32_t blk_c = (n_chunks + 255) / 256;
                        ctok_dp_chunk_kernel<<<blk_c, 256>>>(
                            b.raw, b.chunks, n_chunks, engine->host.utf8_vec_id,
                            engine->d_ascii,
                            engine->d_char, engine->host.char_mask, engine->host.char_shift,
                            engine->d_chunk_tbl, engine->host.chunk_mask,
                            engine->d_voff, engine->d_vbytes, engine->d_first_max,
                            b.pad, b.clens, mtpc
                        );
                    } else {
                        ctok_bpe_warp_kernel<<<blk_w, 256>>>(
                            b.raw, b.chunks, n_chunks, ver, engine->host.utf8_vec_id,
                            engine->d_ascii, engine->d_byte,
                            engine->d_char, engine->host.char_mask, engine->host.char_shift,
                            engine->d_merge, engine->host.merge_mask, engine->host.merge_shift,
                            b.pad, b.clens, mtpc, b.flag
                        );
                    }
                }
                return cudaGetLastError() == cudaSuccess ? 0 : -8;
            };
            for (int w = 0; w < 3 && rc == 0; ++w) rc = launch();
            if (rc == 0) ms_unord = time_ms_per_iter(iters, launch, rc);
            cudaFree(d_nc);
            // The ordered emit kernel must not be reused after this point: `b.chunks` now
            // holds unordered descriptors.
        }

        if (rc == 0) {
            const double gb = utf8_len / 1e9;
            const double mtok = total / 1e6;
            out_stats->ordered_gpu_resident_gb_s = gb / (ms_res / 1e3);
            out_stats->ordered_gpu_resident_mtok_s = mtok / (ms_res / 1e3);
            out_stats->ordered_e2e_gb_s = gb / (ms_e2e / 1e3);
            out_stats->ordered_e2e_mtok_s = mtok / (ms_e2e / 1e3);
            out_stats->unordered_kernel_gb_s = gb / (ms_unord / 1e3);
            out_stats->total_toks = total;
            out_stats->iters = (uint32_t)iters;
            if (out_e2e_toks && out_e2e_toks_cap >= total) {
                memcpy(out_e2e_toks, h_toks, (size_t)total * sizeof(uint32_t));
            }
        }
    }
    cudaFreeHost(h_raw); cudaFreeHost(h_lo); cudaFreeHost(h_toks); cudaFreeHost(h_ltoff);
    return rc;
}

#if defined(CTOK_CUDA_MAIN)
static void cpu_encode_line(const CtokHost& c, const uint8_t* text, uint32_t s, uint32_t e, std::vector<uint32_t>& out) {
    uint32_t p = s;
    bool at_ls = true;
    std::vector<uint16_t> tmp;
    tmp.reserve(64);
    while (p < e) {
        bool nls = false;
        uint32_t cl = pretok_next_chunk(text, s, p, e, c.version, at_ls, nls);
        at_ls = nls;
        if (c.version >= 5) {
            uint32_t dp_buf[32];
            uint32_t n = encode_chunk_dp_common(
                text, p, cl, c.utf8_vec_id,
                c.ascii_to_tok,
                c.char_table.data(), c.char_mask, c.char_shift,
                c.chunk_table.data(), c.chunk_mask,
                c.vocab_offsets.data(), c.vocab_bytes.data(),
                c.first_char_max_len.data(),
                dp_buf
            );
            for (uint32_t k = 0; k < n; ++k) out.push_back(dp_buf[k]);
            p += cl;
            continue;
        }
        tmp.clear();
        uint32_t cp_pos = p;
        while (cp_pos < p + cl) {
            uint32_t l = 0;
            uint32_t cp = next_utf8(text, cp_pos, p + cl, l);
            uint32_t tid = lookup_char_tbl(cp, c.ascii_to_tok, c.char_table.data(), c.char_mask, c.char_shift);
            if (tid != 0xFFFFFFFFu) tmp.push_back((uint16_t)tid);
            else if (c.version >= 4) tmp.push_back((uint16_t)c.utf8_vec_id);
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
        fprintf(stderr, "Usage: ctok_cuda_bench <model.ctok> <lines.txt> [repeat=1] [device=0]\n");
        return 1;
    }
    int repeat = (argc >= 4) ? atoi(argv[3]) : 1;
    int dev = (argc >= 5) ? atoi(argv[4]) : 0;
    char info[256] = {};
    if (ctok_cuda_device_info(dev, info, sizeof(info)) != 0) {
        fprintf(stderr, "No CUDA device %d available\n", dev);
        return 1;
    }
    printf("[CTOK-CUDA] Device %d: %s\n", dev, info);

    CtokCudaEngine* eng = ctok_cuda_create(argv[1], dev);
    if (!eng) { fprintf(stderr, "Failed to load %s\n", argv[1]); return 1; }
    printf("[CTOK-CUDA] Loaded %s | ver=%u V=%u | char_tbl=%.1f KB | merge_tbl=%.1f KB\n",
           argv[1], eng->host.version, eng->host.vocab_size,
           eng->host.char_table.size() * 8.0 / 1024.0, eng->host.merge_table.size() * 8.0 / 1024.0);

    std::ifstream inf(argv[2], std::ios::binary);
    if (!inf) { fprintf(stderr, "Cannot open %s\n", argv[2]); return 1; }
    std::vector<std::string> base_lines;
    std::string line;
    while (std::getline(inf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) base_lines.push_back(line);
    }
    std::vector<uint8_t> raw;
    std::vector<uint32_t> line_offs(1, 0);
    for (int r = 0; r < repeat; ++r) {
        for (const auto& s : base_lines) {
            raw.insert(raw.end(), s.begin(), s.end());
            line_offs.push_back((uint32_t)raw.size());
        }
    }
    uint32_t n_lines = (uint32_t)line_offs.size() - 1;
    printf("[CTOK-CUDA] Corpus: %u lines (%.2f MB UTF-8, repeat=%d)\n", n_lines, raw.size() / 1048576.0, repeat);

    // 1. Exact Bit-Exact Parity Check on up to 5,000 lines
    uint32_t chk_lines = std::min((uint32_t)base_lines.size(), 5000u);
    std::vector<uint32_t> cpu_toks;
    for (uint32_t li = 0; li < chk_lines; ++li) {
        cpu_encode_line(eng->host, raw.data(), line_offs[li], line_offs[li + 1], cpu_toks);
    }
    std::vector<uint32_t> gpu_toks(cpu_toks.size() + 4096);
    uint32_t gpu_total = 0;
    int rc = ctok_cuda_encode_batch(
        eng, raw.data(), line_offs[chk_lines], line_offs.data(), chk_lines,
        gpu_toks.data(), (uint32_t)gpu_toks.size(), nullptr, &gpu_total
    );
    size_t diffs = (rc != 0 || gpu_total != cpu_toks.size()) ? 999999 : 0;
    if (diffs == 0) {
        for (size_t i = 0; i < cpu_toks.size(); ++i) if (gpu_toks[i] != cpu_toks[i]) diffs++;
    }
    printf("[PARITY] Checked %u lines (%zu tokens): GPU vs CPU diffs = %zu -> %s\n",
           chk_lines, cpu_toks.size(), diffs, diffs == 0 ? "PASS (0 diffs)" : "FAIL");

    // 2. Benchmark. The dense tokens from the last timed E2E iteration are checked against
    //    the CPU reference for the first `chk_lines` lines (a prefix of the ordered output).
    CtokCudaBenchStats st;
    std::vector<uint32_t> e2e_toks(raw.size());
    int brc = ctok_cuda_bench_batch(eng, raw.data(), (uint32_t)raw.size(), line_offs.data(), n_lines, 20,
                                    &st, e2e_toks.data(), (uint32_t)e2e_toks.size());
    if (brc != 0) {
        fprintf(stderr, "[BENCH] failed (rc=%d)\n", brc);
        diffs = diffs ? diffs : 1;
    } else {
        size_t e2e_diffs = (st.total_toks < cpu_toks.size()) ? cpu_toks.size() : 0;
        for (size_t i = 0; e2e_diffs == 0 && i < cpu_toks.size(); ++i) if (e2e_toks[i] != cpu_toks[i]) e2e_diffs++;
        printf("[BENCH] iters=%u | total_toks=%llu | timed E2E output vs CPU reference (first %u lines): %s\n",
               st.iters, (unsigned long long)st.total_toks, chk_lines, e2e_diffs == 0 ? "MATCH" : "MISMATCH");
        printf("[BENCH ordered GPU-resident] %.2f GB/s | %.1f M tok/s   (line-ordered, dense output kept in VRAM)\n",
               st.ordered_gpu_resident_gb_s, st.ordered_gpu_resident_mtok_s);
        printf("[BENCH ordered PCIe E2E]     %.2f GB/s | %.1f M tok/s   (pinned H2D text + D2H all tokens & line offsets)\n",
               st.ordered_e2e_gb_s, st.ordered_e2e_mtok_s);
        printf("[BENCH unordered kernels]    %.2f GB/s                 (reference only: atomicAdd chunk order, padded, no D2H)\n",
               st.unordered_kernel_gb_s);
        if (e2e_diffs) diffs += e2e_diffs;
    }
    ctok_cuda_destroy(eng);
    return diffs == 0 ? 0 : 1;
}
#endif
