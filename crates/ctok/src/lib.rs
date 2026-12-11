//! `ctok`: zero-dependency, `std`-only BPE tokenizer for the CTOK `.ctok` binary format.
//!
//! The published models (`models/ctok_16k`, `models/ctok_32k`, `models/ctok_64k`) all use
//! `ver = 4`: zero-regex FSM pretokenizer, BPE with no unreachable ("ghost") tokens,
//! a single `<UTF8_VEC>` token for out-of-vocabulary codepoints (the codepoint itself is
//! carried in [`CtokV2Encoded::utf8_codepoints`]), a whole-chunk lookup table, and an
//! optional 32-dim `KGLY` direction basis.
//!
//! Loading of the older formats `ver = 1..=3` (unreleased prototypes with
//! `<0x00>..<0xFF>` byte fallback) is kept for backward compatibility only.
//!
//! Use [`CombuTok::encode_v2`] / [`CombuTok::decode_v2`] for `ver = 4` models: the plain
//! [`CombuTok::encode`] returns IDs only and therefore drops the codepoint of every
//! `<UTF8_VEC>` token.

use std::collections::HashMap;
use std::path::Path;

/// Alias for [`CombuTok`] when used as a standalone crate.
pub type CtokTokenizer = CombuTok;

pub struct CombuTok {
    /// `.ctok` format version. `4` for all published models; `1..=3` are legacy prototype formats.
    pub version: u32,
    pub vocab_size: usize,
    pub pad_id: usize,
    pub bos_id: usize,
    pub rev_bos_id: usize,
    pub eos_id: usize,
    /// `<UTF8_VEC>` token ID for `ver >= 4` (`u32::MAX` for `ver <= 3`).
    pub utf8_vec_id: u32,
    pub flags: u32,
    pub byte_to_tok: [u16; 256],
    vocab_offsets: Vec<u32>,
    vocab_bytes: Vec<u8>,
    ascii_to_tok: [u32; 128],
    /// O(1) flat BMP lookup table (`U+0000..=U+FFFF`, 256 KB L2-resident, zero SipHash on all Japanese chars!)
    bmp_to_tok: Vec<u32>,
    /// Rare non-BMP (`>= U+10000`, e.g. `𠮷`, `𩸽`) single-char lookup table.
    smp_to_tok: HashMap<char, u32>,
    /// Precomputed reverse byte-fallback lookup (`u16::MAX` = not a byte fallback; avoids 128 KB stack init per `decode()`).
    tok_to_byte: Vec<u16>,
    merge_table: Vec<u64>,
    merge_mask: usize,
    merge_shift: u32,
    /// `CTOK` (`ver >= 4`) O(1) whole-chunk / piece direct lookup table:
    /// packs `(hash32 as u64) | ((tid as u64) << 32)` with exact byte-slice verification against `vocab_bytes`.
    chunk_table: Vec<u64>,
    chunk_mask: usize,
    /// For `ver >= 5` (DP mode): maximum piece length in codepoints starting with each BMP codepoint (`0..65536`).
    first_char_max_len: Vec<u8>,
}

/// Lossless `CTOK v2` encoded sequence:
/// - Regular vocabulary tokens appear in `ids` (`!= utf8_vec_id`).
/// - Out-of-vocabulary Unicode codepoints appear as a SINGLE `utf8_vec_id` token in `ids`,
///   with their exact 1..4 UTF-8 bytes stored in `utf8_payloads` / `utf8_lens` (zero `mod 3` drift, 100% reversible!).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CtokV2Encoded {
    pub ids: Vec<u32>,
    /// Exact Unicode codepoint for each `<UTF8_VEC>` occurrence (in order of appearance in `ids`).
    pub utf8_codepoints: Vec<u32>,
}

/// Loaded `KGLY` / `CTOK v2` 32-dim Semantic-Directional Manifold (`V x 32` FP32).
#[derive(Clone, Debug)]
pub struct CtokDirBasis {
    pub vocab_size: usize,
    pub dim: usize,
    pub basis: Vec<f32>,
}

impl CtokDirBasis {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = std::fs::read(path.as_ref())
            .map_err(|e| format!("failed to read KGLY {}: {e}", path.as_ref().display()))?;
        if raw.len() < 16 || &raw[0..4] != b"KGLY" {
            return Err("invalid KGLY magic".into());
        }
        let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(format!("unsupported KGLY version {ver}"));
        }
        let vocab_size = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let expected = 16 + vocab_size * dim * 4;
        if raw.len() != expected {
            return Err(format!(
                "KGLY size mismatch: got {}, expected {expected}",
                raw.len()
            ));
        }
        let mut basis = Vec::with_capacity(vocab_size * dim);
        for &ch in raw[16..].as_chunks::<4>().0 {
            basis.push(f32::from_le_bytes(ch));
        }
        Ok(Self {
            vocab_size,
            dim,
            basis,
        })
    }

    /// Returns the unified 32-dim semantic/structural direction vector for ANY discrete token OR `<UTF8_VEC>` codepoint!
    #[inline]
    pub fn token_dir_vec(&self, tid: u32, utf8_vec_id: u32, utf8_cp: Option<u32>) -> [f32; 32] {
        if tid == utf8_vec_id {
            if let Some(cp) = utf8_cp {
                return utf8_codepoint_to_vec(cp);
            }
        }
        let mut out = [0.0f32; 32];
        let idx = tid as usize;
        if idx < self.vocab_size && self.dim == 32 {
            out.copy_from_slice(&self.basis[idx * 32..(idx + 1) * 32]);
        }
        out
    }
}

/// Bit 31 tag in `CtokV2Encoded::utf8_codepoints` indicating a bit-packed contiguous range run
/// (disjoint from all Unicode scalar values `0..=0x10FFFF`, which always have bit 31 == 0).
///
/// Layout for ASCII digit runs (`'0'..='9'`, 2..=7 digits, R2L place-value aligned):
/// - bit 31      : `1` (packed range-run tag)
/// - bits 28..30 : `len` (`2..=7` digits)
/// - bits 0..27  : 7 × 4-bit BCD nibbles (`nibble 0` = ones place, `nibble len-1` = MSD)
pub const PACKED_RANGE_TAG: u32 = 0x8000_0000;

/// Bit 30 tag (`0x4000_0000`, bit 31 == 0) in `CtokV2Encoded::utf8_codepoints` indicating a
/// bit-packed Korean Hangul payload (`U+AC00..=U+D7A3`, 14 bits × up to 2 syllables = 28 bits).
/// Zero extra vocab slots; decomposes into `(L, V, T)` aligned with Japanese 50-on phonology in `KGLY`.
pub const PACKED_HANGUL_TAG: u32 = 0x4000_0000;

/// Returns `true` if `cp` is a modern Hangul syllable (`U+AC00..=U+D7A3`, 11,172 syllables).
#[inline(always)]
pub fn is_hangul_cp(cp: u32) -> bool {
    cp.wrapping_sub(0xAC00) < 11_172
}

/// Returns `true` if a `CtokV2Encoded::utf8_codepoints` payload is a bit-packed Hangul payload.
#[inline(always)]
pub fn is_packed_hangul_pair(payload: u32) -> bool {
    (payload & (PACKED_RANGE_TAG | PACKED_HANGUL_TAG)) == PACKED_HANGUL_TAG
}

/// Pack two contiguous Hangul syllables (`U+AC00..=U+D7A3`) into ONE `u32` (14 bits each, 0 vocab slots).
#[inline(always)]
pub fn pack_hangul_pair(c0: u32, c1: u32) -> u32 {
    debug_assert!(is_hangul_cp(c0) && is_hangul_cp(c1));
    let i0 = c0.saturating_sub(0xAC00).min(11_171);
    let i1 = c1.saturating_sub(0xAC00).min(11_171);
    PACKED_HANGUL_TAG | (i0 << 14) | i1
}

/// Pack `' '` + two contiguous Hangul syllables (3 chars / 7 UTF-8 bytes) into ONE `u32` (`bit 28` set).
#[inline(always)]
pub fn pack_space_hangul_pair(c0: u32, c1: u32) -> u32 {
    debug_assert!(is_hangul_cp(c0) && is_hangul_cp(c1));
    let i0 = c0.saturating_sub(0xAC00).min(11_171);
    let i1 = c1.saturating_sub(0xAC00).min(11_171);
    PACKED_HANGUL_TAG | 0x1000_0000 | (i0 << 14) | i1
}

/// Pack `' '` + one Hangul syllable (2 chars / 4 UTF-8 bytes) into ONE `u32` (`bit 29` set).
#[inline(always)]
pub fn pack_space_hangul_single(c0: u32) -> u32 {
    debug_assert!(is_hangul_cp(c0));
    let i0 = c0.saturating_sub(0xAC00).min(11_171);
    PACKED_HANGUL_TAG | 0x2000_0000 | i0
}

/// Unpack a bit-packed Hangul `u32` (bare pair, space+pair, or space+single) back to exact UTF-8.
/// Returns `false` if the payload has an invalid flag (`flags == 3`) or out-of-range syllable index.
#[inline(always)]
pub fn unpack_hangul_pair(payload: u32, out: &mut String) -> bool {
    let flags = (payload >> 28) & 0x3;
    match flags {
        2 => {
            let i0 = payload & 0x3FFF;
            if i0 >= 11_172 {
                return false;
            }
            out.push(' ');
            out.push(char::from_u32(0xAC00 + i0).unwrap());
            true
        }
        0 | 1 => {
            let i0 = (payload >> 14) & 0x3FFF;
            let i1 = payload & 0x3FFF;
            if i0 >= 11_172 || i1 >= 11_172 {
                return false;
            }
            if flags == 1 {
                out.push(' ');
            }
            out.push(char::from_u32(0xAC00 + i0).unwrap());
            out.push(char::from_u32(0xAC00 + i1).unwrap());
            true
        }
        _ => false,
    }
}

#[inline(always)]
fn is_hangul_utf8_at(bytes: &[u8], pos: usize) -> bool {
    if pos + 2 >= bytes.len() {
        return false;
    }
    let b0 = bytes[pos];
    if !(0xEA..=0xED).contains(&b0) {
        return false;
    }
    let cp = (((b0 & 0x0F) as u32) << 12)
        | (((bytes[pos + 1] & 0x3F) as u32) << 6)
        | ((bytes[pos + 2] & 0x3F) as u32);
    is_hangul_cp(cp)
}

/// Returns `true` if a `CtokV2Encoded::utf8_codepoints` payload is a bit-packed ASCII digit run.
#[inline(always)]
pub fn is_packed_digit_run(payload: u32) -> bool {
    (payload & PACKED_RANGE_TAG) != 0
}

/// Bit-parallel SWAR scanner for contiguous ASCII digits (`0x30..=0x39`).
/// Evaluates 8 bytes per iteration using 4 bitwise instructions + `tzcnt` (zero inner branches).
#[inline(always)]
pub fn scan_ascii_digit_run(bytes: &[u8], pos: usize) -> usize {
    let n = bytes.len();
    let mut cur = pos;
    while cur + 8 <= n {
        let word = u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap());
        let lo = word.wrapping_sub(0x3030_3030_3030_3030);
        let hi = word.wrapping_add(0x4646_4646_4646_4646); // 0x7F - 0x39 = 0x46
        let non_digit = (word | lo | hi) & 0x8080_8080_8080_8080;
        if non_digit != 0 {
            return (cur - pos) + ((non_digit.trailing_zeros() >> 3) as usize);
        }
        cur += 8;
    }
    while cur < n && bytes[cur].wrapping_sub(b'0') < 10 {
        cur += 1;
    }
    cur - pos
}

#[inline(always)]
fn pack_bcd_nibbles(digits: &[u8], mut packed: u32) -> Option<u32> {
    let len = digits.len();
    let mut i = 0usize;
    while i < len {
        let d = digits[len - 1 - i].wrapping_sub(b'0');
        if d >= 10 {
            return None;
        }
        packed |= (d as u32) << (i * 4);
        i += 1;
    }
    Some(packed)
}

/// Pack a contiguous 2..=7 ASCII digit slice (`'0'..='9'`) into one `u32` (R2L nibble-aligned).
/// Zero vocabulary slots, zero division, preserves leading zeros losslessly.
#[inline(always)]
pub fn pack_ascii_digit_run(bytes: &[u8]) -> Option<u32> {
    let len = bytes.len();
    if !(2..=7).contains(&len) {
        return None;
    }
    pack_bcd_nibbles(bytes, PACKED_RANGE_TAG | ((len as u32) << 28))
}

/// Pack `' '` + 1..=6 ASCII digits (`'0'..='9'`) into one `u32` (tag `0x9000_0000`, `len` in bits 24..26,
/// R2L 4-bit nibbles in bits 0..23). Zero vocab slots, zero division, preserves leading zeros.
#[inline(always)]
pub fn pack_space_ascii_digit_run(digits: &[u8]) -> Option<u32> {
    let len = digits.len();
    if !(1..=6).contains(&len) {
        return None;
    }
    pack_bcd_nibbles(
        digits,
        PACKED_RANGE_TAG | (1u32 << 28) | ((len as u32) << 24),
    )
}

/// Try to bit-pack a 2..=7-byte ASCII digit chunk (bare 2..=7 digits OR `' '` + 1..=6 digits).
#[inline(always)]
fn try_pack_digit_chunk(bytes: &[u8]) -> Option<u32> {
    if !(2..=7).contains(&bytes.len()) {
        return None;
    }
    if bytes[0].wrapping_sub(b'0') < 10 {
        pack_ascii_digit_run(bytes)
    } else if bytes[0] == b' ' && bytes[1].wrapping_sub(b'0') < 10 {
        pack_space_ascii_digit_run(&bytes[1..])
    } else {
        None
    }
}

/// Decode `(has_space, len)` from a bit-packed ASCII digit-run header, returning `None` if invalid.
#[inline(always)]
fn decode_packed_digit_header(payload: u32) -> Option<(bool, usize)> {
    let hdr = ((payload >> 28) & 0x7) as usize;
    if hdr == 1 {
        let len = ((payload >> 24) & 0x7) as usize;
        (1..=6).contains(&len).then_some((true, len))
    } else {
        (2..=7).contains(&hdr).then_some((false, hdr))
    }
}

/// Strictly validate and unpack a bit-packed ASCII digit-run `u32` back to exact UTF-8.
#[inline(always)]
pub fn try_unpack_ascii_digit_run(payload: u32, out: &mut String) -> bool {
    let Some((has_space, len)) = decode_packed_digit_header(payload) else {
        return false;
    };
    for i in 0..len {
        if ((payload >> (i * 4)) & 0xF) >= 10 {
            return false;
        }
    }
    if has_space {
        out.push(' ');
    }
    for i in (0..len).rev() {
        let d = ((payload >> (i * 4)) & 0xF) as u8;
        out.push((b'0' + d) as char);
    }
    true
}

/// Unpack a bit-packed ASCII digit-run `u32` (bare 2..=7 digits OR space + 1..=6 digits) back to exact UTF-8.
#[inline(always)]
pub fn unpack_ascii_digit_run(payload: u32, out: &mut String) {
    let _ = try_unpack_ascii_digit_run(payload, out);
}

/// Strictly unpack any `<UTF8_VEC>` side-channel `u32` payload (bit-packed digit run, bit-packed
/// Hangul, or plain Unicode scalar value) into `out`.
#[inline]
pub fn try_unpack_side_channel_payload(cp: u32, out: &mut String) -> Result<(), String> {
    if is_packed_digit_run(cp) {
        if !try_unpack_ascii_digit_run(cp, out) {
            return Err(format!("invalid packed digit-run payload: 0x{cp:08X}"));
        }
        Ok(())
    } else if is_packed_hangul_pair(cp) {
        if !unpack_hangul_pair(cp, out) {
            return Err(format!("invalid packed Hangul payload: 0x{cp:08X}"));
        }
        Ok(())
    } else if let Some(ch) = char::from_u32(cp) {
        out.push(ch);
        Ok(())
    } else {
        Err(format!(
            "invalid Unicode scalar in side-channel: 0x{cp:08X}"
        ))
    }
}

#[inline(always)]
fn normalize_unit_rms_32(v: &mut [f32; 32]) {
    let ms = v.iter().map(|&x| x * x).sum::<f32>() / 32.0;
    let inv_rms = 1.0 / (ms.sqrt() + 1e-8);
    for x in v.iter_mut() {
        *x *= inv_rms;
    }
}

/// Deterministic, zero-phase-drift Pixel-inspired **1-Vector UTF-8 Codepoint Encoder** (`cp -> [f32; 32]`):
/// Maps ANY of the 1,114,112 Unicode scalar values (or a bit-packed multi-digit range-run payload
/// with bit 31 set) into ONE 32-dim unit-RMS vector aligned with the exact 4 subspaces of `CTOK v2`
/// (`Script[0..4] | Unicode-Block[4..16] | Multi-Scale Harmonics[16..26] | Fine UTF-8/Gray[26..32]`).
#[inline]
pub fn utf8_codepoint_to_vec(cp: u32) -> [f32; 32] {
    if is_packed_hangul_pair(cp) {
        // Project bit-packed Hangul (bare pair, space+pair, or space+single) onto Japanese 50-on subspace
        let mut v = [0.0f32; 32];
        let flags = (cp >> 28) & 0x3;
        let has_space = flags == 1 || flags == 2;
        let is_single = flags == 2;
        const VOWEL_50ON: [usize; 21] = [
            0, 3, 0, 3, 4, 3, 4, 3, 4, 0, 3, 1, 4, 2, 4, 3, 1, 2, 2, 1, 1,
        ];
        const CONS_50ON: [usize; 19] = [0, 0, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7, 8, 8, 8, 0, 2, 5, 9];
        v[0] = if has_space { 0.35 } else { -0.25 }; // Matches packed-digit leading-space channel
        v[1] = 0.85; // Phonetic syllabary alignment (shared with Japanese Kana 50-on)
        v[2] = -0.25;
        v[3] = if is_single { 0.35 } else { 1.0 }; // 1-syllable vs 2-syllable length
        v[6] = 2.2; // Hangul block activation
        v[7] = if has_space { 0.7 } else { -0.35 };
        let fill_slot = |v: &mut [f32; 32], slot: usize, idx: u32| {
            let idx = idx.min(11_171);
            let l = (idx / 588) as usize;
            let vw = ((idx % 588) / 28) as usize;
            let t = (idx % 28) as usize;
            let base = 16 + slot * 8;
            v[base] = (CONS_50ON[l.min(18)] as f32 / 4.5) - 1.0;
            v[base + 1] = (VOWEL_50ON[vw.min(20)] as f32 / 2.0) - 1.0;
            v[base + 2] = if t > 0 { 0.8 } else { -0.5 };
            v[base + 3] = (t as f32 / 13.5) - 1.0;
            let ang = std::f32::consts::TAU * (idx as f32 / 588.0);
            v[base + 4] = ang.cos() * 0.6;
            v[base + 5] = ang.sin() * 0.6;
            v[base + 6] = if (idx & 1) != 0 { 0.55 } else { -0.55 };
            v[base + 7] = if (idx & 2) != 0 { 0.55 } else { -0.55 };
        };
        if flags == 2 {
            // Single Hangul syllable with leading space: populate slot 0 only (leave slot 1 zeroed)
            fill_slot(&mut v, 0, cp & 0x3FFF);
        } else if flags == 0 || flags == 1 {
            fill_slot(&mut v, 0, (cp >> 14) & 0x3FFF);
            fill_slot(&mut v, 1, cp & 0x3FFF);
        }
        normalize_unit_rms_32(&mut v);
        return v;
    }
    if is_packed_digit_run(cp) {
        let mut v = [0.0f32; 32];
        let (has_space, len) = decode_packed_digit_header(cp).unwrap_or((false, 0));
        let mut val: u32 = 0;
        let mut digit_sum: u32 = 0;
        let mut pow10: u32 = 1;
        for i in 0..len {
            let d = (cp >> (i * 4)) & 0xF;
            val += d * pow10;
            digit_sum += d;
            pow10 *= 10;
            v[16 + i] = (d as f32 / 4.5) - 1.0;
        }
        let msd = if len > 0 {
            (cp >> ((len - 1) * 4)) & 0xF
        } else {
            0
        };
        v[0] = if has_space { 0.35 } else { -0.25 };
        v[1] = -0.25;
        v[2] = 0.8;
        v[3] = (len as f32 - 1.0) / 6.0;
        // Subspace B (dims 4..16): numeric-range subspace + log magnitude + parity + leading-zero
        v[11] = 2.1; // Math/Numeric block alignment
        v[12] = ((1.0 + val as f32).log10()) / 3.5;
        v[13] = if (val & 1) != 0 { 0.7 } else { -0.7 };
        v[14] = if msd == 0 { 0.8 } else { -0.4 };
        v[15] = (len as f32) * 0.35;
        // Subspace C tail + D (dims 23..32): place-value harmonics & modular arithmetic cues
        const TAU: f32 = std::f32::consts::TAU;
        let vf = val as f32;
        v[23] = (TAU * (vf / 10.0)).cos() * 0.6;
        v[24] = (TAU * (vf / 10.0)).sin() * 0.6;
        v[25] = (TAU * (vf / 100.0)).cos() * 0.6;
        v[26] = (TAU * (vf / 100.0)).sin() * 0.6;
        v[27] = (TAU * (vf / 1000.0)).cos() * 0.6;
        v[28] = (TAU * (vf / 1000.0)).sin() * 0.6;
        v[29] = ((digit_sum % 9) as f32 / 4.5) - 1.0;
        v[30] = if (val & 1) != 0 { 0.55 } else { -0.55 };
        v[31] = if (val & 2) != 0 { 0.55 } else { -0.55 };

        normalize_unit_rms_32(&mut v);
        return v;
    }
    let mut v = [0.0f32; 32];
    let is_cjk = (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x323AF).contains(&cp)
        || (0x2E80..=0x2FDF).contains(&cp);
    let is_kana = (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF65..=0xFF9F).contains(&cp)
        || (0x1B000..=0x1B16F).contains(&cp);
    let is_hangul = (0xAC00..=0xD7AF).contains(&cp)
        || (0x1100..=0x11FF).contains(&cp)
        || (0x3130..=0x318F).contains(&cp);
    let is_latin = cp < 0x0250 || (0x1E00..=0x1EFF).contains(&cp);
    let is_cyr_grk = (0x0370..=0x052F).contains(&cp);
    let is_semitic_indic = (0x0590..=0x0EFF).contains(&cp);
    let is_emoji = (0x1F300..=0x1FAFF).contains(&cp)
        || (0x2600..=0x27BF).contains(&cp)
        || (0x1F1E6..=0x1F1FF).contains(&cp)
        || cp == 0x200D
        || cp == 0xFE0F;
    let is_math_tech = (0x2200..=0x23FF).contains(&cp) || (0x27C0..=0x27EF).contains(&cp);
    let is_arrows_geom = (0x2190..=0x21FF).contains(&cp) || (0x2500..=0x25FF).contains(&cp);
    let is_punct_curr = (0x2000..=0x20CF).contains(&cp) || (0x3000..=0x303F).contains(&cp);
    let is_ctrl =
        cp < 0x20 || (0x7F..=0x9F).contains(&cp) || cp == 0x200B || cp == 0x200C || cp == 0xFEFF;

    let utf8_len = if cp <= 0x7F {
        1.0f32
    } else if cp <= 0x7FF {
        2.0
    } else if cp <= 0xFFFF {
        3.0
    } else {
        4.0
    };

    // Subspace A (dims 0..4): Script & UTF-8 byte-length signature (aligned with discrete vocab Subspace A)
    v[0] = if is_cjk { 1.0 } else { -0.25 };
    v[1] = if is_kana { 1.0 } else { -0.25 };
    v[2] = if !is_cjk && !is_kana { 0.8 } else { -0.25 };
    v[3] = (utf8_len - 1.0) / 3.0;

    // Subspace B (dims 4..16): 12-dim Semantic Unicode Block Direction (immediate zero-shot semantic direction!)
    v[4] = if is_cjk { 2.2 } else { 0.0 };
    v[5] = if is_kana { 2.2 } else { 0.0 };
    v[6] = if is_hangul { 2.2 } else { 0.0 };
    v[7] = if is_latin { 2.0 } else { 0.0 };
    v[8] = if is_cyr_grk { 2.1 } else { 0.0 };
    v[9] = if is_semitic_indic { 2.1 } else { 0.0 };
    v[10] = if is_emoji { 2.2 } else { 0.0 };
    v[11] = if is_math_tech { 2.1 } else { 0.0 };
    v[12] = if is_arrows_geom { 2.0 } else { 0.0 };
    v[13] = if is_punct_curr { 2.0 } else { 0.0 };
    v[14] = if is_ctrl { 2.0 } else { 0.0 };
    v[15] = ((cp >> 16) as f32) * 0.45; // Plane indicator (BMP=0, SMP=0.45, SIP/JIS-4=0.90, TIP=1.35)

    // Subspace C (dims 16..26): 5-octave multi-scale Fourier harmonics over exact 21-bit codepoint
    // Includes period=4 (low-nibble quadrature!) so adjacent codepoints `cp` vs `cp+1` separate cleanly (`cos < 0.94`),
    // while coarser octaves (16, 256, 4096, 65536) preserve smooth Unicode-block local similarity!
    const TAU: f32 = std::f32::consts::TAU;
    let periods = [4.0f32, 16.0, 256.0, 4096.0, 65536.0];
    let cpf = cp as f32;
    for (k, &per) in periods.iter().enumerate() {
        let ang = TAU * (cpf / per);
        v[16 + 2 * k] = ang.cos() * 0.50;
        v[16 + 2 * k + 1] = ang.sin() * 0.50;
    }

    // Subspace D (dims 26..32): Exact UTF-8 byte-lane & low-bit orthogonal fingerprint (zero collision across all 1.1M chars)
    let mut b = [0u8; 4];
    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
    let blen = ch.encode_utf8(&mut b).len();
    for i in 0..4 {
        v[26 + i] = if i < blen {
            ((b[i] as f32 / 127.5) - 1.0) * 0.6
        } else {
            0.0
        };
    }
    // Exact bit-0 and bit-1 bipolar flags (guarantee immediate angular separation between consecutive codepoints!)
    v[30] = if (cp & 1) != 0 { 0.55 } else { -0.55 };
    v[31] = if (cp & 2) != 0 { 0.55 } else { -0.55 };

    // Normalize to unit RMS (exact scale match with `KGLY` basis!)
    normalize_unit_rms_32(&mut v);
    v
}

#[inline(always)]
fn hash_chunk_bytes(bytes: &[u8]) -> u32 {
    // Fast deterministic FNV-1a + Murmur finalizer (zero SipHash overhead)
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

/// Reusable zero-allocation scratch buffer for repeated `CombuTok::encode_with_scratch` calls.
#[derive(Default)]
pub struct CtokScratch {
    tmp: Vec<u16>,
}

impl CtokScratch {
    pub fn new() -> Self {
        Self {
            tmp: Vec::with_capacity(64),
        }
    }
}

#[inline(always)]
fn is_digit(c: char) -> bool {
    matches!(c, '0'..='9' | '０'..='９')
}

#[inline(always)]
fn is_hira_core(c: char) -> bool {
    (0x3041..=0x3096).contains(&(c as u32))
}

#[inline(always)]
fn is_kata_core(c: char) -> bool {
    (0x30A1..=0x30FA).contains(&(c as u32))
}

#[inline(always)]
fn is_kanji_core(c: char) -> bool {
    (0x4E00..=0x9FFF).contains(&(c as u32))
}

#[inline(always)]
fn is_hira_or_bar(c: char) -> bool {
    is_hira_core(c) || c == 'ー'
}

#[inline(always)]
fn is_kata_or_bar(c: char) -> bool {
    is_kata_core(c) || c == 'ー'
}

#[inline(always)]
fn is_kanji_ext(c: char) -> bool {
    is_kanji_core(c)
        || (0xF900..=0xFAFF).contains(&(c as u32))
        || matches!(c, '々' | '〆' | 'ヵ' | 'ヶ')
}

#[inline(always)]
fn is_other_non_ws(c: char) -> bool {
    !c.is_whitespace()
        && !is_digit(c)
        && !is_hira_core(c)
        && !is_kata_core(c)
        && !is_kanji_core(c)
        && !c.is_ascii_alphabetic()
}

#[inline(always)]
fn is_v2_punct(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
            | '，'
            | '．'
            | '！'
            | '？'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '('
            | ')'
            | '['
            | ']'
            | '【'
            | '】'
            | '〈'
            | '〉'
            | '《'
            | '》'
            | '・'
            | '…'
            | '―'
            | '〜'
            | '～'
            | '：'
            | '；'
            | '"'
            | '\''
            | '`'
            | '/'
            | '\\'
            | '|'
            | '@'
            | '#'
            | '$'
            | '%'
            | '^'
            | '&'
            | '*'
            | '+'
            | '='
            | '<'
            | '>'
            | '~'
            | ','
            | '.'
            | '!'
            | '?'
            | ':'
            | ';'
    )
}

#[inline(always)]
fn is_v2_content(c: char) -> bool {
    !c.is_whitespace() && !is_digit(c) && !is_v2_punct(c)
}

#[inline(always)]
fn is_v3_ja_content(c: char) -> bool {
    !c.is_ascii() && !c.is_whitespace() && !is_digit(c) && !is_v2_punct(c)
}

#[inline(always)]
fn is_v4_punct_or_symbol(c: char) -> bool {
    is_v2_punct(c)
        || matches!(
            c,
            '￥' | '％'
                | '＋'
                | '－'
                | '＝'
                | '／'
                | '＠'
                | '＃'
                | '＄'
                | '※'
                | '〒'
                | '→'
                | '←'
                | '↑'
                | '↓'
                | '×'
                | '÷'
                | '±'
                | '≒'
                | '≠'
                | '≦'
                | '≧'
                | '∞'
                | '℃'
                | '‘'
                | '’'
                | '“'
                | '”'
                | '○'
                | '●'
                | '△'
                | '▲'
                | '□'
                | '■'
                | '◎'
                | '★'
                | '☆'
                | '♪'
        )
}

/// True Japanese content character for `CTOK v2` (`ver=4`):
/// Kanji (CJK Unified / Ext A / Compat / Ext B-G) + Hiragana + Katakana + `ー々〆ヵヶ`.
/// Foreign scripts (Hangul/Cyrillic/Arabic) and Emojis are intentionally excluded so they NEVER glue
/// onto Japanese words and instead route cleanly to 1-codepoint discrete or `<UTF8_VEC>` tokens!
#[inline(always)]
fn is_v4_ja_script(c: char) -> bool {
    let cp = c as u32;
    (0x3041..=0x3096).contains(&cp)       // Hiragana
        || (0x30A1..=0x30FA).contains(&cp) // Katakana
        || (0x4E00..=0x9FFF).contains(&cp) // CJK Unified Ideographs
        || (0x3400..=0x4DBF).contains(&cp) // CJK Ext A (JIS-3)
        || (0xF900..=0xFAFF).contains(&cp) // CJK Compatibility Ideographs
        || (0x20000..=0x323AF).contains(&cp) // CJK Ext B..G (JIS-3/4)
        || (0xFF66..=0xFF9F).contains(&cp) // Halfwidth Katakana
        || matches!(c, 'ー' | '々' | '〆' | 'ヵ' | 'ヶ' | 'ヽ' | 'ヾ' | 'ゝ' | 'ゞ')
}

#[inline(always)]
fn is_ascii_ident(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

/// ASCII branch for `CTOK v2` (`ver=4`): extends `v3` with `_`-joined code identifiers
/// (`vocab_size`, `encode_v2`) and common ASCII bracket pairs (`()`, `[]`, `{}`, `();`),
/// while preserving the strict 32-byte chunk cap and IME single-digit stability.
#[inline]
fn pretokenize_v4_ascii_next(bytes: &[u8], pos: usize, at_line_start: bool) -> (usize, bool) {
    let n = bytes.len();
    let b0 = bytes[pos];

    if at_line_start && (b0 == b' ' || b0 == b'\t') {
        let cap = if b0 == b' ' { 16 } else { 8 };
        let mut end = pos + 1;
        while end < n && (end - pos) < cap && bytes[end] == b0 {
            end += 1;
        }
        return (end - pos, false);
    }

    if b0 == b'\r' {
        let len = if pos + 1 < n && bytes[pos + 1] == b'\n' {
            2
        } else {
            1
        };
        return (len, true);
    }
    if b0 == b'\n' {
        let mut end = pos + 1;
        while end < n && (end - pos) < 4 && bytes[end] == b'\n' {
            end += 1;
        }
        return (end - pos, true);
    }

    if b0 == b'\'' && pos > 0 && bytes[pos - 1].is_ascii_alphabetic() {
        let rem = n - pos;
        if rem >= 3 {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            let b2 = bytes[pos + 2].to_ascii_lowercase();
            let after_alpha = rem > 3 && bytes[pos + 3].is_ascii_alphabetic();
            if !after_alpha && matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return (3, false);
            }
        }
        if rem >= 2 {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            let after_alpha = rem > 2 && bytes[pos + 2].is_ascii_alphabetic();
            if !after_alpha && matches!(b1, b's' | b't' | b'm' | b'd') {
                return (2, false);
            }
        }
    }

    if b0 == b' ' && pos + 1 < n && is_ascii_ident(bytes[pos + 1]) {
        let mut end = pos + 2;
        while end < n && (end - pos) < 32 && is_ascii_ident(bytes[end]) {
            end += 1;
        }
        return (end - pos, false);
    }

    if b0 == b' ' && pos + 1 < n {
        let rem = n - pos;
        if rem >= 3
            && matches!(
                &bytes[pos + 1..pos + 3],
                b"=="
                    | b"!="
                    | b"<="
                    | b">="
                    | b"->"
                    | b"=>"
                    | b"&&"
                    | b"||"
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b"::"
                    | b"//"
                    | b"/*"
                    | b".."
                    | b"()"
                    | b"[]"
                    | b"{}"
            )
        {
            return (3, false);
        }
        if matches!(
            bytes[pos + 1],
            b'{' | b'}'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'='
                | b'+'
                | b'-'
                | b'*'
                | b'/'
                | b'<'
                | b'>'
                | b'&'
                | b'|'
                | b'!'
                | b'?'
                | b':'
                | b';'
                | b'"'
                | b'\''
                | b'#'
                | b'@'
                | b'$'
        ) {
            return (2, false);
        }
    }

    if b0 == b' ' || b0 == b'\t' {
        let mut end = pos + 1;
        while end < n && (end - pos) < 16 && (bytes[end] == b' ' || bytes[end] == b'\t') {
            end += 1;
        }
        if end - pos > 1 && bytes[end - 1] == b' ' && end < n && is_ascii_ident(bytes[end]) {
            end -= 1;
        }
        return (end - pos, false);
    }

    if is_ascii_ident(b0) {
        let mut end = pos + 1;
        while end < n && (end - pos) < 32 && is_ascii_ident(bytes[end]) {
            end += 1;
        }
        return (end - pos, false);
    }

    if b0.is_ascii_digit() {
        return (1, false);
    }

    let rem = n - pos;
    if rem >= 3 {
        let s3 = &bytes[pos..pos + 3];
        if s3 == b"..." || s3 == b"..=" || s3 == b"();" {
            return (3, false);
        }
    }
    if rem >= 2 {
        if bytes[pos + 1] == b'\n' && matches!(b0, b';' | b',' | b'{' | b'}' | b')' | b':') {
            return (2, true);
        }
        let s2 = &bytes[pos..pos + 2];
        if matches!(
            s2,
            b"=="
                | b"!="
                | b"<="
                | b">="
                | b"->"
                | b"=>"
                | b"::"
                | b"&&"
                | b"||"
                | b"+="
                | b"-="
                | b"*="
                | b"/="
                | b"//"
                | b"/*"
                | b"*/"
                | b"**"
                | b"<<"
                | b">>"
                | b"??"
                | b"?."
                | b"()"
                | b"[]"
                | b"{}"
                | b");"
                | b"),"
                | b")."
                | b"){"
                | b"];"
                | b"],"
                | b"]."
                | b"};"
                | b"},"
                | b"\","
                | b"\";"
                | b"\")"
                | b"\"]"
                | b"\"}"
                | b"\":"
                | b"(\""
        ) {
            return (2, false);
        }
    }
    (1, false)
}

/// Unified `CTOK v2` (`ver=4`) branchless pretokenizer step:
/// Fixes `v3`'s non-ASCII glue-bomb (isolates Emojis, Hangul, Cyrillic, and fullwidth math/currency cleanly!)
/// while preserving 100% of Japanese cross-script SuperBPE (`日本の`, `ている`) and zero-duplication EN+Code!
#[inline]
pub fn pretokenize_v4_next(text: &str, pos: usize, at_line_start: bool) -> (usize, bool) {
    let bytes = text.as_bytes();
    let b0 = bytes[pos];
    if b0 < 128 {
        return pretokenize_v4_ascii_next(bytes, pos, at_line_start);
    }
    let rest = &text[pos..];
    let c0 = rest.chars().next().unwrap();
    if is_digit(c0) || is_v4_punct_or_symbol(c0) {
        return (c0.len_utf8(), false);
    }
    if c0.is_whitespace() {
        let len: usize = rest
            .chars()
            .take(8)
            .take_while(|&c| !c.is_ascii() && c.is_whitespace())
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    if is_v4_ja_script(c0) {
        let len: usize = rest
            .chars()
            .take(32)
            .take_while(|&c| is_v4_ja_script(c))
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    // Non-Japanese Unicode (Emoji, Hangul, Cyrillic, Arabic, rare symbols): clean 1-codepoint chunk -> 1 discrete or 1 <UTF8_VEC>!
    (c0.len_utf8(), false)
}

/// Japanese & Chinese clause/sentence punctuation allowed to attach inside `ver = 5` SuperToken runs.
#[inline(always)]
pub fn is_v5_ja_punct(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
            | '！'
            | '？'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '【'
            | '】'
            | '・'
            | '：'
            | '，'
            | '；'
            | '“'
            | '”'
            | '《'
            | '》'
    )
}

#[inline(always)]
pub fn is_v5_ja_run(c: char) -> bool {
    is_v4_ja_script(c) || is_v5_ja_punct(c)
}

#[inline]
fn pretokenize_v5_ascii_next(bytes: &[u8], pos: usize, at_line_start: bool) -> (usize, bool) {
    let n = bytes.len();
    let b0 = bytes[pos];
    // 1. SWAR bit-parallel ASCII digit-run segmentation (2..=7 -> 1 packed tok, >=8 -> R2L 6-digit)
    if b0.wrapping_sub(b'0') < 10 {
        let run_len = scan_ascii_digit_run(bytes, pos);
        if run_len <= 7 {
            return (run_len, false);
        }
        let rem = run_len % 6;
        return (if rem == 0 { 6 } else { rem }, false);
    }
    // 1b. Leading-space ASCII digit run (`' '` + 1..=6 digits -> 1 packed token, 0 vocab slots!)
    if !at_line_start && b0 == b' ' && pos + 1 < n && bytes[pos + 1].wrapping_sub(b'0') < 10 {
        let dlen = scan_ascii_digit_run(bytes, pos + 1);
        if dlen <= 6 {
            return (1 + dlen, false);
        }
        return (1, false);
    }
    // 2. Leading-space Hangul run (`' '` + up to 31 Hangul syllables)
    if !at_line_start && b0 == b' ' && is_hangul_utf8_at(bytes, pos + 1) {
        let mut cur = pos + 1;
        let mut cnt = 1usize;
        while cnt < 32 && is_hangul_utf8_at(bytes, cur) {
            cur += 3;
            cnt += 1;
        }
        return (cur - pos, false);
    }
    // 3. Newlines + following indentation spaces/tabs (`"\n    "`, `"\n\n"`, up to 17 bytes)
    if b0 == b'\r' {
        let len = if pos + 1 < n && bytes[pos + 1] == b'\n' {
            2
        } else {
            1
        };
        return (len, true);
    }
    if b0 == b'\n' {
        let mut cur = pos + 1;
        if cur < n && (bytes[cur] == b' ' || bytes[cur] == b'\t') {
            let ws = bytes[cur];
            let cap = if ws == b' ' { 16 } else { 8 };
            let start_ws = cur;
            while cur < n && (cur - start_ws) < cap && bytes[cur] == ws {
                cur += 1;
            }
            return (cur - pos, false);
        }
        while cur < n && (cur - pos) < 4 && bytes[cur] == b'\n' {
            cur += 1;
        }
        return (cur - pos, true);
    }
    // 4. Unified Code & English ASCII run (up to 32 bytes; stops at \r, \n, non-ASCII,
    //    leading-space Hangul, or 2+ contiguous ASCII digits; backtracks to last space/boundary
    //    when hitting the 32-byte cap mid-word so leading-space words NEVER split!)
    let mut cur = pos + 1;
    let mut last_space = 0usize;
    while cur < n && (cur - pos) < 32 {
        let b = bytes[cur];
        if b >= 128 || b == b'\n' || b == b'\r' {
            break;
        }
        if b.wrapping_sub(b'0') < 10 && cur + 1 < n && bytes[cur + 1].wrapping_sub(b'0') < 10 {
            break;
        }
        if b == b' ' && cur + 1 < n && bytes[cur + 1].wrapping_sub(b'0') < 10 {
            break;
        }
        if b == b' ' && is_hangul_utf8_at(bytes, cur + 1) {
            break;
        }
        if b == b' ' && cur > pos + 1 {
            last_space = cur;
        }
        cur += 1;
    }
    if cur - pos == 32
        && cur < n
        && bytes[cur] < 128
        && bytes[cur] != b' '
        && bytes[cur] != b'\n'
        && bytes[cur] != b'\r'
        && last_space > pos
    {
        cur = last_space;
    }
    (cur - pos, false)
}

/// Zero-regex finite-state pretokenizer step (`ver = 5` DP + Bilingual SuperToken mode):
/// Allows Japanese clause punctuation (`、。！？「」『』（）【】・：`) inside <= 32-codepoint
/// Japanese runs, and groups pure-alpha English prose words + contractions + trailing `, . ? !`
/// inside <= 32-byte English runs (code identifiers with `_`, digits, and operators stay isolated).
#[inline]
pub fn pretokenize_v5_next(text: &str, pos: usize, at_line_start: bool) -> (usize, bool) {
    let bytes = text.as_bytes();
    let b0 = bytes[pos];
    if b0 < 128 {
        return pretokenize_v5_ascii_next(bytes, pos, at_line_start);
    }
    let rest = &text[pos..];
    let c0 = rest.chars().next().unwrap();
    if is_v5_ja_run(c0) {
        let len: usize = rest
            .chars()
            .take(32)
            .take_while(|&c| is_v5_ja_run(c))
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    if is_hangul_cp(c0 as u32) {
        let len: usize = rest
            .chars()
            .take(32)
            .take_while(|&c| is_hangul_cp(c as u32))
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    if is_digit(c0) || is_v4_punct_or_symbol(c0) {
        return (c0.len_utf8(), false);
    }
    if c0.is_whitespace() {
        let len: usize = rest
            .chars()
            .take(8)
            .take_while(|&c| !c.is_ascii() && c.is_whitespace())
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    (c0.len_utf8(), false)
}

/// Split UTF-8 text into exact `ver = 5` pretokenizer chunks.
pub fn pretokenize_v5(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let mut at_line_start = true;
    while pos < text.len() {
        let (len, next_ls) = pretokenize_v5_next(text, pos, at_line_start);
        chunks.push(&text[pos..pos + len]);
        pos += len;
        at_line_start = next_ls;
    }
    chunks
}

/// Split UTF-8 text into exact `CTOK v2` (`ver=4`) pretokenizer chunks.
pub fn pretokenize_v4(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let mut at_line_start = true;
    while pos < text.len() {
        let (len, next_ls) = pretokenize_v4_next(text, pos, at_line_start);
        chunks.push(&text[pos..pos + len]);
        pos += len;
        at_line_start = next_ls;
    }
    chunks
}

/// Unified `CTOK v3` branchless pretokenizer step (JA + EN + Code, zero regex, strictly O(N)).
/// Returns `(chunk_byte_len, next_at_line_start)`.
#[inline]
pub fn pretokenize_v3_next(text: &str, pos: usize, at_line_start: bool) -> (usize, bool) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let b0 = bytes[pos];

    // 1. Line-start indentation preservation (`2/4/8/16` spaces or `\t` runs)
    if at_line_start && (b0 == b' ' || b0 == b'\t') {
        let cap = if b0 == b' ' { 16 } else { 8 };
        let mut end = pos + 1;
        while end < n && (end - pos) < cap && bytes[end] == b0 {
            end += 1;
        }
        return (end - pos, false);
    }

    // 2. Newlines (`\r\n`, `\n{1,4}`, `\r`)
    if b0 == b'\r' {
        let len = if pos + 1 < n && bytes[pos + 1] == b'\n' {
            2
        } else {
            1
        };
        return (len, true);
    }
    if b0 == b'\n' {
        let mut end = pos + 1;
        while end < n && (end - pos) < 4 && bytes[end] == b'\n' {
            end += 1;
        }
        return (end - pos, true);
    }

    // 3. English contractions (`'s | 't | 'm | 'd | 're | 've | 'll`, ASCII-letter preceded -> Rust lifetime safe!)
    if b0 == b'\'' && pos > 0 && bytes[pos - 1].is_ascii_alphabetic() {
        let rem = n - pos;
        if rem >= 3 {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            let b2 = bytes[pos + 2].to_ascii_lowercase();
            let after_alpha = rem > 3 && bytes[pos + 3].is_ascii_alphabetic();
            if !after_alpha && matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return (3, false);
            }
        }
        if rem >= 2 {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            let after_alpha = rem > 2 && bytes[pos + 2].is_ascii_alphabetic();
            if !after_alpha && matches!(b1, b's' | b't' | b'm' | b'd') {
                return (2, false);
            }
        }
    }

    // 4. Conditional leading-space English word attachment (`' ' + [A-Za-z]+`, zero kanji space duplication!)
    if b0 == b' ' && pos + 1 < n && bytes[pos + 1].is_ascii_alphabetic() {
        let mut end = pos + 2;
        while end < n && (end - pos) < 32 && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
        return (end - pos, false);
    }

    // 5. Mid-line horizontal whitespace (leave 1 trailing space before an ASCII letter if run > 1)
    if b0 == b' ' || b0 == b'\t' {
        let mut end = pos + 1;
        while end < n && (end - pos) < 16 && (bytes[end] == b' ' || bytes[end] == b'\t') {
            end += 1;
        }
        if end - pos > 1 && bytes[end - 1] == b' ' && end < n && bytes[end].is_ascii_alphabetic() {
            end -= 1;
        }
        return (end - pos, false);
    }

    // 6. Bare ASCII alphabetic word / identifier chunk
    if b0.is_ascii_alphabetic() {
        let mut end = pos + 1;
        while end < n && (end - pos) < 32 && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
        return (end - pos, false);
    }

    // 7. Single ASCII digit (IME edit-stable)
    if b0.is_ascii_digit() {
        return (1, false);
    }

    // 8. Multi-char code operators (`... ..= == != <= >= -> => :: && || += -= *= /= // /* */ ** << >> ?? ?.`)
    if b0 < 128 {
        let rem = n - pos;
        if rem >= 3 {
            let s3 = &bytes[pos..pos + 3];
            if s3 == b"..." || s3 == b"..=" {
                return (3, false);
            }
        }
        if rem >= 2 {
            let s2 = &bytes[pos..pos + 2];
            if matches!(
                s2,
                b"=="
                    | b"!="
                    | b"<="
                    | b">="
                    | b"->"
                    | b"=>"
                    | b"::"
                    | b"&&"
                    | b"||"
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b"//"
                    | b"/*"
                    | b"*/"
                    | b"**"
                    | b"<<"
                    | b">>"
                    | b"??"
                    | b"?."
            ) {
                return (2, false);
            }
        }
        return (1, false);
    }

    // 9. Non-ASCII UTF-8: fullwidth digits, Japanese punct, or bounded Japanese/Unicode content span
    let rest = &text[pos..];
    let c0 = rest.chars().next().unwrap();
    if is_digit(c0) || is_v2_punct(c0) {
        return (c0.len_utf8(), false);
    }
    if c0.is_whitespace() {
        let len: usize = rest
            .chars()
            .take(8)
            .take_while(|&c| !c.is_ascii() && c.is_whitespace())
            .map(|c| c.len_utf8())
            .sum();
        return (len.max(c0.len_utf8()), false);
    }
    let len: usize = rest
        .chars()
        .take(32)
        .take_while(|&c| is_v3_ja_content(c))
        .map(|c| c.len_utf8())
        .sum();
    (len.max(c0.len_utf8()), false)
}

/// Split UTF-8 text into exact `CTOK v3` pretokenizer chunks (useful for trainer parity & tests).
pub fn pretokenize_v3(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let mut at_line_start = true;
    while pos < text.len() {
        let (len, next_ls) = pretokenize_v3_next(text, pos, at_line_start);
        chunks.push(&text[pos..pos + len]);
        pos += len;
        at_line_start = next_ls;
    }
    chunks
}

fn read_u32(data: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > data.len() {
        return Err("unexpected EOF in CTOK".into());
    }
    let v = u32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_u16(data: &[u8], off: &mut usize) -> Result<u16, String> {
    if *off + 2 > data.len() {
        return Err("unexpected EOF in CTOK".into());
    }
    let v = u16::from_le_bytes([data[*off], data[*off + 1]]);
    *off += 2;
    Ok(v)
}

impl CombuTok {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = std::fs::read(path.as_ref())
            .map_err(|e| format!("failed to read CTOK {}: {e}", path.as_ref().display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 28 || &data[0..4] != b"CTOK" {
            return Err("invalid CTOK magic".into());
        }
        let mut off = 4usize;
        let ver = read_u32(data, &mut off)?;
        if ver != 1 && ver != 2 && ver != 3 && ver != 4 && ver != 5 {
            return Err(format!("unsupported CTOK version: {ver}"));
        }
        let vocab_size = read_u32(data, &mut off)? as usize;
        let max_vocab = if ver >= 5 { 1_000_000 } else { 65_536 };
        if vocab_size == 0 || vocab_size > max_vocab {
            return Err(format!(
                "CTOK v{ver} vocab_size out of range (1..={max_vocab}): {vocab_size}"
            ));
        }
        let pad_id = read_u32(data, &mut off)? as usize;
        let bos_id = read_u32(data, &mut off)? as usize;
        let rev_bos_id = read_u32(data, &mut off)? as usize;
        let eos_id = read_u32(data, &mut off)? as usize;

        let mut byte_to_tok = [0u16; 256];
        let mut utf8_vec_id = u32::MAX;
        let mut flags = 0u32;
        if ver >= 4 {
            let uv = read_u32(data, &mut off)?;
            if uv as usize >= vocab_size {
                return Err(format!("CTOK v{ver} utf8_vec_id out of range: {uv}"));
            }
            utf8_vec_id = uv;
            flags = read_u32(data, &mut off)?;
        } else {
            for slot in &mut byte_to_tok {
                *slot = read_u16(data, &mut off)?;
            }
        }

        let mut vocab_offsets = Vec::with_capacity(vocab_size + 1);
        for _ in 0..=vocab_size {
            vocab_offsets.push(read_u32(data, &mut off)?);
        }
        let v_bytes_len = read_u32(data, &mut off)? as usize;
        if off + v_bytes_len > data.len() {
            return Err("truncated CTOK vocab_bytes".into());
        }
        let vocab_bytes = data[off..off + v_bytes_len].to_vec();
        off += v_bytes_len;

        // Build O(1) flat BMP lookup (128 KB, zero SipHash for all Japanese!) + SMP fallback + precomputed tok_to_byte
        let mut tok_to_byte = vec![u16::MAX; vocab_size];
        if ver < 4 {
            for (b, &bt) in byte_to_tok.iter().enumerate() {
                if (bt as usize) < vocab_size {
                    tok_to_byte[bt as usize] = b as u16;
                }
            }
        }
        let mut ascii_to_tok = [u32::MAX; 128];
        let mut bmp_to_tok = vec![u32::MAX; 65_536];
        let mut smp_to_tok = HashMap::with_capacity(256);
        for tid in 0..vocab_size {
            if tid == pad_id
                || tid == bos_id
                || tid == rev_bos_id
                || tid == eos_id
                || (ver >= 4 && tid == utf8_vec_id as usize)
                || tok_to_byte[tid] != u16::MAX
            {
                continue;
            }
            let s = vocab_offsets[tid] as usize;
            let e = vocab_offsets[tid + 1] as usize;
            if let Ok(piece) = std::str::from_utf8(&vocab_bytes[s..e]) {
                let mut it = piece.chars();
                if let (Some(ch), None) = (it.next(), it.next()) {
                    let cp = ch as u32;
                    if cp < 128 {
                        ascii_to_tok[cp as usize] = tid as u32;
                        bmp_to_tok[cp as usize] = tid as u32;
                    } else if cp < 65_536 {
                        bmp_to_tok[cp as usize] = tid as u32;
                    } else {
                        smp_to_tok.insert(ch, tid as u32);
                    }
                }
            }
        }

        let n_merges = read_u32(data, &mut off)? as usize;
        if n_merges >= u16::MAX as usize {
            return Err(format!(
                "CTOK n_merges ({n_merges}) exceeds u16::MAX-1 sentinel limit"
            ));
        }
        let (merge_table, merge_mask, merge_shift) = if n_merges == 0 {
            (Vec::new(), 0usize, 0u32)
        } else {
            let cap = (n_merges * 4).next_power_of_two().max(64);
            let mask = cap - 1;
            let shift = 32 - cap.trailing_zeros();
            let mut tbl = vec![u64::MAX; cap];
            for rank in 0..n_merges {
                let a = read_u16(data, &mut off)?;
                let b = read_u16(data, &mut off)?;
                let ab = read_u16(data, &mut off)?;
                let key = ((a as u32) << 16) | (b as u32);
                let mut idx = (key.wrapping_mul(0x9E37_79B1) >> shift) as usize & mask;
                loop {
                    let cur = tbl[idx];
                    if cur == u64::MAX {
                        tbl[idx] = (key as u64) | ((rank as u64) << 32) | ((ab as u64) << 48);
                        break;
                    }
                    if (cur as u32) == key {
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
            (tbl, mask, shift)
        };

        // Build O(1) whole-chunk / piece lookup table for `ver >= 4` when certified (`flags & 1 != 0`).
        let mut first_char_max_len = if ver >= 5 {
            vec![1u8; 65_536]
        } else {
            Vec::new()
        };
        let (chunk_table, chunk_mask) = if ver >= 4 && (flags & 1) != 0 {
            let cap = (vocab_size * 2).next_power_of_two().max(64);
            let mask = cap - 1;
            let mut tbl = vec![u64::MAX; cap];
            for tid in 0..vocab_size {
                if tid == pad_id
                    || tid == bos_id
                    || tid == rev_bos_id
                    || tid == eos_id
                    || tid == utf8_vec_id as usize
                {
                    continue;
                }
                let s = vocab_offsets[tid] as usize;
                let e = vocab_offsets[tid + 1] as usize;
                if e <= s {
                    continue;
                }
                if ver >= 5 {
                    if let Ok(piece) = std::str::from_utf8(&vocab_bytes[s..e]) {
                        let mut it = piece.chars();
                        if let Some(c0) = it.next() {
                            let clen = 1 + it.count();
                            let cp = c0 as u32;
                            if clen > 1 && cp < 65_536 {
                                let clamped = clen.min(32) as u8;
                                if clamped > first_char_max_len[cp as usize] {
                                    first_char_max_len[cp as usize] = clamped;
                                }
                            }
                        }
                    }
                }
                let h = hash_chunk_bytes(&vocab_bytes[s..e]);
                let mut idx = (h as usize) & mask;
                loop {
                    if tbl[idx] == u64::MAX {
                        tbl[idx] = (h as u64) | ((tid as u64) << 32);
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
            (tbl, mask)
        } else {
            (Vec::new(), 0usize)
        };

        Ok(Self {
            version: ver,
            vocab_size,
            pad_id,
            bos_id,
            rev_bos_id,
            eos_id,
            utf8_vec_id,
            flags,
            byte_to_tok,
            vocab_offsets,
            vocab_bytes,
            ascii_to_tok,
            bmp_to_tok,
            smp_to_tok,
            tok_to_byte,
            merge_table,
            merge_mask,
            merge_shift,
            chunk_table,
            chunk_mask,
            first_char_max_len,
        })
    }

    /// Whole-chunk lookup for `ver = 4` (valid because every vocabulary entry is BPE-reachable):
    /// returns the token ID when the whole pretokenized chunk is itself a vocabulary entry.
    #[inline(always)]
    pub fn lookup_whole_chunk(&self, chunk: &[u8]) -> Option<u32> {
        if self.chunk_table.is_empty() || chunk.is_empty() {
            return None;
        }
        let h = hash_chunk_bytes(chunk);
        let mask = self.chunk_mask;
        let mut idx = (h as usize) & mask;
        loop {
            let entry = unsafe { *self.chunk_table.get_unchecked(idx) };
            if entry == u64::MAX {
                return None;
            }
            if (entry as u32) == h {
                let tid = (entry >> 32) as usize;
                let s = unsafe { *self.vocab_offsets.get_unchecked(tid) } as usize;
                let e = unsafe { *self.vocab_offsets.get_unchecked(tid + 1) } as usize;
                if &self.vocab_bytes[s..e] == chunk {
                    return Some(tid as u32);
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    pub fn lookup_merge(&self, a: u16, b: u16) -> (u16, u16) {
        if self.merge_table.is_empty() {
            return (u16::MAX, 0);
        }
        let key = ((a as u32) << 16) | (b as u32);
        let mask = self.merge_mask;
        let mut idx = (key.wrapping_mul(0x9E37_79B1) >> self.merge_shift) as usize & mask;
        loop {
            let entry = unsafe { *self.merge_table.get_unchecked(idx) };
            if entry == u64::MAX {
                return (u16::MAX, 0);
            }
            if (entry as u32) == key {
                return ((entry >> 32) as u16, (entry >> 48) as u16);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    pub fn lookup_char(&self, ch: char) -> Option<u32> {
        let code = ch as u32;
        if code < 65_536 {
            let tid = unsafe { *self.bmp_to_tok.get_unchecked(code as usize) };
            return if tid != u32::MAX { Some(tid) } else { None };
        }
        self.smp_to_tok.get(&ch).copied()
    }

    #[inline(always)]
    pub fn piece_bytes(&self, tid: usize) -> &[u8] {
        if tid >= self.vocab_size {
            return &[];
        }
        let s = self.vocab_offsets[tid] as usize;
        let e = self.vocab_offsets[tid + 1] as usize;
        &self.vocab_bytes[s..e]
    }

    #[inline(always)]
    pub fn piece_str(&self, tid: usize) -> &str {
        std::str::from_utf8(self.piece_bytes(tid)).unwrap_or("")
    }

    #[inline(always)]
    pub fn is_v2_content_piece(&self, tid: usize) -> bool {
        if tid <= 3 || tid >= self.vocab_size {
            return false;
        }
        let p = self.piece_str(tid);
        if p.is_empty() || (p.starts_with("<0x") && p.ends_with('>')) {
            return false;
        }
        p.chars().all(is_v2_content)
    }

    #[inline]
    fn run_bpe_on_tmp(&self, tmp: &mut Vec<u16>) {
        let n0 = tmp.len();
        if n0 <= 1 {
            return;
        }
        // Fast incremental-neighbor BPE merge loop (exact bit-for-bit parity with HF `models.BPE`!):
        // Caches pair `(rank, ab)` on stack for chunks <= 65 tokens, re-probing ONLY the 2 newly-formed neighbor pairs!
        if n0 <= 65 {
            let mut ranks = [u16::MAX; 64];
            let mut merged = [0u16; 64];
            let mut cur_pairs = n0 - 1;
            for i in 0..cur_pairs {
                let (rk, ab) = self.lookup_merge(tmp[i], tmp[i + 1]);
                ranks[i] = rk;
                merged[i] = ab;
            }
            while cur_pairs > 0 {
                let mut best_rank = u16::MAX;
                let mut best_pair = (0u16, 0u16);
                let mut best_ab = 0u16;
                for i in 0..cur_pairs {
                    let rk = ranks[i];
                    if rk < best_rank {
                        best_rank = rk;
                        best_ab = merged[i];
                        best_pair = (tmp[i], tmp[i + 1]);
                    }
                }
                if best_rank == u16::MAX {
                    break;
                }
                let mut w = 0usize;
                let mut i = 0usize;
                let n = cur_pairs + 1;
                let mut single_pos = usize::MAX;
                let mut count_hits = 0usize;
                while i < n {
                    if i + 1 < n && tmp[i] == best_pair.0 && tmp[i + 1] == best_pair.1 {
                        tmp[w] = best_ab;
                        if count_hits == 0 {
                            single_pos = w;
                        }
                        count_hits += 1;
                        w += 1;
                        i += 2;
                    } else {
                        tmp[w] = tmp[i];
                        w += 1;
                        i += 1;
                    }
                }
                tmp.truncate(w);
                let new_pairs = w.saturating_sub(1);
                if count_hits == 1 && single_pos <= new_pairs {
                    if single_pos < new_pairs {
                        ranks.copy_within((single_pos + 1)..cur_pairs, single_pos);
                        merged.copy_within((single_pos + 1)..cur_pairs, single_pos);
                    }
                    if single_pos > 0 {
                        let (rk, ab) = self.lookup_merge(tmp[single_pos - 1], tmp[single_pos]);
                        ranks[single_pos - 1] = rk;
                        merged[single_pos - 1] = ab;
                    }
                    if single_pos < new_pairs {
                        let (rk, ab) = self.lookup_merge(tmp[single_pos], tmp[single_pos + 1]);
                        ranks[single_pos] = rk;
                        merged[single_pos] = ab;
                    }
                } else {
                    for j in 0..new_pairs {
                        let (rk, ab) = self.lookup_merge(tmp[j], tmp[j + 1]);
                        ranks[j] = rk;
                        merged[j] = ab;
                    }
                }
                cur_pairs = new_pairs;
            }
        } else {
            while tmp.len() >= 2 {
                let mut best_rank = u16::MAX;
                let mut best_ab = 0u16;
                let mut best_pair = (0u16, 0u16);
                for i in 0..tmp.len() - 1 {
                    let (rank, ab) = self.lookup_merge(tmp[i], tmp[i + 1]);
                    if rank < best_rank {
                        best_rank = rank;
                        best_ab = ab;
                        best_pair = (tmp[i], tmp[i + 1]);
                    }
                }
                if best_rank == u16::MAX {
                    break;
                }
                let mut w = 0usize;
                let mut i = 0usize;
                let n = tmp.len();
                while i < n {
                    if i + 1 < n && tmp[i] == best_pair.0 && tmp[i + 1] == best_pair.1 {
                        tmp[w] = best_ab;
                        w += 1;
                        i += 2;
                    } else {
                        tmp[w] = tmp[i];
                        w += 1;
                        i += 1;
                    }
                }
                tmp.truncate(w);
            }
        }
    }

    #[inline]
    fn encode_chunk(&self, chunk: &str, tmp: &mut Vec<u16>, out: &mut Vec<usize>) {
        if let Some(tid) = self.lookup_whole_chunk(chunk.as_bytes()) {
            out.push(tid as usize);
            return;
        }
        tmp.clear();
        let mut utf8_buf = [0u8; 4];
        for ch in chunk.chars() {
            let code = ch as u32;
            if code < 128 {
                let tid = unsafe { *self.ascii_to_tok.get_unchecked(code as usize) };
                if tid != u32::MAX {
                    tmp.push(tid as u16);
                } else if self.version == 4 {
                    tmp.push(self.utf8_vec_id as u16);
                } else {
                    tmp.push(self.byte_to_tok[code as usize]);
                }
            } else if code < 65_536 {
                let tid = unsafe { *self.bmp_to_tok.get_unchecked(code as usize) };
                if tid != u32::MAX {
                    tmp.push(tid as u16);
                } else if self.version == 4 {
                    tmp.push(self.utf8_vec_id as u16);
                } else {
                    for &b in ch.encode_utf8(&mut utf8_buf).as_bytes() {
                        tmp.push(self.byte_to_tok[b as usize]);
                    }
                }
            } else if let Some(&tid) = self.smp_to_tok.get(&ch) {
                tmp.push(tid as u16);
            } else if self.version == 4 {
                tmp.push(self.utf8_vec_id as u16);
            } else {
                for &b in ch.encode_utf8(&mut utf8_buf).as_bytes() {
                    tmp.push(self.byte_to_tok[b as usize]);
                }
            }
        }
        self.run_bpe_on_tmp(tmp);
        for &id in tmp.iter() {
            out.push(id as usize);
        }
    }

    #[inline]
    fn encode_chunk_v2(&self, chunk: &str, tmp: &mut Vec<u16>, out: &mut CtokV2Encoded) {
        if let Some(tid) = self.lookup_whole_chunk(chunk.as_bytes()) {
            out.ids.push(tid);
            return;
        }
        tmp.clear();
        for ch in chunk.chars() {
            let code = ch as u32;
            if code < 128 {
                let tid = unsafe { *self.ascii_to_tok.get_unchecked(code as usize) };
                if tid != u32::MAX {
                    tmp.push(tid as u16);
                } else {
                    tmp.push(self.utf8_vec_id as u16);
                    out.utf8_codepoints.push(code);
                }
            } else if code < 65_536 {
                let tid = unsafe { *self.bmp_to_tok.get_unchecked(code as usize) };
                if tid != u32::MAX {
                    tmp.push(tid as u16);
                } else {
                    tmp.push(self.utf8_vec_id as u16);
                    out.utf8_codepoints.push(code);
                }
            } else if let Some(&tid) = self.smp_to_tok.get(&ch) {
                tmp.push(tid as u16);
            } else {
                tmp.push(self.utf8_vec_id as u16);
                out.utf8_codepoints.push(code);
            }
        }
        self.run_bpe_on_tmp(tmp);
        out.ids.extend(tmp.iter().map(|&x| x as u32));
    }

    #[inline(always)]
    fn lookup_piece_with_fnv(&self, piece: &[u8], fnv_state: u32) -> Option<u32> {
        let mut h = fnv_state;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^= h >> 16;
        let mask = self.chunk_mask;
        let mut idx = (h as usize) & mask;
        loop {
            let entry = unsafe { *self.chunk_table.get_unchecked(idx) };
            if entry == u64::MAX {
                return None;
            }
            if (entry as u32) == h {
                let tid = (entry >> 32) as usize;
                let s = unsafe { *self.vocab_offsets.get_unchecked(tid) } as usize;
                let e = unsafe { *self.vocab_offsets.get_unchecked(tid + 1) } as usize;
                if &self.vocab_bytes[s..e] == piece {
                    return Some(tid as u32);
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Exact minimum-token DP encoder for `ver = 5` (`<= 32` codepoints per chunk).
    /// Tie-breaking: strictly fewer tokens first; on tie, smaller token ID (higher frequency).
    #[inline]
    fn encode_chunk_dp(
        &self,
        chunk: &str,
        out_ids_u32: Option<&mut Vec<u32>>,
        out_ids_usize: Option<&mut Vec<usize>>,
        mut out_cps: Option<&mut Vec<u32>>,
    ) {
        let bytes = chunk.as_bytes();
        // Zero-latency O(1) bit-packed multi-digit fast path (skips hash LUT & DP completely!)
        // Active in lossless `encode_v2` (where `out_cps` carries the packed u32 side-channel);
        // IDs-only `encode()` falls through to discrete digits so `decode(encode(x))` stays lossless.
        if out_cps.is_some() {
            if let Some(packed) = try_pack_digit_chunk(bytes) {
                if let Some(v) = out_ids_u32 {
                    v.push(self.utf8_vec_id);
                } else if let Some(v) = out_ids_usize {
                    v.push(self.utf8_vec_id as usize);
                }
                if let Some(ref mut vcp) = out_cps {
                    vcp.push(packed);
                }
                return;
            }
        }
        if let Some(tid) = self.lookup_whole_chunk(bytes) {
            if let Some(v) = out_ids_u32 {
                v.push(tid);
            } else if let Some(v) = out_ids_usize {
                v.push(tid as usize);
            }
            return;
        }
        let mut offs = [0usize; 33];
        let mut cps = [0u32; 32];
        let mut singles = [0u32; 32];
        let mut l = 0usize;
        let mut has_hangul = false;
        for (bpos, ch) in chunk.char_indices() {
            if l >= 32 {
                break;
            }
            let cp = ch as u32;
            has_hangul |= is_hangul_cp(cp);
            offs[l] = bpos;
            cps[l] = cp;
            let tid = if cp < 128 {
                let t = unsafe { *self.ascii_to_tok.get_unchecked(cp as usize) };
                if t != u32::MAX {
                    t
                } else {
                    self.utf8_vec_id
                }
            } else if cp < 65_536 {
                let t = unsafe { *self.bmp_to_tok.get_unchecked(cp as usize) };
                if t != u32::MAX {
                    t
                } else {
                    self.utf8_vec_id
                }
            } else {
                self.smp_to_tok
                    .get(&ch)
                    .copied()
                    .unwrap_or(self.utf8_vec_id)
            };
            singles[l] = tid;
            l += 1;
        }
        offs[l] = bytes.len();
        if l == 0 {
            return;
        }
        if l == 1 {
            let tid = singles[0];
            if let Some(v) = out_ids_u32 {
                v.push(tid);
            } else if let Some(v) = out_ids_usize {
                v.push(tid as usize);
            }
            if tid == self.utf8_vec_id {
                if let Some(ref mut vcp) = out_cps {
                    vcp.push(cps[0]);
                }
            }
            return;
        }

        let mut dp_cost = [0u16; 33];
        let mut dp_len = [1u8; 32];
        let mut dp_tid = [0u32; 32];

        for i in (0..l).rev() {
            let mut best_cost = 1u16 + dp_cost[i + 1];
            let mut best_len = 1u8;
            let mut best_tid = singles[i];

            let cp0 = cps[i];
            let max_l = if cp0 < 65_536 && !self.first_char_max_len.is_empty() {
                (unsafe { *self.first_char_max_len.get_unchecked(cp0 as usize) } as usize)
                    .min(l - i)
            } else {
                1
            };

            if max_l >= 2 && !self.chunk_table.is_empty() {
                // Incremental FNV-1a over UTF-8 bytes of codepoints i..i+len
                let mut fnv: u32 = 0x811C_9DC5;
                for &b in &bytes[offs[i]..offs[i + 1]] {
                    fnv ^= b as u32;
                    fnv = fnv.wrapping_mul(0x0100_0193);
                }
                for len in 2..=max_l {
                    let s_next = offs[i + len - 1];
                    let e_next = offs[i + len];
                    for &b in &bytes[s_next..e_next] {
                        fnv ^= b as u32;
                        fnv = fnv.wrapping_mul(0x0100_0193);
                    }
                    let cand_cost = 1u16 + dp_cost[i + len];
                    if cand_cost <= best_cost {
                        if let Some(tid) = self.lookup_piece_with_fnv(&bytes[offs[i]..e_next], fnv)
                        {
                            if cand_cost < best_cost || tid < best_tid {
                                best_cost = cand_cost;
                                best_len = len as u8;
                                best_tid = tid;
                            }
                        }
                    }
                }
            }
            // Zero-vocab-slot Hangul bit-pack (strictly fewer tokens than discrete lookup):
            // - `' '` + 2 Hangul syllables (len=3, bit 28)
            // - `' '` + 1 Hangul syllable  (len=2, bit 29)
            // - 2 bare Hangul syllables    (len=2, bit 30 only)
            if out_cps.is_some() && has_hangul {
                if cp0 == b' ' as u32 {
                    if i + 1 < l && is_hangul_cp(cps[i + 1]) {
                        if i + 2 < l && is_hangul_cp(cps[i + 2]) {
                            let cand_cost = 1u16 + dp_cost[i + 3];
                            if cand_cost < best_cost {
                                best_cost = cand_cost;
                                best_len = 3;
                                best_tid = self.utf8_vec_id;
                            }
                        }
                        let cand_cost = 1u16 + dp_cost[i + 2];
                        if cand_cost < best_cost {
                            best_cost = cand_cost;
                            best_len = 2;
                            best_tid = self.utf8_vec_id;
                        }
                    }
                } else if i + 1 < l && is_hangul_cp(cp0) && is_hangul_cp(cps[i + 1]) {
                    let cand_cost = 1u16 + dp_cost[i + 2];
                    if cand_cost < best_cost {
                        best_cost = cand_cost;
                        best_len = 2;
                        best_tid = self.utf8_vec_id;
                    }
                }
            }
            dp_cost[i] = best_cost;
            dp_len[i] = best_len;
            dp_tid[i] = best_tid;
        }

        let mut i = 0usize;
        if let Some(v) = out_ids_u32 {
            while i < l {
                let tid = dp_tid[i];
                v.push(tid);
                if tid == self.utf8_vec_id {
                    if let Some(ref mut vcp) = out_cps {
                        let dlen = dp_len[i];
                        vcp.push(if dlen == 3 {
                            pack_space_hangul_pair(cps[i + 1], cps[i + 2])
                        } else if dlen == 2 && cps[i] == b' ' as u32 {
                            pack_space_hangul_single(cps[i + 1])
                        } else if dlen == 2 {
                            pack_hangul_pair(cps[i], cps[i + 1])
                        } else {
                            cps[i]
                        });
                    }
                }
                i += dp_len[i] as usize;
            }
        } else if let Some(v) = out_ids_usize {
            while i < l {
                v.push(dp_tid[i] as usize);
                i += dp_len[i] as usize;
            }
        } else if let Some(ref mut vcp) = out_cps {
            while i < l {
                if dp_tid[i] == self.utf8_vec_id {
                    let dlen = dp_len[i];
                    vcp.push(if dlen == 3 {
                        pack_space_hangul_pair(cps[i + 1], cps[i + 2])
                    } else if dlen == 2 && cps[i] == b' ' as u32 {
                        pack_space_hangul_single(cps[i + 1])
                    } else if dlen == 2 {
                        pack_hangul_pair(cps[i], cps[i + 1])
                    } else {
                        cps[i]
                    });
                }
                i += dp_len[i] as usize;
            }
        }
    }

    /// Encode UTF-8 text into token IDs (no special tokens added).
    ///
    /// For `ver = 4` models every out-of-vocabulary codepoint becomes `<UTF8_VEC>` and its
    /// codepoint is NOT returned; use [`CombuTok::encode_v2`] when the output must be lossless.
    pub fn encode(&self, text: &str, out: &mut Vec<usize>) {
        let mut scratch = CtokScratch::new();
        self.encode_with_scratch(text, &mut scratch, out);
    }

    /// Zero-allocation variant of `encode` reusing `scratch` across sentences.
    pub fn encode_with_scratch(&self, text: &str, scratch: &mut CtokScratch, out: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        let tmp = &mut scratch.tmp;
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        if self.version >= 5 {
            let mut at_line_start = true;
            while pos < bytes.len() {
                let (chunk_len, next_ls) = pretokenize_v5_next(text, pos, at_line_start);
                self.encode_chunk_dp(&text[pos..pos + chunk_len], None, Some(out), None);
                pos += chunk_len;
                at_line_start = next_ls;
            }
            return;
        }
        if self.version == 4 {
            let mut at_line_start = true;
            while pos < bytes.len() {
                let (chunk_len, next_ls) = pretokenize_v4_next(text, pos, at_line_start);
                self.encode_chunk(&text[pos..pos + chunk_len], tmp, out);
                pos += chunk_len;
                at_line_start = next_ls;
            }
            return;
        }
        if self.version == 3 {
            let mut at_line_start = true;
            while pos < bytes.len() {
                let (chunk_len, next_ls) = pretokenize_v3_next(text, pos, at_line_start);
                self.encode_chunk(&text[pos..pos + chunk_len], tmp, out);
                pos += chunk_len;
                at_line_start = next_ls;
            }
            return;
        }
        if self.version == 2 {
            while pos < bytes.len() {
                let rest = &text[pos..];
                let c0 = rest.chars().next().unwrap();
                let chunk_len = if is_digit(c0) {
                    c0.len_utf8()
                } else if c0.is_whitespace() {
                    rest.chars()
                        .take_while(|&c| c.is_whitespace())
                        .map(|c| c.len_utf8())
                        .sum()
                } else if is_v2_punct(c0) {
                    rest.chars()
                        .take_while(|&c| is_v2_punct(c))
                        .map(|c| c.len_utf8())
                        .sum()
                } else {
                    rest.chars()
                        .take_while(|&c| is_v2_content(c))
                        .map(|c| c.len_utf8())
                        .sum()
                };
                let chunk = &text[pos..pos + chunk_len];
                self.encode_chunk(chunk, tmp, out);
                pos += chunk_len;
            }
            return;
        }
        while pos < bytes.len() {
            let rest = &text[pos..];
            let c0 = rest.chars().next().unwrap();
            let chunk_len = if is_digit(c0) {
                c0.len_utf8()
            } else if is_hira_or_bar(c0) {
                rest.chars()
                    .take_while(|&c| is_hira_or_bar(c))
                    .map(|c| c.len_utf8())
                    .sum()
            } else if is_kata_or_bar(c0) {
                rest.chars()
                    .take_while(|&c| is_kata_or_bar(c))
                    .map(|c| c.len_utf8())
                    .sum()
            } else if is_kanji_ext(c0) {
                rest.chars()
                    .take_while(|&c| is_kanji_ext(c))
                    .map(|c| c.len_utf8())
                    .sum()
            } else if c0.is_ascii_alphabetic() {
                rest.chars()
                    .take_while(|&c| c.is_ascii_alphabetic())
                    .map(|c| c.len_utf8())
                    .sum()
            } else if is_other_non_ws(c0) {
                rest.chars()
                    .take_while(|&c| is_other_non_ws(c))
                    .map(|c| c.len_utf8())
                    .sum()
            } else {
                rest.chars()
                    .take_while(|&c| c.is_whitespace())
                    .map(|c| c.len_utf8())
                    .sum()
            };
            let chunk = &text[pos..pos + chunk_len];
            self.encode_chunk(chunk, tmp, out);
            pos += chunk_len;
        }
    }

    pub fn encode_vec(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        self.encode(text, &mut out);
        out
    }

    /// Lossless `CTOK v2` (`ver=4`) encode returning discrete token IDs + single-vector `<UTF8_VEC>` codepoints!
    pub fn encode_v2_with_scratch(
        &self,
        text: &str,
        scratch: &mut CtokScratch,
        out: &mut CtokV2Encoded,
    ) {
        out.ids.clear();
        out.utf8_codepoints.clear();
        if text.is_empty() {
            return;
        }
        let tmp = &mut scratch.tmp;
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut at_line_start = true;
        if self.version >= 5 {
            while pos < bytes.len() {
                let (chunk_len, next_ls) = pretokenize_v5_next(text, pos, at_line_start);
                self.encode_chunk_dp(
                    &text[pos..pos + chunk_len],
                    Some(&mut out.ids),
                    None,
                    Some(&mut out.utf8_codepoints),
                );
                pos += chunk_len;
                at_line_start = next_ls;
            }
            return;
        }
        while pos < bytes.len() {
            let (chunk_len, next_ls) = pretokenize_v4_next(text, pos, at_line_start);
            self.encode_chunk_v2(&text[pos..pos + chunk_len], tmp, out);
            pos += chunk_len;
            at_line_start = next_ls;
        }
    }

    pub fn encode_v2(&self, text: &str) -> CtokV2Encoded {
        let mut scratch = CtokScratch::new();
        let mut out = CtokV2Encoded {
            ids: Vec::with_capacity(text.len() / 2 + 4),
            utf8_codepoints: Vec::new(),
        };
        self.encode_v2_with_scratch(text, &mut scratch, &mut out);
        out
    }

    /// Collect exact `<UTF8_VEC>` side-channel payloads (OOV Unicode codepoints, bit-packed
    /// multi-digit runs, and bit-packed Hangul pairs/space-singles) for a line in `ver >= 5` chunk
    /// order without running DP on normal non-Hangul/in-vocab chunks.
    pub fn collect_side_channel_v5(&self, text: &str, out_cps: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut at_line_start = true;
        while pos < bytes.len() {
            let (chunk_len, next_ls) = pretokenize_v5_next(text, pos, at_line_start);
            let chunk = &text[pos..pos + chunk_len];
            pos += chunk_len;
            at_line_start = next_ls;
            if let Some(packed) = try_pack_digit_chunk(chunk.as_bytes()) {
                out_cps.push(packed);
                continue;
            }
            let needs_dp = chunk
                .chars()
                .any(|ch| is_hangul_cp(ch as u32) || self.lookup_char(ch).is_none());
            if needs_dp {
                self.encode_chunk_dp(chunk, None, None, Some(out_cps));
            }
        }
    }

    /// Strict lossless decode for `CTOK v2` (`ver >= 4`): returns an error if the `<UTF8_VEC>`
    /// side-channel count mismatches or contains an invalid packed payload / codepoint.
    pub fn try_decode_v2(&self, enc: &CtokV2Encoded) -> Result<String, String> {
        let mut out = String::with_capacity(enc.ids.len() * 4);
        let mut cp_idx = 0usize;
        for &id16 in &enc.ids {
            let id = id16 as usize;
            if id == self.pad_id || id == self.bos_id || id == self.rev_bos_id || id == self.eos_id
            {
                continue;
            }
            if id >= self.vocab_size {
                return Err(format!(
                    "token id {id} out of range (vocab_size={})",
                    self.vocab_size
                ));
            }
            if id16 == self.utf8_vec_id {
                let Some(&cp) = enc.utf8_codepoints.get(cp_idx) else {
                    return Err(format!(
                        "missing side-channel entry at index {cp_idx} for <UTF8_VEC>"
                    ));
                };
                cp_idx += 1;
                try_unpack_side_channel_payload(cp, &mut out)?;
            } else {
                let s = self.vocab_offsets[id] as usize;
                let e = self.vocab_offsets[id + 1] as usize;
                let piece = std::str::from_utf8(&self.vocab_bytes[s..e])
                    .map_err(|_| format!("invalid UTF-8 in vocab piece {id}"))?;
                out.push_str(piece);
            }
        }
        if cp_idx != enc.utf8_codepoints.len() {
            return Err(format!(
                "unused side-channel entries: consumed {cp_idx}, got {}",
                enc.utf8_codepoints.len()
            ));
        }
        Ok(out)
    }

    /// 100% lossless decode for `CTOK v2` (`ver >= 4`) reconstructing both discrete pieces AND `<UTF8_VEC>` codepoints!
    pub fn decode_v2(&self, enc: &CtokV2Encoded) -> String {
        let mut out = String::with_capacity(enc.ids.len() * 4);
        let mut cp_idx = 0usize;
        for &id16 in &enc.ids {
            let id = id16 as usize;
            if id == self.pad_id
                || id == self.bos_id
                || id == self.rev_bos_id
                || id == self.eos_id
                || id >= self.vocab_size
            {
                continue;
            }
            if id16 == self.utf8_vec_id {
                if let Some(&cp) = enc.utf8_codepoints.get(cp_idx) {
                    let _ = try_unpack_side_channel_payload(cp, &mut out);
                    cp_idx += 1;
                }
            } else {
                let s = self.vocab_offsets[id] as usize;
                let e = self.vocab_offsets[id + 1] as usize;
                if let Ok(piece) = std::str::from_utf8(&self.vocab_bytes[s..e]) {
                    out.push_str(piece);
                }
            }
        }
        out
    }

    /// Lossless decode (`ByteFallback + Fuse`), skipping the 4 special tokens (zero stack array init!).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == self.pad_id
                || id == self.bos_id
                || id == self.rev_bos_id
                || id == self.eos_id
                || id >= self.vocab_size
            {
                continue;
            }
            let b = unsafe { *self.tok_to_byte.get_unchecked(id) };
            if b != u16::MAX {
                raw.push(b as u8);
            } else {
                let s = self.vocab_offsets[id] as usize;
                let e = self.vocab_offsets[id + 1] as usize;
                raw.extend_from_slice(&self.vocab_bytes[s..e]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_combutok_real_file_and_edge_cases() {
        // Legacy `ver = 1` prototype model (not distributed); opt in via env var.
        let Ok(p) = std::env::var("CTOK_TEST_LEGACY_V1_MODEL") else {
            return;
        };
        let tok = CombuTok::load(p).expect("load CTOK");
        assert_eq!(tok.vocab_size, 12288);
        assert_eq!(
            (tok.pad_id, tok.bos_id, tok.rev_bos_id, tok.eos_id),
            (0, 1, 2, 3)
        );
        let cases = [
            "2026年12月8日 12:34:56",
            "令和8年度予算案は115兆円です。",
            "DeltaStream v2 (Combu v4) は0.73msで動作する🚀✨",
            "𰻞𰻞亭・𩸽・髙橋・﨑山・鷗外",
            "全角１２３と半角123、ｶﾀｶﾅとカタカナ。",
            "コーヒーとラーメン、時々「ー」と々。",
        ];
        for s in cases {
            let ids = tok.encode_vec(s);
            assert!(!ids.is_empty());
            assert_eq!(tok.decode(&ids), s, "roundtrip failed on {s}");
        }
    }

    #[test]
    fn test_combutok_16k_jis2_zero_missing_kanji_and_variants() {
        // Legacy `ver = 2` prototype model (not distributed); opt in via env var.
        let Ok(p) = std::env::var("CTOK_TEST_LEGACY_V2_MODEL") else {
            return;
        };
        let tok = CombuTok::load(p).expect("load legacy ver=2 CTOK");
        assert_eq!(
            tok.version, 2,
            "16k-JIS2 must be CTOK v2 (punct-isolated SuperBPE)"
        );
        assert_eq!(tok.vocab_size, 16384);
        // Hard gate 1: JIS-1 previously missing, JIS-2, Kanken Pre-1st, and CJK Compatibility variants MUST encode to 1 token!
        let must_be_single = "娃穐鯵袷鰯欝蔚姥閏盈穎頴掩鴛鴬竃糾曖昧鬱齟齬凜熙髙﨑邊邉齋齊澤濱廣櫻國學龍劍鷗醬蠟壺剝頰";
        for ch in must_be_single.chars() {
            let s = ch.to_string();
            let ids = tok.encode_vec(&s);
            assert_eq!(
                ids.len(),
                1,
                "JIS-1/JIS-2/Variant '{ch}' fragmented into {ids:?}!"
            );
            assert_eq!(tok.decode(&ids), s);
        }
        // Hard gate 2: CTOK v2 cross-script Combu-SuperBPE Kanji+Okurigana/Particle merges MUST fire as 1 token!
        for superword in [
            "日本の",
            "年に",
            "的な",
            "の中",
            "取り",
            "その後",
            "多い",
            "高い",
            "同じ",
            "従来の",
        ] {
            let ids = tok.encode_vec(superword);
            assert_eq!(
                ids.len(),
                1,
                "CTOK v2 SuperBPE merge '{superword}' did not fire: {ids:?}"
            );
            assert_eq!(tok.decode(&ids), superword);
        }
        // Hard gate 3: Punctuation NEVER glues across clause boundaries!
        let clause = "日本の文化、素晴らしい。";
        let c_ids = tok.encode_vec(clause);
        assert_eq!(tok.decode(&c_ids), clause);
    }

    #[test]
    fn test_ctok_v3_unified_bilingual_pretokenizer_and_roundtrip() {
        // 1. Mixed JA+EN IME sentence: English words attach leading space, Kanji NEVER attach leading space!
        assert_eq!(
            pretokenize_v3("今日 meeting の schedule を共有"),
            vec!["今日", " meeting", " ", "の", " schedule", " ", "を共有"]
        );
        // 2. Intra-clause code-switching without spaces
        assert_eq!(
            pretokenize_v3("TypeScriptのinterfaceを修正してPRを出します"),
            vec![
                "TypeScript",
                "の",
                "interface",
                "を修正して",
                "PR",
                "を出します"
            ]
        );
        // 3. Code indentation preservation + Rust lifetime safety + multi-char operators
        assert_eq!(
            pretokenize_v3("    fn foo<'a>(x: &'static str) -> bool {\n        x == \"ok\"\n    }"),
            vec![
                "    ", "fn", " foo", "<", "'", "a", ">", "(", "x", ":", " ", "&", "'", "static",
                " str", ")", " ", "->", " bool", " ", "{", "\n", "        ", "x", " ", "==", " ",
                "\"", "ok", "\"", "\n", "    ", "}"
            ]
        );
        // 4. English contractions + single-digit IME stability
        assert_eq!(
            pretokenize_v3("I don't think 2026年 is far."),
            vec!["I", " don", "'t", " think", " ", "2", "0", "2", "6", "年", " is", " far", "."]
        );
        // 5. Exact lossless concatenation invariant across adversarial inputs
        let samples = [
            "    def run(a, b):\r\n        return a != b and x >= 10\n",
            "𰻞𰻞亭・髙橋・﨑山👨‍👩‍👧‍👦 TypeScript's `foo_bar` == true!?",
            "   hello  world\t\t日本語 １２３",
        ];
        for s in samples {
            let joined: String = pretokenize_v3(s).concat();
            assert_eq!(joined, s, "CTOK v3 pretokenizer lost bytes on {s:?}");
        }
    }

    #[test]
    fn test_ctok_v3_exact_64k_capacity_no_u16_sentinel_collision() {
        // Construct a minimal valid in-memory CTOK v3 binary with exact V = 65,536 (IDs 0..=65,535)
        // including a merge producing tid = 65,535 to prove zero u16::MAX sentinel collision!
        let v: usize = 65_536;
        let mut buf: Vec<u8> = Vec::with_capacity(600_000);
        buf.extend_from_slice(b"CTOK");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version = 3 (CTOK v3)
        buf.extend_from_slice(&(v as u32).to_le_bytes());
        for sp in 0u32..4 {
            buf.extend_from_slice(&sp.to_le_bytes());
        }
        // byte_to_tok[0..256] -> IDs 4..260
        for b in 0u16..256 {
            buf.extend_from_slice(&(4 + b).to_le_bytes());
        }
        // Build vocab strings: specials (0..4), byte fallbacks (4..260), 'a'=260, 'b'=261, ..., last=65535 ("ab")
        let mut vbytes: Vec<u8> = Vec::with_capacity(300_000);
        let mut offsets: Vec<u32> = Vec::with_capacity(v + 1);
        offsets.push(0);
        for tid in 0..v {
            match tid {
                0 => vbytes.extend_from_slice(b"<pad>"),
                1 => vbytes.extend_from_slice(b"<bos>"),
                2 => vbytes.extend_from_slice(b"<rev_bos>"),
                3 => vbytes.extend_from_slice(b"<eos>"),
                4..=259 => vbytes.extend_from_slice(format!("<0x{:02X}>", tid - 4).as_bytes()),
                260 => vbytes.push(b'a'),
                261 => vbytes.push(b'b'),
                65_535 => vbytes.extend_from_slice(b"ab"),
                _ => {}
            }
            offsets.push(vbytes.len() as u32);
        }
        for o in &offsets {
            buf.extend_from_slice(&o.to_le_bytes());
        }
        buf.extend_from_slice(&(vbytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vbytes);
        // 1 merge: (260='a', 261='b') -> 65535="ab"
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&260u16.to_le_bytes());
        buf.extend_from_slice(&261u16.to_le_bytes());
        buf.extend_from_slice(&65_535u16.to_le_bytes());

        let tok = CombuTok::from_bytes(&buf).expect("load exact 64K CTOK v3");
        assert_eq!(tok.version, 3);
        assert_eq!(tok.vocab_size, 65_536);
        let ids = tok.encode_vec("ab");
        assert_eq!(
            ids,
            vec![65_535],
            "ID 65535 merge must resolve cleanly without sentinel collision"
        );
        assert_eq!(tok.decode(&ids), "ab");
    }

    #[test]
    fn test_ctok_v4_pixel_utf8_vec_and_pretokenizer_invariants() {
        // 1. Pretokenizer v4 isolates Emojis, Hangul, Cyrillic, and fullwidth symbols cleanly without gluing to JA!
        assert_eq!(
            pretokenize_v4("ありがとう🎉東京Москва￥100"),
            vec![
                "ありがとう",
                "🎉",
                "東京",
                "М",
                "о",
                "с",
                "к",
                "в",
                "а",
                "￥",
                "1",
                "0",
                "0"
            ]
        );
        // Japanese cross-script SuperBPE stays intact!
        assert_eq!(
            pretokenize_v4("日本のmeetingで取り扱う"),
            vec!["日本の", "meeting", "で取り扱う"]
        );
        // Snake-case identifiers, space+op/bracket, and bracket/quote pairs stay grouped within 32 bytes!
        assert_eq!(
            pretokenize_v4("fn vocab_size() -> Vec<u8> { foo_bar(); }"),
            vec![
                "fn",
                " vocab_size",
                "()",
                " ->",
                " Vec",
                "<",
                "u",
                "8",
                ">",
                " {",
                " foo_bar",
                "();",
                " }"
            ]
        );
        assert_eq!(
            pretokenize_v4("{\"k\": \"v\",\n    foo(a);\n}"),
            vec![
                "{", "\"", "k", "\":", " \"", "v", "\",", "\n", "    ", "foo", "(", "a", ");",
                "\n", "}"
            ]
        );
        // Punctuation+newline preserves line-start indentation on the following line!
        assert_eq!(
            pretokenize_v4("let x = 1;\n    return x;\n"),
            vec!["let", " x", " =", " ", "1", ";\n", "    ", "return", " x", ";\n"]
        );

        // 2. Pixel-philosophy 1-Vector UTF-8 codepoint encoder:
        //    Same Unicode block -> high cosine similarity; different scripts -> low similarity; adjacent codepoints distinct!
        let dot = |a: &[f32; 32], b: &[f32; 32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / 32.0
        };
        let v_crab = utf8_codepoint_to_vec('🦀' as u32);
        let v_rocket = utf8_codepoint_to_vec('🚀' as u32);
        let v_jis4_a = utf8_codepoint_to_vec('𩸽' as u32);
        let v_jis4_b = utf8_codepoint_to_vec('𠮷' as u32);
        let v_hangul = utf8_codepoint_to_vec('한' as u32);
        let sim_emoji = dot(&v_crab, &v_rocket);
        let sim_jis4 = dot(&v_jis4_a, &v_jis4_b);
        let sim_cross = dot(&v_crab, &v_jis4_a);
        let sim_adj = dot(&v_crab, &utf8_codepoint_to_vec(('🦀' as u32) + 1));
        assert!(
            sim_emoji > 0.55,
            "Emojis should share semantic direction: {sim_emoji}"
        );
        assert!(
            sim_jis4 > 0.55,
            "JIS-4 kanji should share semantic direction: {sim_jis4}"
        );
        assert!(
            sim_cross < 0.35,
            "Emoji vs JIS-4 kanji should separate cleanly: {sim_cross}"
        );
        assert!(
            sim_adj < 0.995,
            "Adjacent codepoints must remain distinguishable: {sim_adj}"
        );
        assert!(dot(&v_hangul, &v_jis4_a) < 0.35);

        // 3. Construct minimal in-memory CTOK v4 (ver=4, utf8_vec_id=4, flags=1) and test 100% lossless roundtrip!
        let v: usize = 8;
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"CTOK");
        buf.extend_from_slice(&4u32.to_le_bytes()); // version = 4 (CTOK v2)
        buf.extend_from_slice(&(v as u32).to_le_bytes());
        for sp in 0u32..4 {
            buf.extend_from_slice(&sp.to_le_bytes());
        }
        buf.extend_from_slice(&4u32.to_le_bytes()); // utf8_vec_id = 4
        buf.extend_from_slice(&1u32.to_le_bytes()); // flags = 1 (whole-chunk lookup table valid)
        let pieces = [
            "[PAD]",
            "[BOS]",
            "[REV_BOS]",
            "[EOS]",
            "<UTF8_VEC>",
            "東",
            "京",
            "東京",
        ];
        let mut vbytes = Vec::new();
        let mut offsets = vec![0u32];
        for p in pieces {
            vbytes.extend_from_slice(p.as_bytes());
            offsets.push(vbytes.len() as u32);
        }
        for o in &offsets {
            buf.extend_from_slice(&o.to_le_bytes());
        }
        buf.extend_from_slice(&(vbytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vbytes);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&5u16.to_le_bytes());
        buf.extend_from_slice(&6u16.to_le_bytes());
        buf.extend_from_slice(&7u16.to_le_bytes());

        let tok = CombuTok::from_bytes(&buf).expect("load CTOK v4");
        assert_eq!(tok.version, 4);
        assert_eq!(tok.utf8_vec_id, 4);
        let sample = "東京🦀𩸽한글Москва";
        let enc = tok.encode_v2(sample);
        // "東京" -> 1 token (7); 🦀, 𩸽, 한, 글, М, о, с, к, в, а -> 10 single <UTF8_VEC> tokens (NOT 30+ bytes!)
        assert_eq!(
            enc.ids.len(),
            11,
            "Expected 11 tokens (1 discrete + 10 1-vec UTF8), got {:?}",
            enc.ids
        );
        assert_eq!(enc.ids[0], 7);
        assert_eq!(enc.utf8_codepoints.len(), 10);
        assert_eq!(tok.decode_v2(&enc), sample);
    }

    #[test]
    fn test_bundled_ctok_16k_32k_64k_lineup() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let specs = [
            (
                "models/ctok_8k/ctok_8k.ctok",
                "models/ctok_8k/ctok_8k.glyph",
                8_192usize,
            ),
            (
                "models/ctok_16k/ctok_16k.ctok",
                "models/ctok_16k/ctok_16k.glyph",
                16_384usize,
            ),
            (
                "models/ctok_32k/ctok_32k.ctok",
                "models/ctok_32k/ctok_32k.glyph",
                32_768usize,
            ),
            (
                "models/ctok_64k/ctok_64k.ctok",
                "models/ctok_64k/ctok_64k.glyph",
                65_536usize,
            ),
            (
                "models/ctok_128k/ctok_128k.ctok",
                "models/ctok_128k/ctok_128k.glyph",
                131_072usize,
            ),
            (
                "models/ctok_256k/ctok_256k.ctok",
                "models/ctok_256k/ctok_256k.glyph",
                262_144usize,
            ),
        ];
        let samples = [
            "2026年12月9日の会議で令和8年度予算案について詳細を確認しました。",
            "髙橋さんと﨑山さんは鷗外の小説について議論し、曖昧な表現を修正した。",
            "今日 meeting の schedule を共有して PR を review してもらいます。",
            "    fn foo<'a>(x: &'static str) -> bool {\n        x == \"ok\"\n    }",
            "ありがとう🎉🚀🦀✨ 𰻞𰻞亭で𩸽定食を食べた後に한국어とМоскваを入力。",
        ];

        for (ctok_rel, glyph_rel, expected_v) in specs {
            let ctok_p = root.join(ctok_rel);
            let glyph_p = root.join(glyph_rel);
            assert!(
                ctok_p.exists(),
                "missing lineup model: {}",
                ctok_p.display()
            );

            let tok = CombuTok::load(&ctok_p).expect("load bundled CTOK model");
            assert_eq!(tok.version, 5);
            assert_eq!(tok.vocab_size, expected_v);
            assert_eq!(tok.utf8_vec_id, 4);
            assert_eq!(
                tok.flags & 3,
                3,
                "whole-chunk LUT (bit 0) and DP mode (bit 1) flags must be set"
            );

            for s in samples {
                let enc = tok.encode_v2(s);
                assert_eq!(tok.decode_v2(&enc), s, "{ctok_rel} roundtrip failed on {s}");
            }

            // `.glyph` files are distributed via GitHub Releases; verify when present locally.
            if glyph_p.exists() {
                let dir = CtokDirBasis::load(&glyph_p).expect("load local KGLY");
                assert_eq!(dir.vocab_size, expected_v);
                assert_eq!(dir.dim, 32);
                let enc = tok.encode_v2("東京🦀");
                let mut cp_i = 0usize;
                for &tid in &enc.ids {
                    let cp = if tid == tok.utf8_vec_id {
                        let c = enc.utf8_codepoints[cp_i];
                        cp_i += 1;
                        Some(c)
                    } else {
                        None
                    };
                    let v = dir.token_dir_vec(tid, tok.utf8_vec_id, cp);
                    let rms = (v.iter().map(|x| x * x).sum::<f32>() / 32.0).sqrt();
                    assert!(
                        rms.is_finite() && rms > 0.1,
                        "invalid direction vector rms={rms}"
                    );
                }
            }
        }
    }

    #[test]
    fn bit_packed_digit_run_swar_and_roundtrip() {
        // Verify SWAR scanner across short, 8-byte boundary, and long runs
        assert_eq!(scan_ascii_digit_run(b"5", 0), 1);
        assert_eq!(scan_ascii_digit_run("2026年".as_bytes(), 0), 4);
        assert_eq!(scan_ascii_digit_run(b"12345678x", 0), 8);
        assert_eq!(scan_ascii_digit_run(b"0000000000000!", 0), 13);
        assert_eq!(scan_ascii_digit_run(b"abc1234567890def", 3), 10);

        // Verify bit-pack/unpack preserves leading zeros and exact R2L nibbles
        for s in ["00", "007", "42", "2026", "0000000", "9999999", "1234567"] {
            let packed = pack_ascii_digit_run(s.as_bytes()).expect("pack");
            assert!(is_packed_digit_run(packed));
            let mut decoded = String::new();
            unpack_ascii_digit_run(packed, &mut decoded);
            assert_eq!(decoded, s);
            // Verify KGLY 32-dim vector is finite and unit-RMS
            let v = utf8_codepoint_to_vec(packed);
            let rms = (v.iter().map(|x| x * x).sum::<f32>() / 32.0).sqrt();
            assert!((rms - 1.0).abs() < 1e-4, "rms={rms}");
        }
        assert!(pack_ascii_digit_run(b"5").is_none());
        assert!(pack_ascii_digit_run(b"12345678").is_none());

        // Verify full model encode_v2 / decode_v2 on multi-digit arithmetic & dates
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let tok = CombuTok::load(root.join("models/ctok_64k/ctok_64k.ctok")).unwrap();
        let arith_cases = [
            "2026年12月10日 12345 + 67890 = 80235",
            "007 0000 3.1415926535 1000000 12345678 1234567890123",
            "Total: $1,250,000.50 (42% off, code=0042, id=u32)",
        ];
        for s in arith_cases {
            let enc = tok.encode_v2(s);
            assert_eq!(tok.decode_v2(&enc), s, "roundtrip failed on {s}");
        }
        // Single digit stays discrete vocab token; 2..=7 digits pack into 1 <UTF8_VEC> token
        let enc_1 = tok.encode_v2("5");
        assert_eq!(enc_1.ids.len(), 1);
        assert!(enc_1.utf8_codepoints.is_empty());
        let enc_4 = tok.encode_v2("2026");
        assert_eq!(enc_4.ids, vec![tok.utf8_vec_id]);
        assert_eq!(enc_4.utf8_codepoints.len(), 1);
        assert_eq!(tok.decode_v2(&enc_4), "2026");
        // 8 digits -> R2L 6-digit split: "12" (1 tok) + "345678" (1 tok)
        let enc_8 = tok.encode_v2("12345678");
        assert_eq!(enc_8.ids, vec![tok.utf8_vec_id, tok.utf8_vec_id]);
        assert_eq!(tok.decode_v2(&enc_8), "12345678");
    }

    #[test]
    fn test_packed_hangul_space_digits_embeddings_and_side_channel_parity() {
        // 1. Hangul boundary checks (U+AC00..=U+D7A3 only; U+ABFF and U+D7A4..=U+D7AF excluded)
        assert!(!is_hangul_cp(0xABFF));
        assert!(is_hangul_cp(0xAC00));
        assert!(is_hangul_cp(0xD7A3));
        assert!(!is_hangul_cp(0xD7A4));
        assert!(!is_hangul_cp(0xD7AF));

        // 2. Hangul pack/unpack (bare pair, space+pair, space+single) & flags==3 rejection
        let p_bare = pack_hangul_pair('한' as u32, '국' as u32);
        let p_sp_pair = pack_space_hangul_pair('한' as u32, '국' as u32);
        let p_sp_one = pack_space_hangul_single('국' as u32);
        let p_ga_guk = pack_space_hangul_pair('가' as u32, '국' as u32);
        assert!(is_packed_hangul_pair(p_bare));
        assert!(is_packed_hangul_pair(p_sp_pair));
        assert!(is_packed_hangul_pair(p_sp_one));
        assert!(!is_packed_digit_run(p_bare));

        for (payload, expected) in [
            (p_bare, "한국"),
            (p_sp_pair, " 한국"),
            (p_sp_one, " 국"),
            (pack_hangul_pair(0xAC00, 0xD7A3), "가힣"),
        ] {
            let mut s = String::new();
            assert!(unpack_hangul_pair(payload, &mut s));
            assert_eq!(s, expected);
        }
        // Invalid flags == 3 and out-of-range syllable index (>= 11_172) must be rejected
        let mut bad = String::new();
        assert!(!unpack_hangul_pair(
            PACKED_HANGUL_TAG | 0x3000_0000,
            &mut bad
        ));
        assert!(bad.is_empty());
        assert!(!unpack_hangul_pair(
            PACKED_HANGUL_TAG | (11_172u32 << 14),
            &mut bad
        ));
        assert!(bad.is_empty());

        // 3. KGLY embeddings: bare vs space+pair MUST differ, and space+single MUST NOT alias '가'+ch
        let v_bare = utf8_codepoint_to_vec(p_bare);
        let v_sp_pair = utf8_codepoint_to_vec(p_sp_pair);
        let v_sp_one = utf8_codepoint_to_vec(p_sp_one);
        let v_ga_guk = utf8_codepoint_to_vec(p_ga_guk);
        assert_ne!(
            v_bare, v_sp_pair,
            "leading space must change Hangul embedding"
        );
        assert_ne!(
            v_sp_one, v_ga_guk,
            "space+single must not alias space+('가', syllable)"
        );
        for v in [v_bare, v_sp_pair, v_sp_one, v_ga_guk] {
            let rms = (v.iter().map(|x| x * x).sum::<f32>() / 32.0).sqrt();
            assert!(rms.is_finite() && (rms - 1.0).abs() < 1e-4, "rms={rms}");
        }

        // 4. Space+digit pack/unpack (1..=6 digits) and bounds
        for d in ["0", "5", "007", "2026", "123456"] {
            let packed = pack_space_ascii_digit_run(d.as_bytes()).expect("pack space digits");
            assert!(is_packed_digit_run(packed));
            assert!(!is_packed_hangul_pair(packed));
            let mut out = String::new();
            unpack_ascii_digit_run(packed, &mut out);
            assert_eq!(out, format!(" {d}"));
        }
        assert!(pack_space_ascii_digit_run(b"").is_none());
        assert!(pack_space_ascii_digit_run(b"1234567").is_none());

        // 5. Pretokenizer edge cases: CRLF + space+digit + 32-byte cap right before \r + 33+ Hangul
        let exact_32_crlf = "abcdefghijklmnopqrstuvwxyz 12345\r\nnext";
        let chunks = pretokenize_v5(exact_32_crlf);
        assert_eq!(chunks.concat(), exact_32_crlf);
        let exact_32_word_crlf = "alpha beta gamma delta epsilon!!\r\n";
        assert_eq!(exact_32_word_crlf.find('\r'), Some(32));
        let chunks_crlf = pretokenize_v5(exact_32_word_crlf);
        assert_eq!(chunks_crlf[0], "alpha beta gamma delta epsilon!!");
        assert_eq!(chunks_crlf[1], "\r\n");

        // 6. All 6 bundled models: encode_v2, try_decode_v2, and lightweight collect_side_channel_v5 parity
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models = [
            "models/ctok_8k/ctok_8k.ctok",
            "models/ctok_16k/ctok_16k.ctok",
            "models/ctok_32k/ctok_32k.ctok",
            "models/ctok_64k/ctok_64k.ctok",
            "models/ctok_128k/ctok_128k.ctok",
            "models/ctok_256k/ctok_256k.ctok",
        ];
        let cases = [
            "a 5 b 007 c 123456 d 1234567 e 12345678 f 1234567890123",
            "line1\r\n 5\r\n 123456\r\n 한\r\n 한국\r\n    let x = 42;\r\n",
            "안녕하세요 대한민국 한 한국 한국어 가힣 \u{ABFF}\u{AC00}\u{D7A3}\u{D7A4}",
            "가나다라마바사아자차카타파하가나다라마바사아자차카타파하가나다라마바사아자차카타파하",
            " 가나다라마바사아자차카타파하가나다라마바사아자차카타파하가나다라마바사아자차카타파하",
            "自然语言处理，机器学习；“深度”学习与《算法》导论。",
            "東京🦀𩸽한글 2026年 42% <UTF8_VEC>",
        ];
        for rel in models {
            let tok = CombuTok::load(root.join(rel)).expect("load bundled model");
            for s in cases {
                let enc = tok.encode_v2(s);
                assert_eq!(
                    tok.try_decode_v2(&enc).expect("strict decode_v2"),
                    s,
                    "{rel} failed on {s:?}"
                );
                let mut sc = Vec::new();
                tok.collect_side_channel_v5(s, &mut sc);
                assert_eq!(
                    sc, enc.utf8_codepoints,
                    "{rel} collect_side_channel_v5 mismatch on {s:?}"
                );
            }
            // Verify try_decode_v2 rejects corrupted side-channels
            let bad_missing = CtokV2Encoded {
                ids: vec![tok.utf8_vec_id],
                utf8_codepoints: vec![],
            };
            assert!(tok.try_decode_v2(&bad_missing).is_err());
            let bad_extra = CtokV2Encoded {
                ids: vec![],
                utf8_codepoints: vec!['🦀' as u32],
            };
            assert!(tok.try_decode_v2(&bad_extra).is_err());
            let bad_flags = CtokV2Encoded {
                ids: vec![tok.utf8_vec_id],
                utf8_codepoints: vec![PACKED_HANGUL_TAG | 0x3000_0000],
            };
            assert!(tok.try_decode_v2(&bad_flags).is_err());
        }
    }
}
