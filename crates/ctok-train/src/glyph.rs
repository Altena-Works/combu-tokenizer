//! Pure-Rust 16x16 Glyph Rasterizer (native Win32 GDI on Windows, deterministic fallback elsewhere)
//! and `KGLY` v1 32-dim Semantic-Directional Manifold builder.
//!
//! Rust port of the original (unpublished) Python glyph / basis builders.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use ctok::{pretokenize_v4, CombuTok, CtokScratch};

use crate::bpe::bpe_sim_str;
use crate::export::encode_ctok_v5_bytes;
use crate::jis::{is_hira, is_kanji, is_kata, kana_phonetic_vec};
use crate::linalg::{randomized_svd_basis, sparse_ppmi_svd, Rng};

// ---------------------------------------------------------------------------
// 1. Native Win32 GDI 16x16 Glyph Rasterizer (Zero External Crates)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win32_gdi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct BitmapInfoHeader {
        pub bi_size: u32,
        pub bi_width: i32,
        pub bi_height: i32,
        pub bi_planes: u16,
        pub bi_bit_count: u16,
        pub bi_compression: u32,
        pub bi_size_image: u32,
        pub bi_x_pels_per_meter: i32,
        pub bi_y_pels_per_meter: i32,
        pub bi_clr_used: u32,
        pub bi_clr_important: u32,
    }

    #[repr(C)]
    pub struct BitmapInfo {
        pub bmi_header: BitmapInfoHeader,
        pub bmi_colors: [u32; 3],
    }

    #[repr(C)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        pub fn CreateDIBSection(
            hdc: *mut c_void,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: *mut c_void,
            offset: u32,
        ) -> *mut c_void;
        pub fn SelectObject(hdc: *mut c_void, h: *mut c_void) -> *mut c_void;
        pub fn CreateFontW(
            c_height: i32,
            c_width: i32,
            c_escapement: i32,
            c_orientation: i32,
            c_weight: i32,
            b_italic: u32,
            b_underline: u32,
            b_strike_out: u32,
            i_char_set: u32,
            i_out_precision: u32,
            i_clip_precision: u32,
            i_quality: u32,
            i_pitch_and_family: u32,
            psz_face_name: *const u16,
        ) -> *mut c_void;
        pub fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
        pub fn SetBkColor(hdc: *mut c_void, color: u32) -> u32;
        pub fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
        pub fn GetStockObject(i: i32) -> *mut c_void;
        pub fn TextOutW(hdc: *mut c_void, x: i32, y: i32, lp_string: *const u16, c: i32) -> i32;
        pub fn DeleteObject(ho: *mut c_void) -> i32;
        pub fn DeleteDC(hdc: *mut c_void) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn FillRect(hdc: *mut c_void, lprc: *const Rect, hbr: *mut c_void) -> i32;
    }

    pub struct Win32Rasterizer {
        hdc: *mut c_void,
        hbmp: *mut c_void,
        old_bmp: *mut c_void,
        hfont: *mut c_void,
        old_font: *mut c_void,
        bits_ptr: *mut u8,
        black_brush: *mut c_void,
        rect: Rect,
    }

    impl Win32Rasterizer {
        pub fn new(font_name: &str) -> Self {
            unsafe {
                let hdc = CreateCompatibleDC(std::ptr::null_mut());
                let bmi = BitmapInfo {
                    bmi_header: BitmapInfoHeader {
                        bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                        bi_width: 16,
                        bi_height: -16,
                        bi_planes: 1,
                        bi_bit_count: 32,
                        bi_compression: 0,
                        bi_size_image: 0,
                        bi_x_pels_per_meter: 0,
                        bi_y_pels_per_meter: 0,
                        bi_clr_used: 0,
                        bi_clr_important: 0,
                    },
                    bmi_colors: [0; 3],
                };
                let mut bits: *mut c_void = std::ptr::null_mut();
                let hbmp = CreateDIBSection(hdc, &bmi, 0, &mut bits, std::ptr::null_mut(), 0);
                let old_bmp = SelectObject(hdc, hbmp);
                let mut face_w: Vec<u16> = font_name.encode_utf16().collect();
                face_w.push(0);
                let hfont = CreateFontW(-16, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, face_w.as_ptr());
                let old_font = SelectObject(hdc, hfont);
                SetBkMode(hdc, 2);
                SetBkColor(hdc, 0x0000_0000);
                SetTextColor(hdc, 0x00FF_FFFF);
                let black_brush = GetStockObject(4);
                Self {
                    hdc,
                    hbmp,
                    old_bmp,
                    hfont,
                    old_font,
                    bits_ptr: bits as *mut u8,
                    black_brush,
                    rect: Rect {
                        left: 0,
                        top: 0,
                        right: 16,
                        bottom: 16,
                    },
                }
            }
        }

        pub fn render_16x16(&mut self, ch: char) -> [f32; 256] {
            let mut out = [0.0f32; 256];
            if self.bits_ptr.is_null() {
                return out;
            }
            let mut u16buf = [0u16; 2];
            let slice = ch.encode_utf16(&mut u16buf);
            unsafe {
                FillRect(self.hdc, &self.rect, self.black_brush);
                TextOutW(self.hdc, 0, 0, slice.as_ptr(), slice.len() as i32);
                let pixels = std::slice::from_raw_parts(self.bits_ptr, 256 * 4);
                for i in 0..256 {
                    out[i] = (pixels[i * 4] as f32) / 255.0;
                }
            }
            out
        }
    }

    impl Drop for Win32Rasterizer {
        fn drop(&mut self) {
            unsafe {
                SelectObject(self.hdc, self.old_font);
                SelectObject(self.hdc, self.old_bmp);
                DeleteObject(self.hfont);
                DeleteObject(self.hbmp);
                DeleteDC(self.hdc);
            }
        }
    }
}

pub struct GlyphRasterizer {
    #[cfg(windows)]
    inner: win32_gdi::Win32Rasterizer,
    cache: HashMap<char, [f32; 192]>,
}

impl GlyphRasterizer {
    pub fn new(font_name: &str) -> Self {
        #[cfg(not(windows))]
        let _ = font_name;
        Self {
            #[cfg(windows)]
            inner: win32_gdi::Win32Rasterizer::new(font_name),
            cache: HashMap::with_capacity(8192),
        }
    }

    pub fn unique_count(&self) -> usize {
        self.cache.len()
    }

    pub fn split_radical(&mut self, ch: char) -> [f32; 192] {
        if let Some(&v) = self.cache.get(&ch) {
            return v;
        }
        #[cfg(windows)]
        let img = self.inner.render_16x16(ch);
        #[cfg(not(windows))]
        let img = fallback_bitmap_16x16(ch);
        let feat = extract_kanji_split_radical(&img);
        self.cache.insert(ch, feat);
        feat
    }
}

/// Deterministic structural 16x16 bitmap fallback for non-Windows hosts (no Win32 GDI).
/// Encodes Unicode block structure, radical-neighborhood proximity, and stroke-phase harmonics
/// instead of unstructured random noise so nearby CJK/script codepoints retain meaningful similarity.
#[cfg(not(windows))]
fn fallback_bitmap_16x16(ch: char) -> [f32; 256] {
    let mut img = [0.0f32; 256];
    let cp = ch as u32;
    let block_phase = ((cp >> 8) as f32) * 0.37;
    let fine_phase = ((cp & 0xFF) as f32) * 0.11;
    let sub_phase = ((cp >> 4) as f32) * 0.23;
    for r in 0..16 {
        let y = (r as f32) / 15.0;
        for c in 0..16 {
            let x = (c as f32) / 15.0;
            let horiz = (std::f32::consts::TAU * (x * 2.0 + block_phase)).sin();
            let vert = (std::f32::consts::TAU * (y * 2.0 + sub_phase)).cos();
            let diag = (std::f32::consts::TAU * ((x + y) * 1.5 + fine_phase)).sin();
            let val = 0.5 + 0.22 * horiz + 0.18 * vert + 0.10 * diag;
            img[r * 16 + c] = val.clamp(0.0, 1.0);
        }
    }
    img
}

/// 8x8 pooled full (64) + weighted 偏/Left (32) + 旁/Right (32) + 冠/Top (32) + 脚/Bottom (32) = 192 dims.
pub fn extract_kanji_split_radical(img: &[f32; 256]) -> [f32; 192] {
    let mut out = [0.0f32; 192];
    let at = |r: usize, c: usize| -> f32 { img[r * 16 + c] };
    // Full 8x8
    let mut idx = 0usize;
    for r in 0..8 {
        for c in 0..8 {
            out[idx] = 0.25
                * (at(2 * r, 2 * c)
                    + at(2 * r, 2 * c + 1)
                    + at(2 * r + 1, 2 * c)
                    + at(2 * r + 1, 2 * c + 1));
            idx += 1;
        }
    }
    // Left 16x8 -> 8x4 (* 1.35)
    for r in 0..8 {
        for c in 0..4 {
            out[idx] = 0.25
                * (at(2 * r, 2 * c)
                    + at(2 * r, 2 * c + 1)
                    + at(2 * r + 1, 2 * c)
                    + at(2 * r + 1, 2 * c + 1))
                * 1.35;
            idx += 1;
        }
    }
    // Right 16x8 -> 8x4 (* 1.15)
    for r in 0..8 {
        for c in 0..4 {
            let cc = 8 + 2 * c;
            out[idx] = 0.25
                * (at(2 * r, cc) + at(2 * r, cc + 1) + at(2 * r + 1, cc) + at(2 * r + 1, cc + 1))
                * 1.15;
            idx += 1;
        }
    }
    // Top 8x16 -> 4x8 (* 1.20)
    for r in 0..4 {
        for c in 0..8 {
            out[idx] = 0.25
                * (at(2 * r, 2 * c)
                    + at(2 * r, 2 * c + 1)
                    + at(2 * r + 1, 2 * c)
                    + at(2 * r + 1, 2 * c + 1))
                * 1.20;
            idx += 1;
        }
    }
    // Bottom 8x16 -> 4x8 (* 1.05)
    for r in 0..4 {
        for c in 0..8 {
            let rr = 8 + 2 * r;
            out[idx] = 0.25
                * (at(rr, 2 * c) + at(rr, 2 * c + 1) + at(rr + 1, 2 * c) + at(rr + 1, 2 * c + 1))
                * 1.05;
            idx += 1;
        }
    }
    out
}

/// Write a `KGLY` v1 FP32 basis binary (`V x dim`).
pub fn write_kgly<P: AsRef<Path>>(
    out_path: P,
    vocab_size: usize,
    dim: usize,
    basis: &[f32],
) -> Result<usize, String> {
    if basis.len() != vocab_size * dim {
        return Err(format!(
            "KGLY basis length mismatch: got {}, expected {}",
            basis.len(),
            vocab_size * dim
        ));
    }
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let mut buf = Vec::with_capacity(16 + basis.len() * 4);
    buf.extend_from_slice(b"KGLY");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    buf.extend_from_slice(&(dim as u32).to_le_bytes());
    for &x in basis {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    fs::write(out_path.as_ref(), &buf)
        .map_err(|e| format!("failed to write {}: {e}", out_path.as_ref().display()))?;
    Ok(buf.len())
}

/// Build 3-Subspace `Combu-Glyph v2` (`KGLY`, default 32d = Script 4 + Kanji 20 + Gojuon 8) + Variant-Tie.
pub fn build_variant_tie_glyph<P: AsRef<Path>>(
    vocab: &HashMap<String, usize>,
    id2str: &[String],
    out_path: P,
    variant_pairs: &HashMap<char, char>,
    kanji_dims: usize,
    kana_dims: usize,
) -> Result<Vec<f32>, String> {
    let t0 = Instant::now();
    let v = id2str.len();
    let mut rast = GlyphRasterizer::new("Yu Gothic");

    let mut script_feats = vec![0.0f32; v * 4];
    let mut kanji_feats = vec![0.0f32; v * 576];
    let mut kana_feats = vec![0.0f32; v * 60];
    let mut has_kanji = vec![false; v];
    let mut has_kana = vec![false; v];

    for (vid, s) in id2str.iter().enumerate() {
        if vid <= 3 || (s.starts_with("<0x") && s.ends_with('>')) || s.is_empty() {
            continue;
        }
        let chars: Vec<char> = s.chars().collect();
        let n = chars.len() as f32;
        let k_chars: Vec<char> = chars.iter().copied().filter(|&c| is_kanji(c)).collect();
        let kn_chars: Vec<char> = chars
            .iter()
            .copied()
            .filter(|&c| is_hira(c) || is_kata(c))
            .collect();

        script_feats[vid * 4] = (k_chars.len() as f32) / n;
        script_feats[vid * 4 + 1] = (kn_chars.len() as f32) / n;
        script_feats[vid * 4 + 2] = (n - k_chars.len() as f32 - kn_chars.len() as f32) / n;
        script_feats[vid * 4 + 3] = ((n + 1.0).log2() / 3.0).min(1.0);

        if !k_chars.is_empty() {
            has_kanji[vid] = true;
            let vecs: Vec<[f32; 192]> = k_chars.iter().map(|&c| rast.split_radical(c)).collect();
            let dst = &mut kanji_feats[vid * 576..(vid + 1) * 576];
            dst[0..192].copy_from_slice(&vecs[0]);
            dst[192..384].copy_from_slice(vecs.last().unwrap());
            let inv = 1.0 / (vecs.len() as f32);
            for fv in &vecs {
                for j in 0..192 {
                    dst[384 + j] += fv[j] * inv;
                }
            }
        }
        if !kn_chars.is_empty() {
            has_kana[vid] = true;
            let vecs: Vec<[f32; 20]> = kn_chars.iter().map(|&c| kana_phonetic_vec(c)).collect();
            let dst = &mut kana_feats[vid * 60..(vid + 1) * 60];
            dst[0..20].copy_from_slice(&vecs[0]);
            dst[20..40].copy_from_slice(vecs.last().unwrap());
            let inv = 1.0 / (vecs.len() as f32);
            for kv in &vecs {
                for j in 0..20 {
                    dst[40 + j] += kv[j] * inv;
                }
            }
        }
    }

    let sub_a = standardize_4d(&script_feats, v, 0.5);
    let (sub_b, ev_kanji) = randomized_svd_basis(&kanji_feats, v, 576, kanji_dims, &has_kanji, 42);
    let (sub_c, ev_kana) = randomized_svd_basis(&kana_feats, v, 60, kana_dims, &has_kana, 99);

    let rank = 4 + kanji_dims + kana_dims;
    let mut basis = vec![0.0f32; v * rank];
    for vid in 0..v {
        let row = &mut basis[vid * rank..(vid + 1) * rank];
        row[0..4].copy_from_slice(&sub_a[vid * 4..(vid + 1) * 4]);
        row[4..4 + kanji_dims].copy_from_slice(&sub_b[vid * kanji_dims..(vid + 1) * kanji_dims]);
        row[4 + kanji_dims..rank].copy_from_slice(&sub_c[vid * kana_dims..(vid + 1) * kana_dims]);
    }

    let mut tied_cnt = 0usize;
    for (&var_ch, &shin_ch) in variant_pairs {
        if var_ch == shin_ch {
            continue;
        }
        let vs = var_ch.to_string();
        let ss = shin_ch.to_string();
        if let (Some(&vi), Some(&si)) = (vocab.get(&vs), vocab.get(&ss)) {
            let s_row: Vec<f32> = basis[si * rank..(si + 1) * rank].to_vec();
            let v_row = &mut basis[vi * rank..(vi + 1) * rank];
            for j in 0..rank {
                v_row[j] = 0.65 * v_row[j] + 0.35 * s_row[j];
            }
            tied_cnt += 1;
        }
    }

    let rms_all = (basis.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
        / (basis.len().max(1) as f64))
        .sqrt() as f32
        + 1e-8;
    for x in &mut basis {
        *x /= rms_all;
    }

    let sz = write_kgly(&out_path, v, rank, &basis)?;
    println!(
        "[Combu-Glyph v2] V={v} rank={rank} (Kanji-ev={:.1}%, Kana-ev={:.1}%) | unique_kanji={} variant_tied={tied_cnt} | {:.1} KB in {:.0} ms",
        ev_kanji * 100.0,
        ev_kana * 100.0,
        rast.unique_count(),
        sz as f64 / 1024.0,
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(basis)
}

/// Build `CTOK v2` 4-Subspace 32-dim Semantic-Directional Manifold (`KGLY`, `V x 32` FP32):
/// - Subspace A (`0..4`): Script, morphology & leading-space signature
/// - Subspace B (`4..16`): Corpus distributional Shifted-PPMI SVD + JA subword propagation + ASCII n-gram morph
/// - Subspace C (`16..26`): Kanji-only split-radical visual SVD
/// - Subspace D (`26..32`): Kana-only Gojuon phonetic SVD + ASCII morphological harmonics
pub fn build_unified_semantic_directional_basis<P: AsRef<Path>>(
    vocab: &HashMap<String, usize>,
    id2str: &[String],
    merges: &[(String, String)],
    base_chars: &std::collections::HashSet<char>,
    pmi_texts: &[String],
    variant_pairs: &HashMap<char, char>,
    out_glyph: P,
) -> Result<Vec<f32>, String> {
    let t0 = Instant::now();
    let v = id2str.len();
    let mut rast = GlyphRasterizer::new("Yu Gothic");

    let mut script_feats = vec![0.0f32; v * 4];
    let mut kanji_feats = vec![0.0f32; v * 576];
    let mut kana_feats = vec![0.0f32; v * 60];
    let mut has_kanji = vec![false; v];
    let mut has_kana = vec![false; v];

    for (vid, s) in id2str.iter().enumerate() {
        if vid <= 4 || s.is_empty() {
            continue;
        }
        let chars: Vec<char> = s.chars().collect();
        let n = chars.len() as f32;
        let k_chars: Vec<char> = chars.iter().copied().filter(|&c| is_kanji(c)).collect();
        let kn_chars: Vec<char> = chars
            .iter()
            .copied()
            .filter(|&c| is_hira(c) || is_kata(c))
            .collect();
        let lead_sp = if s.starts_with(' ') { 0.25f32 } else { 0.0 };

        script_feats[vid * 4] = (k_chars.len() as f32) / n;
        script_feats[vid * 4 + 1] = (kn_chars.len() as f32) / n;
        script_feats[vid * 4 + 2] = (n - k_chars.len() as f32 - kn_chars.len() as f32) / n;
        script_feats[vid * 4 + 3] = ((n + 1.0).log2() / 3.0).min(1.0) + lead_sp;

        if !k_chars.is_empty() {
            has_kanji[vid] = true;
            let vecs: Vec<[f32; 192]> = k_chars.iter().map(|&c| rast.split_radical(c)).collect();
            let dst = &mut kanji_feats[vid * 576..(vid + 1) * 576];
            dst[0..192].copy_from_slice(&vecs[0]);
            dst[192..384].copy_from_slice(vecs.last().unwrap());
            let inv = 1.0 / (vecs.len() as f32);
            for fv in &vecs {
                for j in 0..192 {
                    dst[384 + j] += fv[j] * inv;
                }
            }
        }
        if !kn_chars.is_empty() {
            has_kana[vid] = true;
            let vecs: Vec<[f32; 20]> = kn_chars.iter().map(|&c| kana_phonetic_vec(c)).collect();
            let dst = &mut kana_feats[vid * 60..(vid + 1) * 60];
            dst[0..20].copy_from_slice(&vecs[0]);
            dst[20..40].copy_from_slice(vecs.last().unwrap());
            let inv = 1.0 / (vecs.len() as f32);
            for kv in &vecs {
                for j in 0..20 {
                    dst[40 + j] += kv[j] * inv;
                }
            }
        }
    }

    let sub_a = standardize_4d(&script_feats, v, 0.5);
    let (mut sub_c, ev_kanji) = randomized_svd_basis(&kanji_feats, v, 576, 10, &has_kanji, 42);
    let (mut sub_d, ev_kana) = randomized_svd_basis(&kana_feats, v, 60, 6, &has_kana, 99);

    // Subspace B (12d): Sparse Shifted-PPMI SVD using ctok::pretokenize_v4 directly!
    let t_pmi = Instant::now();
    let merge_rank: HashMap<(String, String), usize> = merges
        .iter()
        .enumerate()
        .map(|(i, (a, b))| ((a.clone(), b.clone()), i))
        .collect();
    let mut ck_cache: HashMap<String, Vec<u32>> = HashMap::with_capacity(v * 2);
    for (p, &tid) in vocab {
        if tid >= 5 {
            ck_cache.insert(p.clone(), vec![tid as u32]);
        }
    }

    let mut tok_cnt = vec![0u64; v];
    let mut pair_cnt: HashMap<u64, u32> = HashMap::with_capacity(1 << 18);
    let mut total_toks: u64 = 0;
    let mut tids: Vec<u32> = Vec::with_capacity(256);

    let dp_tok = if merges.is_empty() {
        encode_ctok_v5_bytes(vocab, id2str, 3)
            .ok()
            .and_then(|b| CombuTok::from_bytes(&b).ok())
    } else {
        None
    };
    let mut dp_scratch = CtokScratch::new();
    let mut dp_enc = ctok::CtokV2Encoded::default();

    for txt in pmi_texts {
        tids.clear();
        if let Some(ref tok) = dp_tok {
            tok.encode_v2_with_scratch(txt, &mut dp_scratch, &mut dp_enc);
            for &id in &dp_enc.ids {
                tids.push(id as u32);
            }
        } else {
            for ck in pretokenize_v4(txt) {
                if let Some(hit) = ck_cache.get(ck) {
                    tids.extend_from_slice(hit);
                } else if let Some(res) = bpe_sim_str(ck, base_chars, &merge_rank) {
                    let enc: Vec<u32> = res
                        .iter()
                        .map(|x| *vocab.get(x).unwrap_or(&4) as u32)
                        .collect();
                    tids.extend_from_slice(&enc);
                    ck_cache.insert(ck.to_string(), enc);
                } else {
                    for ch in ck.chars() {
                        let mut buf = [0u8; 4];
                        let cs = ch.encode_utf8(&mut buf);
                        tids.push(*vocab.get(cs).unwrap_or(&4) as u32);
                    }
                }
            }
        }
        let l = tids.len();
        total_toks += l as u64;
        for i in 0..l {
            let ti = tids[i];
            tok_cnt[ti as usize] += 1;
            if i + 1 < l {
                let tj = tids[i + 1];
                if ti >= 5 && tj >= 5 && ti != tj {
                    *pair_cnt
                        .entry(((ti as u64) << 32) | (tj as u64))
                        .or_insert(0) += 2;
                    *pair_cnt
                        .entry(((tj as u64) << 32) | (ti as u64))
                        .or_insert(0) += 2;
                }
            }
            if i + 2 < l {
                let tk = tids[i + 2];
                if ti >= 5 && tk >= 5 && ti != tk {
                    *pair_cnt
                        .entry(((ti as u64) << 32) | (tk as u64))
                        .or_insert(0) += 1;
                    *pair_cnt
                        .entry(((tk as u64) << 32) | (ti as u64))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    let log_total = ((total_toks as f64) * 3.0).max(1.0).ln();
    let log2 = 2.0f64.ln();
    let mut edges: Vec<(u32, u32, f32)> = Vec::new();
    for (k, c_uw) in pair_cnt {
        if c_uw < 3 {
            continue;
        }
        let u = (k >> 32) as u32;
        let w = (k & 0xFFFF_FFFF) as u32;
        let pmi = (c_uw as f64).ln() + log_total
            - (tok_cnt[u as usize].max(1) as f64).ln()
            - (tok_cnt[w as usize].max(1) as f64).ln()
            - log2;
        if pmi > 0.0 {
            edges.push((u, w, pmi as f32));
        }
    }

    let d_sem = 12usize;
    let mut sub_b = sparse_ppmi_svd(v, &edges, d_sem, 777);
    let mut active_pmi = vec![false; v];
    let mut n_direct_pmi = 0usize;
    for vid in 0..v {
        let row = &mut sub_b[vid * d_sem..(vid + 1) * d_sem];
        let norm = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-5 {
            active_pmi[vid] = true;
            n_direct_pmi += 1;
            let inv = 1.0 / norm;
            for x in row {
                *x *= inv;
            }
        }
    }

    // Deterministic orthonormal-like ASCII n-gram table (4096 x 12)
    let mut ng_rng = Rng::new(2026);
    let mut ng_table = vec![0.0f32; 4096 * d_sem];
    for i in 0..4096 {
        let row = &mut ng_table[i * d_sem..(i + 1) * d_sem];
        let mut n2 = 0.0f32;
        for x in row.iter_mut() {
            let val = ng_rng.next_normal_f32();
            *x = val;
            n2 += val * val;
        }
        let inv = 1.0 / (n2.sqrt() + 1e-8);
        for x in row.iter_mut() {
            *x *= inv;
        }
    }

    let mut n_prop = 0usize;
    let mut n_en_morph = 0usize;
    for vid in 5..v {
        if active_pmi[vid] {
            continue;
        }
        let s = &id2str[vid];
        if s.is_empty() {
            continue;
        }
        if s.is_ascii() {
            let bare = s.trim();
            if bare.len() >= 2 {
                let padded = format!("<{}>", bare.to_ascii_lowercase());
                let pb = padded.as_bytes();
                let mut acc = [0.0f32; 12];
                for &(n_len, w_ng) in &[(3usize, 1.0f32), (4, 1.3), (5, 1.5)] {
                    if pb.len() >= n_len {
                        for i in 0..=(pb.len() - n_len) {
                            let mut h: u32 = 2166136261;
                            for &b in &pb[i..i + n_len] {
                                h = (h ^ (b as u32)).wrapping_mul(16777619);
                            }
                            let nr = &ng_table[((h as usize) & 4095) * d_sem..][..d_sem];
                            for j in 0..d_sem {
                                acc[j] += w_ng * nr[j];
                            }
                        }
                    }
                }
                let nm = acc.iter().map(|&x| x * x).sum::<f32>().sqrt();
                if nm > 1e-6 {
                    let dst = &mut sub_b[vid * d_sem..(vid + 1) * d_sem];
                    for j in 0..d_sem {
                        dst[j] = acc[j] / nm;
                    }
                    n_en_morph += 1;
                }
            }
        } else if s.chars().count() >= 2 {
            let mut acc = [0.0f32; 12];
            let mut cnt = 0usize;
            for ch in s.chars() {
                if (ch as u32) >= 128 {
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    if let Some(&cid) = vocab.get(cs) {
                        if active_pmi[cid] {
                            let sr = &sub_b[cid * d_sem..(cid + 1) * d_sem];
                            for j in 0..d_sem {
                                acc[j] += sr[j];
                            }
                            cnt += 1;
                        }
                    }
                }
            }
            if cnt > 0 {
                let nm = acc.iter().map(|&x| x * x).sum::<f32>().sqrt();
                if nm > 1e-6 {
                    let dst = &mut sub_b[vid * d_sem..(vid + 1) * d_sem];
                    for j in 0..d_sem {
                        dst[j] = acc[j] / nm;
                    }
                    n_prop += 1;
                }
            }
        }
    }

    // Scale Subspace B
    if v > 5 {
        let slice = &sub_b[5 * d_sem..];
        let rms_b = (slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (slice.len().max(1) as f64))
            .sqrt() as f32
            + 1e-8;
        let scale = 1.15 / rms_b;
        for x in &mut sub_b {
            *x *= scale;
        }
    }

    // Variant-Tie across Semantic (B) + Radical (C)
    let mut tied = 0usize;
    for (&var_ch, &orig_ch) in variant_pairs {
        if var_ch == orig_ch {
            continue;
        }
        let vs = var_ch.to_string();
        let os = orig_ch.to_string();
        if let (Some(&vi), Some(&oi)) = (vocab.get(&vs), vocab.get(&os)) {
            let onorm = sub_b[oi * d_sem..(oi + 1) * d_sem]
                .iter()
                .map(|&x| x * x)
                .sum::<f32>()
                .sqrt();
            if onorm > 1e-5 {
                let ob: Vec<f32> = sub_b[oi * d_sem..(oi + 1) * d_sem].to_vec();
                let oc: Vec<f32> = sub_c[oi * 10..(oi + 1) * 10].to_vec();
                for j in 0..d_sem {
                    sub_b[vi * d_sem + j] = 0.85 * ob[j] + 0.15 * sub_b[vi * d_sem + j];
                }
                for j in 0..10 {
                    sub_c[vi * 10 + j] = 0.80 * oc[j] + 0.20 * sub_c[vi * 10 + j];
                }
                tied += 1;
            }
        }
    }

    // Multi-scale ASCII harmonics for Subspace D on non-Kanji/non-Kana tokens
    for vid in 5..v {
        if !has_kana[vid] && !has_kanji[vid] {
            let s = &id2str[vid];
            if let (Some(c_first), Some(c_last)) = (s.chars().next(), s.chars().last()) {
                let hf = (c_first.to_ascii_lowercase() as u32) as f32;
                let hl = (c_last.to_ascii_lowercase() as u32) as f32;
                let is_cap = if s.chars().any(|c| c.is_ascii_uppercase()) {
                    1.0f32
                } else {
                    -0.5
                };
                let has_sp = if s.starts_with(' ') { 1.0f32 } else { -0.5 };
                let row = &mut sub_d[vid * 6..(vid + 1) * 6];
                row[0] = (std::f32::consts::TAU * hf / 32.0).cos() * 0.5;
                row[1] = (std::f32::consts::TAU * hf / 32.0).sin() * 0.5;
                row[2] = (std::f32::consts::TAU * hl / 32.0).cos() * 0.5;
                row[3] = (std::f32::consts::TAU * hl / 32.0).sin() * 0.5;
                row[4] = is_cap * 0.5;
                row[5] = has_sp * 0.5;
            }
        }
    }

    let mut basis = vec![0.0f32; v * 32];
    for vid in 5..v {
        let row = &mut basis[vid * 32..(vid + 1) * 32];
        row[0..4].copy_from_slice(&sub_a[vid * 4..(vid + 1) * 4]);
        row[4..16].copy_from_slice(&sub_b[vid * 12..(vid + 1) * 12]);
        row[16..26].copy_from_slice(&sub_c[vid * 10..(vid + 1) * 10]);
        row[26..32].copy_from_slice(&sub_d[vid * 6..(vid + 1) * 6]);
    }
    if v > 5 {
        let slice = &basis[5 * 32..];
        let rms_all = (slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (slice.len().max(1) as f64))
            .sqrt() as f32
            + 1e-8;
        for x in &mut basis {
            *x /= rms_all;
        }
    }

    let sz = write_kgly(&out_glyph, v, 32, &basis)?;
    println!(
        "[CTOK v2 Semantic-Directional Manifold] V={v} dim=32 (PMI direct={n_direct_pmi} prop={n_prop} en_morph={n_en_morph} edges={} | Kanji-ev={:.1}% Kana-ev={:.1}% | tied={tied} unique_kanji={}) -> {:.1} KB in {:.2}s (PMI={:.2}s)",
        edges.len(),
        ev_kanji * 100.0,
        ev_kana * 100.0,
        rast.unique_count(),
        sz as f64 / 1024.0,
        t0.elapsed().as_secs_f64(),
        t_pmi.elapsed().as_secs_f64(),
    );
    Ok(basis)
}

fn standardize_4d(feats: &[f32], v: usize, scale: f32) -> Vec<f32> {
    let mut mean = [0.0f64; 4];
    for i in 0..v {
        for j in 0..4 {
            mean[j] += feats[i * 4 + j] as f64;
        }
    }
    let inv_v = 1.0 / (v.max(1) as f64);
    for m in &mut mean {
        *m *= inv_v;
    }
    let mut var = [0.0f64; 4];
    for i in 0..v {
        for j in 0..4 {
            let d = (feats[i * 4 + j] as f64) - mean[j];
            var[j] += d * d;
        }
    }
    let mut std = [0.0f32; 4];
    for j in 0..4 {
        std[j] = ((var[j] * inv_v).sqrt() as f32) + 1e-6;
    }
    let mut out = vec![0.0f32; v * 4];
    for i in 0..v {
        for j in 0..4 {
            out[i * 4 + j] = ((feats[i * 4 + j] - mean[j] as f32) / std[j]) * scale;
        }
    }
    out
}
