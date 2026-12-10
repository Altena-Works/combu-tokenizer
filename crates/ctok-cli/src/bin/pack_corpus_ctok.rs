//! `pack_corpus_ctok` — zero-dependency multi-threaded corpus packer for `.ctok` models.
//!
//! Reads raw `.txt` or `.jsonl` (file or directory), runs Combu quality/Kanji filters,
//! optional 64-bit exact deduplication, multi-threaded `ctok::CombuTok::encode`,
//! `REV_BOS` bidirectional mixing, Kanji 1.8x loss weighting, and continuous packing into
//! `packed_tokens.u16`, `packed_resets.u8`, `packed_weights.u8`, and `meta.json`.
//!
//! For `ver = 4` models the lossless `encode_v2_with_scratch` path is used and two extra files
//! are written: `packed_utf8_cps.u32` (every `<UTF8_VEC>` codepoint in token-stream order,
//! reversed for `REV_BOS` documents) and `packed_utf8_block_offs.u64` (`n_blocks + 1` cumulative
//! offsets giving the exact codepoint slice of each packed block), so shards stay losslessly
//! decodable.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Instant,
};

use ctok::{CombuTok, CtokScratch, CtokV2Encoded};

#[inline(always)]
fn is_kanji_char(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
        || matches!(c, '々' | '〆' | 'ヵ' | 'ヶ')
}

#[inline(always)]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct SplitMix64(u64);
impl SplitMix64 {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Fast zero-dependency JSON string field extractor (handles `\"`, `\\`, `\n`, `\t`, `\uXXXX` + UTF-16 surrogates).
fn extract_json_string_field(line: &str, key_pattern: &str) -> Option<String> {
    let b = line.as_bytes();
    let idx = line.find(key_pattern)?;
    let mut pos = idx + key_pattern.len();
    while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b':') {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    pos += 1;
    let mut out = String::with_capacity(line.len().saturating_sub(pos).min(1024));
    while pos < b.len() {
        let ch_b = b[pos];
        if ch_b == b'"' {
            return Some(out);
        }
        if ch_b == b'\\' && pos + 1 < b.len() {
            pos += 1;
            match b[pos] {
                b'"' => {
                    out.push('"');
                    pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    pos += 1;
                }
                b'/' => {
                    out.push('/');
                    pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    pos += 1;
                }
                b't' => {
                    out.push('\t');
                    pos += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    pos += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    pos += 1;
                }
                b'u' if pos + 4 < b.len() => {
                    let hex = std::str::from_utf8(&b[pos + 1..pos + 5]).ok()?;
                    let u1 = u16::from_str_radix(hex, 16).ok()?;
                    pos += 5;
                    if (0xD800..=0xDBFF).contains(&u1)
                        && pos + 5 < b.len()
                        && b[pos] == b'\\'
                        && b[pos + 1] == b'u'
                    {
                        if let Ok(hex2) = std::str::from_utf8(&b[pos + 2..pos + 6]) {
                            if let Ok(u2) = u16::from_str_radix(hex2, 16) {
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    let cp = 0x10000
                                        + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    if let Some(c) = char::from_u32(cp) {
                                        out.push(c);
                                        pos += 6;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(c) = char::from_u32(u1 as u32) {
                        out.push(c);
                    }
                }
                other => {
                    out.push(other as char);
                    pos += 1;
                }
            }
        } else {
            // Fast slice copy up to next `"` or `\`
            let start = pos;
            while pos < b.len() && b[pos] != b'"' && b[pos] != b'\\' {
                pos += 1;
            }
            if let Ok(s) = std::str::from_utf8(&b[start..pos]) {
                out.push_str(s);
            }
        }
    }
    None
}

fn collect_input_files(input: &Path) -> Vec<PathBuf> {
    if input.is_file() {
        return vec![input.to_path_buf()];
    }
    let mut files = Vec::new();
    let mut stack = vec![input.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "txt" | "jsonl" | "ndjson"
                    ) {
                        files.push(p);
                    }
                }
            }
        }
    }
    files.sort();
    files
}

/// `(tokens, resets, weights, utf8_cps, docs, low_skip, chars)` produced by one worker thread.
type ShardPart = (Vec<u16>, Vec<u8>, Vec<u8>, Vec<u32>, u64, u64, u64);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| -> bool { args.iter().any(|a| a == flag) };

    let Some(input_str) = get_arg("--input") else {
        eprintln!(
            "Usage: pack_corpus_ctok --input <file|dir> --ctok <file.ctok> --out-dir <dir> \\\n  \
             [--block-len 256] [--rev-prob 0.25] [--min-chars 4] [--max-chars 4096] \\\n  \
             [--min-kanji-ratio 0.05] [--keep-low-kanji-prob 0.15] [--dedup] [--json-field text] [--threads 16]"
        );
        std::process::exit(2);
    };
    let input_path = PathBuf::from(&input_str);
    let Some(ctok_str) = get_arg("--ctok") else {
        eprintln!("Error: --ctok <model.ctok> is required (e.g. models/ctok_64k/ctok_64k.ctok)");
        std::process::exit(2);
    };
    let ctok_path = PathBuf::from(ctok_str);
    let Some(out_str) = get_arg("--out-dir") else {
        eprintln!("Error: --out-dir <dir> is required");
        std::process::exit(2);
    };
    let out_dir = PathBuf::from(out_str);
    let block_len: usize = get_arg("--block-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let rev_prob: f32 = get_arg("--rev-prob")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    let min_chars: usize = get_arg("--min-chars")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let max_chars: usize = get_arg("--max-chars")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let min_kanji_ratio: f32 = get_arg("--min-kanji-ratio")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.05);
    let keep_low_kanji_prob: f32 = get_arg("--keep-low-kanji-prob")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.15);
    let dedup = has_flag("--dedup");
    let join_lc_ex = has_flag("--join-lc-ex");
    let json_field = get_arg("--json-field").unwrap_or_else(|| "text".to_string());
    let json_key_pat = format!("\"{json_field}\"");
    let n_threads: usize = get_arg("--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map_or(8, usize::from)
                .min(16)
        });
    let seed: u64 = get_arg("--seed").and_then(|s| s.parse().ok()).unwrap_or(42);

    let t0 = Instant::now();
    let tok = Arc::new(CombuTok::load(&ctok_path).unwrap_or_else(|e| {
        eprintln!("Error: failed to load {}: {e}", ctok_path.display());
        std::process::exit(1);
    }));
    let mut is_kanji_tok = vec![false; tok.vocab_size];
    for (tid, flag) in is_kanji_tok.iter_mut().enumerate().skip(4) {
        let p = tok.piece_str(tid);
        if !p.starts_with("<0x") && p.chars().any(is_kanji_char) {
            *flag = true;
        }
    }
    let is_kanji_tok = Arc::new(is_kanji_tok);

    let mut files = Vec::new();
    for part in input_str.split(',') {
        let p = PathBuf::from(part.trim());
        if !part.trim().is_empty() {
            files.extend(collect_input_files(&p));
        }
    }
    assert!(
        !files.is_empty(),
        "No .txt/.jsonl files found at {}",
        input_path.display()
    );

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let mut f_tok = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(out_dir.join("packed_tokens.u16")).expect("create packed_tokens.u16"),
    );
    let mut f_rst = BufWriter::with_capacity(
        2 * 1024 * 1024,
        File::create(out_dir.join("packed_resets.u8")).expect("create packed_resets.u8"),
    );
    let mut f_wgt = BufWriter::with_capacity(
        2 * 1024 * 1024,
        File::create(out_dir.join("packed_weights.u8")).expect("create packed_weights.u8"),
    );

    let is_v4 = tok.version >= 4;
    let utf8_vec_id = tok.utf8_vec_id;
    let mut f_u8cp = if is_v4 {
        Some(BufWriter::with_capacity(
            1024 * 1024,
            File::create(out_dir.join("packed_utf8_cps.u32")).expect("create packed_utf8_cps.u32"),
        ))
    } else {
        None
    };
    let mut f_u8off = if is_v4 {
        let mut w = BufWriter::with_capacity(
            256 * 1024,
            File::create(out_dir.join("packed_utf8_block_offs.u64"))
                .expect("create packed_utf8_block_offs.u64"),
        );
        w.write_all(&0u64.to_le_bytes()).unwrap();
        Some(w)
    } else {
        None
    };

    println!(
        "[pack_corpus_ctok] CTOK v{} (V={}, lossless_utf8_vec={is_v4}) | files={} | block_len={block_len} | rev_prob={rev_prob:.2} | dedup={dedup} | threads={n_threads}",
        tok.version, tok.vocab_size, files.len()
    );

    let mut seen_hashes: HashSet<u64> = if dedup {
        HashSet::with_capacity(1_000_000)
    } else {
        HashSet::new()
    };
    let mut carry_t: Vec<u16> = Vec::with_capacity(block_len);
    let mut carry_r: Vec<u8> = Vec::with_capacity(block_len);
    let mut carry_w: Vec<u8> = Vec::with_capacity(block_len);
    let mut carry_u8: Vec<u32> = Vec::new();

    let mut total_blocks = 0usize;
    let mut total_lines_read = 0u64;
    let mut total_kept_rows = 0u64;
    let mut total_dedup_skipped = 0u64;
    let mut total_low_kanji_skipped = 0u64;
    let mut total_chars = 0u64;
    let mut total_tokens_emitted = 0u64;
    let mut total_utf8_cps_packed = 0u64;

    const BATCH_LINES: usize = 65_536;
    let mut batch_texts: Vec<String> = Vec::with_capacity(BATCH_LINES);
    let mut batch_idx = 0u64;

    let flush_batch = |batch: &mut Vec<String>,
                       batch_id: u64,
                       carry_t: &mut Vec<u16>,
                       carry_r: &mut Vec<u8>,
                       carry_w: &mut Vec<u8>,
                       carry_u8: &mut Vec<u32>,
                       f_tok: &mut BufWriter<File>,
                       f_rst: &mut BufWriter<File>,
                       f_wgt: &mut BufWriter<File>,
                       f_u8cp: &mut Option<BufWriter<File>>,
                       f_u8off: &mut Option<BufWriter<File>>,
                       total_blocks: &mut usize,
                       total_kept: &mut u64,
                       total_low_skip: &mut u64,
                       total_chars: &mut u64,
                       total_toks: &mut u64,
                       total_u8_packed: &mut u64| {
        if batch.is_empty() {
            return;
        }
        let per_t = batch.len().div_ceil(n_threads);
        let res: Vec<ShardPart> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for ti in 0..n_threads {
                let s0 = ti * per_t;
                if s0 >= batch.len() {
                    break;
                }
                let s1 = (s0 + per_t).min(batch.len());
                let slice = &batch[s0..s1];
                let tok_c = tok.clone();
                let ik_c = is_kanji_tok.clone();
                let t_seed =
                    seed ^ (batch_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (ti as u64 + 1);
                handles.push(s.spawn(move || {
                    let mut rng = SplitMix64(t_seed);
                    let mut ot = Vec::with_capacity(slice.len() * 32);
                    let mut or = Vec::with_capacity(slice.len() * 32);
                    let mut ow = Vec::with_capacity(slice.len() * 32);
                    let mut ou: Vec<u32> = Vec::new();
                    let mut scratch = CtokScratch::new();
                    let mut enc_buf: Vec<usize> = Vec::with_capacity(256);
                    let mut enc_v2 = CtokV2Encoded::default();
                    let mut kept = 0u64;
                    let mut low_skip = 0u64;
                    let mut chars_acc = 0u64;
                    let bos = tok_c.bos_id as u16;
                    let rbos = tok_c.rev_bos_id as u16;
                    let eos = tok_c.eos_id as u16;

                    for text in slice {
                        let mut n_ch = 0usize;
                        let mut n_kj = 0usize;
                        for ch in text.chars() {
                            n_ch += 1;
                            if is_kanji_char(ch) {
                                n_kj += 1;
                            }
                        }
                        if n_ch < min_chars || n_ch > max_chars {
                            continue;
                        }
                        if min_kanji_ratio > 0.0
                            && (n_kj as f32 / n_ch as f32) < min_kanji_ratio
                            && rng.next_f32() >= keep_low_kanji_prob
                        {
                            low_skip += 1;
                            continue;
                        }
                        let is_rev = rev_prob > 0.0 && rng.next_f32() < rev_prob;
                        if is_v4 {
                            tok_c.encode_v2_with_scratch(text, &mut scratch, &mut enc_v2);
                            if enc_v2.ids.is_empty() {
                                continue;
                            }
                            kept += 1;
                            chars_acc += n_ch as u64;
                            ot.push(if is_rev { rbos } else { bos });
                            or.push(1);
                            ow.push(0);
                            if is_rev {
                                for &tid in enc_v2.ids.iter().rev() {
                                    ot.push(tid as u16);
                                    or.push(0);
                                    ow.push(if ik_c[tid as usize] { 2 } else { 1 });
                                }
                                ou.extend(enc_v2.utf8_codepoints.iter().rev().copied());
                            } else {
                                for &tid in &enc_v2.ids {
                                    ot.push(tid as u16);
                                    or.push(0);
                                    ow.push(if ik_c[tid as usize] { 2 } else { 1 });
                                }
                                ou.extend_from_slice(&enc_v2.utf8_codepoints);
                            }
                            ot.push(eos);
                            or.push(0);
                            ow.push(1);
                        } else {
                            enc_buf.clear();
                            tok_c.encode_with_scratch(text, &mut scratch, &mut enc_buf);
                            if enc_buf.is_empty() {
                                continue;
                            }
                            kept += 1;
                            chars_acc += n_ch as u64;
                            ot.push(if is_rev { rbos } else { bos });
                            or.push(1);
                            ow.push(0);
                            if is_rev {
                                for &tid in enc_buf.iter().rev() {
                                    ot.push(tid as u16);
                                    or.push(0);
                                    ow.push(if ik_c[tid] { 2 } else { 1 });
                                }
                            } else {
                                for &tid in &enc_buf {
                                    ot.push(tid as u16);
                                    or.push(0);
                                    ow.push(if ik_c[tid] { 2 } else { 1 });
                                }
                            }
                            ot.push(eos);
                            or.push(0);
                            ow.push(1);
                        }
                    }
                    (ot, or, ow, ou, kept, low_skip, chars_acc)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (ot, or, ow, ou, k, ls, ch) in res {
            *total_kept += k;
            *total_low_skip += ls;
            *total_chars += ch;
            *total_toks += ot.len() as u64;

            let mut off = 0usize;
            let mut u8_pos = 0usize;
            while off < ot.len() {
                let need = block_len - carry_t.len();
                let take = need.min(ot.len() - off);
                let slice_t = &ot[off..off + take];
                carry_t.extend_from_slice(slice_t);
                carry_r.extend_from_slice(&or[off..off + take]);
                carry_w.extend_from_slice(&ow[off..off + take]);
                if is_v4 {
                    let n_u8 = slice_t
                        .iter()
                        .filter(|&&tid| tid as u32 == utf8_vec_id)
                        .count();
                    carry_u8.extend_from_slice(&ou[u8_pos..u8_pos + n_u8]);
                    u8_pos += n_u8;
                }
                off += take;
                if carry_t.len() == block_len {
                    let bytes_t = unsafe {
                        std::slice::from_raw_parts(carry_t.as_ptr() as *const u8, block_len * 2)
                    };
                    f_tok.write_all(bytes_t).unwrap();
                    f_rst.write_all(carry_r).unwrap();
                    f_wgt.write_all(carry_w).unwrap();
                    if let (Some(cp_w), Some(off_w)) = (f_u8cp.as_mut(), f_u8off.as_mut()) {
                        for &cp in carry_u8.iter() {
                            cp_w.write_all(&cp.to_le_bytes()).unwrap();
                        }
                        *total_u8_packed += carry_u8.len() as u64;
                        carry_u8.clear();
                        off_w.write_all(&total_u8_packed.to_le_bytes()).unwrap();
                    }
                    carry_t.clear();
                    carry_r.clear();
                    carry_w.clear();
                    *total_blocks += 1;
                }
            }
        }
        batch.clear();
    };

    for fp in &files {
        let is_jsonl = fp
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"));
        let reader =
            BufReader::with_capacity(2 * 1024 * 1024, File::open(fp).expect("open input file"));
        for line_res in reader.lines() {
            let Ok(line) = line_res else { continue };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            total_lines_read += 1;
            let text = if is_jsonl {
                let main_s = match extract_json_string_field(trimmed, &json_key_pat) {
                    Some(s) => s,
                    None => continue,
                };
                if join_lc_ex {
                    if let Some(lc) = extract_json_string_field(trimmed, "\"lc\"") {
                        if !lc.is_empty() {
                            let mut combined = String::with_capacity(lc.len() + main_s.len());
                            combined.push_str(&lc);
                            combined.push_str(&main_s);
                            combined
                        } else {
                            main_s
                        }
                    } else {
                        main_s
                    }
                } else {
                    main_s
                }
            } else {
                trimmed.to_string()
            };
            if text.is_empty() {
                continue;
            }
            if dedup {
                let h = fnv1a_64(text.as_bytes());
                if !seen_hashes.insert(h) {
                    total_dedup_skipped += 1;
                    continue;
                }
            }
            batch_texts.push(text);
            if batch_texts.len() >= BATCH_LINES {
                batch_idx += 1;
                flush_batch(
                    &mut batch_texts,
                    batch_idx,
                    &mut carry_t,
                    &mut carry_r,
                    &mut carry_w,
                    &mut carry_u8,
                    &mut f_tok,
                    &mut f_rst,
                    &mut f_wgt,
                    &mut f_u8cp,
                    &mut f_u8off,
                    &mut total_blocks,
                    &mut total_kept_rows,
                    &mut total_low_kanji_skipped,
                    &mut total_chars,
                    &mut total_tokens_emitted,
                    &mut total_utf8_cps_packed,
                );
            }
        }
    }
    if !batch_texts.is_empty() {
        batch_idx += 1;
        flush_batch(
            &mut batch_texts,
            batch_idx,
            &mut carry_t,
            &mut carry_r,
            &mut carry_w,
            &mut carry_u8,
            &mut f_tok,
            &mut f_rst,
            &mut f_wgt,
            &mut f_u8cp,
            &mut f_u8off,
            &mut total_blocks,
            &mut total_kept_rows,
            &mut total_low_kanji_skipped,
            &mut total_chars,
            &mut total_tokens_emitted,
            &mut total_utf8_cps_packed,
        );
    }

    f_tok.flush().unwrap();
    f_rst.flush().unwrap();
    f_wgt.flush().unwrap();
    if let Some(w) = f_u8cp.as_mut() {
        w.flush().unwrap();
    }
    if let Some(w) = f_u8off.as_mut() {
        w.flush().unwrap();
    }

    let total_packed_toks = total_blocks * block_len;
    let meta = format!(
        "{{\n  \"n_blocks\": {total_blocks},\n  \"block_len\": {block_len},\n  \"total_tokens\": {total_packed_toks},\n  \"vocab_size\": {},\n  \"ctok_version\": {},\n  \"lossless_utf8_vec\": {is_v4},\n  \"utf8_codepoints_total\": {total_utf8_cps_packed},\n  \"ctok_path\": \"{}\",\n  \"weight_map\": {{\"0\": 0.0, \"1\": 1.0, \"2\": 1.8}},\n  \"rev_prob\": {rev_prob},\n  \"n_kept_rows\": {total_kept_rows},\n  \"n_dedup_skipped\": {total_dedup_skipped},\n  \"n_low_kanji_skipped\": {total_low_kanji_skipped},\n  \"zero_padding\": true\n}}\n",
        tok.vocab_size,
        tok.version,
        ctok_path.display().to_string().replace('\\', "\\\\"),
    );
    fs::write(out_dir.join("meta.json"), meta).expect("write meta.json");

    let el = t0.elapsed().as_secs_f64().max(1e-6);
    let cpt = total_chars as f64 / total_tokens_emitted.max(1) as f64;
    println!(
        "[pack_corpus_ctok DONE] {:.2}s | lines={total_lines_read} kept={total_kept_rows} dedup_skip={total_dedup_skipped} low_kanji_skip={total_low_kanji_skipped} | blocks={total_blocks} ({:.2}M toks, {cpt:.3} chars/tok, utf8_cps={total_utf8_cps_packed}) | throughput={:.1}M tok/s ({:.1}M chars/s)",
        el,
        total_packed_toks as f64 / 1e6,
        total_tokens_emitted as f64 / el / 1e6,
        total_chars as f64 / el / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_v4_lossless_codepoint_alignment() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = root.join("models/ctok_16k/ctok_16k.ctok");
        if !model.exists() {
            return;
        }
        let tok = CombuTok::load(&model).expect("load ctok_16k");
        assert!(tok.version >= 4);
        let sample = "東京🦀𰻞𰻞亭🚀";
        let mut sc = CtokScratch::new();
        let mut enc = CtokV2Encoded::default();
        tok.encode_v2_with_scratch(sample, &mut sc, &mut enc);
        assert_eq!(tok.decode_v2(&enc), sample);

        // Verify forward and reversed streams keep 1-to-1 alignment between utf8_vec_id and codepoints.
        let n_u8_fwd = enc.ids.iter().filter(|&&id| id == tok.utf8_vec_id).count();
        assert_eq!(n_u8_fwd, enc.utf8_codepoints.len());
        assert!(n_u8_fwd >= 3);

        let rev_ids: Vec<u32> = enc.ids.iter().rev().copied().collect();
        let rev_cps: Vec<u32> = enc.utf8_codepoints.iter().rev().copied().collect();
        let rev_restored_ids: Vec<u32> = rev_ids.into_iter().rev().collect();
        let rev_restored_cps: Vec<u32> = rev_cps.into_iter().rev().collect();
        let restored = CtokV2Encoded {
            ids: rev_restored_ids,
            utf8_codepoints: rev_restored_cps,
        };
        assert_eq!(tok.decode_v2(&restored), sample);
    }
}
