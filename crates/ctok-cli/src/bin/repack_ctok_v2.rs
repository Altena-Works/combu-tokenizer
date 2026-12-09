//! Blazing-fast Pure-Rust multi-threaded `1.03B`-token corpus repacker:
//! `packed_36m_biloop_combu12k` (`V=12,288, CTOK v1`) -> `packed_combu_jis2_16k` (`V=16,384, CTOK v2`)!
//!
//! 1. Collapses EVERY 3-token UTF-8 byte-fallback triplet (`[4+b0, 4+b1, 4+b2]`) matching any of our
//!    3,455 newly added JIS-1 / JIS-2 / Kanken Pre-1st / Mozc Variant Kanji into 1 single token ID!
//! 2. Applies ALL `CTOK v2` cross-script `Combu-SuperBPE` merges (`日本の`, `年に`, `的な`, `の中`, ...)
//!    inside maximal non-punctuation / non-digit / non-whitespace content spans, preserving BOS resets
//!    and token weights (`max(w_a, w_b)`).
//! 3. Repacks seamlessly into fixed `block_len = 256` blocks (`packed_tokens.u16`, `packed_resets.u8`,
//!    `packed_weights.u8`, `meta.json`) across all CPU cores in ~10 seconds!

use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::PathBuf,
    sync::Arc,
    thread,
    time::Instant,
};

use ctok::CombuTok;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let in_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or(r"D:\works\pnp\llm-ime\.build\combu_v4\packed_36m_biloop_combu12k"),
    );
    let out_dir = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or(r"D:\works\pnp\llm-ime\.build\combu_v4\packed_combu_jis2_16k"),
    );
    let ctok_path = PathBuf::from(
        args.get(3)
            .map(String::as_str)
            .unwrap_or(r"D:\works\pnp\llm-ime\.build\combu_v4\combu_jis2_16k\combu_jis2_16k.ctok"),
    );

    let t0 = Instant::now();
    let tok = Arc::new(CombuTok::load(&ctok_path).expect("load CTOK v2"));
    assert_eq!(tok.version, 2, "Expected CTOK v2");
    assert_eq!(tok.vocab_size, 16384);

    // Precompute fast LUTs for `byte_tok_to_byte` and `is_content_piece` across all 16,384 tokens!
    let mut tok_to_byte = [0xFFFFu16; 16384];
    for (b, &tid) in tok.byte_to_tok.iter().enumerate() {
        tok_to_byte[tid as usize] = b as u16;
    }
    let mut is_content = vec![false; tok.vocab_size];
    for tid in 0..tok.vocab_size {
        is_content[tid] = tok.is_v2_content_piece(tid);
    }
    let tok_to_byte = Arc::new(tok_to_byte);
    let is_content = Arc::new(is_content);

    // Read input sizes from file lengths (block_len = 256)
    let blen = 256usize;
    let tok_meta_len = fs::metadata(in_dir.join("packed_tokens.u16"))
        .expect("stat packed_tokens.u16")
        .len() as usize;
    let n_blocks = tok_meta_len / (blen * 2);
    let total_in_toks = n_blocks * blen;
    println!(
        "[repack_ctok_v2] Input: {} ({n_blocks} blocks, {:.2}M tokens) -> {}",
        in_dir.display(),
        total_in_toks as f64 / 1e6,
        out_dir.display(),
    );

    // Stream in 128k-block (~32.7M tokens = ~65 MB) super-chunks processed in parallel across all threads!
    fs::create_dir_all(&out_dir).expect("create out_dir");
    let mut f_tok_in = File::open(in_dir.join("packed_tokens.u16")).expect("open in toks");
    let mut f_rst_in = File::open(in_dir.join("packed_resets.u8")).expect("open in resets");
    let mut f_wgt_in = File::open(in_dir.join("packed_weights.u8")).expect("open in weights");

    let mut f_tok_out = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_dir.join("packed_tokens.u16")).expect("create out toks"));
    let mut f_rst_out = BufWriter::with_capacity(2 * 1024 * 1024, File::create(out_dir.join("packed_resets.u8")).expect("create out resets"));
    let mut f_wgt_out = BufWriter::with_capacity(2 * 1024 * 1024, File::create(out_dir.join("packed_weights.u8")).expect("create out weights"));

    let n_threads = thread::available_parallelism().map_or(8, usize::from).min(16);
    let super_blocks = 65_536usize; // 16.77M tokens per super-chunk (~33 MB)

    let mut out_blocks_written = 0usize;
    let mut total_jis_recovered = 0u64;
    let mut total_superbpe_merges = 0u64;
    let mut total_out_toks = 0u64;

    // Carry-over partial block buffer (< 256 tokens) between super-chunks
    let mut carry_t: Vec<u16> = Vec::with_capacity(blen);
    let mut carry_r: Vec<u8> = Vec::with_capacity(blen);
    let mut carry_w: Vec<u8> = Vec::with_capacity(blen);

    let mut done_blocks = 0usize;
    while done_blocks < n_blocks {
        let take_blocks = super_blocks.min(n_blocks - done_blocks);
        let n_elems = take_blocks * blen;
        let mut raw_t = vec![0u8; n_elems * 2];
        let mut raw_r = vec![0u8; n_elems];
        let mut raw_w = vec![0u8; n_elems];
        f_tok_in.read_exact(&mut raw_t).expect("read toks");
        f_rst_in.read_exact(&mut raw_r).expect("read resets");
        f_wgt_in.read_exact(&mut raw_w).expect("read weights");

        let chunk_per_thread = take_blocks.div_ceil(n_threads);
        let results: Vec<(Vec<u16>, Vec<u8>, Vec<u8>, u64, u64)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for ti in 0..n_threads {
                let b0 = ti * chunk_per_thread;
                if b0 >= take_blocks {
                    break;
                }
                let b1 = (b0 + chunk_per_thread).min(take_blocks);
                let e0 = b0 * blen;
                let e1 = b1 * blen;
                let t_sl = &raw_t[e0 * 2..e1 * 2];
                let r_sl = &raw_r[e0..e1];
                let w_sl = &raw_w[e0..e1];
                let tok_c = tok.clone();
                let t2b_c = tok_to_byte.clone();
                let ic_c = is_content.clone();
                handles.push(s.spawn(move || {
                    let len = e1 - e0;
                    let mut ot = Vec::with_capacity(len);
                    let mut or = Vec::with_capacity(len);
                    let mut ow = Vec::with_capacity(len);
                    let mut jis_rec = 0u64;
                    let mut sb_merges = 0u64;

                    let mut raw_seg_t: Vec<u16> = Vec::with_capacity(512);
                    let mut raw_seg_w: Vec<u8> = Vec::with_capacity(512);
                    let mut cur_head_tok: u16 = 1;
                    let mut cur_head_rst: u8 = 1;
                    let mut cur_head_wgt: u8 = 0;
                    let mut has_head = false;

                    let mut i = 0usize;
                    while i < len {
                        let tid = u16::from_le_bytes([t_sl[i * 2], t_sl[i * 2 + 1]]);
                        let rst = r_sl[i];
                        let wgt = w_sl[i];

                        if rst != 0 || tid == 1 || tid == 2 {
                            if has_head {
                                emit_full_segment(
                                    &tok_c, &t2b_c, &ic_c, cur_head_tok, cur_head_rst, cur_head_wgt,
                                    &mut raw_seg_t, &mut raw_seg_w, &mut ot, &mut or, &mut ow,
                                    &mut jis_rec, &mut sb_merges,
                                );
                            }
                            cur_head_tok = tid;
                            cur_head_rst = rst;
                            cur_head_wgt = wgt;
                            has_head = true;
                            i += 1;
                            continue;
                        }
                        if !has_head {
                            // Mid-segment continuation at thread chunk boundary: treat as forward segment
                            cur_head_tok = tid;
                            cur_head_rst = rst;
                            cur_head_wgt = wgt;
                            has_head = true;
                            i += 1;
                            continue;
                        }
                        if tid == 3 || tid == 0 {
                            emit_full_segment(
                                &tok_c, &t2b_c, &ic_c, cur_head_tok, cur_head_rst, cur_head_wgt,
                                &mut raw_seg_t, &mut raw_seg_w, &mut ot, &mut or, &mut ow,
                                &mut jis_rec, &mut sb_merges,
                            );
                            has_head = false;
                            ot.push(tid);
                            or.push(rst);
                            ow.push(wgt);
                            i += 1;
                            continue;
                        }
                        raw_seg_t.push(tid);
                        raw_seg_w.push(wgt);
                        i += 1;
                    }
                    if has_head {
                        emit_full_segment(
                            &tok_c, &t2b_c, &ic_c, cur_head_tok, cur_head_rst, cur_head_wgt,
                            &mut raw_seg_t, &mut raw_seg_w, &mut ot, &mut or, &mut ow,
                            &mut jis_rec, &mut sb_merges,
                        );
                    }
                    (ot, or, ow, jis_rec, sb_merges)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (ot, or, ow, jr, sm) in results {
            total_jis_recovered += jr;
            total_superbpe_merges += sm;
            total_out_toks += ot.len() as u64;

            let mut off = 0usize;
            while off < ot.len() {
                let need = blen - carry_t.len();
                let take = need.min(ot.len() - off);
                carry_t.extend_from_slice(&ot[off..off + take]);
                carry_r.extend_from_slice(&or[off..off + take]);
                carry_w.extend_from_slice(&ow[off..off + take]);
                off += take;
                if carry_t.len() == blen {
                    let bytes_t = unsafe {
                        std::slice::from_raw_parts(carry_t.as_ptr() as *const u8, blen * 2)
                    };
                    f_tok_out.write_all(bytes_t).unwrap();
                    f_rst_out.write_all(&carry_r).unwrap();
                    f_wgt_out.write_all(&carry_w).unwrap();
                    carry_t.clear();
                    carry_r.clear();
                    carry_w.clear();
                    out_blocks_written += 1;
                }
            }
        }

        done_blocks += take_blocks;
        if (done_blocks / super_blocks) % 10 == 0 || done_blocks == n_blocks {
            let el = t0.elapsed().as_secs_f64();
            let pct = done_blocks as f64 / n_blocks as f64 * 100.0;
            println!(
                "[repack_ctok_v2] {pct:5.1}% ({done_blocks}/{n_blocks} blks) | out_blks={out_blocks_written} | jis_recovered={total_jis_recovered} | superbpe_merges={total_superbpe_merges} | {:.1}M tok/s",
                (done_blocks * blen) as f64 / el / 1e6
            );
        }
    }

    f_tok_out.flush().unwrap();
    f_rst_out.flush().unwrap();
    f_wgt_out.flush().unwrap();

    // Write updated meta.json
    let orig_meta = fs::read_to_string(in_dir.join("meta.json")).unwrap_or_else(|_| "{}".to_string());
    let new_meta = format!(
        "{{\n  \"n_blocks\": {out_blocks_written},\n  \"block_len\": {blen},\n  \"vocab_size\": 16384,\n  \"tokenizer\": \"combu_jis2_16k.ctok (CTOK v2)\",\n  \"weight_map\": {{\"0\": 0.0, \"1\": 1.0, \"2\": 1.8, \"3\": 1.0}},\n  \"source_blocks\": {n_blocks},\n  \"jis_byte_fallbacks_recovered\": {total_jis_recovered},\n  \"superbpe_cross_script_merges\": {total_superbpe_merges}\n}}\n"
    );
    let _ = orig_meta;
    fs::write(out_dir.join("meta.json"), new_meta).expect("write meta.json");

    let el = t0.elapsed().as_secs_f64();
    let ratio = (1.0 - total_out_toks as f64 / total_in_toks as f64) * 100.0;
    println!(
        "[repack_ctok_v2 DONE] {:.1}s | in={:.2}M -> out={:.2}M toks (-{ratio:.2}%) | out_blocks={out_blocks_written} | JIS-1/2/Variant 3-byte collapses={total_jis_recovered} | Combu-SuperBPE merges={total_superbpe_merges}",
        el,
        total_in_toks as f64 / 1e6,
        total_out_toks as f64 / 1e6,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_full_segment(
    tok: &CombuTok,
    t2b: &[u16; 16384],
    ic: &[bool],
    head_tok: u16,
    head_rst: u8,
    head_wgt: u8,
    body_t: &mut Vec<u16>,
    body_w: &mut Vec<u8>,
    ot: &mut Vec<u16>,
    or: &mut Vec<u8>,
    ow: &mut Vec<u8>,
    jis_rec: &mut u64,
    sb_merges: &mut u64,
) {
    ot.push(head_tok);
    or.push(head_rst);
    ow.push(head_wgt);
    if body_t.is_empty() {
        return;
    }
    let is_rev = head_tok == 2; // REV_BOS -> reverse to forward order, process identically, reverse back!
    if is_rev {
        body_t.reverse();
        body_w.reverse();
    }

    let mut out_t: Vec<u16> = Vec::with_capacity(body_t.len());
    let mut out_w: Vec<u8> = Vec::with_capacity(body_t.len());
    let mut run_t: Vec<u16> = Vec::with_capacity(64);
    let mut run_w: Vec<u8> = Vec::with_capacity(64);

    let len = body_t.len();
    let mut i = 0usize;
    while i < len {
        let tid = body_t[i];
        let wgt = body_w[i];
        let b0 = t2b[tid as usize];
        if b0 != 0xFFFF {
            let b0u = b0 as u8;
            if (0xE0..=0xEF).contains(&b0u) && i + 2 < len {
                let b1 = t2b[body_t[i + 1] as usize];
                let b2 = t2b[body_t[i + 2] as usize];
                if b1 != 0xFFFF && b2 != 0xFFFF {
                    let bytes3 = [b0u, b1 as u8, b2 as u8];
                    if let Ok(s3) = std::str::from_utf8(&bytes3) {
                        if let Some(ch) = s3.chars().next() {
                            if let Some(new_id) = tok.lookup_char(ch) {
                                let nw = wgt.max(body_w[i + 1]).max(body_w[i + 2]).max(if wgt > 0 { 2 } else { 0 });
                                *jis_rec += 1;
                                if ic[new_id as usize] {
                                    run_t.push(new_id);
                                    run_w.push(nw);
                                } else {
                                    flush_run_fw(tok, &mut run_t, &mut run_w, &mut out_t, &mut out_w, sb_merges);
                                    out_t.push(new_id);
                                    out_w.push(nw);
                                }
                                i += 3;
                                continue;
                            }
                        }
                    }
                }
            }
            flush_run_fw(tok, &mut run_t, &mut run_w, &mut out_t, &mut out_w, sb_merges);
            out_t.push(tid);
            out_w.push(wgt);
            i += 1;
            continue;
        }
        if ic[tid as usize] {
            run_t.push(tid);
            run_w.push(wgt);
        } else {
            flush_run_fw(tok, &mut run_t, &mut run_w, &mut out_t, &mut out_w, sb_merges);
            out_t.push(tid);
            out_w.push(wgt);
        }
        i += 1;
    }
    flush_run_fw(tok, &mut run_t, &mut run_w, &mut out_t, &mut out_w, sb_merges);

    if is_rev {
        out_t.reverse();
        out_w.reverse();
    }
    let n_out = out_t.len();
    ot.extend_from_slice(&out_t);
    or.resize(or.len() + n_out, 0);
    ow.extend_from_slice(&out_w);
    body_t.clear();
    body_w.clear();
}

#[inline]
fn flush_run_fw(
    tok: &CombuTok,
    seg_t: &mut Vec<u16>,
    seg_w: &mut Vec<u8>,
    ot: &mut Vec<u16>,
    ow: &mut Vec<u8>,
    merges_cnt: &mut u64,
) {
    if seg_t.is_empty() {
        return;
    }
    if seg_t.len() >= 2 {
        loop {
            let mut best_rank = u16::MAX;
            let mut best_ab = 0u16;
            let mut best_pair = (0u16, 0u16);
            for i in 0..seg_t.len() - 1 {
                let (rank, ab) = tok.lookup_merge(seg_t[i], seg_t[i + 1]);
                if rank < best_rank {
                    best_rank = rank;
                    best_ab = ab;
                    best_pair = (seg_t[i], seg_t[i + 1]);
                }
            }
            if best_rank == u16::MAX {
                break;
            }
            let mut w = 0usize;
            let mut i = 0usize;
            let n = seg_t.len();
            while i < n {
                if i + 1 < n && seg_t[i] == best_pair.0 && seg_t[i + 1] == best_pair.1 {
                    seg_t[w] = best_ab;
                    seg_w[w] = seg_w[i].max(seg_w[i + 1]);
                    *merges_cnt += 1;
                    w += 1;
                    i += 2;
                } else {
                    seg_t[w] = seg_t[i];
                    seg_w[w] = seg_w[i];
                    w += 1;
                    i += 1;
                }
            }
            seg_t.truncate(w);
            seg_w.truncate(w);
            if seg_t.len() < 2 {
                break;
            }
        }
    }
    ot.extend_from_slice(seg_t);
    ow.extend_from_slice(seg_w);
    seg_t.clear();
    seg_w.clear();
}
