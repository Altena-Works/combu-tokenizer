//! Weighted JA SuperBPE trainer and 0-Ghost BPE reachability closure,
//! directly reusing `ctok::pretokenize_v3` and `ctok::pretokenize_v4` (zero duplication).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use ctok::{is_v5_ja_run, pretokenize_v3, pretokenize_v4, pretokenize_v5};

use crate::jis::{is_v3_ja_content, is_v4_ja_script};
use crate::json::extract_json_string_field;

/// Exact BPE merge simulation matching `ctok::CombuTok`.
pub fn bpe_sim_str(
    word: &str,
    base_chars: &HashSet<char>,
    merge_rank: &HashMap<(String, String), usize>,
) -> Option<Vec<String>> {
    let mut syms: Vec<String> = Vec::with_capacity(word.chars().count());
    for c in word.chars() {
        if !base_chars.contains(&c) {
            return None;
        }
        syms.push(c.to_string());
    }
    while syms.len() >= 2 {
        let mut best_r = usize::MAX;
        let mut best_idx = None;
        for i in 0..syms.len() - 1 {
            if let Some(&r) = merge_rank.get(&(syms[i].clone(), syms[i + 1].clone())) {
                if r < best_r {
                    best_r = r;
                    best_idx = Some(i);
                }
            }
        }
        let Some(bi) = best_idx else {
            break;
        };
        let a = syms[bi].clone();
        let b = syms[bi + 1].clone();
        let mut ab = String::with_capacity(a.len() + b.len());
        ab.push_str(&a);
        ab.push_str(&b);

        let mut out = Vec::with_capacity(syms.len());
        let mut i = 0;
        let n = syms.len();
        while i < n {
            if i + 1 < n && syms[i] == a && syms[i + 1] == b {
                out.push(ab.clone());
                i += 2;
            } else {
                out.push(syms[i].clone());
                i += 1;
            }
        }
        syms = out;
    }
    Some(syms)
}

/// Add `word` via greedy longest-piece decomposition (`CTOK v1 64K` strategy).
pub fn add_word_via_merge_chain(
    word: &str,
    vocab_set: &mut HashSet<String>,
    merges_out: &mut Vec<(String, String)>,
    merge_seen: &mut HashSet<(String, String)>,
    max_vocab: usize,
) -> usize {
    if vocab_set.contains(word) || vocab_set.len() >= max_vocab {
        return 0;
    }
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    let mut pieces: Vec<String> = Vec::new();
    let mut i = 0;
    while i < n {
        let mut matched: Option<String> = None;
        for j in (i + 1..=n).rev() {
            let sub: String = chars[i..j].iter().collect();
            if vocab_set.contains(&sub) {
                matched = Some(sub);
                i = j;
                break;
            }
        }
        let Some(m) = matched else {
            return 0;
        };
        pieces.push(m);
    }
    if pieces.len() <= 1 {
        return 0;
    }
    let needed = pieces.len() - 1;
    if vocab_set.len() + needed > max_vocab {
        return 0;
    }
    let mut added = 0usize;
    let mut cur = pieces[0].clone();
    for nxt in &pieces[1..] {
        let mut ab = String::with_capacity(cur.len() + nxt.len());
        ab.push_str(&cur);
        ab.push_str(nxt);
        if !vocab_set.contains(&ab) {
            let pair = (cur.clone(), nxt.clone());
            if merge_seen.insert(pair.clone()) {
                merges_out.push(pair);
            }
            vocab_set.insert(ab.clone());
            added += 1;
        }
        cur = ab;
    }
    added
}

/// Add `word` with 100.00% BPE reachability (`CTOK v2 64K` 0-ghost invariant).
pub fn add_word_bpe_reachable(
    word: &str,
    base_chars: &HashSet<char>,
    vocab_set: &mut HashSet<String>,
    merges_out: &mut Vec<(String, String)>,
    merge_rank: &mut HashMap<(String, String), usize>,
    max_vocab: usize,
    max_merges: usize,
) -> usize {
    if vocab_set.contains(word) || vocab_set.len() >= max_vocab || merges_out.len() >= max_merges {
        return 0;
    }
    let Some(syms) = bpe_sim_str(word, base_chars, merge_rank) else {
        return 0;
    };
    if syms.len() <= 1 {
        return 0;
    }

    let mut sim = syms;
    let mut planned_merges: Vec<(String, String)> = Vec::new();
    let mut planned_tokens: Vec<String> = Vec::new();
    let mut planned_seen_toks: HashSet<String> = HashSet::new();
    let mut planned_seen_pairs: HashSet<(String, String)> = HashSet::new();

    while sim.len() > 1 {
        let a = sim[0].clone();
        let b = sim[1].clone();
        let mut ab = String::with_capacity(a.len() + b.len());
        ab.push_str(&a);
        ab.push_str(&b);
        let pair = (a.clone(), b.clone());
        if vocab_set.contains(&ab) && !merge_rank.contains_key(&pair) {
            return 0;
        }
        if !merge_rank.contains_key(&pair) && planned_seen_pairs.insert(pair.clone()) {
            planned_merges.push(pair);
        }
        if !vocab_set.contains(&ab) && planned_seen_toks.insert(ab.clone()) {
            planned_tokens.push(ab.clone());
        }

        let mut nxt = Vec::with_capacity(sim.len());
        let mut i = 0;
        let n = sim.len();
        while i < n {
            if i + 1 < n && sim[i] == a && sim[i + 1] == b {
                nxt.push(ab.clone());
                i += 2;
            } else {
                nxt.push(sim[i].clone());
                i += 1;
            }
        }
        sim = nxt;
    }

    if vocab_set.len() + planned_tokens.len() > max_vocab {
        return 0;
    }
    if merges_out.len() + planned_merges.len() > max_merges {
        return 0;
    }

    for pair in planned_merges {
        merge_rank.insert(pair.clone(), merges_out.len());
        merges_out.push(pair);
    }
    let added = planned_tokens.len();
    for tok in planned_tokens {
        vocab_set.insert(tok);
    }
    added
}

/// Exhaustive BPE reachability gate: returns any unreachable ghost tokens (must be empty for CTOK v2).
pub fn find_ghost_tokens(
    vocab_set: &HashSet<String>,
    base_chars: &HashSet<char>,
    merge_rank: &HashMap<(String, String), usize>,
) -> Vec<String> {
    let mut ghosts = Vec::new();
    for tok in vocab_set {
        if matches!(
            tok.as_str(),
            "[PAD]" | "[BOS]" | "[REV_BOS]" | "[EOS]" | "<UTF8_VEC>"
        ) || tok.chars().count() <= 1
        {
            continue;
        }
        match bpe_sim_str(tok, base_chars, merge_rank) {
            Some(res) if res.len() == 1 && res[0] == *tok => {}
            _ => ghosts.push(tok.clone()),
        }
    }
    ghosts.sort();
    ghosts
}

/// `(merges, chunk frequencies, PMI sample texts)` returned by [`train_weighted_ja_bpe`].
pub type WeightedBpeOutput = (Vec<(String, String)>, HashMap<String, u64>, Vec<String>);

/// Train weighted Japanese SuperBPE merges on one or more JSONL (`"ex"`/`"text"`) or plain-text corpora.
/// Uses `ctok::pretokenize_v3` when `v4_mode == false`, or `ctok::pretokenize_v4` when `v4_mode == true`.
#[allow(clippy::too_many_arguments)]
pub fn train_weighted_ja_bpe(
    corpus_path: &Path,
    max_lines: usize,
    extra_corpora: &[(&Path, usize)],
    base_chars: &HashSet<char>,
    target_new_merges: usize,
    top_k_chunks: usize,
    v4_mode: bool,
    collect_pmi_cap: usize,
) -> Result<WeightedBpeOutput, String> {
    let t0 = Instant::now();
    let mut chunk_freq: HashMap<String, u64> = HashMap::with_capacity(1 << 18);
    let mut pmi_texts: Vec<String> = Vec::with_capacity(collect_pmi_cap.min(200_000));
    let mut total_scanned = 0usize;

    let mut all_sources: Vec<(&Path, usize)> = Vec::with_capacity(1 + extra_corpora.len());
    all_sources.push((corpus_path, max_lines));
    all_sources.extend_from_slice(extra_corpora);

    for (src_path, src_limit) in all_sources {
        let f = File::open(src_path)
            .map_err(|e| format!("failed to open corpus {}: {e}", src_path.display()))?;
        let reader = BufReader::with_capacity(4 * 1024 * 1024, f);
        let mut scanned = 0usize;

        for line_res in reader.lines() {
            if scanned >= src_limit {
                break;
            }
            let line = match line_res {
                Ok(l) => l,
                Err(_) => continue,
            };
            scanned += 1;
            let txt = if line.trim_start().starts_with('{') {
                match extract_json_string_field(&line, "\"ex\"")
                    .or_else(|| extract_json_string_field(&line, "\"text\""))
                {
                    Some(s) if !s.is_empty() => s,
                    _ => continue,
                }
            } else if !line.trim().is_empty() {
                line
            } else {
                continue;
            };

            if pmi_texts.len() < collect_pmi_cap {
                pmi_texts.push(txt.clone());
            }

            let chunks = if v4_mode {
                pretokenize_v4(&txt)
            } else {
                pretokenize_v3(&txt)
            };
            for ck in chunks {
                let mut it = ck.chars();
                let Some(c0) = it.next() else { continue };
                if it.next().is_none() {
                    continue; // len < 2
                }
                let keep = if v4_mode {
                    (c0 as u32) >= 128 && is_v4_ja_script(c0)
                } else {
                    (c0 as u32) >= 128 && is_v3_ja_content(c0)
                };
                if keep {
                    *chunk_freq.entry(ck.to_string()).or_insert(0) += 1;
                }
            }
        }
        total_scanned += scanned;
    }

    println!(
        "[JA-BPE v{}] Scanned {total_scanned} lines -> {} unique JA chunks in {:.2}s",
        if v4_mode { 4 } else { 3 },
        chunk_freq.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut freq_vec: Vec<(String, u64)> = chunk_freq.into_iter().collect();
    freq_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    freq_vec.truncate(top_k_chunks);

    let (merges, tok_freq) =
        train_bpe_from_weighted_chunks(&freq_vec, base_chars, target_new_merges);
    Ok((merges, tok_freq, pmi_texts))
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct FastHeapItem {
    count: i64,
    pair: u64,
}

impl Ord for FastHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for FastHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Core heap-accelerated integer-ID weighted BPE trainer on pretokenized `(chunk, weight)` pairs.
/// Uses packed `u64` `(a << 32 | b)` keys with zero heap `String` allocations in the inner loop.
pub fn train_bpe_from_weighted_chunks(
    weighted_chunks: &[(String, u64)],
    base_chars: &HashSet<char>,
    target_new_merges: usize,
) -> (Vec<(String, String)>, HashMap<String, u64>) {
    let t1 = Instant::now();

    let mut base_sorted: Vec<char> = base_chars.iter().copied().collect();
    base_sorted.sort_unstable();
    let mut char_to_id: HashMap<char, u32> = HashMap::with_capacity(base_sorted.len() * 2);
    let mut id_to_str: Vec<String> = Vec::with_capacity(base_sorted.len() + target_new_merges);
    let mut id_char_len: Vec<u8> = Vec::with_capacity(base_sorted.len() + target_new_merges);
    let mut vocab_set: HashSet<String> =
        HashSet::with_capacity(base_sorted.len() + target_new_merges);
    for c in base_sorted {
        let id = id_to_str.len() as u32;
        let s = c.to_string();
        char_to_id.insert(c, id);
        id_to_str.push(s.clone());
        id_char_len.push(1);
        vocab_set.insert(s);
    }

    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(weighted_chunks.len());
    let mut weights: Vec<i64> = Vec::with_capacity(weighted_chunks.len());
    for (ck, cnt) in weighted_chunks {
        let mut s_ids: Vec<u32> = Vec::with_capacity(32);
        let mut ok = true;
        for c in ck.chars() {
            if let Some(&id) = char_to_id.get(&c) {
                s_ids.push(id);
            } else {
                ok = false;
                break;
            }
        }
        if ok && s_ids.len() >= 2 {
            seqs.push(s_ids);
            weights.push(*cnt as i64);
        }
    }

    let mut pair_counts: HashMap<u64, i64> = HashMap::with_capacity(1 << 19);
    let mut pair_to_seqs: HashMap<u64, Vec<u32>> = HashMap::with_capacity(1 << 19);
    for (si, (seq, &w)) in seqs.iter().zip(&weights).enumerate() {
        let si32 = si as u32;
        for i in 0..seq.len() - 1 {
            let p = ((seq[i] as u64) << 32) | (seq[i + 1] as u64);
            *pair_counts.entry(p).or_insert(0) += w;
            let list = pair_to_seqs.entry(p).or_default();
            if list.last() != Some(&si32) {
                list.push(si32);
            }
        }
    }

    let mut heap: BinaryHeap<FastHeapItem> = pair_counts
        .iter()
        .filter(|(_, &cnt)| cnt >= 2)
        .map(|(&p, &cnt)| FastHeapItem {
            count: cnt,
            pair: p,
        })
        .collect();

    let mut merges: Vec<(String, String)> = Vec::with_capacity(target_new_merges);
    let mut touched: HashSet<u64> = HashSet::with_capacity(1024);
    let mut new_seq: Vec<u32> = Vec::with_capacity(64);

    while merges.len() < target_new_merges {
        let Some(top) = heap.pop() else {
            break;
        };
        let cur = *pair_counts.get(&top.pair).unwrap_or(&0);
        if cur != top.count || cur < 2 {
            continue;
        }
        let a_id = (top.pair >> 32) as u32;
        let b_id = (top.pair & 0xFFFF_FFFF) as u32;
        let new_clen = id_char_len[a_id as usize].saturating_add(id_char_len[b_id as usize]);
        if new_clen > 16 {
            pair_counts.insert(top.pair, 0);
            continue;
        }
        let mut merged =
            String::with_capacity(id_to_str[a_id as usize].len() + id_to_str[b_id as usize].len());
        merged.push_str(&id_to_str[a_id as usize]);
        merged.push_str(&id_to_str[b_id as usize]);
        if vocab_set.contains(&merged) {
            pair_counts.insert(top.pair, 0);
            continue;
        }
        let new_id = id_to_str.len() as u32;
        merges.push((
            id_to_str[a_id as usize].clone(),
            id_to_str[b_id as usize].clone(),
        ));
        id_to_str.push(merged.clone());
        id_char_len.push(new_clen);
        vocab_set.insert(merged.clone());

        let affected = pair_to_seqs.remove(&top.pair).unwrap_or_default();
        touched.clear();
        for si32 in affected {
            let si = si32 as usize;
            let w = weights[si];
            let seq = &mut seqs[si];
            if seq.len() < 2 {
                continue;
            }
            for i in 0..seq.len() - 1 {
                let p = ((seq[i] as u64) << 32) | (seq[i + 1] as u64);
                *pair_counts.entry(p).or_insert(0) -= w;
                touched.insert(p);
            }
            new_seq.clear();
            let mut i = 0;
            let n = seq.len();
            while i < n {
                if i + 1 < n && seq[i] == a_id && seq[i + 1] == b_id {
                    new_seq.push(new_id);
                    i += 2;
                } else {
                    new_seq.push(seq[i]);
                    i += 1;
                }
            }
            seq.clear();
            seq.extend_from_slice(&new_seq);
            for i in 0..seq.len().saturating_sub(1) {
                let p = ((seq[i] as u64) << 32) | (seq[i + 1] as u64);
                *pair_counts.entry(p).or_insert(0) += w;
                let list = pair_to_seqs.entry(p).or_default();
                if list.last() != Some(&si32) {
                    list.push(si32);
                }
                touched.insert(p);
            }
        }

        for &p in &touched {
            let c2 = *pair_counts.get(&p).unwrap_or(&0);
            if c2 >= 2 {
                heap.push(FastHeapItem { count: c2, pair: p });
            }
        }
        if merges.len().is_multiple_of(5000) {
            println!(
                "  [JA-BPE] {}/{target_new_merges} merges (last={merged:?}, cnt={}, {:.1}s)",
                merges.len(),
                top.count,
                t1.elapsed().as_secs_f64()
            );
        }
    }

    let mut tok_freq: HashMap<String, u64> = HashMap::new();
    for (seq, &w) in seqs.iter().zip(&weights) {
        for &tid in seq {
            *tok_freq.entry(id_to_str[tid as usize].clone()).or_insert(0) += w as u64;
        }
    }
    println!(
        "[JA-BPE] Trained {} merges in {:.2}s",
        merges.len(),
        t1.elapsed().as_secs_f64()
    );
    (merges, tok_freq)
}

/// Run exact minimum-token DP over weighted chunks to count true token usage for Picky Pruning.
fn dp_count_usage(weighted_chunks: &[(String, u64)], cands: &[String]) -> Vec<u64> {
    let mut map: HashMap<&str, usize> = HashMap::with_capacity(cands.len() * 2);
    let mut max_len_bmp = vec![1u8; 65_536];
    for (idx, p) in cands.iter().enumerate() {
        map.insert(p.as_str(), idx);
        let mut it = p.chars();
        if let Some(c0) = it.next() {
            let clen = 1 + it.count();
            let cp = c0 as u32;
            if clen > 1 && cp < 65_536 {
                let c8 = clen.min(32) as u8;
                if c8 > max_len_bmp[cp as usize] {
                    max_len_bmp[cp as usize] = c8;
                }
            }
        }
    }

    let mut usage = vec![0u64; cands.len()];
    let mut offs = [0usize; 33];
    let mut cps = [0u32; 32];
    let mut dp_cost = [0u16; 33];
    let mut dp_len = [1u8; 32];
    let mut dp_cid = [usize::MAX; 32];

    for (ck, w) in weighted_chunks {
        let bytes = ck.as_bytes();
        let mut l = 0usize;
        for (bpos, ch) in ck.char_indices() {
            if l >= 32 {
                break;
            }
            offs[l] = bpos;
            cps[l] = ch as u32;
            l += 1;
        }
        offs[l] = bytes.len();
        if l < 2 {
            continue;
        }
        dp_cost[l] = 0;
        for i in (0..l).rev() {
            let mut best_cost = 1u16 + dp_cost[i + 1];
            let mut best_len = 1u8;
            let mut best_cid = usize::MAX;
            let cp0 = cps[i];
            let max_l = if cp0 < 65_536 {
                (max_len_bmp[cp0 as usize] as usize).min(l - i)
            } else {
                1
            };
            for len in 2..=max_l {
                let cand_cost = 1u16 + dp_cost[i + len];
                if cand_cost <= best_cost {
                    let sub = &ck[offs[i]..offs[i + len]];
                    if let Some(&cid) = map.get(sub) {
                        if cand_cost < best_cost || cid < best_cid {
                            best_cost = cand_cost;
                            best_len = len as u8;
                            best_cid = cid;
                        }
                    }
                }
            }
            dp_cost[i] = best_cost;
            dp_len[i] = best_len;
            dp_cid[i] = best_cid;
        }
        let mut i = 0usize;
        while i < l {
            let cid = dp_cid[i];
            if cid != usize::MAX {
                usage[cid] += *w;
            }
            i += dp_len[i] as usize;
        }
    }
    usage
}

/// Output of [`train_super_dp_ja_vocab`]: `(selected_pieces_by_freq, freq_map, pmi_texts)`.
pub type SuperDpOutput = (Vec<String>, HashMap<String, u64>, Vec<String>);

/// Train a Picky-Pruned SuperToken Japanese vocabulary for `ver = 5` minimum-token DP mode:
/// 1. Scans corpora with `pretokenize_v5` (punctuation-attaching <=32-char Japanese runs).
/// 2. Over-generates BPE + high-frequency whole-chunk/n-gram SuperToken candidates (up to 16 chars).
/// 3. Runs 2-pass Picky DP Pruning ranked by exact tokens saved (`usage * (chars - 1)`),
///    eliminating dead intermediate BPE scaffolding tokens.
#[allow(clippy::too_many_arguments)]
pub fn train_super_dp_ja_vocab(
    corpus_path: &Path,
    max_lines: usize,
    extra_corpora: &[(&Path, usize)],
    base_chars: &HashSet<char>,
    target_ja_tokens: usize,
    top_k_chunks: usize,
    collect_pmi_cap: usize,
) -> Result<SuperDpOutput, String> {
    let t0 = Instant::now();
    let mut chunk_freq: HashMap<String, u64> = HashMap::with_capacity(1 << 19);
    let mut pmi_texts: Vec<String> = Vec::with_capacity(collect_pmi_cap.min(200_000));
    let mut total_scanned = 0usize;

    let mut all_sources: Vec<(&Path, usize)> = Vec::with_capacity(1 + extra_corpora.len());
    all_sources.push((corpus_path, max_lines));
    all_sources.extend_from_slice(extra_corpora);

    for (src_path, src_limit) in all_sources {
        let f = File::open(src_path)
            .map_err(|e| format!("failed to open corpus {}: {e}", src_path.display()))?;
        let reader = BufReader::with_capacity(4 * 1024 * 1024, f);
        let mut scanned = 0usize;

        for line_res in reader.lines() {
            if scanned >= src_limit {
                break;
            }
            let line = match line_res {
                Ok(l) => l,
                Err(_) => continue,
            };
            scanned += 1;
            let txt = if line.trim_start().starts_with('{') {
                match extract_json_string_field(&line, "\"ex\"")
                    .or_else(|| extract_json_string_field(&line, "\"text\""))
                {
                    Some(s) if !s.is_empty() => s,
                    _ => continue,
                }
            } else if !line.trim().is_empty() {
                line
            } else {
                continue;
            };

            if pmi_texts.len() < collect_pmi_cap {
                pmi_texts.push(txt.clone());
            }

            for ck in pretokenize_v5(&txt) {
                let mut it = ck.chars();
                let Some(c0) = it.next() else { continue };
                if it.next().is_none() {
                    continue;
                }
                if (c0 as u32) >= 128 && is_v5_ja_run(c0) {
                    *chunk_freq.entry(ck.to_string()).or_insert(0) += 1;
                }
            }
        }
        total_scanned += scanned;
    }

    println!(
        "[JA-SuperDP] Scanned {total_scanned} lines -> {} unique JA chunks in {:.2}s",
        chunk_freq.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut freq_vec: Vec<(String, u64)> = chunk_freq.into_iter().collect();
    freq_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    freq_vec.truncate(top_k_chunks);

    // Stage 1: Over-generate BPE merges (1.6x target, up to 16 chars) + high-freq whole chunks
    let over_merges = ((target_ja_tokens as f64) * 1.55) as usize;
    let (bpe_merges, _bpe_freq) =
        train_bpe_from_weighted_chunks(&freq_vec, base_chars, over_merges.min(72_000));

    let mut cand_set: HashSet<String> = HashSet::with_capacity(over_merges + 40_000);
    let mut cands: Vec<String> = Vec::with_capacity(over_merges + 40_000);
    for (a, b) in bpe_merges {
        let ab = format!("{a}{b}");
        if cand_set.insert(ab.clone()) {
            cands.push(ab);
        }
    }
    // Add direct high-frequency whole chunks (2..=16 chars) that occur >= 12 times
    for (ck, cnt) in &freq_vec {
        if *cnt < 12 {
            break;
        }
        let clen = ck.chars().count();
        if (2..=16).contains(&clen)
            && ck.chars().all(|c| base_chars.contains(&c))
            && cand_set.insert(ck.clone())
        {
            cands.push(ck.clone());
        }
    }

    // Stage 2: 2-Pass Picky DP Pruning (maximize exact tokens saved = usage * (chars - 1))
    let t_dp = Instant::now();
    let dp_eval_chunks = &freq_vec[..freq_vec.len().min(300_000)];

    // Pass 1: prune to 1.25x target
    let usage1 = dp_count_usage(dp_eval_chunks, &cands);
    let mut scored1: Vec<(u64, u64, String)> = cands
        .into_iter()
        .zip(usage1)
        .filter(|(_, u)| *u > 0)
        .map(|(p, u)| {
            let saved = u.saturating_mul((p.chars().count().saturating_sub(1)) as u64);
            (saved, u, p)
        })
        .collect();
    scored1.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let keep1 = ((target_ja_tokens as f64) * 1.25) as usize;
    scored1.truncate(keep1);
    let cands2: Vec<String> = scored1.into_iter().map(|(_, _, p)| p).collect();

    // Pass 2: re-count post-pruning usage and select exact top `target_ja_tokens`
    let usage2 = dp_count_usage(dp_eval_chunks, &cands2);
    let mut scored2: Vec<(u64, u64, String)> = cands2
        .into_iter()
        .zip(usage2)
        .filter(|(_, u)| *u > 0)
        .map(|(p, u)| {
            let saved = u.saturating_mul((p.chars().count().saturating_sub(1)) as u64);
            (saved, u, p)
        })
        .collect();
    scored2.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    scored2.truncate(target_ja_tokens);

    let mut tok_freq: HashMap<String, u64> = HashMap::with_capacity(scored2.len());
    let mut selected: Vec<String> = Vec::with_capacity(scored2.len());
    for (_, u, p) in scored2 {
        tok_freq.insert(p.clone(), u);
        selected.push(p);
    }
    println!(
        "[JA-SuperDP] Picky DP pruned to {} high-gain SuperTokens in {:.2}s",
        selected.len(),
        t_dp.elapsed().as_secs_f64()
    );
    Ok((selected, tok_freq, pmi_texts))
}
