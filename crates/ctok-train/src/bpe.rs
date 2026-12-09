//! Weighted JA SuperBPE trainer and 0-Ghost BPE reachability closure,
//! directly reusing `ctok::pretokenize_v3` and `ctok::pretokenize_v4` (zero duplication).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use ctok::{pretokenize_v3, pretokenize_v4};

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

#[derive(Clone, Eq, PartialEq)]
struct HeapItem {
    count: i64,
    pair: (String, String),
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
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

/// Core heap-accelerated weighted BPE trainer on pretokenized `(chunk, weight)` pairs.
pub fn train_bpe_from_weighted_chunks(
    weighted_chunks: &[(String, u64)],
    base_chars: &HashSet<char>,
    target_new_merges: usize,
) -> (Vec<(String, String)>, HashMap<String, u64>) {
    let t1 = Instant::now();
    let mut seqs: Vec<Vec<String>> = Vec::with_capacity(weighted_chunks.len());
    let mut weights: Vec<i64> = Vec::with_capacity(weighted_chunks.len());
    for (ck, cnt) in weighted_chunks {
        if ck.chars().all(|c| base_chars.contains(&c)) {
            seqs.push(ck.chars().map(|c| c.to_string()).collect());
            weights.push(*cnt as i64);
        }
    }

    let mut pair_counts: HashMap<(String, String), i64> = HashMap::with_capacity(1 << 18);
    let mut pair_to_seqs: HashMap<(String, String), Vec<usize>> = HashMap::with_capacity(1 << 18);
    for (si, (seq, &w)) in seqs.iter().zip(&weights).enumerate() {
        for i in 0..seq.len().saturating_sub(1) {
            let p = (seq[i].clone(), seq[i + 1].clone());
            *pair_counts.entry(p.clone()).or_insert(0) += w;
            let list = pair_to_seqs.entry(p).or_default();
            if list.last() != Some(&si) {
                list.push(si);
            }
        }
    }

    let mut heap: BinaryHeap<HeapItem> = pair_counts
        .iter()
        .filter(|(_, &cnt)| cnt >= 2)
        .map(|(p, &cnt)| HeapItem {
            count: cnt,
            pair: p.clone(),
        })
        .collect();

    let mut vocab_set: HashSet<String> = base_chars.iter().map(|c| c.to_string()).collect();
    let mut merges: Vec<(String, String)> = Vec::with_capacity(target_new_merges);
    let mut touched: HashSet<(String, String)> = HashSet::new();

    while merges.len() < target_new_merges {
        let Some(top) = heap.pop() else {
            break;
        };
        let cur = *pair_counts.get(&top.pair).unwrap_or(&0);
        if cur != top.count || cur < 2 {
            continue;
        }
        let mut merged = String::with_capacity(top.pair.0.len() + top.pair.1.len());
        merged.push_str(&top.pair.0);
        merged.push_str(&top.pair.1);
        if vocab_set.contains(&merged) || merged.chars().count() > 12 {
            pair_counts.insert(top.pair, 0);
            continue;
        }
        merges.push(top.pair.clone());
        vocab_set.insert(merged.clone());

        let affected = pair_to_seqs.remove(&top.pair).unwrap_or_default();
        touched.clear();
        for si in affected {
            let w = weights[si];
            if seqs[si].len() < 2 {
                continue;
            }
            for i in 0..seqs[si].len() - 1 {
                let p = (seqs[si][i].clone(), seqs[si][i + 1].clone());
                *pair_counts.entry(p.clone()).or_insert(0) -= w;
                touched.insert(p);
            }
            let old_seq = &seqs[si];
            let mut new_seq = Vec::with_capacity(old_seq.len());
            let mut i = 0;
            let n = old_seq.len();
            while i < n {
                if i + 1 < n && old_seq[i] == top.pair.0 && old_seq[i + 1] == top.pair.1 {
                    new_seq.push(merged.clone());
                    i += 2;
                } else {
                    new_seq.push(old_seq[i].clone());
                    i += 1;
                }
            }
            seqs[si] = new_seq;
            for i in 0..seqs[si].len().saturating_sub(1) {
                let p = (seqs[si][i].clone(), seqs[si][i + 1].clone());
                *pair_counts.entry(p.clone()).or_insert(0) += w;
                let list = pair_to_seqs.entry(p.clone()).or_default();
                if list.last() != Some(&si) {
                    list.push(si);
                }
                touched.insert(p);
            }
        }

        for p in &touched {
            let c2 = *pair_counts.get(p).unwrap_or(&0);
            if c2 >= 2 {
                heap.push(HeapItem {
                    count: c2,
                    pair: p.clone(),
                });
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
        for tok in seq {
            *tok_freq.entry(tok.clone()).or_insert(0) += w as u64;
        }
    }
    println!(
        "[JA-BPE] Trained {} merges in {:.2}s",
        merges.len(),
        t1.elapsed().as_secs_f64()
    );
    (merges, tok_freq)
}
