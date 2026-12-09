//! Pure-Rust CTOK v1 64K (`ver = 3`), CTOK v2 64K (`ver = 4`), and standalone KGLY builders.
//!
//! Replaces `python/build_ctok_v1_64k.py`, `python/build_ctok_v2_64k.py`,
//! `python/build_combu_jis2_16k.py`, and `python/build_combu_glyph.py`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bpe::{
    add_word_bpe_reachable, add_word_via_merge_chain, find_ghost_tokens, train_weighted_ja_bpe,
};
use crate::export::{
    encode_ctok_v123_bytes, encode_ctok_v4_bytes, write_ctok_v3_tokenizer_json,
    write_ctok_v4_tokenizer_json,
};
use crate::glyph::{build_unified_semantic_directional_basis, build_variant_tie_glyph};
use crate::jis::{enumerate_jis123, is_ascii_en_word, is_cjk_kanji, load_variant_pairs, CODE_OPS};
use crate::json::JsonValue;

#[derive(Clone, Debug)]
pub struct BuildConfig {
    pub wiki_jsonl: PathBuf,
    pub wiki_lines: usize,
    pub mozc_dict_dir: Option<PathBuf>,
    pub mozc_single_kanji_dir: Option<PathBuf>,
    pub base_16k_json: Option<PathBuf>,
    pub qwen_tok_json: Option<PathBuf>,
    pub out_dir: PathBuf,
}

impl BuildConfig {
    pub fn default_with_out(out_dir: PathBuf) -> Self {
        let legacy_root = PathBuf::from(r"D:\works\pnp\llm-ime");
        let mozc_dict = legacy_root.join(
            r".build\mozc\src\mozc-e7ab408ab1175bee24d0b4b19d0ba926beea3d6d\src\data\dictionary_oss",
        );
        let mozc_sk = legacy_root.join(
            r".build\mozc\src\mozc-e7ab408ab1175bee24d0b4b19d0ba926beea3d6d\src\data\single_kanji",
        );
        let base_16k = legacy_root.join(r".build\combu_v4\combu_jis2_16k\tokenizer.json");
        Self {
            wiki_jsonl: legacy_root.join(r".build\combu_v2\clean_ja_v2_wiki_decontam.jsonl"),
            wiki_lines: 400_000,
            mozc_dict_dir: mozc_dict.exists().then_some(mozc_dict),
            mozc_single_kanji_dir: mozc_sk.exists().then_some(mozc_sk),
            base_16k_json: base_16k.exists().then_some(base_16k),
            qwen_tok_json: find_hf_qwen_tok(),
            out_dir,
        }
    }
}

pub fn find_hf_qwen_tok() -> Option<PathBuf> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    let hub = PathBuf::from(home).join(".cache").join("huggingface").join("hub");
    for name in ["models--Qwen--Qwen3.5-4B", "models--Qwen--Qwen2.5-3B-Instruct"] {
        let snaps = hub.join(name).join("snapshots");
        if let Ok(entries) = fs::read_dir(snaps) {
            for ent in entries.flatten() {
                let p = ent.path().join("tokenizer.json");
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.len() > 1_000_000 {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

fn decode_gpt2_piece(p: &str) -> String {
    if let Some(rest) = p.strip_prefix('Ġ') {
        format!(" {rest}")
    } else {
        p.to_string()
    }
}

pub fn harvest_english_oed_and_code(
    qwen_tok_path: &Path,
    target_count: usize,
) -> Result<Vec<String>, String> {
    let raw = fs::read_to_string(qwen_tok_path)
        .map_err(|e| format!("failed to read {}: {e}", qwen_tok_path.display()))?;
    let obj = JsonValue::parse(&raw)?;
    let vocab_entries = obj
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "missing model.vocab in reference English tokenizer.json".to_string())?;

    let mut items: Vec<(&str, usize)> = vocab_entries
        .iter()
        .filter_map(|(k, v)| Some((k.as_str(), v.as_usize()?)))
        .collect();
    items.sort_by_key(|&(_, tid)| tid);

    let mut words = Vec::with_capacity(target_count);
    let mut seen = HashSet::with_capacity(target_count * 2);
    for (raw_p, _) in items {
        let s = decode_gpt2_piece(raw_p);
        if s.len() < 2 || s.len() > 24 || !s.bytes().all(|b| (32..127).contains(&b)) {
            continue;
        }
        if is_ascii_en_word(&s) && seen.insert(s.clone()) {
            words.push(s);
            if words.len() >= target_count {
                break;
            }
        }
    }
    Ok(words)
}

pub fn harvest_kanken1_and_mozc_compounds(
    mozc_dict_dir: Option<&Path>,
    jis2_set: &HashSet<char>,
    jis3_set: &HashSet<char>,
    existing: &HashSet<String>,
    target_kanken: usize,
) -> Vec<String> {
    let Some(dir) = mozc_dict_dir else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map_or(false, |s| s.starts_with("dictionary") && s.ends_with(".txt"))
        })
        .collect();
    files.sort();

    let mut scored: Vec<(i32, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for fp in files {
        let Ok(f) = File::open(&fp) else { continue };
        for ln in BufReader::new(f).lines().map_while(Result::ok) {
            let parts: Vec<&str> = ln.split('\t').collect();
            if parts.len() < 5 {
                continue;
            }
            let surf = parts[4];
            let n_ch = surf.chars().count();
            if !(2..=4).contains(&n_ch) || existing.contains(surf) || seen.contains(surf) {
                continue;
            }
            if !surf.chars().all(is_cjk_kanji) {
                continue;
            }
            let Ok(cost) = parts[3].parse::<i32>() else {
                continue;
            };
            let has_rare = surf
                .chars()
                .any(|c| jis2_set.contains(&c) || jis3_set.contains(&c));
            let is_yoji = n_ch == 4 && cost <= 8500;
            if has_rare || is_yoji {
                seen.insert(surf.to_string());
                let prio = cost - if has_rare { 1200 } else { 0 } - if is_yoji { 800 } else { 0 };
                scored.push((prio, surf.to_string()));
            }
        }
    }
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(target_kanken)
        .map(|(_, s)| s)
        .collect()
}

fn collect_base_chars(
    jis1: &[char],
    jis2: &[char],
    jis3: &[char],
    variant_pairs: &HashMap<char, char>,
    base_16k_json: Option<&Path>,
) -> HashSet<char> {
    let mut base_set = HashSet::with_capacity(9500);
    for cp in [9u32, 10, 13] {
        base_set.insert(char::from_u32(cp).unwrap());
    }
    for cp in 32u32..127 {
        base_set.insert(char::from_u32(cp).unwrap());
    }
    for cp in (0x3000u32..=0x30FF).chain(0xFF01u32..=0xFF60) {
        if let Some(c) = char::from_u32(cp) {
            base_set.insert(c);
        }
    }
    for ch in "々〆ヵヶ―…〜～・‘’“”※〒○●△▲□■◎★☆♪→←↑↓×÷±≒≠≦≧∞℃％￥＄＃＠".chars()
    {
        base_set.insert(ch);
    }
    if let Some(p) = base_16k_json {
        if let Ok(raw) = fs::read_to_string(p) {
            if let Ok(obj) = JsonValue::parse(&raw) {
                if let Some(entries) = obj
                    .get("model")
                    .and_then(|m| m.get("vocab"))
                    .and_then(JsonValue::as_object)
                {
                    for (piece, _) in entries {
                        let mut it = piece.chars();
                        if let (Some(c), None) = (it.next(), it.next()) {
                            base_set.insert(c);
                        }
                    }
                }
            }
        }
    }
    for &c in jis1.iter().chain(jis2).chain(jis3) {
        base_set.insert(c);
    }
    for (&k, &v) in variant_pairs {
        base_set.insert(k);
        base_set.insert(v);
    }
    base_set
}

/// Build `CTOK v1 64K` (`ver = 3`, `V = 65,536`) + `ctok_v1_64k.glyph` (`KGLY` 3-subspace).
pub fn build_ctok_v1_64k(cfg: &BuildConfig) -> Result<(), String> {
    let t0 = Instant::now();
    const TARGET_V: usize = 65_536;

    let (jis1, jis2, jis3) = enumerate_jis123();
    let variant_pairs = load_variant_pairs(cfg.mozc_single_kanji_dir.as_deref());
    let base_set = collect_base_chars(
        &jis1,
        &jis2,
        &jis3,
        &variant_pairs,
        cfg.base_16k_json.as_deref(),
    );

    let (ja_merges, ja_tok_freq, _) = train_weighted_ja_bpe(
        &cfg.wiki_jsonl,
        cfg.wiki_lines,
        &base_set,
        19_400,
        120_000,
        false,
        0,
    )?;

    let mut vocab_set: HashSet<String> = ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]"]
        .into_iter()
        .map(String::from)
        .collect();
    for b in 0..256usize {
        vocab_set.insert(format!("<0x{b:02X}>"));
    }
    for &c in &base_set {
        vocab_set.insert(c.to_string());
    }

    let mut merges_all: Vec<(String, String)> = Vec::new();
    let mut merge_seen: HashSet<(String, String)> = HashSet::new();
    for &op in CODE_OPS {
        add_word_via_merge_chain(op, &mut vocab_set, &mut merges_all, &mut merge_seen, TARGET_V);
    }
    for (a, b) in ja_merges {
        let ab = format!("{a}{b}");
        if !vocab_set.contains(&ab)
            && vocab_set.contains(&a)
            && vocab_set.contains(&b)
            && vocab_set.len() < TARGET_V
        {
            vocab_set.insert(ab);
            merge_seen.insert((a.clone(), b.clone()));
            merges_all.push((a, b));
        }
    }
    let ja_after_bpe = vocab_set.len();

    let jis1_set: HashSet<char> = jis1.iter().copied().collect();
    let jis2_set: HashSet<char> = jis2.iter().copied().collect();
    let jis3_set: HashSet<char> = jis3.iter().copied().collect();

    let kanken_words = harvest_kanken1_and_mozc_compounds(
        cfg.mozc_dict_dir.as_deref(),
        &jis2_set,
        &jis3_set,
        &vocab_set,
        6_200,
    );
    let kanken_budget = (TARGET_V - 31_000).min(ja_after_bpe + 6_200);
    for w in kanken_words {
        if vocab_set.len() >= kanken_budget {
            break;
        }
        add_word_via_merge_chain(&w, &mut vocab_set, &mut merges_all, &mut merge_seen, kanken_budget);
    }

    let mut en_word_rank: HashMap<String, usize> = HashMap::new();
    if let Some(qwen_p) = &cfg.qwen_tok_json {
        let en_words = harvest_english_oed_and_code(qwen_p, 45_000)?;
        for (rank_i, w) in en_words.into_iter().enumerate() {
            en_word_rank.insert(w.clone(), rank_i);
            if vocab_set.len() >= TARGET_V {
                break;
            }
            add_word_via_merge_chain(&w, &mut vocab_set, &mut merges_all, &mut merge_seen, TARGET_V);
        }
    }
    if vocab_set.len() < TARGET_V {
        let all_jis: HashSet<char> = jis1_set.union(&jis2_set).copied().collect();
        let extra = harvest_kanken1_and_mozc_compounds(
            cfg.mozc_dict_dir.as_deref(),
            &all_jis,
            &jis3_set,
            &vocab_set,
            15_000,
        );
        for w in extra {
            if vocab_set.len() >= TARGET_V {
                break;
            }
            add_word_via_merge_chain(&w, &mut vocab_set, &mut merges_all, &mut merge_seen, TARGET_V);
        }
    }
    if vocab_set.len() != TARGET_V {
        return Err(format!(
            "CTOK v1 64K vocab size mismatch: {} != {TARGET_V} (supply --qwen-tok / --mozc-dict)",
            vocab_set.len()
        ));
    }

    let mut id_to_piece: Vec<String> = Vec::with_capacity(TARGET_V);
    let mut vocab: HashMap<String, usize> = HashMap::with_capacity(TARGET_V);
    for sp in ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]"] {
        vocab.insert(sp.to_string(), id_to_piece.len());
        id_to_piece.push(sp.to_string());
    }
    for b in 0..256usize {
        let k = format!("<0x{b:02X}>");
        vocab.insert(k.clone(), id_to_piece.len());
        id_to_piece.push(k);
    }

    let mut rest: Vec<String> = vocab_set
        .iter()
        .filter(|t| !vocab.contains_key(*t))
        .cloned()
        .collect();
    let code_ops_set: HashSet<&str> = CODE_OPS.iter().copied().collect();
    rest.sort_by(|a, b| {
        let key = |tok: &str| -> (u8, i64) {
            let f = *ja_tok_freq.get(tok).unwrap_or(&0) as i64;
            let mut it = tok.chars();
            let single = match (it.next(), it.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            };
            if let Some(c) = single {
                if (c as u32) < 128 || (0x3000..=0x30FF).contains(&(c as u32)) {
                    return (0, -(f + 10_000_000));
                }
            }
            if code_ops_set.contains(tok) {
                return (0, -5_000_000);
            }
            if f > 0 {
                return (1, -f);
            }
            if let Some(c) = single {
                if jis1_set.contains(&c) {
                    return (2, 0);
                }
            }
            if let Some(&r) = en_word_rank.get(tok) {
                if r < 2500 {
                    return (2, r as i64);
                }
            }
            if let Some(c) = single {
                if jis2_set.contains(&c) {
                    return (3, 0);
                }
            }
            if let Some(&r) = en_word_rank.get(tok) {
                return (4, r as i64);
            }
            (5, tok.chars().count() as i64)
        };
        key(a).cmp(&key(b)).then_with(|| a.cmp(b))
    });
    for tok in rest {
        vocab.insert(tok.clone(), id_to_piece.len());
        id_to_piece.push(tok);
    }

    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create {}: {e}", cfg.out_dir.display()))?;
    let ctok_bytes = encode_ctok_v123_bytes(3, &vocab, &id_to_piece, &merges_all)?;
    let out_ctok = cfg.out_dir.join("ctok_v1_64k.ctok");
    let out_json = cfg.out_dir.join("tokenizer.json");
    let out_glyph = cfg.out_dir.join("ctok_v1_64k.glyph");
    fs::write(&out_ctok, &ctok_bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_ctok.display()))?;
    write_ctok_v3_tokenizer_json(&out_json, &id_to_piece, &merges_all)?;
    build_variant_tie_glyph(&vocab, &id_to_piece, &out_glyph, &variant_pairs, 20, 8)?;

    println!(
        "[DONE CTOK v1 64K] {} ({:.1} KB | V={} merges={}) in {:.1}s",
        out_ctok.display(),
        ctok_bytes.len() as f64 / 1024.0,
        id_to_piece.len(),
        merges_all.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Build `CTOK v2 64K` (`ver = 4`, `V = 65,536`, 0-ghost BPE, `<UTF8_VEC>`) + 4-Subspace `KGLY`.
pub fn build_ctok_v2_64k(cfg: &BuildConfig) -> Result<(), String> {
    let t0 = Instant::now();
    const TARGET_V: usize = 65_536;

    let (jis1, jis2, jis3) = enumerate_jis123();
    let variant_pairs = load_variant_pairs(cfg.mozc_single_kanji_dir.as_deref());
    let base_set = collect_base_chars(
        &jis1,
        &jis2,
        &jis3,
        &variant_pairs,
        cfg.base_16k_json.as_deref(),
    );

    let (ja_merges, ja_tok_freq, pmi_texts) = train_weighted_ja_bpe(
        &cfg.wiki_jsonl,
        cfg.wiki_lines,
        &base_set,
        20_000,
        140_000,
        true,
        160_000,
    )?;

    let mut vocab_set: HashSet<String> = ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]", "<UTF8_VEC>"]
        .into_iter()
        .map(String::from)
        .collect();
    for &c in &base_set {
        vocab_set.insert(c.to_string());
    }

    let mut merges_all: Vec<(String, String)> = Vec::new();
    let mut merge_rank: HashMap<(String, String), usize> = HashMap::new();

    for &op in CODE_OPS {
        add_word_bpe_reachable(
            op,
            &base_set,
            &mut vocab_set,
            &mut merges_all,
            &mut merge_rank,
            TARGET_V,
            65_000,
        );
    }
    for (a, b) in ja_merges {
        let ab = format!("{a}{b}");
        if !vocab_set.contains(&ab)
            && vocab_set.contains(&a)
            && vocab_set.contains(&b)
            && vocab_set.len() < TARGET_V
        {
            merge_rank.insert((a.clone(), b.clone()), merges_all.len());
            merges_all.push((a, b));
            vocab_set.insert(ab);
        }
    }
    let ja_after_bpe = vocab_set.len();

    let jis1_set: HashSet<char> = jis1.iter().copied().collect();
    let jis2_set: HashSet<char> = jis2.iter().copied().collect();
    let jis3_set: HashSet<char> = jis3.iter().copied().collect();

    let kanken_words = harvest_kanken1_and_mozc_compounds(
        cfg.mozc_dict_dir.as_deref(),
        &jis2_set,
        &jis3_set,
        &vocab_set,
        7_500,
    );
    let kanken_budget = (TARGET_V - 30_500).min(ja_after_bpe + 6_200);
    for w in kanken_words {
        if vocab_set.len() >= kanken_budget {
            break;
        }
        add_word_bpe_reachable(
            &w,
            &base_set,
            &mut vocab_set,
            &mut merges_all,
            &mut merge_rank,
            kanken_budget,
            65_000,
        );
    }

    let mut en_word_rank: HashMap<String, usize> = HashMap::new();
    if let Some(qwen_p) = &cfg.qwen_tok_json {
        let en_words = harvest_english_oed_and_code(qwen_p, 55_000)?;
        for (rank_i, w) in en_words.into_iter().enumerate() {
            en_word_rank.insert(w.clone(), rank_i);
            if vocab_set.len() >= TARGET_V {
                break;
            }
            add_word_bpe_reachable(
                &w,
                &base_set,
                &mut vocab_set,
                &mut merges_all,
                &mut merge_rank,
                TARGET_V,
                65_000,
            );
        }
    }
    if vocab_set.len() < TARGET_V {
        let all_jis: HashSet<char> = jis1_set.union(&jis2_set).copied().collect();
        let extra = harvest_kanken1_and_mozc_compounds(
            cfg.mozc_dict_dir.as_deref(),
            &all_jis,
            &jis3_set,
            &vocab_set,
            25_000,
        );
        for w in extra {
            if vocab_set.len() >= TARGET_V {
                break;
            }
            add_word_bpe_reachable(
                &w,
                &base_set,
                &mut vocab_set,
                &mut merges_all,
                &mut merge_rank,
                TARGET_V,
                65_000,
            );
        }
    }
    if vocab_set.len() != TARGET_V {
        return Err(format!(
            "CTOK v2 64K vocab size mismatch: {} != {TARGET_V} (supply --qwen-tok / --mozc-dict)",
            vocab_set.len()
        ));
    }

    // Hard 0-Ghost Gate
    let ghosts = find_ghost_tokens(&vocab_set, &base_set, &merge_rank);
    if !ghosts.is_empty() {
        return Err(format!(
            "CTOK v2 Hard Gate FAILED: {} unreachable ghost tokens (first: {:?})",
            ghosts.len(),
            &ghosts[..ghosts.len().min(5)]
        ));
    }

    // Balanced Bilingual Matryoshka Tiering
    let mut id_to_piece: Vec<String> = Vec::with_capacity(TARGET_V);
    let mut vocab: HashMap<String, usize> = HashMap::with_capacity(TARGET_V);
    for sp in ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]", "<UTF8_VEC>"] {
        vocab.insert(sp.to_string(), id_to_piece.len());
        id_to_piece.push(sp.to_string());
    }

    let code_ops_set: HashSet<&str> = CODE_OPS.iter().copied().collect();
    let mut essential: Vec<(i64, String)> = Vec::new();
    let mut en_pool: Vec<(usize, String)> = Vec::new();
    let mut ja_freq_pool: Vec<(i64, String)> = Vec::new();
    let mut jis1_pool: Vec<String> = Vec::new();
    let mut jis2_pool: Vec<String> = Vec::new();
    let mut tail_pool: Vec<(usize, String)> = Vec::new();

    for tok in &vocab_set {
        if vocab.contains_key(tok) {
            continue;
        }
        let f = *ja_tok_freq.get(tok).unwrap_or(&0) as i64;
        let mut it = tok.chars();
        let single = match (it.next(), it.next()) {
            (Some(c), None) => Some(c),
            _ => None,
        };
        let is_ess_single =
            single.map_or(false, |c| (c as u32) < 128 || (0x3000..=0x30FF).contains(&(c as u32)));
        if is_ess_single || code_ops_set.contains(tok.as_str()) {
            essential.push((-f, tok.clone()));
        } else if let Some(&r) = en_word_rank.get(tok) {
            en_pool.push((r, tok.clone()));
        } else if f > 0 {
            ja_freq_pool.push((-f, tok.clone()));
        } else if single.map_or(false, |c| jis1_set.contains(&c)) {
            jis1_pool.push(tok.clone());
        } else if single.map_or(false, |c| jis2_set.contains(&c)) {
            jis2_pool.push(tok.clone());
        } else {
            tail_pool.push((tok.chars().count(), tok.clone()));
        }
    }
    essential.sort();
    en_pool.sort();
    ja_freq_pool.sort();
    jis1_pool.sort();
    jis2_pool.sort();
    tail_pool.sort();

    let tier0_en = 1_200usize.min(en_pool.len());
    let tier1_en = 2_000usize.min(en_pool.len().saturating_sub(tier0_en));
    let t0_fixed = essential.len() + tier0_en;
    let ja_need_t0 = 8_192usize
        .saturating_sub(id_to_piece.len())
        .saturating_sub(t0_fixed)
        .min(ja_freq_pool.len());

    let mut push_tok = |t: &str| {
        if !vocab.contains_key(t) {
            vocab.insert(t.to_string(), id_to_piece.len());
            id_to_piece.push(t.to_string());
        }
    };

    for (_, t) in &essential {
        push_tok(t);
    }
    for (_, t) in &en_pool[..tier0_en] {
        push_tok(t);
    }
    for (_, t) in &ja_freq_pool[..ja_need_t0] {
        push_tok(t);
    }

    let ja_t1_end = (ja_need_t0 + 6_200).min(ja_freq_pool.len());
    for (_, t) in &en_pool[tier0_en..tier0_en + tier1_en] {
        push_tok(t);
    }
    for (_, t) in &ja_freq_pool[ja_need_t0..ja_t1_end] {
        push_tok(t);
    }
    for t in &jis1_pool {
        push_tok(t);
    }
    for t in &jis2_pool {
        push_tok(t);
    }

    for (_, t) in &ja_freq_pool[ja_t1_end..] {
        push_tok(t);
    }
    for (_, t) in &en_pool[tier0_en + tier1_en..] {
        push_tok(t);
    }
    for (_, t) in &tail_pool {
        push_tok(t);
    }
    let mut sorted_all: Vec<&String> = vocab_set.iter().collect();
    sorted_all.sort();
    for t in sorted_all {
        push_tok(t);
    }

    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create {}: {e}", cfg.out_dir.display()))?;
    let flags = 1u32;
    let ctok_bytes = encode_ctok_v4_bytes(&vocab, &id_to_piece, &merges_all, flags)?;
    let out_ctok = cfg.out_dir.join("ctok_v2_64k.ctok");
    let out_json = cfg.out_dir.join("tokenizer.json");
    let out_glyph = cfg.out_dir.join("ctok_v2_64k.glyph");
    fs::write(&out_ctok, &ctok_bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_ctok.display()))?;
    write_ctok_v4_tokenizer_json(&out_json, &id_to_piece, &merges_all, flags)?;

    build_unified_semantic_directional_basis(
        &vocab,
        &id_to_piece,
        &merges_all,
        &base_set,
        &pmi_texts,
        &variant_pairs,
        &out_glyph,
    )?;

    println!(
        "[DONE CTOK v2 64K] {} ({:.1} KB | ver=4 V={} merges={} ghosts=0) in {:.1}s",
        out_ctok.display(),
        ctok_bytes.len() as f64 / 1024.0,
        id_to_piece.len(),
        merges_all.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Build a standalone `KGLY` basis directly from any `tokenizer.json`.
pub fn build_glyph_from_tokenizer_json<P: AsRef<Path>, Q: AsRef<Path>>(
    tok_json: P,
    out_glyph: Q,
    mozc_single_kanji_dir: Option<&Path>,
    kanji_dims: usize,
    kana_dims: usize,
) -> Result<(), String> {
    let raw = fs::read_to_string(tok_json.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", tok_json.as_ref().display()))?;
    let obj = JsonValue::parse(&raw)?;
    let entries = obj
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "missing model.vocab in tokenizer.json".to_string())?;

    let v = entries.len();
    let mut vocab = HashMap::with_capacity(v);
    let mut id2str = vec![String::new(); v];
    for (p, val) in entries {
        let tid = val
            .as_usize()
            .ok_or_else(|| format!("invalid tid for {p:?}"))?;
        if tid >= v {
            return Err(format!("tid {tid} >= vocab_size {v}"));
        }
        vocab.insert(p.clone(), tid);
        id2str[tid] = p.clone();
    }
    let variant_pairs = load_variant_pairs(mozc_single_kanji_dir);
    build_variant_tie_glyph(
        &vocab,
        &id2str,
        out_glyph,
        &variant_pairs,
        kanji_dims,
        kana_dims,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::train_bpe_from_weighted_chunks;
    use ctok::{CombuTok, CtokDirBasis};

    #[test]
    fn test_synthetic_v2_end_to_end_pipeline() {
        // End-to-end Pure-Rust test: BPE train -> 0-ghost closure -> .ctok v4 -> CombuTok -> KGLY -> CtokDirBasis
        let corpus = [
            "日本の会議で東京の予算案を確認しました。",
            "東京の会議で日本の技術とsystemを確認した。",
            "日本の伝統文化と最新の技術を融合した入力システム。",
            "髙橋さんと﨑山さんは東京の会議に参加しました。",
            "    fn main() { if x == y { return; } }",
        ];
        let mut base_set: HashSet<char> = HashSet::new();
        for cp in 32u32..127 {
            base_set.insert(char::from_u32(cp).unwrap());
        }
        for s in &corpus {
            for c in s.chars() {
                base_set.insert(c);
            }
        }
        for &c in &['高', '崎'] {
            base_set.insert(c);
        }

        let weighted: Vec<(String, u64)> = vec![
            ("日本の".into(), 50),
            ("東京の".into(), 45),
            ("会議で".into(), 40),
            ("確認しました".into(), 35),
            ("システム".into(), 30),
        ];
        let (ja_merges, _) = train_bpe_from_weighted_chunks(&weighted, &base_set, 16);
        assert!(!ja_merges.is_empty());

        let mut vocab_set: HashSet<String> = ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]", "<UTF8_VEC>"]
            .into_iter()
            .map(String::from)
            .collect();
        for &c in &base_set {
            vocab_set.insert(c.to_string());
        }
        let mut merges_all = Vec::new();
        let mut merge_rank = HashMap::new();
        for op in ["    ", "==", "->"] {
            add_word_bpe_reachable(op, &base_set, &mut vocab_set, &mut merges_all, &mut merge_rank, 4096, 4000);
        }
        for (a, b) in ja_merges {
            let ab = format!("{a}{b}");
            if !vocab_set.contains(&ab) {
                merge_rank.insert((a.clone(), b.clone()), merges_all.len());
                merges_all.push((a, b));
                vocab_set.insert(ab);
            }
        }
        add_word_bpe_reachable(" system", &base_set, &mut vocab_set, &mut merges_all, &mut merge_rank, 4096, 4000);

        let ghosts = find_ghost_tokens(&vocab_set, &base_set, &merge_rank);
        assert!(ghosts.is_empty(), "unexpected ghosts: {ghosts:?}");

        let mut id2str: Vec<String> = ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]", "<UTF8_VEC>"]
            .into_iter()
            .map(String::from)
            .collect();
        let mut vocab: HashMap<String, usize> = id2str
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        let mut rest: Vec<String> = vocab_set
            .iter()
            .filter(|t| !vocab.contains_key(*t))
            .cloned()
            .collect();
        rest.sort();
        for t in rest {
            vocab.insert(t.clone(), id2str.len());
            id2str.push(t);
        }

        let bytes = encode_ctok_v4_bytes(&vocab, &id2str, &merges_all, 1).expect("encode v4");
        let tok = CombuTok::from_bytes(&bytes).expect("load v4");
        assert_eq!(tok.version, 4);
        for s in corpus {
            let enc = tok.encode_v2(s);
            assert_eq!(tok.decode_v2(&enc), s);
        }
        let oov = "東京🦀𩸽";
        let enc_oov = tok.encode_v2(oov);
        assert_eq!(tok.decode_v2(&enc_oov), oov);
        assert_eq!(enc_oov.utf8_codepoints, vec!['🦀' as u32, '𩸽' as u32]);

        let tmp = std::env::temp_dir().join("ctok_train_e2e_glyph.glyph");
        let pmi_texts: Vec<String> = (0..20).flat_map(|_| corpus.iter().map(|s| s.to_string())).collect();
        let vp = load_variant_pairs(None);
        build_unified_semantic_directional_basis(&vocab, &id2str, &merges_all, &base_set, &pmi_texts, &vp, &tmp)
            .expect("build 4-subspace KGLY");
        let dir = CtokDirBasis::load(&tmp).expect("load KGLY");
        assert_eq!(dir.vocab_size, id2str.len());
        assert_eq!(dir.dim, 32);
        let _ = fs::remove_file(&tmp);
    }
}
