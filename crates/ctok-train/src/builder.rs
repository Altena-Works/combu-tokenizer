//! Pure-Rust CTOK (`ver = 4`: 0-Ghost BPE + `<UTF8_VEC>` + 4-Subspace `KGLY`) unified builder
//! for the 3 supported vocabulary sizes: `16k` (`16,384`), `32k` (`32,768`), and `64k` (`65,536`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bpe::train_super_dp_ja_vocab;
use crate::export::encode_ctok_v5_bytes;
use crate::glyph::{build_unified_semantic_directional_basis, build_variant_tie_glyph};
use crate::jis::{
    enumerate_jis123, is_ascii_code_or_en_word, is_cjk_kanji, load_variant_pairs, CODE_OPS,
};
use crate::json::JsonValue;
use crate::quality::{
    audit_ctok_vocab, is_clean_ascii_piece, is_clean_ja_piece, is_clean_zh_piece,
};

/// Supported CTOK vocabulary size lineup (`8k`, `16k`, `32k`, `64k`, `128k`, `256k`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtokSize {
    K8,
    K16,
    K32,
    K64,
    K128,
    K256,
}

impl CtokSize {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "8k" | "8192" => Ok(Self::K8),
            "16k" | "16384" => Ok(Self::K16),
            "32k" | "32768" => Ok(Self::K32),
            "64k" | "65536" => Ok(Self::K64),
            "128k" | "131072" => Ok(Self::K128),
            "256k" | "262144" => Ok(Self::K256),
            _ => Err(format!(
                "unsupported CTOK size '{s}' (supported: 8k, 16k, 32k, 64k, 128k, 256k)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::K8 => "8k",
            Self::K16 => "16k",
            Self::K32 => "32k",
            Self::K64 => "64k",
            Self::K128 => "128k",
            Self::K256 => "256k",
        }
    }

    pub fn vocab_size(self) -> usize {
        match self {
            Self::K8 => 8_192,
            Self::K16 => 16_384,
            Self::K32 => 32_768,
            Self::K64 => 65_536,
            Self::K128 => 131_072,
            Self::K256 => 262_144,
        }
    }

    fn include_all_jis2(self) -> bool {
        !matches!(self, Self::K8)
    }

    fn include_jis3(self) -> bool {
        matches!(self, Self::K32 | Self::K64 | Self::K128 | Self::K256)
    }

    fn ja_bpe_merges(self) -> usize {
        match self {
            Self::K8 => 3_800,
            Self::K16 => 7_600,
            Self::K32 => 19_500,
            Self::K64 => 44_000,
            Self::K128 => 82_000,
            Self::K256 => 120_000,
        }
    }

    fn ja_top_k_chunks(self) -> usize {
        match self {
            Self::K8 => 300_000,
            Self::K16 => 350_000,
            Self::K32 => 450_000,
            Self::K64 => 550_000,
            Self::K128 => 550_000,
            Self::K256 => 750_000,
        }
    }

    fn kanken_budget_add(self) -> usize {
        match self {
            Self::K8 => 0,
            Self::K16 => 100,
            Self::K32 => 400,
            Self::K64 => 800,
            Self::K128 => 2_000,
            Self::K256 => 3_500,
        }
    }

    fn en_reserve(self) -> usize {
        match self {
            Self::K8 => 700,
            Self::K16 => 1_600,
            Self::K32 => 4_600,
            Self::K64 => 12_400,
            Self::K128 => 38_000,
            Self::K256 => 127_000,
        }
    }

    fn en_supertoken_budgets(self, compact_profile: bool) -> (usize, usize) {
        if !compact_profile {
            // Default clean profile: keep English single-word / morpheme boundaries clean
            return (0, 0);
        }
        // Optional compact profile: allow high-frequency English function-word bigrams only
        match self {
            Self::K8 => (30, 0),
            Self::K16 => (80, 0),
            Self::K32 => (200, 0),
            Self::K64 => (400, 0),
            Self::K128 => (500, 0),
            Self::K256 => (500, 0),
        }
    }

    fn tier0_end(self) -> usize {
        match self {
            Self::K8 => 2_048,
            Self::K16 => 4_096,
            Self::K32 | Self::K64 => 8_192,
            Self::K128 => 16_384,
            Self::K256 => 32_768,
        }
    }

    fn tier0_en_quota(self) -> usize {
        match self {
            Self::K8 => 250,
            Self::K16 => 500,
            Self::K32 => 1_000,
            Self::K64 => 1_400,
            Self::K128 => 3_200,
            Self::K256 => 6_400,
        }
    }

    fn tier1_en_quota(self) -> usize {
        match self {
            Self::K8 => 400,
            Self::K16 => 800,
            Self::K32 => 1_600,
            Self::K64 => 2_400,
            Self::K128 => 8_000,
            Self::K256 => 16_000,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BuildConfig {
    pub wiki_jsonl: PathBuf,
    pub wiki_lines: usize,
    pub extra_ja_jsonl: Option<PathBuf>,
    pub extra_ja_lines: usize,
    pub en_jsonl: Option<PathBuf>,
    pub en_lines: usize,
    pub zh_jsonl: Option<PathBuf>,
    pub zh_lines: usize,
    pub mozc_dict_dir: Option<PathBuf>,
    pub mozc_single_kanji_dir: Option<PathBuf>,
    pub base_16k_json: Option<PathBuf>,
    pub base_ctok: Option<PathBuf>,
    pub qwen_tok_json: Option<PathBuf>,
    pub code_tok_json: Option<PathBuf>,
    pub out_dir: PathBuf,
    /// Training profile: `false` = default `clean` (strict morphology & 0 over-specialized),
    /// `true` = `compact` (allows high-frequency EN function-word bigrams).
    pub compact_profile: bool,
}

impl BuildConfig {
    /// Empty config: every input must be supplied explicitly (see `ctok train`), except the
    /// optional Qwen tokenizer which is auto-discovered in the standard Hugging Face cache.
    pub fn default_with_out(out_dir: PathBuf) -> Self {
        Self {
            wiki_jsonl: PathBuf::new(),
            wiki_lines: 400_000,
            extra_ja_jsonl: None,
            extra_ja_lines: 250_000,
            en_jsonl: None,
            en_lines: 50_000,
            zh_jsonl: None,
            zh_lines: 50_000,
            mozc_dict_dir: None,
            mozc_single_kanji_dir: None,
            base_16k_json: None,
            base_ctok: None,
            qwen_tok_json: find_hf_qwen_tok(),
            code_tok_json: None,
            out_dir,
            compact_profile: false,
        }
    }
}

/// Looks for a Qwen `tokenizer.json` in the Hugging Face hub cache
/// (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`).
pub fn find_hf_qwen_tok() -> Option<PathBuf> {
    let hub = if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        PathBuf::from(p)
    } else if let Ok(p) = std::env::var("HF_HOME") {
        PathBuf::from(p).join("hub")
    } else {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub")
    };
    for name in [
        "models--Qwen--Qwen3.5-4B",
        "models--Qwen--Qwen2.5-3B-Instruct",
    ] {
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

/// Exact inverse of GPT-2 ByteLevel `bytes_to_unicode`, decoding a ByteLevel vocab key into a
/// valid UTF-8 `String` (returns `None` if the key contains incomplete/invalid UTF-8 byte fragments).
fn decode_gpt2_utf8(raw: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        let cp = ch as u32;
        let b =
            if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
                cp as u8
            } else if (256..=323).contains(&cp) {
                let idx = (cp - 256) as usize;
                // Reconstruct the 68 remapped byte values in order: 0..=32, 127..=160, 173
                if idx <= 32 {
                    idx as u8
                } else if idx <= 32 + 34 {
                    (127 + (idx - 33)) as u8
                } else if idx == 67 {
                    173u8
                } else {
                    return None;
                }
            } else {
                return None;
            };
        bytes.push(b);
    }
    String::from_utf8(bytes).ok()
}

/// Harvest high-frequency ASCII source-code tokens (snake_case/camelCase subwords, keywords,
/// indentation runs, multi-char operators & delimiters; excludes pure multi-digit runs handled by SWAR).
fn harvest_code_tokens(path: &Path, target_count: usize) -> Result<Vec<String>, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let obj = JsonValue::parse(&raw)?;
    let vocab_entries = obj
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "missing model.vocab in code tokenizer.json".to_string())?;

    let mut items: Vec<(&str, usize)> = vocab_entries
        .iter()
        .filter_map(|(k, v)| Some((k.as_str(), v.as_usize()?)))
        .collect();
    items.sort_by_key(|&(_, tid)| tid);

    let mut out = Vec::with_capacity(target_count);
    let mut seen = HashSet::with_capacity(target_count * 2);
    for (raw_p, _) in items {
        let Some(s) = decode_gpt2_utf8(raw_p) else {
            continue;
        };
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes.len() > 20 {
            continue;
        }
        // Pure printable ASCII + tab/newline only; enforce strict anti-over-specialization & zero multi-digit
        if !bytes
            .iter()
            .all(|&b| b == b'\t' || b == b'\n' || (32..127).contains(&b))
        {
            continue;
        }
        if !is_clean_ascii_piece(&s) {
            continue;
        }
        if seen.insert(s.clone()) {
            out.push(s);
            if out.len() >= target_count {
                break;
            }
        }
    }
    Ok(out)
}

/// Harvest valid UTF-8 CJK extension tokens (Simplified/Traditional Chinese chars & words,
/// Hangul syllables, and high-frequency Unicode symbols/math/box-drawing/emoji) from Qwen's 248k vocab.
fn harvest_cjk_and_unicode_extension(
    qwen_path: &Path,
    existing: &HashSet<String>,
    max_single_chars: usize,
    max_cjk_words: usize,
) -> Result<(Vec<char>, Vec<String>), String> {
    let raw = fs::read_to_string(qwen_path)
        .map_err(|e| format!("failed to read {}: {e}", qwen_path.display()))?;
    let obj = JsonValue::parse(&raw)?;
    let vocab_entries = obj
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "missing model.vocab in Qwen tokenizer.json".to_string())?;

    let mut items: Vec<(&str, usize)> = vocab_entries
        .iter()
        .filter_map(|(k, v)| Some((k.as_str(), v.as_usize()?)))
        .collect();
    items.sort_by_key(|&(_, tid)| tid);

    let ko_cap = max_cjk_words.min(6_000);
    let mut singles: Vec<char> = Vec::with_capacity(max_single_chars);
    let mut single_seen: HashSet<char> = HashSet::with_capacity(max_single_chars * 2);
    let mut ko_words: Vec<String> = Vec::with_capacity(ko_cap);
    let mut zh_words: Vec<String> = Vec::with_capacity(max_cjk_words);
    let mut word_seen: HashSet<String> = HashSet::with_capacity(max_cjk_words * 2);

    let is_cjk_or_hangul_or_sym = |c: char| -> bool {
        let cp = c as u32;
        (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || ctok::is_hangul_cp(cp) // Hangul syllables (U+AC00..=U+D7A3)
            || (0x2190..=0x27BF).contains(&cp) // Arrows, Math, Box drawing, Dingbats
            || (0x1F300..=0x1FAFF).contains(&cp) // Emoji
    };

    for (raw_p, _) in items {
        let Some(s) = decode_gpt2_utf8(raw_p) else {
            continue;
        };
        if s.is_empty() || existing.contains(&s) {
            continue;
        }
        let mut it = s.chars();
        let Some(c0) = it.next() else {
            continue;
        };
        if it.next().is_none() {
            if singles.len() < max_single_chars
                && is_cjk_or_hangul_or_sym(c0)
                && single_seen.insert(c0)
            {
                singles.push(c0);
            }
        } else if ko_words.len() < ko_cap || zh_words.len() < max_cjk_words {
            let has_sp = s.starts_with(' ');
            let trimmed = s.strip_prefix(' ').unwrap_or(&s);
            let mut clen = 0usize;
            let mut all_ko = !trimmed.is_empty();
            let mut all_zh = !has_sp;
            for c in trimmed.chars() {
                clen += 1;
                let cp = c as u32;
                if all_ko && !ctok::is_hangul_cp(cp) {
                    all_ko = false;
                }
                if all_zh && !((0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp)) {
                    all_zh = false;
                }
            }
            if all_ko
                && (clen >= 2 || has_sp)
                && ko_words.len() < ko_cap
                && word_seen.insert(s.clone())
            {
                ko_words.push(s);
            } else if all_zh
                && (2..=4).contains(&clen)
                && zh_words.len() < max_cjk_words
                && word_seen.insert(s.clone())
            {
                zh_words.push(s);
            }
        }
        if singles.len() >= max_single_chars
            && ko_words.len() >= ko_cap
            && zh_words.len() >= max_cjk_words
        {
            break;
        }
    }
    // Prioritize up to `ko_cap` high-frequency Korean morphemes/space-words, then Chinese
    let zh_take = max_cjk_words.saturating_sub(ko_words.len());
    ko_words.extend(zh_words.into_iter().take(zh_take));
    Ok((singles, ko_words))
}

/// Harvests ASCII English words (and code identifiers) from the vocabulary of a reference BPE
/// `tokenizer.json` (e.g. Qwen). Despite the historical name, nothing here is derived from the OED.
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

    let mut space_words = Vec::with_capacity(target_count);
    let mut bare_words = Vec::with_capacity(target_count / 2);
    let mut seen = HashSet::with_capacity(target_count * 2);

    // Guarantee all 52 `" a".." z"` and `" A".." Z"` single-letter space-prefixed words first!
    for ch in ('a'..='z').chain('A'..='Z') {
        let s = format!(" {ch}");
        if seen.insert(s.clone()) {
            space_words.push(s);
        }
    }

    for (raw_p, _) in items {
        let s = decode_gpt2_piece(raw_p);
        if s.len() < 2 || s.len() > 20 || !s.bytes().all(|b| (32..127).contains(&b)) {
            continue;
        }
        if is_ascii_code_or_en_word(&s) && is_clean_ascii_piece(&s) && seen.insert(s.clone()) {
            if s.starts_with(' ') {
                space_words.push(s);
            } else {
                bare_words.push(s);
            }
            if space_words.len() + bare_words.len() >= target_count * 2 {
                break;
            }
        }
    }

    // Interleave at 75:25 (3 space-prefixed English words per 1 bare word / code identifier)
    let mut words = Vec::with_capacity(target_count);
    let (mut si, mut bi) = (0usize, 0usize);
    while words.len() < target_count && (si < space_words.len() || bi < bare_words.len()) {
        for _ in 0..3 {
            if si < space_words.len() && words.len() < target_count {
                words.push(std::mem::take(&mut space_words[si]));
                si += 1;
            }
        }
        if bi < bare_words.len() && words.len() < target_count {
            words.push(std::mem::take(&mut bare_words[bi]));
            bi += 1;
        }
    }
    Ok(words)
}

const EN_CONTRACTIONS: &[&str] = &[
    "I'm",
    "I've",
    "I'll",
    "I'd",
    " I'm",
    " I've",
    " I'll",
    " I'd",
    "don't",
    " don't",
    "didn't",
    " didn't",
    "doesn't",
    " doesn't",
    "can't",
    " can't",
    "won't",
    " won't",
    "wouldn't",
    " wouldn't",
    "couldn't",
    " couldn't",
    "shouldn't",
    " shouldn't",
    "isn't",
    " isn't",
    "aren't",
    " aren't",
    "wasn't",
    " wasn't",
    "weren't",
    " weren't",
    "haven't",
    " haven't",
    "hasn't",
    " hasn't",
    "hadn't",
    " hadn't",
    "it's",
    " it's",
    "It's",
    "that's",
    " that's",
    "That's",
    "there's",
    " there's",
    "There's",
    "what's",
    " what's",
    "What's",
    "who's",
    " who's",
    "he's",
    " he's",
    "He's",
    "she's",
    " she's",
    "She's",
    "you're",
    " you're",
    "You're",
    "we're",
    " we're",
    "We're",
    "they're",
    " they're",
    "They're",
    "you've",
    " you've",
    "we've",
    " we've",
    "they've",
    " they've",
    "you'll",
    " you'll",
    "we'll",
    " we'll",
    "they'll",
    " they'll",
    "he'll",
    " he'll",
    "she'll",
    " she'll",
    "you'd",
    " you'd",
    "we'd",
    " we'd",
    "they'd",
    " they'd",
    "he'd",
    " he'd",
    "she'd",
    " she'd",
    "let's",
    " let's",
    "Let's",
];

/// Harvests general English 2-word SuperTokens (`" of the"`, `" in the"`, ...) and trailing
/// sentence-punctuation words (`" it."`, `" time."`, `" that,"`, ...) from an English JSONL or
/// plain-text corpus (e.g. FineWeb-Edu), with zero external dependencies.
fn harvest_english_supertokens(
    en_path: Option<&Path>,
    max_lines: usize,
    max_bigrams: usize,
    max_puncts: usize,
) -> (Vec<String>, Vec<String>) {
    let Some(path) = en_path else {
        return (Vec::new(), Vec::new());
    };
    let Ok(f) = File::open(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut bigrams: HashMap<String, u32> = HashMap::new();
    let mut puncts: HashMap<String, u32> = HashMap::new();
    let reader = BufReader::with_capacity(1 << 20, f);
    let mut seen_lines = 0usize;
    for line_res in reader.lines() {
        let Ok(raw) = line_res else {
            break;
        };
        if raw.is_empty() {
            continue;
        }
        let text = if raw.as_bytes().first() == Some(&b'{') {
            match crate::json::extract_json_string_field(&raw, "\"text\"") {
                Some(t) => t,
                None => continue,
            }
        } else {
            raw
        };
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        let mut prev_space_word: Option<(usize, usize)> = None;
        while i < n {
            let starts_space = b[i] == b' ' && i + 1 < n && b[i + 1].is_ascii_alphabetic();
            if starts_space || b[i].is_ascii_alphabetic() {
                let start = i;
                if starts_space {
                    i += 1;
                }
                while i < n && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
                // Skip code identifiers containing '_'
                if i < n && b[i] == b'_' {
                    while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                        i += 1;
                    }
                    prev_space_word = None;
                    continue;
                }
                let word_end = i;
                if starts_space && (word_end - start) <= 14 {
                    if let Some((ps, pe)) = prev_space_word {
                        if (pe - ps) + (word_end - start) <= 18 {
                            let mut s = String::with_capacity((pe - ps) + (word_end - start));
                            s.push_str(&text[ps..pe]);
                            s.push_str(&text[start..word_end]);
                            *bigrams.entry(s).or_insert(0) += 1;
                        }
                    }
                    prev_space_word = Some((start, word_end));
                } else {
                    prev_space_word = None;
                }
                if i < n
                    && matches!(b[i], b'.' | b',' | b'?' | b'!')
                    && (i + 1 == n || matches!(b[i + 1], b' ' | b'\t' | b'\n' | b'\r'))
                    && starts_space
                    && (word_end - start) >= 2
                    && (word_end - start + 1) <= 18
                {
                    let mut s = String::with_capacity(word_end - start + 1);
                    s.push_str(&text[start..word_end]);
                    s.push(b[i] as char);
                    *puncts.entry(s).or_insert(0) += 1;
                    prev_space_word = None;
                    i += 1;
                }
            } else {
                prev_space_word = None;
                i += 1;
            }
        }
        seen_lines += 1;
        if seen_lines >= max_lines {
            break;
        }
    }
    let mut bi_vec: Vec<(String, u32)> = bigrams.into_iter().filter(|&(_, c)| c >= 5).collect();
    bi_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    bi_vec.truncate(max_bigrams);

    let mut pu_vec: Vec<(String, u32)> = puncts.into_iter().filter(|&(_, c)| c >= 5).collect();
    pu_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pu_vec.truncate(max_puncts);

    (
        bi_vec.into_iter().map(|(s, _)| s).collect(),
        pu_vec.into_iter().map(|(s, _)| s).collect(),
    )
}

/// Heuristic proxy for advanced (Kanken grade-1 level) vocabulary: 2-4 kanji Mozc dictionary
/// entries that contain a JIS level 2/3 kanji or are low-cost 4-kanji compounds. This is not an
/// official Kanken word list.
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
                .is_some_and(|s| s.starts_with("dictionary") && s.ends_with(".txt"))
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

fn harvest_top_jis2_from_corpus(wiki_jsonl: &Path, jis2: &[char], top_k: usize) -> Vec<char> {
    let jis2_set: HashSet<char> = jis2.iter().copied().collect();
    let Ok(f) = File::open(wiki_jsonl) else {
        return jis2.iter().take(top_k).copied().collect();
    };
    let mut counts: HashMap<char, u64> = HashMap::with_capacity(jis2.len());
    for (li, line_res) in BufReader::with_capacity(1 << 20, f).lines().enumerate() {
        if li >= 300_000 {
            break;
        }
        let Ok(raw) = line_res else {
            break;
        };
        let text = if raw.as_bytes().first() == Some(&b'{') {
            crate::json::extract_json_string_field(&raw, "\"ex\"")
                .or_else(|| crate::json::extract_json_string_field(&raw, "\"text\""))
                .unwrap_or(raw)
        } else {
            raw
        };
        for ch in text.chars() {
            if jis2_set.contains(&ch) {
                *counts.entry(ch).or_insert(0) += 1;
            }
        }
    }
    let mut scored: Vec<(char, u64)> = counts.into_iter().collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().take(top_k).map(|(c, _)| c).collect()
}

fn collect_base_chars(
    jis1: &[char],
    jis2: &[char],
    jis3: &[char],
    size: CtokSize,
    extra_jis2: &[char],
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
    for &c in jis1 {
        base_set.insert(c);
    }
    if size.include_all_jis2() {
        for &c in jis2 {
            base_set.insert(c);
        }
    } else {
        for &c in extra_jis2 {
            base_set.insert(c);
        }
    }
    if size.include_jis3() {
        for &c in jis3 {
            base_set.insert(c);
        }
    }
    if size.include_all_jis2() {
        for (&k, &v) in variant_pairs {
            base_set.insert(k);
            base_set.insert(v);
        }
    }
    base_set
}

type JaHarvestOut = (Vec<String>, HashMap<String, u64>, Vec<String>);

/// Harvest high-frequency Chinese multi-char & clause-punct (`，`, `。`, `《`, `》`, `、`) SuperTokens
/// from a public Chinese corpus (e.g. Chinese Wikipedia) by sliding 2..=5 char n-grams.
fn harvest_zh_supertokens(
    zh_jsonl: Option<&Path>,
    max_lines: usize,
    base_set: &HashSet<char>,
    existing: &HashSet<String>,
    max_add: usize,
) -> Result<Vec<String>, String> {
    let Some(path) = zh_jsonl else {
        return Ok(Vec::new());
    };
    let f = File::open(path)
        .map_err(|e| format!("failed to open --zh-jsonl {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut line = String::new();
    let mut freq: HashMap<String, u64> = HashMap::with_capacity(400_000);
    let mut seen = 0usize;
    let mut offs = [0usize; 33];
    while seen < max_lines {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read --zh-jsonl {}: {e}", path.display()))?;
        if nread == 0 {
            break;
        }
        let Some(text) = extract_jsonl_text_fast(&line) else {
            continue;
        };
        seen += 1;
        let mut pos = 0usize;
        let mut at_ls = true;
        while pos < text.len() {
            let (clen_b, next_ls) = ctok::pretokenize_v5_next(&text, pos, at_ls);
            let chunk = &text[pos..pos + clen_b];
            pos += clen_b;
            at_ls = next_ls;
            let mut clen = 0usize;
            let mut all_base = true;
            for (bpos, c) in chunk.char_indices() {
                if !base_set.contains(&c) || clen >= 32 {
                    all_base = false;
                    break;
                }
                offs[clen] = bpos;
                clen += 1;
            }
            if !all_base || clen < 2 {
                continue;
            }
            offs[clen] = chunk.len();
            for i in 0..clen {
                let max_n = (clen - i).min(5);
                for n in 2..=max_n {
                    let sub = &chunk[offs[i]..offs[i + n]];
                    if let Some(cnt) = freq.get_mut(sub) {
                        *cnt += 1;
                    } else {
                        freq.insert(sub.to_string(), 1);
                    }
                }
            }
        }
    }
    let mut cands: Vec<(u64, String)> = freq
        .into_iter()
        .filter(|(k, cnt)| *cnt >= 8 && !existing.contains(k) && is_clean_zh_piece(k))
        .map(|(k, cnt)| {
            let cc = k.chars().count() as u64;
            let gain = (cc.saturating_sub(1) as f64).powf(0.70);
            (((cnt as f64) * gain) as u64, k)
        })
        .collect();
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let out: Vec<String> = cands.into_iter().take(max_add).map(|(_, s)| s).collect();
    println!(
        "[ZH-SuperTok] Scanned {seen} ZH lines -> harvested {} Chinese SuperTokens",
        out.len()
    );
    Ok(out)
}

/// Fast single-pass JA chunk harvester for extending an existing `.ctok` model (e.g. `128k -> 256k`)
/// in seconds without re-running BPE. Scores candidate multi-char JA chunks by `freq * (clen - 1)`.
fn harvest_top_ja_chunks_fast(
    wiki_jsonl: &Path,
    wiki_lines: usize,
    extra_corpora: &[(&Path, usize)],
    base_set: &HashSet<char>,
    existing: &HashSet<String>,
    max_add: usize,
    max_pmi_texts: usize,
) -> Result<JaHarvestOut, String> {
    let t0 = Instant::now();
    let mut chunk_freq: HashMap<String, u64> = HashMap::with_capacity(1_500_000);
    let mut pmi_texts: Vec<String> = Vec::with_capacity(max_pmi_texts);
    let mut total_lines = 0usize;

    let mut scan_one = |path: &Path, limit: usize| -> Result<(), String> {
        let f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut reader = BufReader::with_capacity(1 << 20, f);
        let mut line = String::new();
        let mut seen = 0usize;
        while seen < limit {
            line.clear();
            if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let text = if let Some(t) = extract_jsonl_text_fast(&line) {
                t
            } else {
                continue;
            };
            seen += 1;
            total_lines += 1;
            if pmi_texts.len() < max_pmi_texts {
                pmi_texts.push(text.clone());
            }
            let mut pos = 0usize;
            let mut at_ls = true;
            while pos < text.len() {
                let (clen_b, next_ls) = ctok::pretokenize_v4_next(&text, pos, at_ls);
                let chunk = &text[pos..pos + clen_b];
                pos += clen_b;
                at_ls = next_ls;
                let first = chunk.chars().next().unwrap_or('\0');
                if !first.is_ascii() && crate::jis::is_v4_ja_script(first) {
                    let cc = chunk.chars().count();
                    if (2..=7).contains(&cc)
                        && is_clean_ja_piece(chunk)
                        && chunk.chars().all(|c| base_set.contains(&c))
                    {
                        *chunk_freq.entry(chunk.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        Ok(())
    };

    scan_one(wiki_jsonl, wiki_lines)?;
    for &(p, lim) in extra_corpora {
        scan_one(p, lim)?;
    }

    let mut cands: Vec<(u64, String)> = chunk_freq
        .iter()
        .filter(|(k, &cnt)| {
            let cc = k.chars().count();
            let min_cnt = match cc {
                2..=3 => 8,
                4 => 20,
                5 => 50,
                6..=7 => 100,
                _ => u64::MAX,
            };
            cnt >= min_cnt && !existing.contains(*k) && is_clean_ja_piece(k)
        })
        .map(|(k, &cnt)| {
            let cc = k.chars().count() as u64;
            let gain = (cc.saturating_sub(1) as f64).powf(0.70);
            (((cnt as f64) * gain) as u64, k.clone())
        })
        .collect();
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let added: Vec<String> = cands.into_iter().take(max_add).map(|(_, s)| s).collect();
    println!(
        "[JA-FastExt] Scanned {total_lines} lines -> {} unique JA chunks -> {} top SuperTokens in {:.2}s",
        chunk_freq.len(),
        added.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok((added, chunk_freq, pmi_texts))
}

/// Fast JSONL `"text"` / `"ex"` extractor (avoids full JSON DOM parse on millions of lines).
fn extract_jsonl_text_fast(line: &str) -> Option<String> {
    let v = JsonValue::parse(line).ok()?;
    v.get("text")
        .or_else(|| v.get("ex"))
        .and_then(JsonValue::as_str)
        .map(String::from)
}

/// Build a unified `CTOK` (`ver = 5`, Picky-SuperToken + Minimum-Token DP + `<UTF8_VEC>` + `KGLY`)
/// for `8k`, `16k`, `32k`, `64k`, `128k`, or `256k`.
pub fn build_ctok(size: CtokSize, cfg: &BuildConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let target_v = size.vocab_size();

    let (jis1, jis2, jis3) = enumerate_jis123();
    let variant_pairs = load_variant_pairs(cfg.mozc_single_kanji_dir.as_deref());
    let top_jis2 = if size.include_all_jis2() {
        Vec::new()
    } else {
        harvest_top_jis2_from_corpus(&cfg.wiki_jsonl, &jis2, 250)
    };
    let mut base_set = collect_base_chars(
        &jis1,
        &jis2,
        &jis3,
        size,
        &top_jis2,
        &variant_pairs,
        cfg.base_16k_json.as_deref(),
    );

    println!(
        "[CTOK {}] Target V={target_v} | base_chars={} (JIS1=100%, JIS2={}, JIS3={})",
        size.name(),
        base_set.len(),
        if size.include_all_jis2() {
            "100%".to_string()
        } else {
            format!("top-{}", top_jis2.len())
        },
        if size.include_jis3() {
            "100%"
        } else {
            "<UTF8_VEC>"
        }
    );

    let extra_corpora: Vec<(&Path, usize)> = cfg
        .extra_ja_jsonl
        .as_deref()
        .map(|p| vec![(p, cfg.extra_ja_lines)])
        .unwrap_or_default();

    let mut vocab_set: HashSet<String> = ["[PAD]", "[BOS]", "[REV_BOS]", "[EOS]", "<UTF8_VEC>"]
        .into_iter()
        .map(String::from)
        .collect();
    for &c in &base_set {
        vocab_set.insert(c.to_string());
    }
    for &op in CODE_OPS {
        if vocab_set.len() < target_v {
            vocab_set.insert(op.to_string());
        }
    }

    let (ja_super_tokens, ja_tok_freq, pmi_texts) = if let Some(base_p) = &cfg.base_ctok {
        let base_tok = ctok::CombuTok::load(base_p)?;
        for tid in 0..base_tok.vocab_size {
            let p = base_tok.piece_str(tid);
            if !p.is_empty() {
                vocab_set.insert(p.to_string());
                if p.chars().count() == 1 {
                    if let Some(c) = p.chars().next() {
                        base_set.insert(c);
                    }
                }
            }
        }
        println!(
            "[CTOK {}] Seeded {} pieces from base {}",
            size.name(),
            vocab_set.len(),
            base_p.display()
        );
        harvest_top_ja_chunks_fast(
            &cfg.wiki_jsonl,
            cfg.wiki_lines,
            &extra_corpora,
            &base_set,
            &vocab_set,
            55_000,
            120_000,
        )?
    } else {
        train_super_dp_ja_vocab(
            &cfg.wiki_jsonl,
            cfg.wiki_lines,
            &extra_corpora,
            &base_set,
            size.ja_bpe_merges(),
            size.ja_top_k_chunks(),
            120_000,
        )?
    };
    let ja_add_limit = if cfg.base_ctok.is_some() {
        vocab_set.len() + 35_000
    } else {
        target_v
    };
    let mut ja_overflow: Vec<String> = Vec::new();
    for tok in ja_super_tokens {
        if vocab_set.len() < ja_add_limit && vocab_set.len() < target_v {
            vocab_set.insert(tok);
        } else {
            ja_overflow.push(tok);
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
        size.kanken_budget_add() + 1_500,
    );
    let kanken_budget = target_v
        .saturating_sub(size.en_reserve())
        .min(ja_after_bpe + size.kanken_budget_add());
    for w in kanken_words {
        if vocab_set.len() >= kanken_budget {
            break;
        }
        if w.chars().all(|c| base_set.contains(&c)) {
            vocab_set.insert(w);
        }
    }

    let mut en_word_rank: HashMap<String, usize> = HashMap::new();
    // 1. High-value English contractions + corpus-learned 2-word SuperTokens & punct-words
    let (max_bi, max_pu) = size.en_supertoken_budgets(cfg.compact_profile);
    let (en_bigrams, en_puncts) =
        harvest_english_supertokens(cfg.en_jsonl.as_deref(), cfg.en_lines, max_bi, max_pu);
    let mut en_rank_cursor = 0usize;
    for &c in EN_CONTRACTIONS {
        if vocab_set.len() >= target_v {
            break;
        }
        if c.chars().all(|ch| base_set.contains(&ch)) && vocab_set.insert(c.to_string()) {
            en_word_rank.insert(c.to_string(), en_rank_cursor);
            en_rank_cursor += 1;
        }
    }
    for s in en_bigrams.into_iter().chain(en_puncts) {
        if vocab_set.len() >= target_v {
            break;
        }
        if s.chars().all(|ch| base_set.contains(&ch)) && vocab_set.insert(s.clone()) {
            en_word_rank.insert(s, en_rank_cursor);
            en_rank_cursor += 1;
        }
    }

    // 2. 75:25 space-prefixed / bare English words & code identifiers (incl. all 52 " a".." Z")
    if let Some(qwen_p) = &cfg.qwen_tok_json {
        let en_limit = if size == CtokSize::K256 {
            95_000
        } else {
            65_000
        };
        let en_words = harvest_english_oed_and_code(qwen_p, en_limit)?;
        for w in en_words {
            en_word_rank.entry(w.clone()).or_insert(en_rank_cursor);
            en_rank_cursor += 1;
            if vocab_set.len() >= target_v {
                break;
            }
            if w.chars().all(|c| base_set.contains(&c)) {
                vocab_set.insert(w);
            }
        }
    }
    // 3. For K256: dedicated Code resilience (StarCoder2 / Qwen) + CJK/Hangul/Unicode extension
    if size == CtokSize::K256 {
        let code_src = cfg
            .code_tok_json
            .as_deref()
            .or(cfg.qwen_tok_json.as_deref());
        if let Some(code_p) = code_src {
            let code_toks = harvest_code_tokens(code_p, 42_000)?;
            let code_cap = vocab_set.len() + 38_000;
            for w in code_toks {
                if vocab_set.len() >= target_v || vocab_set.len() >= code_cap {
                    break;
                }
                if w.chars().all(|c| base_set.contains(&c)) && vocab_set.insert(w.clone()) {
                    en_word_rank.entry(w).or_insert(en_rank_cursor);
                    en_rank_cursor += 1;
                }
            }
        }
        if let Some(qwen_p) = &cfg.qwen_tok_json {
            let qwen_code = harvest_code_tokens(qwen_p, 40_000)?;
            let qcode_cap = vocab_set.len() + 20_000;
            for w in qwen_code {
                if vocab_set.len() >= target_v || vocab_set.len() >= qcode_cap {
                    break;
                }
                if w.chars().all(|c| base_set.contains(&c)) && vocab_set.insert(w.clone()) {
                    en_word_rank.entry(w).or_insert(en_rank_cursor);
                    en_rank_cursor += 1;
                }
            }
            let (cjk_singles, cjk_words) =
                harvest_cjk_and_unicode_extension(qwen_p, &vocab_set, 12_000, 80_000)?;
            for ch in cjk_singles {
                if vocab_set.len() >= target_v {
                    break;
                }
                base_set.insert(ch);
                vocab_set.insert(ch.to_string());
            }
            // Inject corpus-mined Chinese multi-char & clause-punct SuperTokens BEFORE raw Qwen ZH tail
            let zh_super = harvest_zh_supertokens(
                cfg.zh_jsonl.as_deref(),
                cfg.zh_lines,
                &base_set,
                &vocab_set,
                12_000,
            )?;
            for w in zh_super {
                if vocab_set.len() >= target_v {
                    break;
                }
                vocab_set.insert(w);
            }
            for w in cjk_words {
                if vocab_set.len() >= target_v {
                    break;
                }
                if w.chars().all(|c| base_set.contains(&c)) {
                    vocab_set.insert(w);
                }
            }
        }
        for tok in ja_overflow {
            if vocab_set.len() >= target_v {
                break;
            }
            vocab_set.insert(tok);
        }
    }
    if vocab_set.len() < target_v {
        let all_jis: HashSet<char> = jis1_set.union(&jis2_set).copied().collect();
        let extra = harvest_kanken1_and_mozc_compounds(
            cfg.mozc_dict_dir.as_deref(),
            &all_jis,
            &jis3_set,
            &vocab_set,
            25_000,
        );
        for w in extra {
            if vocab_set.len() >= target_v {
                break;
            }
            if w.chars().all(|c| base_set.contains(&c)) {
                vocab_set.insert(w);
            }
        }
    }
    if vocab_set.len() != target_v {
        return Err(format!(
            "CTOK {} vocab size mismatch: {} != {target_v} (supply --qwen-tok / --mozc-dict)",
            size.name(),
            vocab_set.len()
        ));
    }

    // Balanced Bilingual Matryoshka Tiering
    let mut id_to_piece: Vec<String> = Vec::with_capacity(target_v);
    let mut vocab: HashMap<String, usize> = HashMap::with_capacity(target_v);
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
            single.is_some_and(|c| (c as u32) < 128 || (0x3000..=0x30FF).contains(&(c as u32)));
        if is_ess_single || code_ops_set.contains(tok.as_str()) {
            essential.push((-f, tok.clone()));
        } else if let Some(&r) = en_word_rank.get(tok) {
            en_pool.push((r, tok.clone()));
        } else if f > 0 {
            ja_freq_pool.push((-f, tok.clone()));
        } else if single.is_some_and(|c| jis1_set.contains(&c)) {
            jis1_pool.push(tok.clone());
        } else if single.is_some_and(|c| jis2_set.contains(&c)) {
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

    let tier0_en = size.tier0_en_quota().min(en_pool.len());
    let tier1_en = size
        .tier1_en_quota()
        .min(en_pool.len().saturating_sub(tier0_en));
    let t0_fixed = essential.len() + tier0_en;
    let ja_need_t0 = size
        .tier0_end()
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

    let ja_t1_end = (ja_need_t0 + (size.tier0_end() * 3 / 4)).min(ja_freq_pool.len());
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
    let flags = 3u32;
    let ctok_bytes = encode_ctok_v5_bytes(&vocab, &id_to_piece, flags)?;
    let stem = format!("ctok_{}", size.name());
    let out_ctok = cfg.out_dir.join(format!("{stem}.ctok"));
    let out_glyph = cfg.out_dir.join(format!("{stem}.glyph"));
    fs::write(&out_ctok, &ctok_bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_ctok.display()))?;

    let empty_merges: Vec<(String, String)> = Vec::new();
    build_unified_semantic_directional_basis(
        &vocab,
        &id_to_piece,
        &empty_merges,
        &base_set,
        &pmi_texts,
        &variant_pairs,
        &out_glyph,
    )?;

    println!(
        "[DONE CTOK {}] {} ({:.1} KB | DP V={} ghosts=0) in {:.1}s",
        size.name(),
        out_ctok.display(),
        ctok_bytes.len() as f64 / 1024.0,
        id_to_piece.len(),
        t0.elapsed().as_secs_f64()
    );
    if let Ok(loaded) = ctok::CombuTok::from_bytes(&ctok_bytes) {
        let rep = audit_ctok_vocab(&loaded);
        println!(
            "[AUDIT CTOK {}] gate={} | invalid_utf8={} multi_digit={} jp_punct={} unbal_br={} k+p={} ja_ge7={} en_punct={} ascii_gt20={} max_len={}",
            size.name(),
            if rep.passes_strict_gate() { "PASS" } else { "WARN" },
            rep.invalid_utf8_tokens,
            rep.multi_digit_tokens,
            rep.jp_punct_attached_tokens,
            rep.unbalanced_bracket_tokens,
            rep.kanji_kata_particle_tokens,
            rep.ja_overlong_ge7_tokens,
            rep.en_word_punct_tokens,
            rep.ascii_overlong_gt20_tokens,
            rep.max_char_len,
        );
    }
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
    use crate::bpe::{add_word_bpe_reachable, find_ghost_tokens};
    use crate::export::encode_ctok_v4_bytes;
    use ctok::{CombuTok, CtokDirBasis};

    #[test]
    fn test_size_lineup_parse() {
        assert_eq!(CtokSize::parse("8k").unwrap().vocab_size(), 8_192);
        assert_eq!(CtokSize::parse("16k").unwrap().vocab_size(), 16_384);
        assert_eq!(CtokSize::parse("32k").unwrap().vocab_size(), 32_768);
        assert_eq!(CtokSize::parse("64k").unwrap().vocab_size(), 65_536);
        assert_eq!(CtokSize::parse("128k").unwrap().vocab_size(), 131_072);
        assert!(CtokSize::parse("12k").is_err());
    }

    #[test]
    fn test_synthetic_v2_end_to_end_pipeline() {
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
            add_word_bpe_reachable(
                op,
                &base_set,
                &mut vocab_set,
                &mut merges_all,
                &mut merge_rank,
                4096,
                4000,
            );
        }
        for (a, b) in ja_merges {
            let ab = format!("{a}{b}");
            if !vocab_set.contains(&ab) {
                merge_rank.insert((a.clone(), b.clone()), merges_all.len());
                merges_all.push((a, b));
                vocab_set.insert(ab);
            }
        }
        add_word_bpe_reachable(
            " system",
            &base_set,
            &mut vocab_set,
            &mut merges_all,
            &mut merge_rank,
            4096,
            4000,
        );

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
        let pmi_texts: Vec<String> = (0..20)
            .flat_map(|_| corpus.iter().map(|s| s.to_string()))
            .collect();
        let vp = load_variant_pairs(None);
        build_unified_semantic_directional_basis(
            &vocab,
            &id2str,
            &merges_all,
            &base_set,
            &pmi_texts,
            &vp,
            &tmp,
        )
        .expect("build 4-subspace KGLY");
        let dir = CtokDirBasis::load(&tmp).expect("load KGLY");
        assert_eq!(dir.vocab_size, id2str.len());
        assert_eq!(dir.dim, 32);
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_harvest_zh_supertokens_errors_on_missing_file() {
        let base_set: HashSet<char> = HashSet::new();
        let existing: HashSet<String> = HashSet::new();
        let missing = Path::new("definitely_nonexistent_zh_wiki_corpus_file.jsonl");
        let res = harvest_zh_supertokens(Some(missing), 100, &base_set, &existing, 100);
        assert!(res.is_err(), "missing --zh-jsonl must return Err");
        let none_res = harvest_zh_supertokens(None, 100, &base_set, &existing, 100);
        assert!(none_res.expect("None zh_jsonl").is_empty());
    }
}
