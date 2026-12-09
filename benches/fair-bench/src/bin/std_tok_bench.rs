//! Standard academic & industry intrinsic tokenizer benchmark suite:
//!   1. OPUS-100 (en-ja) Cross-Lingual Parity: |T(JA)| / |T(EN)|
//!   2. Subword Fertility (SF) & Proportion of Continued Words (PCW) on EN prose
//!   3. Renyi Efficiency (alpha = 2.5, Zouhar et al. ACL 2023) & Vocab Utilization on held-out JA
//!   4. Standard Domain Compression (BpT & CpT): HumanEval (Python), GSM8K (Math), JA General (held-out)
//!   5. TokEval Structural Metrics: Digit Place-Value Consistency & UTF-8 Char Integrity (JIS1-3 + Ext-B + Emoji)
//!   6. TokSuite-style Perturbation Robustness (fullwidth/NFD/noise inflation ratio)

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use ctok::CombuTok;
use tokenizers::Tokenizer as HfTokenizer;

#[allow(clippy::large_enum_variant)]
enum Engine {
    Ctok(CombuTok),
    Hf(HfTokenizer),
}

impl Engine {
    fn vocab_size(&self) -> usize {
        match self {
            Engine::Ctok(t) => t.vocab_size,
            Engine::Hf(t) => t.get_vocab_size(true),
        }
    }

    fn encode_ids(&self, text: &str) -> Vec<u32> {
        match self {
            Engine::Ctok(t) => {
                if t.version >= 4 {
                    t.encode_v2(text).ids.into_iter().map(u32::from).collect()
                } else {
                    t.encode_vec(text).into_iter().map(|x| x as u32).collect()
                }
            }
            Engine::Hf(t) => t
                .encode_fast(text, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default(),
        }
    }
}

fn load_lines(path: &str) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
        .lines()
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn renyi_efficiency(counts: &HashMap<u32, u64>, total: u64, vocab_size: usize) -> (f64, f64, f64) {
    if total == 0 || vocab_size <= 1 {
        return (0.0, 0.0, 0.0);
    }
    let alpha = 2.5f64;
    let tot = total as f64;
    let sum_p_alpha: f64 = counts.values().map(|&c| (c as f64 / tot).powf(alpha)).sum();
    let h_renyi = (1.0 / (1.0 - alpha)) * sum_p_alpha.log2();
    let e_full = h_renyi / (vocab_size as f64).log2();
    let used = counts.len().max(2);
    let e_active = h_renyi / (used as f64).log2();
    let util_pct = 100.0 * (counts.len() as f64) / (vocab_size as f64);
    (e_full, e_active, util_pct)
}

fn decompose_dakuten_nfd(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 32);
    for c in s.chars() {
        let rep: Option<(char, char)> = match c {
            'が' => Some(('か', '\u{3099}')),
            'ぎ' => Some(('き', '\u{3099}')),
            'ぐ' => Some(('く', '\u{3099}')),
            'げ' => Some(('け', '\u{3099}')),
            'ご' => Some(('こ', '\u{3099}')),
            'ざ' => Some(('さ', '\u{3099}')),
            'じ' => Some(('し', '\u{3099}')),
            'ず' => Some(('す', '\u{3099}')),
            'ぜ' => Some(('せ', '\u{3099}')),
            'ぞ' => Some(('そ', '\u{3099}')),
            'だ' => Some(('た', '\u{3099}')),
            'ぢ' => Some(('ち', '\u{3099}')),
            'づ' => Some(('つ', '\u{3099}')),
            'で' => Some(('て', '\u{3099}')),
            'ど' => Some(('と', '\u{3099}')),
            'ば' => Some(('は', '\u{3099}')),
            'び' => Some(('ひ', '\u{3099}')),
            'ぶ' => Some(('ふ', '\u{3099}')),
            'べ' => Some(('へ', '\u{3099}')),
            'ぼ' => Some(('ほ', '\u{3099}')),
            'ぱ' => Some(('は', '\u{309A}')),
            'ぴ' => Some(('ひ', '\u{309A}')),
            'ぷ' => Some(('ふ', '\u{309A}')),
            'ぺ' => Some(('へ', '\u{309A}')),
            'ぽ' => Some(('ほ', '\u{309A}')),
            _ => None,
        };
        if let Some((base, mark)) = rep {
            out.push(base);
            out.push(mark);
        } else {
            out.push(c);
        }
    }
    out
}

fn to_fullwidth_ascii_digits(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '0'..='9' => char::from_u32(c as u32 - '0' as u32 + 0xFF10).unwrap(),
            'A'..='Z' => char::from_u32(c as u32 - 'A' as u32 + 0xFF21).unwrap(),
            'a'..='z' => char::from_u32(c as u32 - 'a' as u32 + 0xFF41).unwrap(),
            _ => c,
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ctok_specs: Vec<(String, PathBuf)> = Vec::new();
    let mut hf_specs: Vec<(String, PathBuf)> = Vec::new();
    let mut opus_en = String::new();
    let mut opus_ja = String::new();
    let mut gsm8k_path = String::new();
    let mut humaneval_path = String::new();
    let mut ja_heldout_path = String::new();
    let mut en_prose_path = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ctok" => {
                i += 1;
                let (n, p) = args[i].split_once('=').expect("--ctok name=path");
                ctok_specs.push((n.to_string(), PathBuf::from(p)));
            }
            "--hf" => {
                i += 1;
                let (n, p) = args[i].split_once('=').expect("--hf name=path");
                hf_specs.push((n.to_string(), PathBuf::from(p)));
            }
            "--opus-en" => {
                i += 1;
                opus_en = args[i].clone();
            }
            "--opus-ja" => {
                i += 1;
                opus_ja = args[i].clone();
            }
            "--gsm8k" => {
                i += 1;
                gsm8k_path = args[i].clone();
            }
            "--humaneval" => {
                i += 1;
                humaneval_path = args[i].clone();
            }
            "--ja-heldout" => {
                i += 1;
                ja_heldout_path = args[i].clone();
            }
            "--en-prose" => {
                i += 1;
                en_prose_path = args[i].clone();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let opus_en_lines = load_lines(&opus_en);
    let opus_ja_lines = load_lines(&opus_ja);
    let gsm8k_lines = load_lines(&gsm8k_path);
    let humaneval_text = fs::read_to_string(&humaneval_path).expect("read humaneval");
    let humaneval_lines: Vec<&str> = humaneval_text.lines().filter(|s| !s.is_empty()).collect();
    let ja_heldout_lines = load_lines(&ja_heldout_path);
    let en_prose_lines = load_lines(&en_prose_path);

    // Pre-build TokEval digit test numbers (1..=8 digits + decimals)
    let mut digit_tests: Vec<(String, usize)> = Vec::new();
    for d in 0..10 {
        digit_tests.push((format!("{d}"), 1));
    }
    for &n in &[
        12, 42, 99, 100, 256, 384, 512, 768, 999, 1024, 1984, 2025, 2026, 4096, 8192, 16384, 32768,
        65536, 100000, 123456, 987654, 1048576, 12345678, 87654321,
    ] {
        let s = n.to_string();
        let expected_digits = s.len();
        digit_tests.push((s, expected_digits));
    }
    // Pre-build UTF-8 integrity test chars (JIS1/2/3 kanji + Ext-B + Emoji)
    let integrity_chars: Vec<char> = concat!(
        "日本語東京大学経済産業省国際連合環境問題技術革新人工知能研究開発",
        "曖昧鬱憂鬱薔薇檸檬醤油躊躇挨拶綺麗齟齬拉麺痙攣嚥下",
        "﨑髙齋邊邉廣澤濱國學龍龜櫻鐵鹽鷗剝塡頰",
        "𠮷𩸽𠮟𡈽𣘺𥝱𦥑𧚄𨐌𩙿",
        "🦀🚀🎉🔥✨💡🧠⚡🌐🇯🇵"
    )
    .chars()
    .collect();

    // Perturbation test: first 500 lines of ja_heldout
    let pert_clean: Vec<&str> = ja_heldout_lines
        .iter()
        .take(500)
        .map(|s| s.as_str())
        .collect();
    let pert_nfd: Vec<String> = pert_clean
        .iter()
        .map(|s| decompose_dakuten_nfd(s))
        .collect();
    let pert_fw: Vec<String> = pert_clean
        .iter()
        .map(|s| to_fullwidth_ascii_digits(s))
        .collect();

    // English words for PCW (first 20,000 whitespace words of Pride & Prejudice)
    let en_words: Vec<String> = en_prose_lines
        .iter()
        .flat_map(|l| l.split_whitespace())
        .take(20_000)
        .map(|w| format!(" {w}"))
        .collect();

    let mut engines: Vec<(String, Engine)> = Vec::new();
    for (n, p) in ctok_specs {
        engines.push((n, Engine::Ctok(CombuTok::load(&p).expect("load ctok"))));
    }
    for (n, p) in hf_specs {
        engines.push((n, Engine::Hf(HfTokenizer::from_file(&p).expect("load hf"))));
    }

    println!("=== TABLE A: CROSS-LINGUAL PARITY (OPUS-100 en-ja) & EN FERTILITY / PCW ===");
    println!("| Tokenizer | Vocab | OPUS Parity (JA/EN) | OPUS JA CpT | OPUS EN CpT | EN Fertility (SF) | EN Continued Words (PCW%) |");
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let mut table_b = Vec::new();
    let mut table_c = Vec::new();

    for (name, eng) in &engines {
        let v = eng.vocab_size();

        // 1. OPUS-100 Parity
        let (mut ja_toks, mut ja_chars, mut en_toks, mut en_chars) =
            (0usize, 0usize, 0usize, 0usize);
        for (je, ee) in opus_ja_lines.iter().zip(opus_en_lines.iter()) {
            ja_toks += eng.encode_ids(je).len();
            ja_chars += je.chars().count();
            en_toks += eng.encode_ids(ee).len();
            en_chars += ee.chars().count();
        }
        let parity = ja_toks as f64 / en_toks.max(1) as f64;
        let opus_ja_cpt = ja_chars as f64 / ja_toks.max(1) as f64;
        let opus_en_cpt = en_chars as f64 / en_toks.max(1) as f64;

        // 2. EN Fertility (SF) & PCW
        let (mut en_p_toks, mut en_p_words) = (0usize, 0usize);
        for l in &en_prose_lines {
            en_p_toks += eng.encode_ids(l).len();
            en_p_words += l.split_whitespace().count();
        }
        let sf = en_p_toks as f64 / en_p_words.max(1) as f64;
        // PCW in mid-line context (avoids line-start indentation rule on leading space)
        let prefix_len = eng.encode_ids("a").len();
        let mut continued = 0usize;
        for w in &en_words {
            let probe = format!("a{w}");
            if eng.encode_ids(&probe).len().saturating_sub(prefix_len) >= 2 {
                continued += 1;
            }
        }
        let pcw = 100.0 * continued as f64 / en_words.len().max(1) as f64;

        println!(
            "| {name} | {v} | {parity:.3} | {opus_ja_cpt:.3} | {opus_en_cpt:.3} | {sf:.3} | {pcw:.1}% |"
        );

        // 3. Renyi Efficiency (alpha=2.5) + Vocab Utilization on JA General held-out (20k)
        let mut counts: HashMap<u32, u64> = HashMap::new();
        let (mut ja_h_toks, mut ja_h_bytes) = (0u64, 0usize);
        for l in &ja_heldout_lines {
            let ids = eng.encode_ids(l);
            ja_h_toks += ids.len() as u64;
            ja_h_bytes += l.len();
            for id in ids {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        let (renyi_full, renyi_active, util_pct) = renyi_efficiency(&counts, ja_h_toks, v);
        let ja_h_bpt = ja_h_bytes as f64 / ja_h_toks.max(1) as f64;

        // 4. HumanEval (Python) & GSM8K (Math)
        let (mut he_toks, mut he_bytes, mut he_chars) = (0usize, 0usize, 0usize);
        for l in &humaneval_lines {
            he_toks += eng.encode_ids(l).len();
            he_bytes += l.len();
            he_chars += l.chars().count();
        }
        let he_bpt = he_bytes as f64 / he_toks.max(1) as f64;
        let he_cpt = he_chars as f64 / he_toks.max(1) as f64;

        let (mut gsm_toks, mut gsm_bytes, mut gsm_chars) = (0usize, 0usize, 0usize);
        for l in &gsm8k_lines {
            gsm_toks += eng.encode_ids(l).len();
            gsm_bytes += l.len();
            gsm_chars += l.chars().count();
        }
        let gsm_bpt = gsm_bytes as f64 / gsm_toks.max(1) as f64;
        let gsm_cpt = gsm_chars as f64 / gsm_toks.max(1) as f64;

        table_b.push(format!(
            "| {name} | {v} | {renyi_full:.4} | {renyi_active:.4} | {util_pct:.1}% | {ja_h_bpt:.2} | {he_cpt:.3} ({he_bpt:.2}) | {gsm_cpt:.3} ({gsm_bpt:.2}) |"
        ));

        // 5. TokEval Structural: Digit Consistency & UTF-8 Char Integrity
        let mut digit_exact = 0usize;
        for (s, exp_len) in &digit_tests {
            if eng.encode_ids(s).len() == *exp_len {
                digit_exact += 1;
            }
        }
        let digit_pct = 100.0 * digit_exact as f64 / digit_tests.len() as f64;

        let mut char_intact = 0usize;
        let mut char_buf = [0u8; 4];
        for &c in &integrity_chars {
            let s = c.encode_utf8(&mut char_buf);
            if eng.encode_ids(s).len() == 1 {
                char_intact += 1;
            }
        }
        let integrity_pct = 100.0 * char_intact as f64 / integrity_chars.len() as f64;

        // 6. TokSuite Perturbation Inflation (NFD & Fullwidth)
        let mut clean_toks = 0usize;
        let mut nfd_toks = 0usize;
        let mut fw_toks = 0usize;
        for idx in 0..pert_clean.len() {
            clean_toks += eng.encode_ids(pert_clean[idx]).len();
            nfd_toks += eng.encode_ids(&pert_nfd[idx]).len();
            fw_toks += eng.encode_ids(&pert_fw[idx]).len();
        }
        let nfd_ratio = nfd_toks as f64 / clean_toks.max(1) as f64;
        let fw_ratio = fw_toks as f64 / clean_toks.max(1) as f64;

        table_c.push(format!(
            "| {name} | {v} | {digit_pct:.1}% | {integrity_pct:.1}% | {nfd_ratio:.3}x | {fw_ratio:.3}x |"
        ));
    }

    println!("\n=== TABLE B: RENYI EFFICIENCY (ACL 2023) & HUMANEVAL / GSM8K COMPRESSION ===");
    println!("| Tokenizer | Vocab | Renyi E2.5 (full) | Renyi E2.5 (active) | Vocab Util (20k JA) | JA Held-out BpT | HumanEval Py CpT (BpT) | GSM8K Math CpT (BpT) |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in table_b {
        println!("{r}");
    }

    println!("\n=== TABLE C: TOKEVAL STRUCTURAL & TOKSUITE PERTURBATION ROBUSTNESS ===");
    println!("| Tokenizer | Vocab | 1-Digit/Tok Consistency | UTF-8 1-Tok Integrity (JIS1-4+Emoji) | NFD Dakuten Inflation | Fullwidth Inflation |");
    println!("|---|---:|---:|---:|---:|---:|");
    for r in table_c {
        println!("{r}");
    }
}
