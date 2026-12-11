//! Zero-dependency (`std`-only) vocabulary quality, morphological alignment, and
//! over-specialization filters & auditor for `ctok-train`.
//!
//! Enforces:
//! 1. Zero invalid UTF-8 tokens.
//! 2. Zero multi-digit ASCII tokens (all 2..=7-digit runs use `ver = 5` SWAR R2L-BitPack).
//! 3. Zero punctuation/bracket attachment or unbalanced brackets in multi-char tokens.
//! 4. Japanese morphological boundary protection (blocks noun+particle over-merges and
//!    particle-leading cross-morpheme bridges while preserving kanji+okurigana stems).
//! 5. Anti-over-specialization length caps across JA / EN / Code / ZH pieces.

use ctok::CombuTok;

use crate::jis::is_cjk_kanji;

/// Japanese / CJK punctuation and bracket characters that must NEVER attach to multi-char words.
#[inline]
pub fn is_cjk_punct_or_bracket(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
            | '！'
            | '？'
            | '・'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '【'
            | '】'
            | '《'
            | '》'
            | '〈'
            | '〉'
            | '〔'
            | '〕'
            | '：'
            | '；'
            | '，'
            | '．'
            | '…'
            | '―'
            | '〜'
            | '～'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '※'
    )
}

#[inline]
pub fn is_hiragana(c: char) -> bool {
    (0x3041..=0x3096).contains(&(c as u32)) || matches!(c, 'ゝ' | 'ゞ')
}

#[inline]
pub fn is_katakana(c: char) -> bool {
    let cp = c as u32;
    (0x30A1..=0x30FA).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
        || matches!(c, 'ー' | 'ヵ' | 'ヶ' | 'ヽ' | 'ヾ')
}

#[inline]
pub fn is_ja_content_char(c: char) -> bool {
    is_cjk_kanji(c) || is_hiragana(c) || is_katakana(c) || matches!(c, '々' | '〆')
}

/// High-frequency single-char Japanese case/topic particles that cause Noun+Particle over-merges.
#[inline]
fn is_ja_case_particle(c: char) -> bool {
    matches!(
        c,
        'の' | 'は' | 'が' | 'を' | 'に' | 'で' | 'と' | 'も' | 'へ' | 'や'
    )
}

/// 2-char Japanese compound particles / postpositions that must not glue onto nouns/stems.
fn ends_with_ja_2char_particle(s: &str) -> bool {
    const P2: &[&str] = &[
        "から", "まで", "より", "には", "では", "とは", "への", "での", "との", "にも", "でも",
        "とも", "だけ", "ほど", "など", "しか", "こそ", "さえ", "なら", "のみ", "ずつ", "って",
        "ので", "のに", "ため",
    ];
    P2.iter().any(|&p| s.ends_with(p))
}

/// Returns `true` if `s` contains 2+ consecutive ASCII digits (or `' '` + ASCII digit),
/// which would conflict with `ver = 5` SWAR R2L-BitPack digit encoding.
pub fn has_disallowed_digit_pattern(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 2 {
        return false;
    }
    if b[0] == b' ' && b[1].is_ascii_digit() {
        return true;
    }
    let mut run = 0usize;
    for &ch in b {
        if ch.is_ascii_digit() {
            run += 1;
            if run >= 2 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Returns `true` if `s` starts with Japanese geminate/moraic verb conjugation tail
/// (`んだ`, `んで`, `んでいる`, `んでいます`, `んでいた`, etc.).
#[inline]
fn is_n_conjugation_tail(chars: &[char]) -> bool {
    chars.len() >= 2 && chars[0] == 'ん' && matches!(chars[1], 'だ' | 'で')
}

/// Returns `true` if `s` is a clean sentence-final predicate/auxiliary ending with `。`
/// (2..=7 chars: pure hiragana like `ます。`, `した。`, `っています。`, `んでいます。`, `られています。`,
/// or 1-kanji verb+okurigana like `思います。`, `立っています。`, `走っています。`),
/// or a clean pure-hiragana functional clause connector ending with `、`
/// (2..=4 chars, e.g. `は、`, `が、`, `に、`, `で、`, `て、`, `また、`, `ので、`).
/// Zero over-specialization, zero unbalanced brackets, zero noun+particle over-merge.
/// Stack-only char unpacker (zero heap allocations for hot-loop n-gram mining).
#[inline(always)]
fn collect_chars_stack<const N: usize>(s: &str, out: &mut [char; N]) -> Option<usize> {
    let mut n = 0usize;
    for c in s.chars() {
        if n >= N {
            return None;
        }
        out[n] = c;
        n += 1;
    }
    Some(n)
}

#[inline]
pub fn is_clean_ja_clause_punct(s: &str) -> bool {
    let mut buf = ['\0'; 8];
    let Some(n) = collect_chars_stack(s, &mut buf) else {
        return false;
    };
    let chars = &buf[..n];
    if n < 2 {
        return false;
    }
    let last = chars[n - 1];
    if last == '。' {
        if n > 7
            || matches!(chars[0], 'ー' | '々' | 'ゝ' | 'ゞ')
            || (chars[0] == 'ん' && !is_n_conjugation_tail(&chars[..n - 1]))
        {
            return false;
        }
        let stem = &chars[..n - 1];
        if stem.iter().all(|&c| is_hiragana(c)) {
            return true;
        }
        if stem.len() >= 3
            && is_cjk_kanji(stem[0])
            && stem[1..].iter().all(|&c| is_hiragana(c))
            && !is_ja_case_particle(stem[stem.len() - 1])
        {
            return true;
        }
        return false;
    }
    if last == '、' {
        if n > 4
            || matches!(chars[0], 'ー' | '々' | 'ゝ' | 'ゞ')
            || (chars[0] == 'ん' && !is_n_conjugation_tail(&chars[..n - 1]))
        {
            return false;
        }
        return chars[..n - 1].iter().all(|&c| is_hiragana(c));
    }
    false
}

/// Returns `true` if `s` is a clean, morphologically well-behaved, non-over-specialized
/// Japanese multi-character piece suitable for the vocabulary.
pub fn is_clean_ja_piece(s: &str) -> bool {
    let mut buf = ['\0'; 11];
    let Some(n) = collect_chars_stack(s, &mut buf) else {
        return false;
    };
    let chars = &buf[..n];
    if n < 2 {
        return true;
    }
    // 0. Allow clean pure-hiragana predicate+`。` (<=7ch) and functional+`、` (<=4ch)
    if matches!(chars[n - 1], '。' | '、') {
        return is_clean_ja_clause_punct(s);
    }
    // 1. Strictly reject any other punctuation, brackets, whitespace, or non-JA chars in JA pieces
    if chars
        .iter()
        .any(|&c| is_cjk_punct_or_bracket(c) || c.is_ascii() || !is_ja_content_char(c))
    {
        return false;
    }
    // 2. Reject leading iteration/prolonged marks or non-conjugation moraic nasal `ん`/`ン`
    //    (allow `っ` for `った`/`っている` and `んだ`/`んで...` verb conjugation tails)
    if matches!(
        chars[0],
        'ー' | '々' | 'ゝ' | 'ゞ' | 'ヽ' | 'ヾ' | 'ッ' | 'ン'
    ) || (chars[0] == 'ん' && !is_n_conjugation_tail(chars))
    {
        return false;
    }

    let mut has_kanji = false;
    let mut has_hira = false;
    let mut has_kata = false;
    for &c in chars {
        if is_cjk_kanji(c) || matches!(c, '々' | '〆') {
            has_kanji = true;
        } else if is_hiragana(c) {
            has_hira = true;
        } else if is_katakana(c) {
            has_kata = true;
        }
    }

    // 3. Script-specific anti-over-specialization length caps & boundary rules
    if has_kanji && !has_hira && !has_kata {
        // Pure kanji compound: allow 2..=6 chars (standard compounds, 4-char idioms,
        // and high-frequency 5-6 char terms like `国際連合`, `代表取締役社長`)
        return n <= 6;
    }
    if has_kata && !has_kanji && !has_hira {
        // Pure katakana loanword: allow 2..=10 chars (`インターネット`, `プログラミング`,
        // `アプリケーション`, `データベース`, `スマートフォン`, etc.)
        return n <= 10;
    }
    if has_hira && !has_kanji && !has_kata {
        // Pure hiragana functional morpheme/auxiliary: allow 2..=6 chars (`ありがとう`,
        // `ございます`, `いたします`, `しています`, `されている`, `ております`, `ていました`),
        // and block obvious formal-noun + particle over-merges (`ことが`, `ことは`, `ものは`, ...)
        if n > 6 {
            return false;
        }
        const BLOCKED_HIRA: &[&str] = &[
            "ことが",
            "ことを",
            "ことは",
            "ことに",
            "ことで",
            "ことの",
            "ことも",
            "ものが",
            "ものを",
            "ものは",
            "ものに",
            "もので",
            "ものの",
            "ものも",
            "ための",
            "ために",
            "ためは",
            "ためが",
            "ようが",
            "ようを",
            "ようは",
            "ように",
            "ようで",
            "ときが",
            "ときは",
            "ときに",
            "ときの",
            "ところ",
            "ことがで",
            "ことがあ",
            "ことにな",
            "こととし",
            "ものがた",
        ];
        if BLOCKED_HIRA.contains(&s) {
            return false;
        }
        // Block pure-hiragana pieces ending in particle after a 2-3 char stem unless it is a
        // standard functional multi-char postposition/conjunction.
        const ALLOWED_PARTICLE_END_HIRA: &[&str] = &[
            "ので",
            "のに",
            "には",
            "では",
            "とは",
            "への",
            "での",
            "との",
            "にも",
            "でも",
            "とも",
            "まで",
            "など",
            "ものの",
            "ように",
            "すでに",
            "さらに",
            "ともに",
            "とくに",
            "すぐに",
            "まさに",
            "おいて",
            "ついて",
            "よって",
            "として",
            "からの",
            "までの",
            "だけの",
            "などの",
            "ための",
            "ことの",
            "ものの",
        ];
        if n >= 3 && is_ja_case_particle(chars[n - 1]) && !ALLOWED_PARTICLE_END_HIRA.contains(&s) {
            return false;
        }
        return true;
    }

    // Mixed-script Japanese rules:
    // 4. Katakana + Hiragana is virtually always a morphological boundary (loanword + particle/suru)
    if has_kata && has_hira {
        return false;
    }
    // 5. Kanji + Katakana mixed: allow compact 2..=5 char terms (e.g., `プロ野球`, `電子メール`)
    if has_kanji && has_kata && !has_hira {
        return n <= 5;
    }

    // 6. Kanji + Hiragana (the critical Okurigana vs Noun+Particle trade-off):
    //    Allow up to 6 chars to cover full verb conjugations + auxiliaries (`立っています`,
    //    `置かれて`, `見られる`, `使われて`, `確認する`, `重要な`, `打ち合わせ`).
    if n > 6 {
        return false;
    }
    let first = chars[0];
    let last = chars[n - 1];

    // 6a. Block hiragana-leading bridges into kanji (`を実行`, `した会社`),
    //     except compact honorific prefixes `お`/`ご` + kanji stem (`ご案内`, `お願い`)
    //     and universal positional/relational `の` + 1-kanji phrases (`の上`, `の中`, `の前`, etc.,
    //     which are Particle+Noun — never Noun+Particle over-merges).
    if is_hiragana(first) {
        if matches!(first, 'お' | 'ご')
            && n <= 3
            && is_cjk_kanji(chars[1])
            && !is_ja_case_particle(last)
            && !ends_with_ja_2char_particle(s)
        {
            return true;
        }
        if first == 'の'
            && n == 2
            && matches!(
                chars[1],
                '上' | '中'
                    | '前'
                    | '後'
                    | '下'
                    | '間'
                    | '方'
                    | '時'
                    | '人'
                    | '子'
                    | '場'
                    | '横'
                    | '隣'
                    | '側'
                    | '内'
                    | '外'
                    | '先'
                    | '元'
                    | '奥'
                    | '端'
            )
        {
            return true;
        }
        return false;
    }

    // 6b. Block any kanji+hiragana ending in a single case/topic particle (`日本の`, `人は`, `動きが`)
    if is_ja_case_particle(last) {
        return false;
    }

    // 6c. Block any kanji+hiragana ending in a 2-char particle (`日本から`, `学校では`)
    if ends_with_ja_2char_particle(s) {
        return false;
    }

    // 6d. Count leading kanji run.
    //     - 1 leading kanji + 1..=3 hiragana: classic kun-yomi verb/adjective/adverb okurigana
    //       (`思う`, `行う`, `食べる`, `美しい`, `新しい`, `大きい`, `作る`, `見る`, `変わる`, `始まる`).
    //       Also allow 1-kanji + 1-hira + 1-kanji + 0..=1-hira compound verbs (`取り組む`, `受け取る`, `見直す`).
    //     - 2+ leading kanji + trailing hiragana: almost always Sino-Japanese noun + suru/na/da/particle
    //       (`確認し`, `重要な`, `使用さ`, `発生す`), which crosses a morphological boundary in Sudachi/UniDic.
    //       Allow only if it is a small set of genuine 2-kanji+okurigana words (e.g. `面白い`, `素晴ら`).
    let lead_kanji = chars
        .iter()
        .take_while(|&&c| is_cjk_kanji(c) || c == '々')
        .count();
    if lead_kanji >= 2 {
        // Allow genuine 2-kanji adjectives (`美味しい`, `素晴らしい`, `珍しい`, ...),
        // suru-verb conjugations (`確認する`, `確認した`, `確認して`, `使用され`, `発生する`),
        // and na-adjectives (`重要な`, `必要な`, `可能な`, `様々な`) — NONE of these are
        // Noun+Particle over-merges (suru is a verb; na is an auxiliary).
        if lead_kanji == 2 {
            let tail_byte = chars[0].len_utf8() + chars[1].len_utf8();
            let tail = &s[tail_byte..];
            if matches!(
                tail,
                "する"
                    | "した"
                    | "して"
                    | "し"
                    | "され"
                    | "される"
                    | "された"
                    | "されて"
                    | "でき"
                    | "できる"
                    | "できた"
                    | "な"
                    | "的な"
                    | "的に"
                    | "しい"
                    | "しく"
                    | "しさ"
                    | "い"
                    | "く"
                    | "さ"
            ) {
                return true;
            }
        }
        return matches!(
            s,
            "面白い"
                | "面白く"
                | "美味し"
                | "素晴ら"
                | "素晴らし"
                | "大人し"
                | "真面目"
                | "一生懸命"
        );
    }

    // For 1 leading kanji: ensure no internal particle-like bridge followed by kanji
    // (allow `[K][H..]` up to 5 chars and compound verbs `[K][H][K][H..]` up to 5 chars like
    //  `取り組む`, `受け取る`, `打ち合わせ`, `組み合わせ`, `問い合わせ`,
    //  reject `[K][particle][K...]`)
    if n >= 3 && is_ja_case_particle(chars[1]) && (is_cjk_kanji(chars[2]) || chars[2] == '々') {
        return false;
    }
    // Reject trailing bare kanji after 2+ hiragana (usually verb+noun bridge)
    if n >= 4
        && is_cjk_kanji(chars[n - 1])
        && is_hiragana(chars[n - 2])
        && is_hiragana(chars[n - 3])
    {
        return false;
    }

    true
}

/// Returns `true` if an ASCII identifier looks like an over-specialized multi-segment camelCase
/// framework symbol (e.g. `UIImagePickerController`, `didReceiveMemoryWarning`, `NotImplementedException`).
fn is_overspecialized_camel_case(s: &str) -> bool {
    let b = s.as_bytes();
    let start = usize::from(b.first() == Some(&b' '));
    let slice = &b[start..];
    if slice.len() < 14 {
        return false;
    }
    let mut transitions = 0usize;
    for w in slice.windows(2) {
        if w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase() {
            transitions += 1;
        }
    }
    let leading_upper = slice.first().is_some_and(u8::is_ascii_uppercase);
    transitions >= 3 || (leading_upper && transitions >= 2 && slice.len() >= 16)
}

/// Returns `true` if an ASCII / English / Code piece is clean and non-over-specialized.
pub fn is_clean_ascii_piece(s: &str) -> bool {
    let b = s.as_bytes();
    let n = b.len();
    if n < 2 {
        return true;
    }
    // 1. Block disallowed multi-digit or space+digit patterns (handled by SWAR R2L-BitPack)
    if has_disallowed_digit_pattern(s) {
        return false;
    }
    // 2. Keep pure indentation / newline runs (up to 16 spaces, 8 tabs, 4 newlines, or `\n` + spaces)
    if b.iter()
        .all(|&c| c == b' ' || c == b'\t' || c == b'\n' || c == b'\r')
    {
        return n <= 17;
    }
    // 3. Cap length at 20 bytes (allows standard English words like `internationalization`)
    //    while rejecting over-specialized multi-segment camelCase framework identifiers.
    if n > 20 || is_overspecialized_camel_case(s) {
        return false;
    }
    // 4. Reject leading indentation + code/word glue (`"    let mut "`, `"        assert!("`)
    if n >= 3 && b[0] == b' ' && b[1] == b' ' {
        return false;
    }
    if b[0] == b'\n' || b[0] == b'\t' {
        return false;
    }
    // 5. Reject English word + trailing sentence punctuation (`" it."`, `" However,"`, `" time,"`)
    if b.windows(2).any(|w| {
        w[0].is_ascii_alphabetic() && matches!(w[1], b'.' | b',' | b';' | b':' | b'!' | b'?')
    }) {
        return false;
    }
    // 6. Reject multi-word English phrases (`" of the"`, `" in the"`, `" let mut "`)
    let inner = if b[0] == b' ' { &b[1..] } else { b };
    if inner.contains(&b' ') {
        return false;
    }
    true
}

/// Returns `true` if a Chinese (`ZH`) multi-char piece is clean (no CJK punctuation attached, 2..=4 chars).
pub fn is_clean_zh_piece(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    if n < 2 {
        return true;
    }
    if n > 4 {
        return false;
    }
    chars.iter().all(|&c| is_cjk_kanji(c))
}

/// Returns `true` if `s` has unbalanced Japanese or ASCII brackets (for auditing).
pub fn has_unbalanced_brackets(s: &str) -> bool {
    if s.chars().count() < 2 {
        return false;
    }
    const PAIRS: &[(char, char)] = &[
        ('（', '）'),
        ('「', '」'),
        ('『', '』'),
        ('【', '】'),
        ('《', '》'),
        ('〈', '〉'),
    ];
    for &(open, close) in PAIRS {
        let mut depth = 0i32;
        for c in s.chars() {
            if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth < 0 {
                    return true;
                }
            }
        }
        if depth != 0 {
            return true;
        }
    }
    false
}

/// Summary report produced by [`audit_ctok_vocab`].
#[derive(Clone, Debug, Default)]
pub struct VocabAuditReport {
    pub vocab_size: usize,
    pub version: u32,
    pub invalid_utf8_tokens: usize,
    pub multi_digit_tokens: usize,
    pub jp_punct_attached_tokens: usize,
    pub unbalanced_bracket_tokens: usize,
    pub kanji_kata_particle_tokens: usize,
    pub ja_overlong_ge7_tokens: usize,
    pub en_multiword_tokens: usize,
    pub en_word_punct_tokens: usize,
    pub ascii_overlong_gt20_tokens: usize,
    pub max_char_len: usize,
    pub sample_violations: Vec<(String, &'static str)>,
}

impl VocabAuditReport {
    /// Returns `true` if all hard quality invariants pass.
    pub fn passes_strict_gate(&self) -> bool {
        self.invalid_utf8_tokens == 0
            && self.multi_digit_tokens == 0
            && self.jp_punct_attached_tokens == 0
            && self.unbalanced_bracket_tokens == 0
            && self.ja_overlong_ge7_tokens == 0
            && self.en_word_punct_tokens == 0
            && self.ascii_overlong_gt20_tokens == 0
    }
}

/// Audit a loaded [`CombuTok`] vocabulary against all non-speed/non-compression quality gates.
pub fn audit_ctok_vocab(tok: &CombuTok) -> VocabAuditReport {
    let mut r = VocabAuditReport {
        vocab_size: tok.vocab_size,
        version: tok.version,
        ..Default::default()
    };

    for tid in 0..tok.vocab_size {
        let raw = tok.piece_bytes(tid);
        let Ok(s) = std::str::from_utf8(raw) else {
            r.invalid_utf8_tokens += 1;
            continue;
        };
        if tid < 5
            && matches!(
                s,
                "[PAD]"
                    | "[BOS]"
                    | "[REV_BOS]"
                    | "[EOS]"
                    | "<UTF8_VEC>"
                    | "<pad>"
                    | "<bos>"
                    | "<rev_bos>"
                    | "<eos>"
            )
        {
            continue;
        }
        let clen = s.chars().count();
        if clen > r.max_char_len {
            r.max_char_len = clen;
        }
        if clen < 2 {
            continue;
        }

        if has_disallowed_digit_pattern(s) {
            r.multi_digit_tokens += 1;
            if r.sample_violations.len() < 20 {
                r.sample_violations.push((s.to_string(), "multi_digit"));
            }
        }
        let has_ja = s.chars().any(is_ja_content_char);
        let has_jp_punct = s.chars().any(is_cjk_punct_or_bracket);
        if has_ja && has_jp_punct && !is_clean_ja_clause_punct(s) {
            r.jp_punct_attached_tokens += 1;
            if r.sample_violations.len() < 20 {
                r.sample_violations
                    .push((s.to_string(), "jp_punct_attached"));
            }
        }
        if has_unbalanced_brackets(s) {
            r.unbalanced_bracket_tokens += 1;
            if r.sample_violations.len() < 20 {
                r.sample_violations
                    .push((s.to_string(), "unbalanced_bracket"));
            }
        }
        let chars: Vec<char> = s.chars().collect();
        if chars.iter().all(|&c| is_ja_content_char(c)) {
            let last = chars[chars.len() - 1];
            let has_kk_prefix = chars[..chars.len() - 1]
                .iter()
                .any(|&c| is_cjk_kanji(c) || is_katakana(c));
            if has_kk_prefix && is_ja_case_particle(last) {
                r.kanji_kata_particle_tokens += 1;
                if r.sample_violations.len() < 20 {
                    r.sample_violations
                        .push((s.to_string(), "kanji_kata_particle"));
                }
            }
            if clen >= 7 && !chars.iter().all(|&c| is_katakana(c)) {
                r.ja_overlong_ge7_tokens += 1;
                if r.sample_violations.len() < 20 {
                    r.sample_violations.push((s.to_string(), "ja_overlong"));
                }
            }
        }
        if s.is_ascii() {
            let b = s.as_bytes();
            let pure_ws = b
                .iter()
                .all(|&c| c == b' ' || c == b'\t' || c == b'\n' || c == b'\r');
            if !pure_ws {
                if s.len() > 20 || is_overspecialized_camel_case(s) {
                    r.ascii_overlong_gt20_tokens += 1;
                    if r.sample_violations.len() < 20 {
                        r.sample_violations.push((s.to_string(), "ascii_overlong"));
                    }
                }
                let inner = if b[0] == b' ' { &b[1..] } else { b };
                if inner.windows(3).any(|w| {
                    w[0].is_ascii_alphabetic() && w[1] == b' ' && w[2].is_ascii_alphabetic()
                }) {
                    r.en_multiword_tokens += 1;
                }
                if b.windows(2).any(|w| {
                    w[0].is_ascii_alphabetic()
                        && matches!(w[1], b'.' | b',' | b';' | b':' | b'!' | b'?')
                }) {
                    r.en_word_punct_tokens += 1;
                    if r.sample_violations.len() < 20 {
                        r.sample_violations.push((s.to_string(), "en_word_punct"));
                    }
                }
            }
        }
    }

    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_ja_piece_morphology_and_overspec() {
        // Allowed: kanji compounds, katakana, okurigana verbs/adjectives, functional hiragana
        assert!(is_clean_ja_piece("日本"));
        assert!(is_clean_ja_piece("人工知能"));
        assert!(is_clean_ja_piece("システム"));
        assert!(is_clean_ja_piece("コンピュータ"));
        assert!(is_clean_ja_piece("思う"));
        assert!(is_clean_ja_piece("思い"));
        assert!(is_clean_ja_piece("美しい"));
        assert!(is_clean_ja_piece("新しい"));
        assert!(is_clean_ja_piece("食べる"));
        assert!(is_clean_ja_piece("取り組む"));
        assert!(is_clean_ja_piece("お願い"));
        assert!(is_clean_ja_piece("ている"));
        assert!(is_clean_ja_piece("について"));
        assert!(is_clean_ja_piece("しました"));

        // Rejected: noun+particle over-merges
        assert!(!is_clean_ja_piece("日本の"));
        assert!(!is_clean_ja_piece("東京に"));
        assert!(!is_clean_ja_piece("会社は"));
        assert!(!is_clean_ja_piece("システムの"));
        assert!(!is_clean_ja_piece("データを"));
        assert!(!is_clean_ja_piece("人の"));
        assert!(!is_clean_ja_piece("日本から"));
        assert!(!is_clean_ja_piece("ことが"));

        // Rejected: particle-leading bridges & punctuation/over-specialized templates
        assert!(!is_clean_ja_piece("の日本"));
        assert!(!is_clean_ja_piece("を実行"));
        assert!(is_clean_ja_piece("である。"));
        assert!(is_clean_ja_piece("ています。"));
        assert!(is_clean_ja_piece("確認する"));
        assert!(is_clean_ja_piece("重要な"));
        assert!(!is_clean_ja_piece("日本。"));
        assert!(!is_clean_ja_piece("年（昭和"));
        assert!(!is_clean_ja_piece("アメリカ合衆国の元プロ野球選手。"));
        assert!(!is_clean_ja_piece("逆数が循環小数になる数で循環節が"));
    }

    #[test]
    fn test_clean_ascii_piece() {
        assert!(is_clean_ascii_piece(" the"));
        assert!(is_clean_ascii_piece("function"));
        assert!(is_clean_ascii_piece("    "));
        assert!(is_clean_ascii_piece("\n    "));
        assert!(is_clean_ascii_piece("=="));
        assert!(!is_clean_ascii_piece("00"));
        assert!(!is_clean_ascii_piece(" 0"));
        assert!(!is_clean_ascii_piece("123"));
        assert!(!is_clean_ascii_piece(" of the"));
        assert!(!is_clean_ascii_piece(" However,"));
        assert!(!is_clean_ascii_piece(" it."));
        assert!(!is_clean_ascii_piece("        assert!("));
        assert!(!is_clean_ascii_piece("NotImplementedException"));
    }

    #[test]
    fn test_bundled_models_pass_strict_quality_audit() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models = [
            "models/ctok_8k/ctok_8k.ctok",
            "models/ctok_16k/ctok_16k.ctok",
            "models/ctok_32k/ctok_32k.ctok",
            "models/ctok_64k/ctok_64k.ctok",
            "models/ctok_128k/ctok_128k.ctok",
            "models/ctok_256k/ctok_256k.ctok",
        ];
        for rel in models {
            let path = root.join(rel);
            let tok = CombuTok::load(&path)
                .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
            let rep = audit_ctok_vocab(&tok);
            assert!(
                rep.passes_strict_gate(),
                "{rel} failed strict quality gate: {rep:#?}"
            );
            assert_eq!(
                rep.kanji_kata_particle_tokens, 0,
                "{rel} has kanji/katakana+particle over-merged tokens"
            );
            assert_eq!(
                rep.en_multiword_tokens, 0,
                "{rel} has over-specialized multi-word EN tokens"
            );
        }
    }
}
