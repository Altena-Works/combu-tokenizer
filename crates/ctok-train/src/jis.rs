//! Embedded JIS Level 1-3 kanji tables, canonical variant pairs, Japanese script predicates,
//! and 20-dim Gojuon (五十音) phonetic vectors.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

const JIS1_RAW: &str = include_str!("../data/jis1.txt");
const JIS2_RAW: &str = include_str!("../data/jis2.txt");
const JIS3_RAW: &str = include_str!("../data/jis3.txt");
const VARIANTS_RAW: &str = include_str!("../data/variants.tsv");

/// Code operators, contractions, and indentation primitives prioritized in CTOK v1/v2 64K.
pub const CODE_OPS: &[&str] = &[
    "...",
    "..=",
    "==",
    "!=",
    "<=",
    ">=",
    "->",
    "=>",
    "::",
    "&&",
    "||",
    "+=",
    "-=",
    "*=",
    "/=",
    "//",
    "/*",
    "*/",
    "**",
    "<<",
    ">>",
    "??",
    "?.",
    "()",
    "[]",
    "{}",
    "();",
    ");",
    "),",
    ").",
    "){",
    "];",
    "],",
    "].",
    "};",
    "},",
    "\",",
    "\";",
    "\")",
    "\"]",
    "\"}",
    "\":",
    "(\"",
    ";\n",
    ",\n",
    "{\n",
    "}\n",
    ")\n",
    ":\n",
    " ==",
    " !=",
    " <=",
    " >=",
    " ->",
    " =>",
    " &&",
    " ||",
    " +=",
    " -=",
    " *=",
    " /=",
    " ::",
    " //",
    " /*",
    " ..",
    " ()",
    " []",
    " {}",
    " {",
    " }",
    " (",
    " )",
    " [",
    " ]",
    " =",
    " +",
    " -",
    " *",
    " /",
    " <",
    " >",
    " &",
    " |",
    " !",
    " ?",
    " :",
    " ;",
    " \"",
    " '",
    " #",
    " @",
    " $",
    "'s",
    "'t",
    "'m",
    "'d",
    "'re",
    "'ve",
    "'ll",
    "  ",
    "   ",
    "    ",
    "      ",
    "        ",
    "            ",
    "                ",
    ", ",
    ". ",
    ": ",
    "; ",
    ") ",
    "] ",
    "} ",
    "- ",
    " = ",
    " == ",
    " != ",
    " <= ",
    " >= ",
    " + ",
    " - ",
    " * ",
    " / ",
    " -> ",
    " => ",
    " += ",
    " -= ",
    " && ",
    " || ",
    "\n  ",
    "\n    ",
    "\n      ",
    "\n        ",
    "\n            ",
    "\n                ",
    "    return ",
    "    if ",
    "    for ",
    "    def ",
    "    >>> ",
    "    \"\"\"",
    "self.",
    " = <<",
    " #### ",
    " = $",
    " $<<",
    "    let ",
    "        let ",
    "            let ",
    "    let mut ",
    "        let mut ",
    "let mut ",
    " let mut ",
    "    }",
    "        }",
    "            }",
    "        if ",
    "            if ",
    "        for ",
    "        return ",
    "            return ",
    "        else ",
    "    else ",
    "    } else {",
    "        } else {",
    "    pub fn ",
    "    fn ",
    "pub fn ",
    "\", \"",
    "\", ",
    "\": ",
    ".len()",
    ".push(",
    ".iter()",
    ".unwrap()",
    ".clone()",
    ".to_string()",
    ".as_bytes()",
    "usize",
    "Option<",
    "Result<",
    "Vec<",
    "String",
    "    assert_eq!(",
    "    assert!(",
    "        assert!(",
    "    elif ",
    "        elif ",
    "    else:",
    "        else:",
    " in range(",
    "range(len(",
    "append(",
    "return True",
    "return False",
    "return None",
    " == None",
    " is None",
    " is not None",
    "\t\t",
    "\r\n",
    "\n\n",
    "\n\n\n",
];

/// Return exact embedded JIS X 0208 Level-1 (2,965), Level-2 (3,390), and JIS X 0213 Level-3 (1,260) kanji.
pub fn enumerate_jis123() -> (Vec<char>, Vec<char>, Vec<char>) {
    (
        JIS1_RAW.chars().collect(),
        JIS2_RAW.chars().collect(),
        JIS3_RAW.chars().collect(),
    )
}

/// Load canonical variant->shinjitai pairs, optionally merged with Mozc `single_kanji/variant_rule.txt`.
pub fn load_variant_pairs(mozc_single_kanji_dir: Option<&Path>) -> HashMap<char, char> {
    let mut pairs = HashMap::with_capacity(900);
    for line in VARIANTS_RAW.lines() {
        if let Some((a, b)) = line.split_once('\t') {
            let mut ca = a.chars();
            let mut cb = b.chars();
            if let (Some(k), None, Some(v), None) = (ca.next(), ca.next(), cb.next(), cb.next()) {
                pairs.insert(k, v);
            }
        }
    }
    if let Some(dir) = mozc_single_kanji_dir {
        let vr = dir.join("variant_rule.txt");
        if let Ok(raw) = fs::read_to_string(vr) {
            for line in raw.lines() {
                let ln = line.trim();
                if ln.is_empty() || ln.starts_with('#') {
                    continue;
                }
                let mut parts = ln.split('\t');
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    let mut ca = a.chars();
                    let mut cb = b.chars();
                    if let (Some(tgt), None, Some(orig), None) =
                        (ca.next(), ca.next(), cb.next(), cb.next())
                    {
                        pairs.entry(tgt).or_insert(orig);
                    }
                }
            }
        }
    }
    pairs
}

#[inline]
pub fn is_cjk_kanji(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
}

#[inline]
pub fn is_kanji(c: char) -> bool {
    is_cjk_kanji(c) || matches!(c, '々' | '〆' | 'ヵ' | 'ヶ')
}

#[inline]
pub fn is_hira(c: char) -> bool {
    let cp = c as u32;
    (0x3041..=0x3096).contains(&cp)
}

#[inline]
pub fn is_kata(c: char) -> bool {
    let cp = c as u32;
    (0x30A1..=0x30FA).contains(&cp) || c == 'ー'
}

#[inline]
pub fn is_v2_punct(c: char) -> bool {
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
            | ':'
            | ';'
            | '!'
            | '?'
    )
}

#[inline]
pub fn is_v3_ja_content(c: char) -> bool {
    (c as u32) >= 128 && !c.is_whitespace() && !('０'..='９').contains(&c) && !is_v2_punct(c)
}

#[inline]
pub fn is_v4_ja_script(c: char) -> bool {
    let cp = c as u32;
    (0x3041..=0x3096).contains(&cp)
        || (0x30A1..=0x30FA).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x323AF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
        || matches!(
            c,
            'ー' | '々' | '〆' | 'ヵ' | 'ヶ' | 'ヽ' | 'ヾ' | 'ゝ' | 'ゞ'
        )
}

/// Pure ASCII English word with optional single leading space (`^ ?[A-Za-z]{2,24}$`).
#[inline]
pub fn is_ascii_en_word(s: &str) -> bool {
    let b = s.as_bytes();
    let rest = if b.first() == Some(&b' ') { &b[1..] } else { b };
    (2..=24).contains(&rest.len()) && rest.iter().all(|&c| c.is_ascii_alphabetic())
}

/// ASCII English word or `_`-joined code identifier with optional single leading space
/// ASCII English word or code identifier (`^ [A-Za-z_]{1,23}$` or `^[A-Za-z_]{2,24}$`
/// containing at least one ASCII letter — notably allows `" a"`, `" I"`, `" x"`).
#[inline]
pub fn is_ascii_code_or_en_word(s: &str) -> bool {
    let b = s.as_bytes();
    let has_space = b.first() == Some(&b' ');
    let rest = if has_space { &b[1..] } else { b };
    let min_len = if has_space { 1 } else { 2 };
    (min_len..=24).contains(&rest.len())
        && rest.iter().all(|&c| c.is_ascii_alphabetic() || c == b'_')
        && rest.iter().any(|&c| c.is_ascii_alphabetic())
}

fn gojuon_info(ch: char) -> Option<(usize, usize, f32, f32, f32)> {
    Some(match ch {
        'あ' => (0, 0, 0.0, 0.0, 0.0),
        'い' => (0, 1, 0.0, 0.0, 0.0),
        'う' => (0, 2, 0.0, 0.0, 0.0),
        'え' => (0, 3, 0.0, 0.0, 0.0),
        'お' => (0, 4, 0.0, 0.0, 0.0),
        'か' => (1, 0, 0.0, 0.0, 0.0),
        'き' => (1, 1, 0.0, 0.0, 0.0),
        'く' => (1, 2, 0.0, 0.0, 0.0),
        'け' => (1, 3, 0.0, 0.0, 0.0),
        'こ' => (1, 4, 0.0, 0.0, 0.0),
        'さ' => (2, 0, 0.0, 0.0, 0.0),
        'し' => (2, 1, 0.0, 0.0, 0.0),
        'す' => (2, 2, 0.0, 0.0, 0.0),
        'せ' => (2, 3, 0.0, 0.0, 0.0),
        'そ' => (2, 4, 0.0, 0.0, 0.0),
        'た' => (3, 0, 0.0, 0.0, 0.0),
        'ち' => (3, 1, 0.0, 0.0, 0.0),
        'つ' => (3, 2, 0.0, 0.0, 0.0),
        'て' => (3, 3, 0.0, 0.0, 0.0),
        'と' => (3, 4, 0.0, 0.0, 0.0),
        'な' => (4, 0, 0.0, 0.0, 0.0),
        'に' => (4, 1, 0.0, 0.0, 0.0),
        'ぬ' => (4, 2, 0.0, 0.0, 0.0),
        'ね' => (4, 3, 0.0, 0.0, 0.0),
        'の' => (4, 4, 0.0, 0.0, 0.0),
        'は' => (5, 0, 0.0, 0.0, 0.0),
        'ひ' => (5, 1, 0.0, 0.0, 0.0),
        'ふ' => (5, 2, 0.0, 0.0, 0.0),
        'へ' => (5, 3, 0.0, 0.0, 0.0),
        'ほ' => (5, 4, 0.0, 0.0, 0.0),
        'ま' => (6, 0, 0.0, 0.0, 0.0),
        'み' => (6, 1, 0.0, 0.0, 0.0),
        'む' => (6, 2, 0.0, 0.0, 0.0),
        'め' => (6, 3, 0.0, 0.0, 0.0),
        'も' => (6, 4, 0.0, 0.0, 0.0),
        'ら' => (8, 0, 0.0, 0.0, 0.0),
        'り' => (8, 1, 0.0, 0.0, 0.0),
        'る' => (8, 2, 0.0, 0.0, 0.0),
        'れ' => (8, 3, 0.0, 0.0, 0.0),
        'ろ' => (8, 4, 0.0, 0.0, 0.0),
        'が' => (1, 0, 1.0, 0.0, 0.0),
        'ぎ' => (1, 1, 1.0, 0.0, 0.0),
        'ぐ' => (1, 2, 1.0, 0.0, 0.0),
        'げ' => (1, 3, 1.0, 0.0, 0.0),
        'ご' => (1, 4, 1.0, 0.0, 0.0),
        'ざ' => (2, 0, 1.0, 0.0, 0.0),
        'じ' => (2, 1, 1.0, 0.0, 0.0),
        'ず' => (2, 2, 1.0, 0.0, 0.0),
        'ぜ' => (2, 3, 1.0, 0.0, 0.0),
        'ぞ' => (2, 4, 1.0, 0.0, 0.0),
        'だ' => (3, 0, 1.0, 0.0, 0.0),
        'ぢ' => (3, 1, 1.0, 0.0, 0.0),
        'づ' => (3, 2, 1.0, 0.0, 0.0),
        'で' => (3, 3, 1.0, 0.0, 0.0),
        'ど' => (3, 4, 1.0, 0.0, 0.0),
        'ば' => (5, 0, 1.0, 0.0, 0.0),
        'び' => (5, 1, 1.0, 0.0, 0.0),
        'ぶ' => (5, 2, 1.0, 0.0, 0.0),
        'べ' => (5, 3, 1.0, 0.0, 0.0),
        'ぼ' => (5, 4, 1.0, 0.0, 0.0),
        'ぱ' => (5, 0, 0.0, 1.0, 0.0),
        'ぴ' => (5, 1, 0.0, 1.0, 0.0),
        'ぷ' => (5, 2, 0.0, 1.0, 0.0),
        'ぺ' => (5, 3, 0.0, 1.0, 0.0),
        'ぽ' => (5, 4, 0.0, 1.0, 0.0),
        'や' => (7, 0, 0.0, 0.0, 0.0),
        'ゆ' => (7, 2, 0.0, 0.0, 0.0),
        'よ' => (7, 4, 0.0, 0.0, 0.0),
        'ゃ' => (7, 0, 0.0, 0.0, 1.0),
        'ゅ' => (7, 2, 0.0, 0.0, 1.0),
        'ょ' => (7, 4, 0.0, 0.0, 1.0),
        'ぁ' => (0, 0, 0.0, 0.0, 1.0),
        'ぃ' => (0, 1, 0.0, 0.0, 1.0),
        'ぅ' => (0, 2, 0.0, 0.0, 1.0),
        'ぇ' => (0, 3, 0.0, 0.0, 1.0),
        'ぉ' => (0, 4, 0.0, 0.0, 1.0),
        'わ' => (9, 0, 0.0, 0.0, 0.0),
        'ゐ' => (9, 1, 0.0, 0.0, 0.0),
        'ゑ' => (9, 3, 0.0, 0.0, 0.0),
        'を' => (9, 4, 0.0, 0.0, 0.0),
        'ん' => (10, 0, 0.0, 0.0, 0.0),
        'っ' => (3, 2, 0.0, 0.0, 1.0),
        'ー' => (10, 1, 0.0, 0.0, 1.0),
        _ => return None,
    })
}

/// 20-dim exact Japanese Gojuon vector shared across Hiragana and Katakana.
pub fn kana_phonetic_vec(ch: char) -> [f32; 20] {
    let mut v = [0.0f32; 20];
    let cp = ch as u32;
    let (ch_h, is_k) = if (0x30A1..=0x30F6).contains(&cp) {
        (char::from_u32(cp - 0x60).unwrap_or(ch), 1.0f32)
    } else {
        (ch, 0.0f32)
    };
    if let Some((r, c, dak, handak, small)) = gojuon_info(ch_h) {
        v[r] = 1.0;
        v[11 + c] = 1.0;
        v[16] = dak;
        v[17] = handak;
        v[18] = small;
        v[19] = 0.25 * is_k;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_jis_counts_and_gojuon_alignment() {
        let (j1, j2, j3) = enumerate_jis123();
        assert_eq!(j1.len(), 2965);
        assert_eq!(j2.len(), 3390);
        assert_eq!(j3.len(), 1260);
        let pairs = load_variant_pairs(None);
        assert_eq!(pairs.get(&'髙'), Some(&'高'));
        assert_eq!(pairs.get(&'﨑'), Some(&'崎'));

        let vh = kana_phonetic_vec('か');
        let vk = kana_phonetic_vec('カ');
        let dot: f32 = vh.iter().zip(&vk).map(|(a, b)| a * b).sum();
        let nh = vh.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nk = vk.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(dot / (nh * nk) > 0.95);
    }
}
