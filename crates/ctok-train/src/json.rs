//! Zero-dependency JSON parser and serializer (handles UTF-16 surrogate pairs).

use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut p = Parser {
            b: input.as_bytes(),
            pos: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.b.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(v)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|n| n as i64)
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64()
            .and_then(|n| if n >= 0.0 { Some(n as usize) } else { None })
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        let entries = self.as_object()?;
        entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn to_map(&self) -> Option<HashMap<&str, &JsonValue>> {
        let entries = self.as_object()?;
        let mut map = HashMap::with_capacity(entries.len());
        for (k, v) in entries {
            map.insert(k.as_str(), v);
        }
        Some(map)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.pos] {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.expect_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected byte 0x{:02x} at offset {}",
                other, self.pos
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.b[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut out = Vec::new();
        if self.pos < self.b.len() && self.b[self.pos] == b'}' {
            self.pos += 1;
            return Ok(JsonValue::Object(out));
        }
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
                return Err(format!("expected object key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            out.push((key, val));
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err("unterminated object".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(out));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut out = Vec::new();
        if self.pos < self.b.len() && self.b[self.pos] == b']' {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            let val = self.parse_value()?;
            out.push(val);
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err("unterminated array".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(out));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.b.len() {
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos] != b'"' && self.b[self.pos] != b'\\' {
                self.pos += 1;
            }
            if self.pos > start {
                let s = std::str::from_utf8(&self.b[start..self.pos])
                    .map_err(|e| format!("invalid utf-8 in string: {e}"))?;
                out.push_str(s);
            }
            if self.pos >= self.b.len() {
                return Err("unterminated string".into());
            }
            let ch = self.b[self.pos];
            self.pos += 1;
            if ch == b'"' {
                return Ok(out);
            }
            // Escape sequence
            if self.pos >= self.b.len() {
                return Err("unterminated escape".into());
            }
            let esc = self.b[self.pos];
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let u1 = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if self.pos + 2 <= self.b.len()
                            && self.b[self.pos] == b'\\'
                            && self.b[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                if let Some(c) = char::from_u32(cp) {
                                    out.push(c);
                                }
                            }
                        }
                    } else if let Some(c) = char::from_u32(u1 as u32) {
                        out.push(c);
                    }
                }
                other => return Err(format!("invalid escape \\x{:02x}", other)),
            }
        }
        Err("unterminated string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.b.len() {
            return Err("truncated \\uXXXX".into());
        }
        let hex = std::str::from_utf8(&self.b[self.pos..self.pos + 4])
            .map_err(|_| "invalid hex in \\uXXXX".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|e| format!("invalid hex '{hex}': {e}"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.b[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.b.len() && self.b[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.b.len() && matches!(self.b[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.b.len() && matches!(self.b[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.pos])
            .map_err(|_| "invalid number utf-8".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|e| format!("invalid number '{s}': {e}"))?;
        Ok(JsonValue::Number(n))
    }
}

/// Fast zero-allocation extractor for a single JSON string field on one JSONL line.
pub fn extract_json_string_field(line: &str, key_pattern: &str) -> Option<String> {
    let b = line.as_bytes();
    let idx = line.find(key_pattern)?;
    let mut pos = idx + key_pattern.len();
    while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b':') {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    let mut p = Parser { b, pos };
    p.parse_string().ok()
}

/// Write a UTF-8 string as a valid JSON string literal (preserving non-ASCII UTF-8 like `ensure_ascii=False`).
pub fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_parse_roundtrip_and_surrogates() {
        let src =
            r#"{"a": 12.5, "b": [true, false, null, "東京\uD83E\uDD80"], "c": {"k": "v\n\"x\""}}"#;
        let v = JsonValue::parse(src).expect("parse json");
        assert_eq!(v.get("a").and_then(JsonValue::as_f64), Some(12.5));
        let arr = v.get("b").and_then(JsonValue::as_array).unwrap();
        assert_eq!(arr[3].as_str(), Some("東京🦀"));
        assert_eq!(
            v.get("c")
                .and_then(|o| o.get("k"))
                .and_then(JsonValue::as_str),
            Some("v\n\"x\"")
        );
        assert_eq!(
            extract_json_string_field(r#"{"id":1,"ex":"日本語\tテスト"}"#, "\"ex\""),
            Some("日本語\tテスト".to_string())
        );
    }
}
