//! Pure-Rust `.ctok` binary exporter (`ver = 1, 2, 3, 4`) and HF `tokenizer.json` writer.
//!
//! Rust port of the original (unpublished) Python export scripts.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::{push_json_string, JsonValue};

/// Export a HuggingFace `tokenizer.json` into a zero-dependency `.ctok` binary (`ver = 1` or `2`).
pub fn export_hf_json_to_ctok<P: AsRef<Path>, Q: AsRef<Path>>(
    tok_json_path: P,
    out_path: Q,
    force_version: Option<u32>,
) -> Result<(u32, usize, usize, usize), String> {
    let raw = fs::read_to_string(tok_json_path.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", tok_json_path.as_ref().display()))?;
    let obj = JsonValue::parse(&raw)?;

    let model = obj
        .get("model")
        .ok_or_else(|| "missing 'model' object in tokenizer.json".to_string())?;
    let vocab_entries = model
        .get("vocab")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "missing 'model.vocab' object".to_string())?;
    let merges_raw = model
        .get("merges")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'model.merges' array".to_string())?;

    let v = vocab_entries.len();
    if v == 0 || v > 65_536 {
        return Err(format!("vocab size {v} out of supported range 1..=65536"));
    }

    let version = match force_version {
        Some(ver) => ver,
        None => {
            let pt_regex = obj
                .get("pre_tokenizer")
                .and_then(|pt| pt.get("pattern"))
                .and_then(|pat| pat.get("Regex"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if pt_regex.contains('、') && !pt_regex.contains("\\u4e00") {
                2
            } else {
                1
            }
        }
    };

    let mut vocab: HashMap<String, usize> = HashMap::with_capacity(v);
    let mut id_to_piece = vec![String::new(); v];
    for (piece, val) in vocab_entries {
        let tid = val
            .as_usize()
            .ok_or_else(|| format!("non-integer tid for piece {piece:?}"))?;
        if tid >= v {
            return Err(format!("out-of-range tid {tid} for piece {piece:?}"));
        }
        vocab.insert(piece.clone(), tid);
        id_to_piece[tid] = piece.clone();
    }

    let mut merges: Vec<(String, String)> = Vec::with_capacity(merges_raw.len());
    for item in merges_raw {
        let pair = if let Some(arr) = item.as_array() {
            if arr.len() >= 2 {
                Some((
                    arr[0].as_str().unwrap_or("").to_string(),
                    arr[1].as_str().unwrap_or("").to_string(),
                ))
            } else {
                None
            }
        } else if let Some(s) = item.as_str() {
            s.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
        } else {
            None
        };
        if let Some((a, b)) = pair {
            let mut ab = String::with_capacity(a.len() + b.len());
            ab.push_str(&a);
            ab.push_str(&b);
            if vocab.contains_key(&a) && vocab.contains_key(&b) && vocab.contains_key(&ab) {
                merges.push((a, b));
            }
        }
    }

    let bytes = encode_ctok_v123_bytes(version, &vocab, &id_to_piece, &merges)?;
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    fs::write(out_path.as_ref(), &bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_path.as_ref().display()))?;

    Ok((version, v, merges.len(), bytes.len()))
}

/// Serialize a `CTOK` v1 / v2 / v3 binary (with `<0x00>..<0xFF>` byte fallback table).
pub fn encode_ctok_v123_bytes(
    version: u32,
    vocab: &HashMap<String, usize>,
    id_to_piece: &[String],
    merges: &[(String, String)],
) -> Result<Vec<u8>, String> {
    let v = id_to_piece.len();
    if v == 0 || v > 65_536 {
        return Err(format!("vocab size {v} out of range 1..=65536"));
    }
    if merges.len() >= 65_535 {
        return Err(format!(
            "n_merges={} must be < 65535 for u16 sentinel safety",
            merges.len()
        ));
    }

    let pad_id = *vocab.get("[PAD]").unwrap_or(&0) as u32;
    let bos_id = *vocab.get("[BOS]").unwrap_or(&1) as u32;
    let rev_bos_id = *vocab.get("[REV_BOS]").unwrap_or(&2) as u32;
    let eos_id = *vocab.get("[EOS]").unwrap_or(&3) as u32;

    let mut byte_to_tok = [0u16; 256];
    for (b, slot) in byte_to_tok.iter_mut().enumerate() {
        let key = format!("<0x{b:02X}>");
        let tid = *vocab
            .get(&key)
            .ok_or_else(|| format!("missing byte fallback token {key}"))?;
        *slot = tid as u16;
    }

    let mut v_offsets: Vec<u32> = Vec::with_capacity(v + 1);
    let mut v_bytes: Vec<u8> = Vec::new();
    v_offsets.push(0);
    for piece in id_to_piece {
        v_bytes.extend_from_slice(piece.as_bytes());
        v_offsets.push(v_bytes.len() as u32);
    }

    let mut triples: Vec<(u16, u16, u16)> = Vec::with_capacity(merges.len());
    for (a, b) in merges {
        let mut ab = String::with_capacity(a.len() + b.len());
        ab.push_str(a);
        ab.push_str(b);
        let ta = *vocab
            .get(a)
            .ok_or_else(|| format!("merge left piece missing from vocab: {a:?}"))?;
        let tb = *vocab
            .get(b)
            .ok_or_else(|| format!("merge right piece missing from vocab: {b:?}"))?;
        let tab = *vocab
            .get(&ab)
            .ok_or_else(|| format!("merge result missing from vocab: {ab:?}"))?;
        triples.push((ta as u16, tb as u16, tab as u16));
    }

    let mut buf =
        Vec::with_capacity(28 + 512 + (v + 1) * 4 + 4 + v_bytes.len() + 4 + triples.len() * 6);
    buf.extend_from_slice(b"CTOK");
    for x in [version, v as u32, pad_id, bos_id, rev_bos_id, eos_id] {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    for &bt in &byte_to_tok {
        buf.extend_from_slice(&bt.to_le_bytes());
    }
    for &o in &v_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    buf.extend_from_slice(&(v_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&v_bytes);
    buf.extend_from_slice(&(triples.len() as u32).to_le_bytes());
    for (a, b, ab) in triples {
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&ab.to_le_bytes());
    }
    Ok(buf)
}

/// Serialize a `CTOK` (`ver = 5`) DP + SuperToken binary (`<UTF8_VEC>`, `flags = 3`, `n_merges = 0`).
pub fn encode_ctok_v5_bytes(
    vocab: &HashMap<String, usize>,
    id_to_piece: &[String],
    flags: u32,
) -> Result<Vec<u8>, String> {
    let v = id_to_piece.len();
    if v == 0 || v > 1_000_000 {
        return Err(format!("vocab size {v} out of range 1..=1000000"));
    }

    let pad_id = *vocab.get("[PAD]").unwrap_or(&0) as u32;
    let bos_id = *vocab.get("[BOS]").unwrap_or(&1) as u32;
    let rev_bos_id = *vocab.get("[REV_BOS]").unwrap_or(&2) as u32;
    let eos_id = *vocab.get("[EOS]").unwrap_or(&3) as u32;
    let utf8_vec_id = *vocab
        .get("<UTF8_VEC>")
        .ok_or_else(|| "missing <UTF8_VEC> special token".to_string())?
        as u32;

    let mut v_offsets: Vec<u32> = Vec::with_capacity(v + 1);
    let mut v_bytes: Vec<u8> = Vec::new();
    v_offsets.push(0);
    for piece in id_to_piece {
        v_bytes.extend_from_slice(piece.as_bytes());
        v_offsets.push(v_bytes.len() as u32);
    }

    let mut buf: Vec<u8> = Vec::with_capacity(44 + (v + 1) * 4 + v_bytes.len());
    buf.extend_from_slice(b"CTOK");
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(v as u32).to_le_bytes());
    buf.extend_from_slice(&pad_id.to_le_bytes());
    buf.extend_from_slice(&bos_id.to_le_bytes());
    buf.extend_from_slice(&rev_bos_id.to_le_bytes());
    buf.extend_from_slice(&eos_id.to_le_bytes());
    buf.extend_from_slice(&utf8_vec_id.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    for &o in &v_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    buf.extend_from_slice(&(v_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&v_bytes);
    buf.extend_from_slice(&0u32.to_le_bytes()); // n_merges = 0 (DP mode)
    Ok(buf)
}

/// Serialize a `CTOK v2` (`ver = 4`) binary (with `<UTF8_VEC>` ID and `flags`).
pub fn encode_ctok_v4_bytes(
    vocab: &HashMap<String, usize>,
    id_to_piece: &[String],
    merges: &[(String, String)],
    flags: u32,
) -> Result<Vec<u8>, String> {
    let v = id_to_piece.len();
    if v == 0 || v > 65_536 {
        return Err(format!("vocab size {v} out of range 1..=65536"));
    }
    if merges.len() >= 65_535 {
        return Err(format!(
            "n_merges={} must be < 65535 for u16 sentinel safety",
            merges.len()
        ));
    }

    let pad_id = *vocab.get("[PAD]").unwrap_or(&0) as u32;
    let bos_id = *vocab.get("[BOS]").unwrap_or(&1) as u32;
    let rev_bos_id = *vocab.get("[REV_BOS]").unwrap_or(&2) as u32;
    let eos_id = *vocab.get("[EOS]").unwrap_or(&3) as u32;
    let utf8_vec_id = *vocab
        .get("<UTF8_VEC>")
        .ok_or_else(|| "missing <UTF8_VEC> special token".to_string())?
        as u32;

    let mut v_offsets: Vec<u32> = Vec::with_capacity(v + 1);
    let mut v_bytes: Vec<u8> = Vec::new();
    v_offsets.push(0);
    for piece in id_to_piece {
        v_bytes.extend_from_slice(piece.as_bytes());
        v_offsets.push(v_bytes.len() as u32);
    }

    let mut triples: Vec<(u16, u16, u16)> = Vec::with_capacity(merges.len());
    for (a, b) in merges {
        let mut ab = String::with_capacity(a.len() + b.len());
        ab.push_str(a);
        ab.push_str(b);
        let ta = *vocab
            .get(a)
            .ok_or_else(|| format!("merge left piece missing from vocab: {a:?}"))?;
        let tb = *vocab
            .get(b)
            .ok_or_else(|| format!("merge right piece missing from vocab: {b:?}"))?;
        let tab = *vocab
            .get(&ab)
            .ok_or_else(|| format!("merge result missing from vocab: {ab:?}"))?;
        triples.push((ta as u16, tb as u16, tab as u16));
    }

    let mut buf = Vec::with_capacity(36 + (v + 1) * 4 + 4 + v_bytes.len() + 4 + triples.len() * 6);
    buf.extend_from_slice(b"CTOK");
    for x in [
        4u32,
        v as u32,
        pad_id,
        bos_id,
        rev_bos_id,
        eos_id,
        utf8_vec_id,
        flags,
    ] {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    for &o in &v_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    buf.extend_from_slice(&(v_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&v_bytes);
    buf.extend_from_slice(&(triples.len() as u32).to_le_bytes());
    for (a, b, ab) in triples {
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&ab.to_le_bytes());
    }
    Ok(buf)
}

/// Write a `CTOK v1` (`ver = 3`) HuggingFace-compatible `tokenizer.json`.
pub fn write_ctok_v3_tokenizer_json<P: AsRef<Path>>(
    out_json: P,
    id_to_piece: &[String],
    merges: &[(String, String)],
) -> Result<(), String> {
    let mut s = String::with_capacity(id_to_piece.len() * 16 + merges.len() * 16 + 1024);
    let regex = r#"\r\n|\n{1,4}|'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL]| [A-Za-z]{1,31}|[A-Za-z]{1,32}|[0-9０-９]|[ \t]+|\.\.\.|\.\.=|==|!=|<=|>=|->|=>|::|&&|\|\||\+=|-=|\*=|/=|//|/\*|\*/|\*\*|<<|>>|\?\?|\?\.|[、。，．！？「」『』（）\(\)\[\]【】〈〉《》・…―〜～：；\"'`/\\|@#\$%\^&\*\+=<>~,.:;!?]|[^\s0-9０-９A-Za-z、。，．！？「」『』（）\(\)\[\]【】〈〉《》・…―〜～：；\"'`/\\|@#\$%\^&\*\+=<>~,.:;!?]{1,32}"#;
    s.push_str("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":");
    push_json_string(&mut s, regex);
    s.push_str("},\"behavior\":\"Isolated\",\"invert\":false},\"post_processor\":null,\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"}]},\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":true,\"ignore_merges\":false,\"vocab\":{");
    for (tid, piece) in id_to_piece.iter().enumerate() {
        if tid > 0 {
            s.push(',');
        }
        push_json_string(&mut s, piece);
        s.push(':');
        s.push_str(&tid.to_string());
    }
    s.push_str("},\"merges\":[");
    for (i, (a, b)) in merges.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('[');
        push_json_string(&mut s, a);
        s.push(',');
        push_json_string(&mut s, b);
        s.push(']');
    }
    s.push_str("]}}");
    fs::write(out_json.as_ref(), s)
        .map_err(|e| format!("failed to write {}: {e}", out_json.as_ref().display()))
}

/// Write a `CTOK v2` (`ver = 4`) metadata `tokenizer.json`.
pub fn write_ctok_v4_tokenizer_json<P: AsRef<Path>>(
    out_json: P,
    id_to_piece: &[String],
    merges: &[(String, String)],
    flags: u32,
) -> Result<(), String> {
    let v = id_to_piece.len();
    let mut s = String::with_capacity(v * 16 + merges.len() * 16 + 512);
    s.push_str(&format!(
        "{{\"format\":\"CTOK v2 (binary ver=4)\",\"vocab_size\":{v},\"specials\":{{\"pad\":0,\"bos\":1,\"rev_bos\":2,\"eos\":3,\"utf8_vec\":4}},\"flags\":{flags},\"n_merges\":{},\"ghost_tokens\":0,\"model\":{{\"type\":\"BPE\",\"utf8_vec_fallback\":true,\"vocab\":{{",
        merges.len()
    ));
    for (tid, piece) in id_to_piece.iter().enumerate() {
        if tid > 0 {
            s.push(',');
        }
        push_json_string(&mut s, piece);
        s.push(':');
        s.push_str(&tid.to_string());
    }
    s.push_str("},\"merges\":[");
    for (i, (a, b)) in merges.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('[');
        push_json_string(&mut s, a);
        s.push(',');
        push_json_string(&mut s, b);
        s.push(']');
    }
    s.push_str("]}}");
    fs::write(out_json.as_ref(), s)
        .map_err(|e| format!("failed to write {}: {e}", out_json.as_ref().display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ctok::CombuTok;

    #[test]
    fn test_export_hf_json_roundtrip() {
        let mut vocab_entries = vec![
            "\"[PAD]\":0".to_string(),
            "\"[BOS]\":1".to_string(),
            "\"[REV_BOS]\":2".to_string(),
            "\"[EOS]\":3".to_string(),
        ];
        for b in 0..256usize {
            vocab_entries.push(format!("\"<0x{b:02X}>\":{}", 4 + b));
        }
        vocab_entries.push("\"東\":260".to_string());
        vocab_entries.push("\"京\":261".to_string());
        vocab_entries.push("\"東京\":262".to_string());
        let json = format!(
            "{{\"pre_tokenizer\":{{\"pattern\":{{\"Regex\":\"[、。]\"}}}},\"model\":{{\"vocab\":{{{}}},\"merges\":[[\"東\",\"京\"]]}}}}",
            vocab_entries.join(",")
        );

        let tmp = std::env::temp_dir().join("ctok_train_export_test");
        let _ = fs::create_dir_all(&tmp);
        let in_p = tmp.join("tokenizer.json");
        let out_p = tmp.join("out.ctok");
        fs::write(&in_p, json).unwrap();

        let (ver, v, m, _sz) = export_hf_json_to_ctok(&in_p, &out_p, None).expect("export");
        assert_eq!(ver, 2);
        assert_eq!(v, 263);
        assert_eq!(m, 1);

        let tok = CombuTok::load(&out_p).expect("load exported ctok");
        assert_eq!(tok.version, 2);
        assert_eq!(tok.encode_vec("東京"), vec![262]);
        assert_eq!(tok.decode(&[262]), "東京");
        let _ = fs::remove_dir_all(&tmp);
    }
}
