//! `ctok` — Zero-dependency Pure-Rust CLI for inspecting, encoding, decoding, and verifying `.ctok` models.

use ctok::{CombuTok, CtokDirBasis};
use std::env;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "Usage:
  ctok info   <model.ctok> [model.glyph]
  ctok encode <model.ctok> <text>
  ctok decode <model.ctok> <id1,id2,...>
  ctok verify <model.ctok> [model.glyph]"
    );
    process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let cmd = args[1].as_str();
    let model_path = &args[2];

    let t0 = Instant::now();
    let tok = CombuTok::load(model_path).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        process::exit(1);
    });
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    match cmd {
        "info" => {
            println!("model:       {model_path}");
            println!("version:     {}", tok.version);
            println!("vocab_size:  {}", tok.vocab_size);
            println!(
                "specials:    pad={} bos={} rev_bos={} eos={}",
                tok.pad_id, tok.bos_id, tok.rev_bos_id, tok.eos_id
            );
            println!("utf8_vec_id: {}", tok.utf8_vec_id);
            println!("flags:       0x{:08x}", tok.flags);
            println!("load_ms:     {load_ms:.3}");
            if let Some(glyph_path) = args.get(3) {
                let dir = CtokDirBasis::load(glyph_path).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
                println!("glyph:       {} ({} x {})", glyph_path, dir.vocab_size, dir.dim);
            }
        }
        "encode" => {
            if args.len() < 4 {
                usage();
            }
            let text = args[3..].join(" ");
            if tok.version >= 4 {
                let enc = tok.encode_v2(&text);
                let roundtrip = tok.decode_v2(&enc);
                println!("tokens ({}): {:?}", enc.ids.len(), enc.ids);
                if !enc.utf8_codepoints.is_empty() {
                    println!("utf8_codepoints: {:X?}", enc.utf8_codepoints);
                }
                let pieces: Vec<String> = enc
                    .ids
                    .iter()
                    .map(|&id| {
                        if id == tok.utf8_vec_id {
                            "<UTF8_VEC>".to_string()
                        } else {
                            tok.piece_str(id as usize).to_string()
                        }
                    })
                    .collect();
                println!("pieces: {:?}", pieces);
                assert_eq!(roundtrip, text, "lossless roundtrip mismatch");
            } else {
                let ids = tok.encode_vec(&text);
                let roundtrip = tok.decode(&ids);
                println!("tokens ({}): {:?}", ids.len(), ids);
                let pieces: Vec<&str> = ids.iter().map(|&id| tok.piece_str(id)).collect();
                println!("pieces: {:?}", pieces);
                assert_eq!(roundtrip, text, "lossless roundtrip mismatch");
            }
        }
        "decode" => {
            if args.len() < 4 {
                usage();
            }
            let ids: Vec<usize> = args[3]
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse::<usize>().unwrap_or_else(|e| {
                        eprintln!("Invalid token ID '{s}': {e}");
                        process::exit(2);
                    })
                })
                .collect();
            println!("{}", tok.decode(&ids));
        }
        "verify" => {
            let samples = [
                "2026年12月9日の会議で令和8年度予算案について詳細を確認しました。",
                "髙橋さんと﨑山さんは鷗外の小説について議論し、曖昧な表現を修正した。",
                "今日 meeting の schedule を共有して PR を review してもらいます。",
                "    fn main() {\n        println!(\"hello != world -> ok\");\n    }\n",
                "ありがとう🎉🚀🦀✨ 𠮷野家で𩸽定食を食べた後に한국어とМоскваを入力。",
            ];
            for s in samples {
                if tok.version >= 4 {
                    let enc = tok.encode_v2(s);
                    let rt = tok.decode_v2(&enc);
                    assert_eq!(rt, s, "CTOK v4 roundtrip failed on: {s}");
                } else {
                    let ids = tok.encode_vec(s);
                    let rt = tok.decode(&ids);
                    assert_eq!(rt, s, "CTOK v{} roundtrip failed on: {s}", tok.version);
                }
            }
            if let Some(glyph_path) = args.get(3) {
                let dir = CtokDirBasis::load(glyph_path).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
                assert_eq!(dir.vocab_size, tok.vocab_size, "glyph vocab_size mismatch");
            }
            println!(
                "PASS: {} (ver={}, V={}, load={load_ms:.3} ms, {}/{} lossless roundtrip)",
                model_path,
                tok.version,
                tok.vocab_size,
                samples.len(),
                samples.len()
            );
        }
        _ => usage(),
    }
}
