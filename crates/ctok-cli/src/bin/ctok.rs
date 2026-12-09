//! `ctok` — Zero-dependency Pure-Rust CLI for CTOK inference, training, export, KGLY building, and SVG chart rendering.

use ctok::{CombuTok, CtokDirBasis};
use ctok_train::{
    builder::{build_ctok_v1_64k, build_ctok_v2_64k, build_glyph_from_tokenizer_json, BuildConfig},
    chart::render_fair_dashboard_file,
    export::export_hf_json_to_ctok,
};
use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "Usage:
  ctok info     <model.ctok> [model.glyph]
  ctok encode   <model.ctok> <text>
  ctok decode   <model.ctok> <id1,id2,...>
  ctok verify   <model.ctok> [model.glyph]
  ctok export   <tokenizer.json> <out.ctok> [--version 1|2]
  ctok chart    <ctok_fair_results.json> <out.svg>
  ctok glyph    <tokenizer.json> <out.glyph> [--kanji-dims 20] [--kana-dims 8] [--mozc-single-kanji <dir>]
  ctok train-v1 [--wiki-jsonl <path>] [--wiki-lines 400000] [--mozc-dict <dir>] [--mozc-single-kanji <dir>] [--base-16k <json>] [--qwen-tok <json>] [--out-dir <dir>]
  ctok train-v2 [--wiki-jsonl <path>] [--wiki-lines 400000] [--mozc-dict <dir>] [--mozc-single-kanji <dir>] [--base-16k <json>] [--qwen-tok <json>] [--out-dir <dir>]"
    );
    process::exit(2);
}

fn parse_build_config(args: &[String], default_out: &str) -> BuildConfig {
    let mut cfg = BuildConfig::default_with_out(PathBuf::from(default_out));
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-jsonl" if i + 1 < args.len() => {
                cfg.wiki_jsonl = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--wiki-lines" if i + 1 < args.len() => {
                cfg.wiki_lines = args[i + 1].parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--mozc-dict" if i + 1 < args.len() => {
                cfg.mozc_dict_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mozc-single-kanji" if i + 1 < args.len() => {
                cfg.mozc_single_kanji_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--base-16k" if i + 1 < args.len() => {
                cfg.base_16k_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--qwen-tok" if i + 1 < args.len() => {
                cfg.qwen_tok_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                cfg.out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => usage(),
        }
    }
    cfg
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].as_str();

    match cmd {
        "export" => {
            if args.len() < 4 {
                usage();
            }
            let mut version = None;
            let mut i = 4;
            while i < args.len() {
                if args[i] == "--version" && i + 1 < args.len() {
                    version = Some(args[i + 1].parse::<u32>().unwrap_or_else(|_| usage()));
                    i += 2;
                } else {
                    usage();
                }
            }
            match export_hf_json_to_ctok(&args[2], &args[3], version) {
                Ok((ver, v, merges, sz)) => {
                    println!(
                        "[CTOK v{ver} Export] OK -> {} ({:.1} KB | V={v} merges={merges})",
                        args[3],
                        sz as f64 / 1024.0
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
            return;
        }
        "chart" => {
            if args.len() != 4 {
                usage();
            }
            match render_fair_dashboard_file(&args[2], &args[3]) {
                Ok(sz) => println!("Wrote Fair Peer-Review CTOK SVG -> {} ({sz} bytes)", args[3]),
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
            return;
        }
        "glyph" => {
            if args.len() < 4 {
                usage();
            }
            let mut kanji_dims = 20usize;
            let mut kana_dims = 8usize;
            let mut mozc_sk: Option<PathBuf> = None;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--kanji-dims" if i + 1 < args.len() => {
                        kanji_dims = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--kana-dims" if i + 1 < args.len() => {
                        kana_dims = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--mozc-single-kanji" if i + 1 < args.len() => {
                        mozc_sk = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if let Err(e) = build_glyph_from_tokenizer_json(
                &args[2],
                &args[3],
                mozc_sk.as_deref(),
                kanji_dims,
                kana_dims,
            ) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
            return;
        }
        "train-v1" => {
            let cfg = parse_build_config(&args[2..], "out/ctok_v1_64k");
            if let Err(e) = build_ctok_v1_64k(&cfg) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
            return;
        }
        "train-v2" => {
            let cfg = parse_build_config(&args[2..], "out/ctok_v2_64k");
            if let Err(e) = build_ctok_v2_64k(&cfg) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
            return;
        }
        _ => {}
    }

    if args.len() < 3 {
        usage();
    }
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
