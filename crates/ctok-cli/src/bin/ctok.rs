//! `ctok` — Zero-dependency Pure-Rust CLI for CTOK CPU & CUDA inference, training, export, KGLY, and SVG charts.

use ctok::{CombuTok, CtokDirBasis};
use ctok_cuda::{device_count, device_info, CtokCudaEngine};
use ctok_train::{
    builder::{build_ctok, build_glyph_from_tokenizer_json, BuildConfig, CtokSize},
    chart::render_fair_dashboard_file,
    export::export_hf_json_to_ctok,
    quality::audit_ctok_vocab,
};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "Usage:
  ctok info       <model.ctok> [model.glyph]
  ctok encode     <model.ctok> [--gpu [--device N]] <text>
  ctok decode     <model.ctok> <id1,id2,...>
  ctok verify     <model.ctok> [model.glyph]
  ctok audit      <model.ctok> [--strict]
  ctok gpu-info
  ctok verify-gpu <model.ctok> [--device N] [--file <lines.txt>]
  ctok gpu-bench  <model.ctok> <lines.txt> [--repeat N] [--iters N] [--device N]
  ctok export     <tokenizer.json> <out.ctok> [--version 1|2]
  ctok chart      <ctok_fair_results.json> <out.svg>
  ctok glyph      <tokenizer.json> <out.glyph> [--kanji-dims 20] [--kana-dims 8] [--mozc-single-kanji <dir>]
  ctok train      --size 8k|16k|32k|64k|128k|256k --wiki-jsonl <path> [--wiki-lines 400000] [--extra-ja-jsonl <path>] [--extra-ja-lines 250000] [--en-jsonl <path>] [--en-lines 50000] [--zh-jsonl <path>] [--zh-lines 50000] [--mozc-dict <dir>] [--mozc-single-kanji <dir>] [--base-16k <json>] [--base-ctok <ctok>] [--qwen-tok <json>] [--code-tok <json>] [--profile clean|compact] [--out-dir <dir>]"
    );
    process::exit(2);
}

fn parse_train_args(args: &[String]) -> (CtokSize, BuildConfig) {
    let mut size = CtokSize::K64;
    let mut out_dir_override: Option<PathBuf> = None;
    let mut cfg = BuildConfig::default_with_out(PathBuf::from("models/ctok_64k"));
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--size" if i + 1 < args.len() => {
                size = CtokSize::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--wiki-jsonl" if i + 1 < args.len() => {
                cfg.wiki_jsonl = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--wiki-lines" if i + 1 < args.len() => {
                cfg.wiki_lines = args[i + 1].parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--extra-ja-jsonl" if i + 1 < args.len() => {
                cfg.extra_ja_jsonl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--extra-ja-lines" if i + 1 < args.len() => {
                cfg.extra_ja_lines = args[i + 1].parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--en-jsonl" if i + 1 < args.len() => {
                cfg.en_jsonl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--en-lines" if i + 1 < args.len() => {
                cfg.en_lines = args[i + 1].parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--zh-jsonl" if i + 1 < args.len() => {
                cfg.zh_jsonl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--zh-lines" if i + 1 < args.len() => {
                cfg.zh_lines = args[i + 1].parse().unwrap_or_else(|_| usage());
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
            "--base-ctok" if i + 1 < args.len() => {
                cfg.base_ctok = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--qwen-tok" if i + 1 < args.len() => {
                cfg.qwen_tok_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--code-tok" if i + 1 < args.len() => {
                cfg.code_tok_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                match args[i + 1].to_ascii_lowercase().as_str() {
                    "clean" => cfg.compact_profile = false,
                    "compact" => cfg.compact_profile = true,
                    other => {
                        eprintln!("Error: unsupported --profile '{other}' (use clean|compact)");
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => usage(),
        }
    }
    if cfg.wiki_jsonl.as_os_str().is_empty() {
        eprintln!("Error: --wiki-jsonl <corpus.jsonl> is required for `ctok train`");
        process::exit(2);
    }
    cfg.out_dir =
        out_dir_override.unwrap_or_else(|| PathBuf::from(format!("models/ctok_{}", size.name())));
    (size, cfg)
}

fn print_v2_encoded(tok: &CombuTok, enc: &ctok::CtokV2Encoded, expected: &str, label: &str) {
    let roundtrip = tok.try_decode_v2(enc).unwrap_or_else(|e| {
        eprintln!("{label} lossless decode error: {e}");
        process::exit(1);
    });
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
    assert_eq!(roundtrip, expected, "{label} lossless roundtrip mismatch");
}

fn default_verify_samples() -> Vec<String> {
    vec![
        "2026年12月9日の会議で令和8年度予算案について詳細を確認しました。".into(),
        "髙橋さんと﨑山さんは鷗外の小説について議論し、曖昧な表現を修正した。".into(),
        "今日 meeting の schedule を共有して PR を review してもらいます。".into(),
        "    fn foo_bar<'a>(vocab_size: &'static str) -> Vec<u8> {\n        if x != \"ok\" && x == \"yes\" { return vec![]; }\n        foo_bar();\n    }"
            .into(),
        "I don't think 2026年 is far; we're building zero-dep CTOK!".into(),
        "ありがとう🎉🚀🦀✨ 𰻞𰻞亭で𩸽定食を食べた後に한국어とМоскваを入力。".into(),
        "   hello  world\t\t日本語 １２３ ￥1,000 -> 100%".into(),
        "aaa aaaa 日本の会議で取り扱う... ..= <= >= :: && || += // /* */".into(),
        "0 1 007 123456 1234567 12345678 1234567890123 a 5 b 123456 c 1234567 d 12345678".into(),
        "안녕하세요 대한민국 한 한국 한국어 가힣 \u{D7A3}\u{D7A4} 가나다라마바사아자차카타파하가나다라마바사아자차카타파하가나다라마바".into(),
        "line1\r\n 5\r\n 123456\r\n 한\r\n    let x = 42;\r\n".into(),
        "自然语言处理，机器学习；“深度”学习与《算法》导论。".into(),
    ]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].as_str();

    match cmd {
        "gpu-info" => {
            let cnt = device_count().unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(1);
            });
            println!("CUDA devices: {cnt}");
            for d in 0..cnt {
                match device_info(d) {
                    Ok(info) => println!("  [{d}] {info}"),
                    Err(e) => eprintln!("  [{d}] Error: {e}"),
                }
            }
            return;
        }
        "verify-gpu" => {
            if args.len() < 3 {
                usage();
            }
            let model_path = &args[2];
            let mut device_id = 0i32;
            let mut file_path: Option<PathBuf> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--device" if i + 1 < args.len() => {
                        device_id = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--file" if i + 1 < args.len() => {
                        file_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let cpu = CombuTok::load(model_path).unwrap_or_else(|e| {
                eprintln!("CPU load error: {e}");
                process::exit(1);
            });
            let gpu = CtokCudaEngine::load(model_path, device_id).unwrap_or_else(|e| {
                eprintln!("GPU load error: {e}");
                process::exit(1);
            });
            let lines_owned: Vec<String> = if let Some(fp) = file_path {
                let f = File::open(&fp).unwrap_or_else(|e| {
                    eprintln!("Error opening {}: {e}", fp.display());
                    process::exit(1);
                });
                let mut out = Vec::new();
                for (line_no, res) in BufReader::new(f).lines().enumerate() {
                    let l = res.unwrap_or_else(|e| {
                        eprintln!(
                            "Error reading {} at line {}: {e}",
                            fp.display(),
                            line_no + 1
                        );
                        process::exit(1);
                    });
                    if !l.is_empty() {
                        out.push(l);
                        if out.len() >= 5000 {
                            break;
                        }
                    }
                }
                out
            } else {
                default_verify_samples()
            };
            let line_refs: Vec<&str> = lines_owned.iter().map(String::as_str).collect();
            let mut total_toks = 0usize;
            let mut diffs = 0usize;
            if cpu.version >= 4 {
                let gpu_v2 = gpu.encode_batch_v2(&line_refs, &cpu).unwrap_or_else(|e| {
                    eprintln!("GPU encode_v2 error: {e}");
                    process::exit(1);
                });
                let (gpu_ids_flat, gpu_ids_offs) =
                    gpu.encode_batch(&line_refs).unwrap_or_else(|e| {
                        eprintln!("GPU encode_batch error: {e}");
                        process::exit(1);
                    });
                for (li, &s) in line_refs.iter().enumerate() {
                    let cpu_enc = cpu.encode_v2(s);
                    let g_enc = &gpu_v2[li];
                    total_toks += cpu_enc.ids.len();
                    let decoded = cpu.try_decode_v2(g_enc);
                    let cpu_ids_only: Vec<u32> =
                        cpu.encode_vec(s).into_iter().map(|x| x as u32).collect();
                    let g_ids_only =
                        &gpu_ids_flat[gpu_ids_offs[li] as usize..gpu_ids_offs[li + 1] as usize];
                    if cpu_enc != *g_enc
                        || decoded.as_deref() != Ok(s)
                        || cpu_ids_only.as_slice() != g_ids_only
                    {
                        diffs += 1;
                        if diffs <= 5 {
                            eprintln!(
                                "MISMATCH line {li}: {:?}\n  CPU v2 ({} ids, {} cps): {:?}\n  GPU v2 ({} ids, {} cps): {:?}\n  GPU try_decode_v2={:?}\n  ids-only match={}",
                                s,
                                cpu_enc.ids.len(),
                                cpu_enc.utf8_codepoints.len(),
                                cpu_enc.ids,
                                g_enc.ids.len(),
                                g_enc.utf8_codepoints.len(),
                                g_enc.ids,
                                decoded,
                                cpu_ids_only.as_slice() == g_ids_only
                            );
                        }
                    }
                }
            } else {
                let (gpu_flat, gpu_offs) = gpu.encode_batch(&line_refs).unwrap_or_else(|e| {
                    eprintln!("GPU encode error: {e}");
                    process::exit(1);
                });
                for (li, &s) in line_refs.iter().enumerate() {
                    let cpu_ids: Vec<u32> =
                        cpu.encode_vec(s).into_iter().map(|x| x as u32).collect();
                    let g_slice = &gpu_flat[gpu_offs[li] as usize..gpu_offs[li + 1] as usize];
                    total_toks += cpu_ids.len();
                    if cpu_ids.as_slice() != g_slice {
                        diffs += 1;
                        if diffs <= 5 {
                            eprintln!(
                                "MISMATCH line {li}: {:?}\n  CPU ({}): {:?}\n  GPU ({}): {:?}",
                                s,
                                cpu_ids.len(),
                                cpu_ids,
                                g_slice.len(),
                                g_slice
                            );
                        }
                    }
                }
            }
            let info = device_info(device_id).unwrap_or_default();
            if diffs == 0 {
                println!(
                    "PASS [CPU vs CUDA]: {} (ver={}, V={}) on [{device_id}] {} | {} lines, {} tokens -> 100.000% BIT-EXACT (0 diffs)",
                    model_path, cpu.version, cpu.vocab_size, info, line_refs.len(), total_toks
                );
            } else {
                eprintln!("FAIL [CPU vs CUDA]: {diffs} mismatched lines");
                process::exit(1);
            }
            return;
        }
        "gpu-bench" => {
            if args.len() < 4 {
                usage();
            }
            let model_path = &args[2];
            let file_path = &args[3];
            let mut repeat = 1usize;
            let mut iters = 20i32;
            let mut device_id = 0i32;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--repeat" if i + 1 < args.len() => {
                        repeat = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--iters" if i + 1 < args.len() => {
                        iters = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--device" if i + 1 < args.len() => {
                        device_id = args[i + 1].parse().unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let f = File::open(file_path).unwrap_or_else(|e| {
                eprintln!("Error opening {file_path}: {e}");
                process::exit(1);
            });
            let base: Vec<String> = BufReader::new(f)
                .lines()
                .map_while(Result::ok)
                .filter(|l| !l.is_empty())
                .collect();
            let mut refs: Vec<&str> = Vec::with_capacity(base.len() * repeat);
            for _ in 0..repeat {
                for s in &base {
                    refs.push(s.as_str());
                }
            }
            let eng = CtokCudaEngine::load(model_path, device_id).unwrap_or_else(|e| {
                eprintln!("GPU load error: {e}");
                process::exit(1);
            });
            let info = device_info(device_id).unwrap_or_default();
            let res = eng.bench_batch(&refs, iters).unwrap_or_else(|e| {
                eprintln!("GPU bench error: {e}");
                process::exit(1);
            });
            let mb = refs.iter().map(|s| s.len()).sum::<usize>() as f64 / 1_048_576.0;
            println!(
                "[CTOK-CUDA] {} (ver={}, V={}) on [{device_id}] {}",
                model_path,
                eng.version(),
                eng.vocab_size(),
                info
            );
            println!(
                "  Corpus: {} lines ({mb:.2} MiB) | total_toks={} | iters={}",
                refs.len(),
                res.total_toks,
                res.iters
            );
            println!(
                "  ordered GPU-resident : {:.2} GB/s ({:.1} M tok/s)  [line order, dense tokens left in VRAM]",
                res.ordered_gpu_resident_gb_s, res.ordered_gpu_resident_mtok_s
            );
            println!(
                "  ordered PCIe E2E     : {:.2} GB/s ({:.1} M tok/s)  [pinned H2D text + D2H all tokens/offsets]",
                res.ordered_e2e_gb_s, res.ordered_e2e_mtok_s
            );
            println!(
                "  unordered kernels    : {:.2} GB/s  [reference only: nondeterministic chunk order, no D2H]",
                res.unordered_kernel_gb_s
            );
            return;
        }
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
                Ok(sz) => println!("Wrote SVG -> {} ({sz} bytes)", args[3]),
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
        "train" => {
            let (size, cfg) = parse_train_args(&args[2..]);
            if let Err(e) = build_ctok(size, &cfg) {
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
                println!(
                    "glyph:       {} ({} x {})",
                    glyph_path, dir.vocab_size, dir.dim
                );
            }
        }
        "encode" => {
            let mut use_gpu = false;
            let mut device_id = 0i32;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--gpu" {
                    use_gpu = true;
                    i += 1;
                } else if args[i] == "--device" && i + 1 < args.len() {
                    device_id = args[i + 1].parse().unwrap_or_else(|_| usage());
                    i += 2;
                } else {
                    break;
                }
            }
            if i >= args.len() {
                usage();
            }
            let text = args[i..].join(" ");
            if use_gpu {
                let eng = CtokCudaEngine::load(model_path, device_id).unwrap_or_else(|e| {
                    eprintln!("GPU load error: {e}");
                    process::exit(1);
                });
                println!("backend: CUDA device {device_id}");
                if tok.version >= 4 {
                    let enc_list =
                        eng.encode_batch_v2(&[text.as_str()], &tok)
                            .unwrap_or_else(|e| {
                                eprintln!("GPU encode_v2 error: {e}");
                                process::exit(1);
                            });
                    print_v2_encoded(&tok, &enc_list[0], &text, "GPU");
                } else {
                    let (ids, _) = eng.encode_batch(&[text.as_str()]).unwrap_or_else(|e| {
                        eprintln!("GPU encode error: {e}");
                        process::exit(1);
                    });
                    println!("tokens ({}): {:?}", ids.len(), ids);
                    let pieces: Vec<String> = ids
                        .iter()
                        .map(|&id| tok.piece_str(id as usize).to_string())
                        .collect();
                    println!("pieces: {:?}", pieces);
                }
            } else if tok.version >= 4 {
                let enc = tok.encode_v2(&text);
                print_v2_encoded(&tok, &enc, &text, "CPU");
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
            let samples = default_verify_samples();
            for s in &samples {
                if tok.version >= 4 {
                    let enc = tok.encode_v2(s);
                    let rt = tok.decode_v2(&enc);
                    assert_eq!(rt, *s, "CTOK v4 roundtrip failed on: {s}");
                } else {
                    let ids = tok.encode_vec(s);
                    let rt = tok.decode(&ids);
                    assert_eq!(rt, *s, "CTOK v{} roundtrip failed on: {s}", tok.version);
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
        "audit" => {
            let strict = args.iter().skip(3).any(|a| a == "--strict");
            let rep = audit_ctok_vocab(&tok);
            let gate = if rep.passes_strict_gate() {
                "PASS"
            } else {
                "FAIL"
            };
            println!(
                "AUDIT {gate}: {} (ver={}, V={}, max_char_len={})",
                model_path, rep.version, rep.vocab_size, rep.max_char_len
            );
            println!("  invalid_utf8_tokens        : {}", rep.invalid_utf8_tokens);
            println!("  multi_digit_tokens         : {}", rep.multi_digit_tokens);
            println!(
                "  jp_punct_attached_tokens   : {}",
                rep.jp_punct_attached_tokens
            );
            println!(
                "  unbalanced_bracket_tokens  : {}",
                rep.unbalanced_bracket_tokens
            );
            println!(
                "  kanji_kata_particle_tokens : {}",
                rep.kanji_kata_particle_tokens
            );
            println!(
                "  ja_overlong_ge7_tokens     : {}",
                rep.ja_overlong_ge7_tokens
            );
            println!("  en_multiword_tokens        : {}", rep.en_multiword_tokens);
            println!(
                "  en_word_punct_tokens       : {}",
                rep.en_word_punct_tokens
            );
            println!(
                "  ascii_overlong_gt20_tokens : {}",
                rep.ascii_overlong_gt20_tokens
            );
            if !rep.sample_violations.is_empty() {
                println!("  sample_violations:");
                for (tok_s, kind) in &rep.sample_violations {
                    println!("    [{kind}] {tok_s:?}");
                }
            }
            if strict && !rep.passes_strict_gate() {
                process::exit(1);
            }
        }
        _ => usage(),
    }
}
