//! Smoke test + micro-benchmark for the bundled CTOK lineup (`16k`, `32k`, `64k`).
//!
//! Usage: `bench_ctok [--models-dir models] [--corpus <lines.txt>] [--gpu]`
//!
//! * Always: roundtrip check and token counts on a fixed set of 14 short samples.
//! * `hot-loop` numbers re-encode those same 14 samples (~1.4 KB) 5,000 times on one thread.
//!   The input, the scratch buffers and the touched table entries stay resident in L1/L2 and the
//!   branch predictor is fully trained, so this is a best-case latency figure, NOT corpus
//!   throughput. (The `ver = 4` whole-chunk table is a static vocabulary lookup built at load
//!   time; it does not memoize earlier inputs, so repetition does not add a cache hit-rate effect
//!   beyond hardware caches.)
//! * `--corpus` adds a single pass over a real line-per-sample file (each line encoded once),
//!   which is the number to quote for throughput. Use `benches/fair-bench` for baselines.
//! * `--gpu`: CPU vs CUDA token-ID parity on the samples (needs the CTOK-CUDA library).

use ctok::{CombuTok, CtokDirBasis, CtokScratch, CtokV2Encoded};
use ctok_cuda::CtokCudaEngine;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_gpu = args.iter().any(|a| a == "--gpu");
    let arg_val = |flag: &str| args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone());
    let models_dir = PathBuf::from(arg_val("--models-dir").unwrap_or_else(|| "models".into()));
    let corpus: Vec<String> = match arg_val("--corpus") {
        Some(p) => std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("read {p}: {e}"))
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect(),
        None => Vec::new(),
    };
    let corpus_bytes: usize = corpus.iter().map(String::len).sum();
    let lineup: Vec<(&str, PathBuf, PathBuf)> = ["16k", "32k", "64k"]
        .iter()
        .map(|&sz| {
            let d = models_dir.join(format!("ctok_{sz}"));
            (
                sz,
                d.join(format!("ctok_{sz}.ctok")),
                d.join(format!("ctok_{sz}.glyph")),
            )
        })
        .collect();

    let domains: &[(&str, &[&str])] = &[
        ("Japanese IME", &[
            "2026年12月9日の会議で令和8年度予算案について詳細を確認しました。",
            "日本の伝統文化と最新のAI技術を融合させた入力システムを開発しています。",
            "髙橋さんと﨑山さんは鷗外の小説について議論し、曖昧な表現を修正した。",
            "明日の天気予報は晴れ時々曇り、最高気温は18℃、降水確率は10％です。",
        ]),
        ("Mixed JA+EN", &[
            "今日 meeting の schedule を共有して PR を review してもらいます。",
            "TypeScriptのinterfaceを修正して、Rustのzero-allocationベンチマークを走らせる。",
            "The computer system processes Japanese kanji and English text on the same GPU.",
            "We don't need Python or PyTorch when CUDA runs Warp-Register BPE.",
        ]),
        ("Rust/Py Code", &[
            "    fn encode_v2(&self, text: &str) -> CtokV2Encoded {\n        if text.is_empty() { return Default::default(); }\n    }",
            "    for i in range(0, len(items)):\n        if items[i] != None and items[i] >= 10:\n            result += items[i]\n",
            "        let mask = cap - 1;\n        while idx < cap && tbl[idx] != u64::MAX { idx = (idx + 1) & mask; }",
        ]),
        ("OOV/Emoji/Multi", &[
            "ありがとう🎉🚀🦀✨ 日本語とEmoji👨‍👩‍👧‍👦が混ざる文です！",
            "𠮷野家で𩸽定食を食べた後に한국어とМоскваとالعربيةを入力するテスト。",
            "Rare symbols: 𝄞 𝄢 ♠ ♣ ♥ ♦ ∑ ∏ ∫ √ ∞ ≢ ⊕ ⊗ 🚀🔥⚡🧠",
        ]),
    ];

    let all_texts: Vec<&str> = domains
        .iter()
        .flat_map(|(_, ss)| ss.iter().copied())
        .collect();
    let total_bytes: usize = all_texts.iter().map(|s| s.len()).sum();

    println!("=== CTOK lineup smoke test + micro-benchmark (16k / 32k / 64k, ver=4, 1 thread) ===");
    println!("    hot-loop = 14 short samples x 5,000 repeats (cache-resident best case, not corpus throughput)");
    for (label, ctok_p, glyph_p) in lineup {
        let t_l = Instant::now();
        let tok =
            CombuTok::load(&ctok_p).unwrap_or_else(|e| panic!("load {}: {e}", ctok_p.display()));
        let load_ms = t_l.elapsed().as_secs_f64() * 1e3;
        let dir = CtokDirBasis::load(&glyph_p)
            .unwrap_or_else(|e| panic!("load {}: {e}", glyph_p.display()));
        assert_eq!(dir.vocab_size, tok.vocab_size);
        assert_eq!(dir.dim, 32);

        let mut dom_counts = Vec::new();
        for (dname, ss) in domains {
            let mut sum = 0usize;
            for &s in *ss {
                let enc = tok.encode_v2(s);
                assert_eq!(tok.decode_v2(&enc), s, "{label} roundtrip failed on {s}");
                sum += enc.ids.len();
            }
            dom_counts.push(format!("{dname}={sum}"));
        }

        let iters = 5_000usize;
        let mut sc = CtokScratch::new();
        let mut out = CtokV2Encoded::default();
        for &s in &all_texts {
            tok.encode_v2_with_scratch(s, &mut sc, &mut out);
        }
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            for &s in &all_texts {
                tok.encode_v2_with_scratch(s, &mut sc, &mut out);
                acc += out.ids.len();
            }
        }
        let el = t0.elapsed().as_secs_f64();
        let hot_mib_s = ((total_bytes * iters) as f64 / 1_048_576.0) / el;
        let hot_us_sent = (el * 1e6) / ((all_texts.len() * iters) as f64);

        let corpus_note = if corpus.is_empty() {
            "corpus=skipped (pass --corpus <lines.txt>)".to_string()
        } else {
            let t1 = Instant::now();
            for s in &corpus {
                tok.encode_v2_with_scratch(s, &mut sc, &mut out);
                acc += out.ids.len();
            }
            let el1 = t1.elapsed().as_secs_f64();
            format!(
                "corpus 1-pass={:.1} MiB/s ({} lines)",
                corpus_bytes as f64 / 1_048_576.0 / el1,
                corpus.len()
            )
        };

        let gpu_note = if use_gpu {
            match CtokCudaEngine::load(&ctok_p, 0) {
                Ok(eng) => match eng.encode_batch(&all_texts) {
                    Ok((g_ids, g_offs)) => {
                        let mut diffs = 0usize;
                        for (i, &s) in all_texts.iter().enumerate() {
                            let c_ids = tok.encode_v2(s).ids;
                            let g_slice = &g_ids[g_offs[i] as usize..g_offs[i + 1] as usize];
                            if c_ids.as_slice() != g_slice {
                                diffs += 1;
                            }
                        }
                        if diffs == 0 {
                            "CUDA=PASS(0 diffs)".to_string()
                        } else {
                            format!("CUDA=FAIL({diffs} diffs)")
                        }
                    }
                    Err(e) => format!("CUDA=ERR({e})"),
                },
                Err(_) => "CUDA=N/A".to_string(),
            }
        } else {
            "CUDA=skipped (pass --gpu)".to_string()
        };

        println!(
            "  [{label}] V={:<5} load={:.2}ms | hot-loop 1T={:>6.1} MiB/s ({:.2} us/sample, best case) | {} | {} | {} (acc={acc})",
            tok.vocab_size,
            load_ms,
            hot_mib_s,
            hot_us_sent,
            corpus_note,
            dom_counts.join(" "),
            gpu_note
        );
    }
}
