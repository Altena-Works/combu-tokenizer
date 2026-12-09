//! Benchmark and verify the 3 CTOK lineup sizes (`16k`, `32k`, `64k`) on Pure-Rust CPU
//! (plus optional CUDA GPU bit-exact parity check when `ctok_cuda.dll` is present).

use ctok::{CombuTok, CtokDirBasis, CtokScratch, CtokV2Encoded};
use ctok_cuda::CtokCudaEngine;
use std::time::Instant;

fn main() {
    let use_gpu = std::env::args().any(|a| a == "--gpu");
    let lineup = [
        ("16k", "models/ctok_16k/ctok_16k.ctok", "models/ctok_16k/ctok_16k.glyph"),
        ("32k", "models/ctok_32k/ctok_32k.ctok", "models/ctok_32k/ctok_32k.glyph"),
        ("64k", "models/ctok_64k/ctok_64k.ctok", "models/ctok_64k/ctok_64k.glyph"),
    ];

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

    println!("=== CTOK Lineup Benchmark (16k / 32k / 64k · ver=4) ===");
    for (label, ctok_p, glyph_p) in lineup {
        let t_l = Instant::now();
        let tok = CombuTok::load(ctok_p).unwrap_or_else(|e| panic!("load {ctok_p}: {e}"));
        let load_ms = t_l.elapsed().as_secs_f64() * 1e3;
        let dir = CtokDirBasis::load(glyph_p).unwrap_or_else(|e| panic!("load {glyph_p}: {e}"));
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
        let mb_s = ((total_bytes * iters) as f64 / 1_048_576.0) / el;
        let us_sent = (el * 1e6) / ((all_texts.len() * iters) as f64);

        let gpu_note = if use_gpu {
            match CtokCudaEngine::load(ctok_p, 0) {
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
            "  [{label}] V={:<5} load={:.2}ms | 1T={:>6.1} MB/s ({:.2} us/sent) | {} | {} (acc={acc})",
            tok.vocab_size,
            load_ms,
            mb_s,
            us_sent,
            dom_counts.join(" "),
            gpu_note
        );
    }
}
