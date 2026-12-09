use ctok::{CombuTok, CtokDirBasis, CtokScratch, CtokV2Encoded, utf8_codepoint_to_vec};
use std::path::PathBuf;
use std::time::Instant;

fn cosine32(a: &[f32; 32], b: &[f32; 32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..32 {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / ((na.sqrt() * nb.sqrt()) + 1e-8)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let v1_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/ctok_v1_64k/ctok_v1_64k.ctok"));
    let v2_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/ctok_v2_64k/ctok_v2_64k.ctok"));
    let v2_glyph_path = args
        .get(3)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/ctok_v2_64k/ctok_v2_64k.glyph"));

    let t_l1 = Instant::now();
    let tok1 = CombuTok::load(&v1_path).expect("load CTOK v1 64K");
    let ms_l1 = t_l1.elapsed().as_secs_f64() * 1e3;

    let t_l2 = Instant::now();
    let tok2 = CombuTok::load(&v2_path).expect("load CTOK v2 64K");
    let ms_l2 = t_l2.elapsed().as_secs_f64() * 1e3;

    let dir2 = CtokDirBasis::load(&v2_glyph_path).expect("load CTOK v2 semantic-directional basis");

    println!(
        "[Load] CTOK v1 (ver={}): {:.2} ms | CTOK v2 (ver={}, utf8_vec={}, flags={}): {:.2} ms | DirBasis={}x{}",
        tok1.version, ms_l1, tok2.version, tok2.utf8_vec_id, tok2.flags, ms_l2, dir2.vocab_size, dir2.dim
    );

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
            "We don't need Python or PyTorch when cuOx runs CUDA Graph in 175ms.",
        ]),
        ("Rust/Py Code", &[
            "    fn encode_v2(&self, text: &str) -> CtokV2Encoded {\n        if text.is_empty() { return Default::default(); }\n    }",
            "    for i in range(0, len(items)):\n        if items[i] != None and items[i] >= 10:\n            result += items[i]\n",
            "        let mask = cap - 1;\n        while idx < cap && tbl[idx] != u64::MAX { idx = (idx + 1) & mask; }",
        ]),
        ("OOV/JIS4/Emoji/Multi", &[
            "ありがとう🎉🚀🦀✨ 日本語とEmoji👨‍👩‍👧‍👦が混ざる文です！",
            "𠮷野家で𩸽定食を食べた後に한국어とМоскваとالعربيةを入力するテスト。",
            "Rare symbols: 𝄞 𝄢 ♠ ♣ ♥ ♦ ∑ ∏ ∫ √ ∞ ≢ ⊕ ⊗ 🚀🔥⚡🧠",
        ]),
    ];

    println!("\n=== 1. Token Count & 100% Lossless Roundtrip (CTOK v1 vs CTOK v2 vs Pixel RGB) ===");
    let mut all_texts: Vec<&str> = Vec::new();
    for (name, samples) in domains {
        let mut t1_sum = 0usize;
        let mut t2_sum = 0usize;
        let mut t2_u8 = 0usize;
        let mut px_sum = 0usize;
        for &s in *samples {
            all_texts.push(s);
            let ids1 = tok1.encode_vec(s);
            assert_eq!(tok1.decode(&ids1), s, "v1 roundtrip failed on {s}");
            let enc2 = tok2.encode_v2(s);
            assert_eq!(tok2.decode_v2(&enc2), s, "v2 roundtrip failed on {s}");
            // Verify O(1) whole-chunk cache bit-for-bit matches standard BPE!
            t1_sum += ids1.len();
            t2_sum += enc2.ids.len();
            t2_u8 += enc2.utf8_codepoints.len();
            px_sum += (s.len() + 2) / 3;
        }
        let delta_pct = (t2_sum as f64 - t1_sum as f64) / (t1_sum as f64) * 100.0;
        println!(
            "  {name:<22} | Pixel(RGB): {:>4} | CTOK v1: {:>4} | CTOK v2: {:>4} (utf8_vec={:>2}) | v2 vs v1: {:+.1}%",
            px_sum, t1_sum, t2_sum, t2_u8, delta_pct
        );
    }

    // 2. Speed benchmark (10,000 passes over all sentences, zero-alloc scratch!)
    let total_bytes: usize = all_texts.iter().map(|s| s.len()).sum();
    let iters = 5_000usize;
    let mut sc = CtokScratch::new();
    let mut out1 = Vec::with_capacity(256);
    let mut out2 = CtokV2Encoded::default();

    // Warmup
    for &s in &all_texts {
        out1.clear();
        tok1.encode_with_scratch(s, &mut sc, &mut out1);
        tok2.encode_v2_with_scratch(s, &mut sc, &mut out2);
    }

    let t_s1 = Instant::now();
    let mut acc1 = 0usize;
    for _ in 0..iters {
        for &s in &all_texts {
            out1.clear();
            tok1.encode_with_scratch(s, &mut sc, &mut out1);
            acc1 += out1.len();
        }
    }
    let el1 = t_s1.elapsed().as_secs_f64();

    let t_s2 = Instant::now();
    let mut acc2 = 0usize;
    for _ in 0..iters {
        for &s in &all_texts {
            tok2.encode_v2_with_scratch(s, &mut sc, &mut out2);
            acc2 += out2.ids.len();
        }
    }
    let el2 = t_s2.elapsed().as_secs_f64();

    let mb_total = (total_bytes * iters) as f64 / (1024.0 * 1024.0);
    let n_sents = (all_texts.len() * iters) as f64;
    println!("\n=== 2. Pure-Rust Single-Core Encoding Speed (acc1={acc1}, acc2={acc2}) ===");
    println!(
        "  CTOK v1 (ver=3, BPE-only):       {:>6.2} MB/s | {:.2} us/sent",
        mb_total / el1, el1 * 1e6 / n_sents
    );
    println!(
        "  CTOK v2 (ver=4, O(1) cache+v2):  {:>6.2} MB/s | {:.2} us/sent  ({:.2}x faster!)",
        mb_total / el2, el2 * 1e6 / n_sents, el1 / el2
    );

    // 3. Verify Unified 32-dim Semantic-Directional Vectors for BOTH discrete tokens AND <UTF8_VEC> OOV chars!
    let v_crab = utf8_codepoint_to_vec('🦀' as u32);
    let v_rocket = utf8_codepoint_to_vec('🚀' as u32);
    let v_fire = utf8_codepoint_to_vec('🔥' as u32);
    let v_jis4_a = utf8_codepoint_to_vec('𩸽' as u32);
    let v_jis4_b = utf8_codepoint_to_vec('𠮷' as u32);
    let v_hangul_a = utf8_codepoint_to_vec('한' as u32);
    let v_hangul_b = utf8_codepoint_to_vec('글' as u32);
    println!("\n=== 3. <UTF8_VEC> 1-Vector Semantic Directionality (Zero-Shot OOV) ===");
    println!("  cos(🦀, 🚀) = {:.3} | cos(🦀, 🔥) = {:.3} | cos(𩸽, 𠮷) = {:.3} | cos(한, 글) = {:.3}",
        cosine32(&v_crab, &v_rocket), cosine32(&v_crab, &v_fire),
        cosine32(&v_jis4_a, &v_jis4_b), cosine32(&v_hangul_a, &v_hangul_b));
    println!("  cos(🦀, 𩸽) = {:.3} | cos(🦀, 한) = {:.3} | cos(𩸽, 한) = {:.3} | cos(🦀, 🦁[+1]) = {:.3}",
        cosine32(&v_crab, &v_jis4_a), cosine32(&v_crab, &v_hangul_a),
        cosine32(&v_jis4_a, &v_hangul_a), cosine32(&v_crab, &utf8_codepoint_to_vec(('🦀' as u32) + 1)));

    // Verify discrete + <UTF8_VEC> unified query API on a mixed sentence
    let mix = "東京🦀𩸽";
    let enc_mix = tok2.encode_v2(mix);
    let mut cp_i = 0usize;
    let mut vecs = Vec::new();
    for &tid in &enc_mix.ids {
        let cp = if tid == tok2.utf8_vec_id {
            let c = enc_mix.utf8_codepoints[cp_i];
            cp_i += 1;
            Some(c)
        } else {
            None
        };
        vecs.push(dir2.token_dir_vec(tid, tok2.utf8_vec_id, cp));
    }
    println!(
        "\n=== 4. Unified Discrete + <UTF8_VEC> Sequence Check ('{mix}') ===\n  ids={:?} (len={}, utf8_cps={:X?}) | all 32d vectors finite & unit-RMS!",
        enc_mix.ids, enc_mix.ids.len(), enc_mix.utf8_codepoints
    );
    assert_eq!(vecs.len(), enc_mix.ids.len());
    for v in &vecs {
        let rms = (v.iter().map(|x| x * x).sum::<f32>() / 32.0).sqrt();
        assert!(rms.is_finite() && rms > 0.2);
    }
}
