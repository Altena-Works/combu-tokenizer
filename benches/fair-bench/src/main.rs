//! `ctok-fair-bench`: same-process CPU benchmark of `ctok` against the Rust Hugging Face
//! `tokenizers` crate.
//!
//! Every input is supplied on the command line (no machine-specific paths). Measurements:
//!   1. Cold load (`from_file` / `from_bytes`, median & p95)
//!   2. In-memory encode-only throughput at fixed thread counts (rayon pools of equal size)
//!   3. Single-sentence latency distribution (1 thread)
//!   4. Identical-pipeline JSONL -> 256-token shard packing (same reader / writer for all engines)
//!   5. Optional large-scale run (mean ± 95% CI over 5 runs)
//!   6. Per-domain compression (chars/token, bytes/token, fallback-token share)
//!   7. Exact ID parity for user-declared same-vocabulary pairs
//!   8. Lossless roundtrip + unpunctuated worst-case scaling
//!
//! Fairness rules applied here:
//!   * `ver = 4` CTOK models are measured through the lossless `encode_v2` path (IDs plus the
//!     `<UTF8_VEC>` codepoint side channel), not the IDs-only `encode` shortcut.
//!   * Both engines allocate their per-call output (`encode_v2` result / HF `Encoding`);
//!     HF uses `encode_fast(text, add_special_tokens = false)` and CTOK adds no special tokens.
//!   * HF tokenizers run their full pipeline (normalizer + pre-tokenizer + model); CTOK does no
//!     Unicode normalization. Token counts are therefore not expected to match across
//!     different tokenizers and are reported, not compared, unless a pair is declared same-vocab.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ctok::CombuTok;
use rayon::prelude::*;
use serde::Serialize;
use tokenizers::Tokenizer as HfTokenizer;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    percentile(vals, 0.5)
}

fn mean_ci95(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let m = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 {
        return (m, 0.0);
    }
    let var = vals.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    // t_{0.975, df=4} = 2.776 for n=5; fallback 1.96 for larger n
    let t_crit = match vals.len() {
        2 => 12.706,
        3 => 4.303,
        4 => 3.182,
        5 => 2.776,
        _ => 1.96,
    };
    (m, t_crit * (var / n).sqrt())
}

/// Fast zero-dependency JSON string field extractor (same logic as `pack_corpus_ctok.rs`)
fn extract_json_string_field(line: &str, key_pattern: &str) -> Option<String> {
    let b = line.as_bytes();
    let idx = line.find(key_pattern)?;
    let mut pos = idx + key_pattern.len();
    while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b':') {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    pos += 1;
    let mut out = String::with_capacity(line.len().saturating_sub(pos).min(1024));
    while pos < b.len() {
        let ch_b = b[pos];
        if ch_b == b'"' {
            return Some(out);
        }
        if ch_b == b'\\' && pos + 1 < b.len() {
            pos += 1;
            match b[pos] {
                b'"' => {
                    out.push('"');
                    pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    pos += 1;
                }
                b'/' => {
                    out.push('/');
                    pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    pos += 1;
                }
                b't' => {
                    out.push('\t');
                    pos += 1;
                }
                b'u' if pos + 4 < b.len() => {
                    let hex = std::str::from_utf8(&b[pos + 1..pos + 5]).ok()?;
                    let u1 = u16::from_str_radix(hex, 16).ok()?;
                    pos += 5;
                    if let Some(c) = char::from_u32(u1 as u32) {
                        out.push(c);
                    }
                }
                other => {
                    out.push(other as char);
                    pos += 1;
                }
            }
        } else {
            let start = pos;
            while pos < b.len() && b[pos] != b'"' && b[pos] != b'\\' {
                pos += 1;
            }
            if let Ok(s) = std::str::from_utf8(&b[start..pos]) {
                out.push_str(s);
            }
        }
    }
    None
}

// A handful of engines live for the whole run; boxing buys nothing.
#[allow(clippy::large_enum_variant)]
enum Engine {
    /// `fallback[id]` marks byte-fallback tokens (`ver <= 3`) or `<UTF8_VEC>` (`ver = 4`).
    Ctok {
        tok: CombuTok,
        fallback: Vec<bool>,
    },
    Hf(HfTokenizer),
}

fn ctok_engine(tok: CombuTok) -> Engine {
    let mut fallback = vec![false; tok.vocab_size];
    if tok.version >= 4 {
        if let Some(f) = fallback.get_mut(tok.utf8_vec_id as usize) {
            *f = true;
        }
    } else {
        for &b in tok.byte_to_tok.iter() {
            if let Some(f) = fallback.get_mut(b as usize) {
                *f = true;
            }
        }
    }
    Engine::Ctok { tok, fallback }
}

impl Engine {
    fn encode_ids(&self, s: &str, buf: &mut Vec<usize>) {
        buf.clear();
        match self {
            Engine::Ctok { tok, .. } if tok.version >= 4 => {
                let enc = tok.encode_v2(s);
                buf.extend(enc.ids.iter().map(|&x| x as usize));
            }
            Engine::Ctok { tok, .. } => tok.encode(s, buf),
            Engine::Hf(t) => {
                if let Ok(enc) = t.encode_fast(s, false) {
                    buf.extend(enc.get_ids().iter().map(|&x| x as usize));
                }
            }
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Engine::Ctok { tok, .. } => tok.vocab_size,
            Engine::Hf(t) => t.get_vocab_size(true),
        }
    }

    fn is_byte_fallback(&self, tid: usize) -> Option<bool> {
        match self {
            Engine::Ctok { fallback, .. } => Some(fallback.get(tid).copied().unwrap_or(false)),
            Engine::Hf(_) => None,
        }
    }

    /// Lossless roundtrip check (CTOK only).
    fn roundtrip_ok(&self, s: &str) -> Option<bool> {
        match self {
            Engine::Ctok { tok, .. } if tok.version >= 4 => {
                Some(tok.decode_v2(&tok.encode_v2(s)) == s)
            }
            Engine::Ctok { tok, .. } => Some(tok.decode(&tok.encode_vec(s)) == s),
            Engine::Hf(_) => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Output Structs
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ParityMismatch {
    line_idx: usize,
    text_sample: String,
    ctok_len: usize,
    hf_len: usize,
}

#[derive(Serialize)]
struct ParityResult {
    pair: String,
    lines_tested: usize,
    exact_id_match_lines: usize,
    exact_id_match_pct: f64,
    ctok_total_tokens: usize,
    hf_total_tokens: usize,
    token_diff: isize,
    sample_mismatches: Vec<ParityMismatch>,
}

#[derive(Serialize)]
struct ColdLoadResult {
    name: String,
    file_kb: f64,
    from_file_median_ms: f64,
    from_file_p95_ms: f64,
    from_bytes_median_ms: f64,
    from_bytes_p95_ms: f64,
}

#[derive(Serialize)]
struct EncodeSpeedRow {
    name: String,
    vocab_size: usize,
    threads: usize,
    median_sec: f64,
    utf8_mb_s: f64,
    mtok_s: f64,
    ns_per_char: f64,
    total_tokens: usize,
}

#[derive(Serialize)]
struct SentenceLatencyRow {
    name: String,
    n_sentences: usize,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    mean_us: f64,
}

#[derive(Serialize)]
struct SamePipeE2ERow {
    name: String,
    threads: usize,
    jsonl_mb: f64,
    median_sec: f64,
    jsonl_mb_s: f64,
    mtok_s: f64,
    packed_tokens: usize,
}

#[derive(Serialize)]
struct LargeScaleRow {
    name: String,
    threads: usize,
    lines: usize,
    jsonl_mb: f64,
    runs_sec: Vec<f64>,
    mean_sec: f64,
    ci95_sec: f64,
    mean_mb_s: f64,
    ci95_mb_s: f64,
    mean_mtok_s: f64,
}

#[derive(Serialize)]
struct DomainCompRow {
    domain: String,
    name: String,
    vocab_size: usize,
    chars: usize,
    utf8_bytes: usize,
    tokens: usize,
    chars_per_tok: f64,
    bytes_per_tok: f64,
    /// Share of fallback tokens (`<0xNN>` for `ver <= 3`, `<UTF8_VEC>` for `ver = 4`; each
    /// `<UTF8_VEC>` also carries a codepoint outside the ID stream). `None` for HF tokenizers.
    fallback_pct: Option<f64>,
}

#[derive(Serialize)]
struct ProbeRow {
    name: String,
    probes: Vec<(String, usize)>,
}

#[derive(Serialize)]
struct WorstCaseRow {
    name: String,
    pattern: String,
    char_len: usize,
    median_us: f64,
    ns_per_char: f64,
    out_tokens: usize,
}

#[derive(Serialize)]
struct RoundtripAudit {
    name: String,
    wiki_100k_tested: usize,
    wiki_100k_exact_pass: usize,
    edge_cases_tested: usize,
    edge_cases_exact_pass: usize,
    failed_edge_cases: Vec<String>,
}

#[derive(Serialize)]
struct BenchMeta {
    machine: String,
    corpus_file: String,
    corpus_lines: usize,
    corpus_chars: usize,
    corpus_utf8_bytes: usize,
    large_lines: usize,
    threads: Vec<usize>,
    ctok_measured_api: String,
    hf_measured_api: String,
}

#[derive(Serialize)]
struct FullReport {
    meta: BenchMeta,
    parity: Vec<ParityResult>,
    cold_load: Vec<ColdLoadResult>,
    encode_only_rust: Vec<EncodeSpeedRow>,
    sentence_latency_1t: Vec<SentenceLatencyRow>,
    same_pipeline_e2e_rust: Vec<SamePipeE2ERow>,
    large_scale_1m: Vec<LargeScaleRow>,
    multi_domain: Vec<DomainCompRow>,
    all_8_probes: Vec<ProbeRow>,
    roundtrip: Vec<RoundtripAudit>,
    worst_case_scaling: Vec<WorstCaseRow>,
}

// ---------------------------------------------------------------------------
// Benchmark Helpers
// ---------------------------------------------------------------------------

fn bench_encode_only(
    name: &str,
    eng: &Engine,
    texts: &[String],
    total_chars: usize,
    total_utf8: usize,
    threads: usize,
    runs: usize,
) -> EncodeSpeedRow {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let mut times = Vec::with_capacity(runs);
    let mut tot_toks = 0usize;
    for r in 0..=runs {
        let t0 = Instant::now();
        let toks: usize = pool.install(|| {
            let chunk_size = (texts.len() / (threads * 4).max(1)).max(256);
            texts
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut buf = Vec::with_capacity(256);
                    let mut acc = 0usize;
                    for s in chunk {
                        eng.encode_ids(s, &mut buf);
                        acc += buf.len();
                    }
                    acc
                })
                .sum()
        });
        let dt = t0.elapsed().as_secs_f64();
        if r > 0 {
            times.push(dt);
        }
        tot_toks = toks;
    }
    let med = median(&mut times);
    let utf8_mb = total_utf8 as f64 / (1024.0 * 1024.0);
    EncodeSpeedRow {
        name: name.to_string(),
        vocab_size: eng.vocab_size(),
        threads,
        median_sec: (med * 10000.0).round() / 10000.0,
        utf8_mb_s: ((utf8_mb / med) * 100.0).round() / 100.0,
        mtok_s: (((tot_toks as f64 / 1e6) / med) * 100.0).round() / 100.0,
        ns_per_char: (((med * 1e9) / total_chars as f64) * 100.0).round() / 100.0,
        total_tokens: tot_toks,
    }
}

fn bench_sentence_latency(name: &str, eng: &Engine, texts: &[String]) -> SentenceLatencyRow {
    let n = texts.len().min(10_000);
    let mut buf = Vec::with_capacity(256);
    // Warmup 500 sentences
    for s in &texts[..500.min(n)] {
        eng.encode_ids(s, &mut buf);
    }
    let mut lat_us = Vec::with_capacity(n);
    for s in &texts[..n] {
        let t0 = Instant::now();
        eng.encode_ids(s, &mut buf);
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mean = lat_us.iter().sum::<f64>() / lat_us.len() as f64;
    lat_us.sort_by(|a, b| a.total_cmp(b));
    SentenceLatencyRow {
        name: name.to_string(),
        n_sentences: n,
        p50_us: (percentile(&lat_us, 0.50) * 100.0).round() / 100.0,
        p95_us: (percentile(&lat_us, 0.95) * 100.0).round() / 100.0,
        p99_us: (percentile(&lat_us, 0.99) * 100.0).round() / 100.0,
        mean_us: (mean * 100.0).round() / 100.0,
    }
}

fn bench_same_pipeline_e2e(
    name: &str,
    eng: &Engine,
    jsonl_path: &Path,
    out_dir: &Path,
    threads: usize,
    runs: usize,
) -> (Vec<f64>, usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    fs::create_dir_all(out_dir).unwrap();
    let use_u32 = eng.vocab_size() > 65535;
    let mut times = Vec::with_capacity(runs);
    let mut packed_toks = 0usize;

    for r in 0..=runs {
        let t0 = Instant::now();
        let fin = BufReader::with_capacity(4 * 1024 * 1024, File::open(jsonl_path).unwrap());
        let mut f_tok = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(out_dir.join("packed_tokens.bin")).unwrap(),
        );
        let mut f_rst = BufWriter::with_capacity(
            2 * 1024 * 1024,
            File::create(out_dir.join("packed_resets.u8")).unwrap(),
        );

        let mut batch: Vec<String> = Vec::with_capacity(65_536);
        let mut carry_t: Vec<u32> = Vec::with_capacity(256);
        let mut carry_r: Vec<u8> = Vec::with_capacity(256);
        let mut blocks = 0usize;

        let flush = |batch: &mut Vec<String>,
                     carry_t: &mut Vec<u32>,
                     carry_r: &mut Vec<u8>,
                     f_tok: &mut BufWriter<File>,
                     f_rst: &mut BufWriter<File>,
                     blocks: &mut usize| {
            let chunk_sz = (batch.len() / (threads * 2).max(1)).max(128);
            let encoded_chunks: Vec<(Vec<u32>, Vec<u8>)> = pool.install(|| {
                batch
                    .par_chunks(chunk_sz)
                    .map(|sl| {
                        let mut tids = Vec::with_capacity(sl.len() * 32);
                        let mut rsts = Vec::with_capacity(sl.len() * 32);
                        let mut buf = Vec::with_capacity(256);
                        for s in sl {
                            eng.encode_ids(s, &mut buf);
                            if buf.is_empty() {
                                continue;
                            }
                            tids.push(1);
                            rsts.push(1);
                            for &id in &buf {
                                tids.push(id as u32);
                                rsts.push(0);
                            }
                            tids.push(3);
                            rsts.push(0);
                        }
                        (tids, rsts)
                    })
                    .collect()
            });
            for (tids, rsts) in encoded_chunks {
                carry_t.extend_from_slice(&tids);
                carry_r.extend_from_slice(&rsts);
            }
            let n_blk = carry_t.len() / 256;
            if n_blk > 0 {
                let cut = n_blk * 256;
                if use_u32 {
                    let mut bytes = Vec::with_capacity(cut * 4);
                    for &v in &carry_t[..cut] {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    f_tok.write_all(&bytes).unwrap();
                } else {
                    let mut bytes = Vec::with_capacity(cut * 2);
                    for &v in &carry_t[..cut] {
                        bytes.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                    f_tok.write_all(&bytes).unwrap();
                }
                f_rst.write_all(&carry_r[..cut]).unwrap();
                carry_t.drain(..cut);
                carry_r.drain(..cut);
                *blocks += n_blk;
            }
            batch.clear();
        };

        for line in fin.lines() {
            let line = line.unwrap();
            if let Some(txt) = extract_json_string_field(&line, "\"text\"") {
                if !txt.is_empty() {
                    batch.push(txt);
                    if batch.len() >= 65_536 {
                        flush(
                            &mut batch,
                            &mut carry_t,
                            &mut carry_r,
                            &mut f_tok,
                            &mut f_rst,
                            &mut blocks,
                        );
                    }
                }
            }
        }
        if !batch.is_empty() {
            flush(
                &mut batch,
                &mut carry_t,
                &mut carry_r,
                &mut f_tok,
                &mut f_rst,
                &mut blocks,
            );
        }
        f_tok.flush().unwrap();
        f_rst.flush().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        if r > 0 {
            times.push(dt);
        }
        packed_toks = blocks * 256;
    }
    let _ = name;
    (times, packed_toks)
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

const USAGE: &str = "Usage: ctok-fair-bench --corpus <file.jsonl|file.txt> [options]

  --corpus <path>            JSONL (string field, see --json-field) or plain text (one sentence per line)
  --json-field <name>        JSONL field holding the text (default: text)
  --lines <N>                sentences used for most experiments (default: 100000)
  --large-lines <N>          lines for the large-scale run, 0 = skip (default: 0)
  --ctok <name>=<model.ctok> CTOK model (repeatable; default: the bundled 16k/32k/64k models)
  --hf <name>=<tokenizer.json>  Hugging Face tokenizer baseline (repeatable)
  --same-vocab <ctok>=<hf>   declare a same-vocabulary pair for exact ID parity (repeatable)
  --domain <name>=<lines.txt>   extra compression domain, one sample per line (repeatable)
  --threads <a,b,c>          thread counts (default: 1,4,16)
  --machine <text>           free-form hardware description stored in the JSON
  --out <path>               output JSON (default: ctok_fair_results.json)";

struct Args {
    corpus: PathBuf,
    json_field: String,
    lines: usize,
    large_lines: usize,
    ctok: Vec<(String, PathBuf)>,
    hf: Vec<(String, PathBuf)>,
    same_vocab: Vec<(String, String)>,
    domains: Vec<(String, PathBuf)>,
    threads: Vec<usize>,
    machine: String,
    out: PathBuf,
}

fn die(msg: &str) -> ! {
    eprintln!("Error: {msg}\n\n{USAGE}");
    std::process::exit(2);
}

fn split_kv(v: &str) -> (String, String) {
    match v.split_once('=') {
        Some((k, val)) if !k.is_empty() && !val.is_empty() => (k.to_string(), val.to_string()),
        _ => die(&format!("expected <name>=<value>, got '{v}'")),
    }
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        corpus: PathBuf::new(),
        json_field: "text".into(),
        lines: 100_000,
        large_lines: 0,
        ctok: Vec::new(),
        hf: Vec::new(),
        same_vocab: Vec::new(),
        domains: Vec::new(),
        threads: vec![1, 4, 16],
        machine: "unspecified".into(),
        out: PathBuf::from("ctok_fair_results.json"),
    };
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let Some(val) = argv.get(i + 1) else {
            die(&format!("missing value for {flag}"))
        };
        let num = |v: &str| {
            v.parse::<usize>()
                .unwrap_or_else(|_| die(&format!("invalid number for {flag}: {v}")))
        };
        match flag {
            "--corpus" => a.corpus = PathBuf::from(val),
            "--json-field" => a.json_field = val.clone(),
            "--lines" => a.lines = num(val),
            "--large-lines" => a.large_lines = num(val),
            "--ctok" => {
                let (k, v) = split_kv(val);
                a.ctok.push((k, PathBuf::from(v)));
            }
            "--hf" => {
                let (k, v) = split_kv(val);
                a.hf.push((k, PathBuf::from(v)));
            }
            "--same-vocab" => a.same_vocab.push(split_kv(val)),
            "--domain" => {
                let (k, v) = split_kv(val);
                a.domains.push((k, PathBuf::from(v)));
            }
            "--threads" => a.threads = val.split(',').map(|t| num(t.trim())).collect(),
            "--machine" => a.machine = val.clone(),
            "--out" => a.out = PathBuf::from(val),
            _ => die(&format!("unknown option {flag}")),
        }
        i += 2;
    }
    if a.corpus.as_os_str().is_empty() {
        die("--corpus is required");
    }
    if a.threads.is_empty() || a.threads.contains(&0) {
        die("--threads must list positive integers");
    }
    if a.ctok.is_empty() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for size in ["8k", "16k", "32k", "64k", "128k"] {
            let p = root.join(format!("models/ctok_{size}/ctok_{size}.ctok"));
            if p.exists() {
                a.ctok.push((format!("ctok_{size}"), p));
            }
        }
    }
    a
}

/// Reads up to `max` non-empty texts (JSONL field or plain lines).
fn read_texts(path: &Path, json_field: &str, max: usize) -> Vec<String> {
    let f =
        File::open(path).unwrap_or_else(|e| die(&format!("cannot open {}: {e}", path.display())));
    let is_jsonl = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    let key = format!("\"{json_field}\"");
    let mut out = Vec::new();
    for ln in BufReader::with_capacity(4 * 1024 * 1024, f).lines() {
        if out.len() >= max {
            break;
        }
        let ln = ln.unwrap_or_else(|e| die(&format!("read error in {}: {e}", path.display())));
        let txt = if is_jsonl {
            extract_json_string_field(&ln, &key)
        } else {
            Some(ln)
        };
        if let Some(t) = txt {
            let t = t.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
    }
    out
}

fn write_jsonl(path: &Path, texts: &[String]) -> f64 {
    let mut f = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path).unwrap());
    for s in texts {
        writeln!(f, "{}", serde_json::json!({ "text": s })).unwrap();
    }
    f.flush().unwrap();
    path.metadata().unwrap().len() as f64 / (1024.0 * 1024.0)
}

fn main() {
    let args = parse_args();
    let tmp_dir = std::env::temp_dir().join("ctok_fair_bench_tmp");
    fs::create_dir_all(&tmp_dir).unwrap();

    // -----------------------------------------------------------------------
    // 0. Corpus
    // -----------------------------------------------------------------------
    let want = args.lines.max(args.large_lines);
    let all_texts = read_texts(&args.corpus, &args.json_field, want);
    let texts: Vec<String> = all_texts.iter().take(args.lines).cloned().collect();
    if texts.is_empty() {
        die("corpus produced no texts");
    }
    let chars: usize = texts.iter().map(|s| s.chars().count()).sum();
    let utf8: usize = texts.iter().map(String::len).sum();
    let jsonl_main = tmp_dir.join("bench_main.jsonl");
    let jsonl_main_mb = write_jsonl(&jsonl_main, &texts);
    let large = if args.large_lines > 0 {
        let p = tmp_dir.join("bench_large.jsonl");
        let mb = write_jsonl(&p, &all_texts[..all_texts.len().min(args.large_lines)]);
        Some((p, mb, all_texts.len().min(args.large_lines)))
    } else {
        None
    };
    println!(
        "[PREP] {} texts, {} chars, {:.2} MiB UTF-8 ({:.2} MiB JSONL){}",
        texts.len(),
        chars,
        utf8 as f64 / 1048576.0,
        jsonl_main_mb,
        large
            .as_ref()
            .map(|(_, mb, n)| format!(" | large: {n} lines ({mb:.2} MiB JSONL)"))
            .unwrap_or_default()
    );

    // -----------------------------------------------------------------------
    // 1. Cold load
    // -----------------------------------------------------------------------
    println!("\n=== Cold load (median of up to 20 runs) ===");
    let mut specs: Vec<(String, PathBuf, bool)> = Vec::new();
    specs.extend(args.ctok.iter().map(|(n, p)| (n.clone(), p.clone(), true)));
    specs.extend(args.hf.iter().map(|(n, p)| (n.clone(), p.clone(), false)));
    let mut cold_load_rows = Vec::new();
    for (name, path, is_ctok) in &specs {
        let raw_bytes =
            fs::read(path).unwrap_or_else(|e| die(&format!("cannot read {}: {e}", path.display())));
        let file_kb = (raw_bytes.len() as f64 / 1024.0 * 10.0).round() / 10.0;
        let iters = if raw_bytes.len() > 2_000_000 { 7 } else { 20 };
        let mut t_file = Vec::with_capacity(iters);
        let mut t_bytes = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            if *is_ctok {
                let _ = CombuTok::load(path).unwrap();
            } else {
                let _ = HfTokenizer::from_file(path).unwrap();
            }
            t_file.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            if *is_ctok {
                let _ = CombuTok::from_bytes(&raw_bytes).unwrap();
            } else {
                let _ = HfTokenizer::from_bytes(&raw_bytes).unwrap();
            }
            t_bytes.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        t_file.sort_by(|a, b| a.total_cmp(b));
        t_bytes.sort_by(|a, b| a.total_cmp(b));
        let row = ColdLoadResult {
            name: name.clone(),
            file_kb,
            from_file_median_ms: (percentile(&t_file, 0.5) * 1000.0).round() / 1000.0,
            from_file_p95_ms: (percentile(&t_file, 0.95) * 1000.0).round() / 1000.0,
            from_bytes_median_ms: (percentile(&t_bytes, 0.5) * 1000.0).round() / 1000.0,
            from_bytes_p95_ms: (percentile(&t_bytes, 0.95) * 1000.0).round() / 1000.0,
        };
        println!(
            "  {:28} | {:8.1} KB | from_file={:7.3} ms (p95 {:7.3}) | from_bytes={:7.3} ms",
            row.name,
            row.file_kb,
            row.from_file_median_ms,
            row.from_file_p95_ms,
            row.from_bytes_median_ms
        );
        cold_load_rows.push(row);
    }

    let engines: Vec<(String, Engine)> = specs
        .iter()
        .map(|(n, p, is_ctok)| {
            let e = if *is_ctok {
                ctok_engine(CombuTok::load(p).unwrap())
            } else {
                Engine::Hf(HfTokenizer::from_file(p).unwrap())
            };
            (n.clone(), e)
        })
        .collect();
    let find = |name: &str| -> &Engine {
        &engines
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| {
                die(&format!(
                    "--same-vocab refers to unknown tokenizer '{name}'"
                ))
            })
            .1
    };
    let is_ctok = |e: &Engine| matches!(e, Engine::Ctok { .. });

    // -----------------------------------------------------------------------
    // 2. Same-vocabulary exact ID parity (only for declared pairs)
    // -----------------------------------------------------------------------
    println!("\n=== Same-vocabulary exact ID parity ===");
    let mut parity_rows = Vec::new();
    for (c_name, h_name) in &args.same_vocab {
        let (ce, he) = (find(c_name), find(h_name));
        let mut exact = 0usize;
        let (mut ctok_tot, mut hf_tot) = (0usize, 0usize);
        let mut samples = Vec::new();
        let (mut b1, mut b2) = (Vec::with_capacity(256), Vec::with_capacity(256));
        for (idx, s) in texts.iter().enumerate() {
            ce.encode_ids(s, &mut b1);
            he.encode_ids(s, &mut b2);
            ctok_tot += b1.len();
            hf_tot += b2.len();
            if b1 == b2 {
                exact += 1;
            } else if samples.len() < 8 {
                samples.push(ParityMismatch {
                    line_idx: idx,
                    text_sample: s.chars().take(48).collect(),
                    ctok_len: b1.len(),
                    hf_len: b2.len(),
                });
            }
        }
        let pct = (10000.0 * exact as f64 / texts.len() as f64).round() / 100.0;
        let diff = ctok_tot as isize - hf_tot as isize;
        println!(
            "  {c_name} vs {h_name} | exact={exact}/{} ({pct:.2}%) | token diff={diff:+}",
            texts.len()
        );
        parity_rows.push(ParityResult {
            pair: format!("{c_name} vs {h_name}"),
            lines_tested: texts.len(),
            exact_id_match_lines: exact,
            exact_id_match_pct: pct,
            ctok_total_tokens: ctok_tot,
            hf_total_tokens: hf_tot,
            token_diff: diff,
            sample_mismatches: samples,
        });
    }

    // -----------------------------------------------------------------------
    // 3. Encode-only throughput
    // -----------------------------------------------------------------------
    println!(
        "\n=== In-memory encode-only ({:?} threads, median of 3 after 1 warmup) ===",
        args.threads
    );
    let mut encode_rows = Vec::new();
    for &threads in &args.threads {
        for (name, eng) in &engines {
            let row = bench_encode_only(name, eng, &texts, chars, utf8, threads, 3);
            println!(
                "  {:28} | {:2}T | {:.4}s | {:7.1} MB/s | {:6.2} Mtok/s | {:6.1} ns/ch",
                row.name, row.threads, row.median_sec, row.utf8_mb_s, row.mtok_s, row.ns_per_char
            );
            encode_rows.push(row);
        }
    }

    // -----------------------------------------------------------------------
    // 4. Single-sentence latency
    // -----------------------------------------------------------------------
    println!("\n=== Single-sentence latency (1T, first 10,000 texts) ===");
    let mut lat_rows = Vec::new();
    for (name, eng) in &engines {
        let row = bench_sentence_latency(name, eng, &texts);
        println!(
            "  {:28} | p50={:6.2} us | p95={:6.2} us | p99={:7.2} us | mean={:6.2} us",
            row.name, row.p50_us, row.p95_us, row.p99_us, row.mean_us
        );
        lat_rows.push(row);
    }

    // -----------------------------------------------------------------------
    // 5. Identical-pipeline JSONL -> shard packing
    // -----------------------------------------------------------------------
    let e2e_threads = [
        *args.threads.iter().min().unwrap(),
        *args.threads.iter().max().unwrap(),
    ];
    println!("\n=== Identical-pipeline JSONL -> shards ({e2e_threads:?} threads) ===");
    let mut e2e_rows = Vec::new();
    for threads in e2e_threads
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
    {
        for (name, eng) in &engines {
            let (mut ts, ptoks) = bench_same_pipeline_e2e(
                name,
                eng,
                &jsonl_main,
                &tmp_dir.join("e2e_out"),
                threads,
                3,
            );
            let med = median(&mut ts);
            let row = SamePipeE2ERow {
                name: name.clone(),
                threads,
                jsonl_mb: (jsonl_main_mb * 100.0).round() / 100.0,
                median_sec: (med * 10000.0).round() / 10000.0,
                jsonl_mb_s: ((jsonl_main_mb / med) * 100.0).round() / 100.0,
                mtok_s: (((ptoks as f64 / 1e6) / med) * 100.0).round() / 100.0,
                packed_tokens: ptoks,
            };
            println!(
                "  {:28} | {:2}T | {:.4}s | {:7.1} MB/s (JSONL) | {:6.2} Mtok/s",
                row.name, row.threads, row.median_sec, row.jsonl_mb_s, row.mtok_s
            );
            e2e_rows.push(row);
        }
    }

    // -----------------------------------------------------------------------
    // 6. Optional large-scale run
    // -----------------------------------------------------------------------
    let mut large_rows = Vec::new();
    if let Some((path, mb, n)) = &large {
        let threads = e2e_threads[1];
        println!("\n=== Large-scale {n} lines ({mb:.1} MiB JSONL, {threads}T, 5 runs, 95% CI) ===");
        for (name, eng) in &engines {
            let (ts, ptoks) =
                bench_same_pipeline_e2e(name, eng, path, &tmp_dir.join("e2e_large"), threads, 5);
            let (m_s, ci_s) = mean_ci95(&ts);
            let mb_vals: Vec<f64> = ts.iter().map(|&t| mb / t).collect();
            let (m_mb, ci_mb) = mean_ci95(&mb_vals);
            let m_mtok = (ptoks as f64 / 1e6) / m_s;
            println!("  {name:28} | {m_s:.3} ± {ci_s:.3}s | {m_mb:6.1} ± {ci_mb:4.1} MB/s | {m_mtok:5.2} Mtok/s");
            large_rows.push(LargeScaleRow {
                name: name.clone(),
                threads,
                lines: *n,
                jsonl_mb: (mb * 100.0).round() / 100.0,
                runs_sec: ts.iter().map(|x| (x * 10000.0).round() / 10000.0).collect(),
                mean_sec: (m_s * 10000.0).round() / 10000.0,
                ci95_sec: (ci_s * 10000.0).round() / 10000.0,
                mean_mb_s: (m_mb * 100.0).round() / 100.0,
                ci95_mb_s: (ci_mb * 100.0).round() / 100.0,
                mean_mtok_s: (m_mtok * 100.0).round() / 100.0,
            });
        }
    }

    // -----------------------------------------------------------------------
    // 7. Per-domain compression
    // -----------------------------------------------------------------------
    println!("\n=== Per-domain compression ===");
    let mut domain_sets: Vec<(String, Vec<String>)> =
        vec![("main_corpus".to_string(), texts.clone())];
    for (dname, dpath) in &args.domains {
        domain_sets.push((
            dname.clone(),
            read_texts(dpath, &args.json_field, usize::MAX),
        ));
    }
    let mut domain_rows = Vec::new();
    for (dname, lines) in &domain_sets {
        let d_chars: usize = lines.iter().map(|s| s.chars().count()).sum();
        let d_bytes: usize = lines.iter().map(String::len).sum();
        println!(
            "  -- {dname} ({} lines, {d_chars} chars, {d_bytes} bytes) --",
            lines.len()
        );
        for (name, eng) in &engines {
            let (mut toks, mut fb) = (0usize, 0usize);
            let mut buf = Vec::with_capacity(256);
            for s in lines {
                eng.encode_ids(s, &mut buf);
                toks += buf.len();
                fb += buf
                    .iter()
                    .filter(|&&id| eng.is_byte_fallback(id) == Some(true))
                    .count();
            }
            let cpt = (d_chars as f64 / toks.max(1) as f64 * 1000.0).round() / 1000.0;
            let bpt = (d_bytes as f64 / toks.max(1) as f64 * 1000.0).round() / 1000.0;
            let fb_pct =
                is_ctok(eng).then(|| (10000.0 * fb as f64 / toks.max(1) as f64).round() / 100.0);
            println!("    {name:28} | toks={toks:9} | {cpt:.3} ch/tok | {bpt:.3} B/tok | fallback={fb_pct:?}%");
            domain_rows.push(DomainCompRow {
                domain: dname.clone(),
                name: name.clone(),
                vocab_size: eng.vocab_size(),
                chars: d_chars,
                utf8_bytes: d_bytes,
                tokens: toks,
                chars_per_tok: cpt,
                bytes_per_tok: bpt,
                fallback_pct: fb_pct,
            });
        }
    }

    // Fixed probe phrases (all reported).
    let probes = [
        "思います",
        "あります",
        "しました",
        "という",
        "について",
        "ことができます",
        "よろしくお願いいたします",
        "﨑山髙橋齋藤",
    ];
    let mut probe_rows = Vec::new();
    for (name, eng) in &engines {
        let mut buf = Vec::new();
        let res = probes
            .iter()
            .map(|&p| {
                eng.encode_ids(p, &mut buf);
                (p.to_string(), buf.len())
            })
            .collect();
        probe_rows.push(ProbeRow {
            name: name.clone(),
            probes: res,
        });
    }

    // -----------------------------------------------------------------------
    // 8A. Lossless roundtrip (CTOK)
    // -----------------------------------------------------------------------
    println!("\n=== Lossless roundtrip (CTOK) ===");
    let edge_cases = [
        (
            "NFD combining dakuten",
            "か\u{3099}き\u{3099}く\u{3099}け\u{3099}こ\u{3099}",
        ),
        ("IVS selector", "葛\u{E0100}飾区・辻\u{E0101}さん"),
        ("CJK Ext-B", "𰻞𰻞亭・𩸽・𠮟る・𪚲"),
        ("CRLF & tabs", "line1\r\nline2\tindented\r\n"),
        ("ZWJ emoji family", "日本語👨‍👩‍👧‍👦テスト🚀✨"),
        ("Zero-width chars", "ゼロ幅\u{200B}スペース\u{FEFF}BOM"),
        ("Fullwidth ASCII/Digits", "ＡＢＣ１２３！＠＃　全角スペース"),
        ("Compatibility Ideographs", "社祈祐祖祝禍髙﨑鷗醬蠟"),
    ];
    let mut roundtrip_rows = Vec::new();
    for (name, eng) in engines.iter().filter(|(_, e)| is_ctok(e)) {
        let pass = texts
            .iter()
            .filter(|s| eng.roundtrip_ok(s) == Some(true))
            .count();
        let failed: Vec<String> = edge_cases
            .iter()
            .filter(|(_, s)| eng.roundtrip_ok(s) != Some(true))
            .map(|(n, _)| (*n).to_string())
            .collect();
        println!(
            "  {name:28} | corpus={pass}/{} | edge_cases={}/{} | failed={failed:?}",
            texts.len(),
            edge_cases.len() - failed.len(),
            edge_cases.len()
        );
        roundtrip_rows.push(RoundtripAudit {
            name: name.clone(),
            wiki_100k_tested: texts.len(),
            wiki_100k_exact_pass: pass,
            edge_cases_tested: edge_cases.len(),
            edge_cases_exact_pass: edge_cases.len() - failed.len(),
            failed_edge_cases: failed,
        });
    }

    // -----------------------------------------------------------------------
    // 8B. Unpunctuated worst-case scaling
    // -----------------------------------------------------------------------
    println!("\n=== Unpunctuated scaling (64 .. 8,192 chars) ===");
    let mut wc_rows = Vec::new();
    let seed_ja = "東京都渋谷区にある株式会社システム開発部の担当者が新しい日本語変換エンジンの高速化手法を検証した";
    for (pat_name, base_unit) in [
        ("unpunctuated_ja_prose", seed_ja),
        ("repeated_hiragana", "あいうえお"),
    ] {
        for &target_chars in &[64usize, 256, 1024, 4096, 8192] {
            let s: String = base_unit.chars().cycle().take(target_chars).collect();
            for (name, eng) in &engines {
                let mut buf = Vec::with_capacity(target_chars);
                eng.encode_ids(&s, &mut buf);
                let iters = if target_chars >= 4096 { 5 } else { 11 };
                let mut times_us: Vec<f64> = (0..iters)
                    .map(|_| {
                        let t0 = Instant::now();
                        eng.encode_ids(&s, &mut buf);
                        t0.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                let med_us = median(&mut times_us);
                let ns_ch = (med_us * 1000.0) / target_chars as f64;
                println!("  {pat_name:22} | len={target_chars:5} | {name:28} | {med_us:9.1} us | {ns_ch:7.1} ns/ch | toks={}", buf.len());
                wc_rows.push(WorstCaseRow {
                    name: name.clone(),
                    pattern: pat_name.to_string(),
                    char_len: target_chars,
                    median_us: (med_us * 10.0).round() / 10.0,
                    ns_per_char: (ns_ch * 10.0).round() / 10.0,
                    out_tokens: buf.len(),
                });
            }
        }
    }

    let report = FullReport {
        meta: BenchMeta {
            machine: args.machine.clone(),
            corpus_file: args
                .corpus
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default(),
            corpus_lines: texts.len(),
            corpus_chars: chars,
            corpus_utf8_bytes: utf8,
            large_lines: large.as_ref().map_or(0, |(_, _, n)| *n),
            threads: args.threads.clone(),
            ctok_measured_api: "ver=4: CombuTok::encode_v2 (lossless, allocates per call); ver<=3: CombuTok::encode".into(),
            hf_measured_api: "tokenizers::Tokenizer::encode_fast(text, false)".into(),
        },
        parity: parity_rows,
        cold_load: cold_load_rows,
        encode_only_rust: encode_rows,
        sentence_latency_1t: lat_rows,
        same_pipeline_e2e_rust: e2e_rows,
        large_scale_1m: large_rows,
        multi_domain: domain_rows,
        all_8_probes: probe_rows,
        roundtrip: roundtrip_rows,
        worst_case_scaling: wc_rows,
    };
    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).unwrap();
        }
    }
    fs::write(&args.out, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("\nSaved benchmark JSON -> {}", args.out.display());
}
