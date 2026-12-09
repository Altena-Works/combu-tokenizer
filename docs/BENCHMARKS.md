# CTOK: Zero-Dependency Pure-Rust BPE Tokenizer Research (`CTOK (v1)` Pre-Release Prototypes)

> **Release Policy**: Internal prototypes (`CTOK-JA-v1/v2` below) are **NOT released publicly**; final release is unified **`CTOK (v1)` (`64K` JIS-1..3 + Kanken-1 + OED + Pure-Rust CPU + CUDA GPU)** — see [**`CTOK_V1_RELEASE_SPEC.md`**](CTOK_V1_RELEASE_SPEC.md).  
> **Core Implementation**: [`crates/ctok/src/lib.rs`](../crates/ctok/src/lib.rs) · [`crates/ctok-cli/src/bin/pack_corpus_ctok.rs`](../crates/ctok-cli/src/bin/pack_corpus_ctok.rs)  
> **Fair Pure-Rust Benchmark Harness**: [`benches/fair-bench/src/main.rs`](../benches/fair-bench/src/main.rs) · [`results/ctok_fair_results.json`](results/ctok_fair_results.json) · [`crates/ctok-train/src/chart.rs`](../crates/ctok-train/src/chart.rs)

![CTOK-JA Peer-Review Fair Benchmark Dashboard](assets/ctok_speed_compression_benchmark.png)

---

## 1. Benchmark Fairness & Audit Methodology

Following an adversarial peer-review audit of our initial Python-vs-Rust measurements, this study replaces all cross-language / hardcoded comparisons with a **single Pure-Rust benchmark binary (`ctok-fair-bench`)** linking both **`dashi::tok` (`CTOK-JA-v1 / CTOK-JA-v2`)** and the **native Rust HuggingFace `tokenizers` crate (`v0.21.4`, `encode_fast` without offsets)** in the exact same process:

- **Zero cross-language / FFI distortion**: Every speed, latency, and cold-load benchmark compares **Pure Rust vs. Pure Rust** under identical thread pools (`rayon` pinned to `1T / 4T / 16T`).
- **Same-vocabulary controlled ablation preserved**: To separate **engine speed** from **vocabulary differences**, we report both **same-vocabulary controlled pairs** (`CTOK-JA-v1/v2` vs. Rust `tokenizers` loading the identical `tokenizer.json`) AND comparisons against public external tokenizers (`Qwen3.5-4B`, `Qwen2.5-3B`, `kototok-ime-8k`, `zenz-v3.2-small`).
- **Direct CTOK measurements & parity disclosure**: Every token count, compression ratio, roundtrip test, and cold-load timing for `CTOK-JA-v1/v2` is measured directly on `dashi::tok` (zero copied values, zero hardcoded latencies), including exact 100k-sentence ID parity diffs.
- **Honest multi-domain tradeoffs**: Compression is reported across **in-domain JA Wikipedia**, **held-out JA IME**, **English prose**, **Rust/Python source code**, and **all 8 probes** (including phrases where the Japanese-only prototypes lose to larger multilingual tokenizers — motivating our unified 64K CPU+CUDA [`CTOK (v1)` release spec](CTOK_V1_RELEASE_SPEC.md)).

---

## 2. Controlled Pure-Rust Speed & Latency Results (Ryzen 9 9950X)

### 2.1 In-Memory `encode_only` Throughput (100k JA Wikipedia · `12.68 MB` UTF-8 · `4.62M` chars)

| Engine / Tokenizer | Vocab ($V$) | `1T` (`MB/s`) | `4T` (`MB/s`) | `16T` (`MB/s`) | `16T` (`M tok/s`) | `16T` (`ns/ch`) | `1T→16T` Scaling |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CTOK-JA-v1 (12k · dashi)`** | `12,288` | **`148.3`** | **`430.8`** | **`1,596.0`** | **`364.28`** | **`1.7`** | **`10.8×`** |
| **`CTOK-JA-v2 (16k-JIS2 · dashi)`** | `16,384` | **`62.0`** | **`185.7`** | **`687.1`** | **`149.44`** | **`4.0`** | **`11.1×`** |
| *(Same-V Control)* `HF Rust: CombuTok-12k` | `12,288` | `10.6` | `25.1` | `53.1` | `12.11` | `51.7` | `5.0×` |
| *(Same-V Control)* `HF Rust: CombuTok-16k-JIS2` | `16,384` | `14.2` | `31.3` | `76.6` | `16.66` | `35.8` | `5.4×` |
| `HF Rust: Qwen3.5-4B` | `248,070` | `5.2` | `12.0` | `36.4` | `8.21` | `75.5` | `7.0×` |
| `HF Rust: zenz-v3.2-small` | `6,000` | `5.8` | `13.5` | `36.3` | `13.12` | `75.6` | `6.3×` |
| `HF Rust: Qwen2.5-3B` | `151,665` | `5.2` | `12.2` | `34.6` | `9.42` | `79.3` | `6.7×` |
| `HF Rust: kototok-ime-8k` | `8,697` | `5.0` | `11.2` | `34.5` | `9.21` | `79.4` | `6.9×` |

- **Same-Vocab Pure-Rust Speedup**: **`CTOK-JA-v1`** is **`14.0×` (1T) / `30.1×` (16T)** faster than native Rust `tokenizers` on the exact same `12k` vocabulary; **`CTOK-JA-v2`** is **`4.4×` (1T) / `9.0×` (16T)** faster on the exact same `16k` vocabulary.
- **External Pure-Rust Speedup**: At matched `16T`, **`CTOK-JA-v2`** is **`18.9×` faster** than native Rust `Qwen3.5-4B` (`687.1` vs `36.4 MB/s`) and **`19.9×` faster** than `kototok-ime-8k` (`34.5 MB/s`). Multi-thread scaling (`11.1×` vs `5.4×`) reflects `dashi::tok`'s zero-allocation scratch-buffer reuse avoiding global allocator contention.

### 2.2 Single-Sentence IME Latency (`1T`, 10,000 JA Sentences) & Measured Cold Load (20 Runs)

| Engine / Tokenizer | Single-Sent `p50` | `p95` | `p99` | File Size | `from_file` Median | `from_bytes` Median |
|---|---:|---:|---:|---:|---:|---:|
| **`CTOK-JA-v1 (12k · dashi)`** | **`0.90 µs`** | **`2.00 µs`** | **`2.50 µs`** | **`176.9 KB`** | **`0.210 ms`** | **`0.173 ms`** |
| **`CTOK-JA-v2 (16k-JIS2 · dashi)`** | **`2.10 µs`** | **`5.30 µs`** | **`7.20 µs`** | **`211.4 KB`** | **`0.332 ms`** | **`0.327 ms`** |
| *(Same-V Control)* `HF Rust: CombuTok-16k` | `10.00 µs` | `19.00 µs` | `23.50 µs` | `837.2 KB` | `12.197 ms` | `11.654 ms` |
| *(Same-V Control)* `HF Rust: CombuTok-12k` | `13.70 µs` | `26.40 µs` | `36.60 µs` | `673.1 KB` | `10.320 ms` | `9.993 ms` |
| `HF Rust: zenz-v3.2-small` | `22.10 µs` | `47.20 µs` | `64.30 µs` | `384.9 KB` | `4.624 ms` | `4.478 ms` |
| `HF Rust: Qwen3.5-4B` | `24.30 µs` | `54.10 µs` | `71.30 µs` | `12,507.8 KB` | `336.116 ms` | `341.092 ms` |
| `HF Rust: Qwen2.5-3B` | `24.30 µs` | `55.20 µs` | `78.00 µs` | `6,866.8 KB` | `177.807 ms` | `175.399 ms` |
| `HF Rust: kototok-ime-8k` | `28.80 µs` | `60.40 µs` | `76.10 µs` | `377.6 KB` | `5.844 ms` | `5.475 ms` |

- **Measured Cold Load**: `CTOK-JA-v2` loads in **`0.332 ms`** — **`36.7×` faster** than native Rust `tokenizers` on the exact same vocabulary (`12.20 ms`) and **`1,012×` faster** than `Qwen3.5-4B` (`336.12 ms`).

### 2.3 Large-Scale `1,000,000`-Line (`139.69 MB` JSONL) Identical-Pipeline E2E (`16T`, 5 Runs, 95% CI)

All runs execute the **exact same Rust JSONL reader, string extractor, and 256-tok binary shard writer**, swapping only the tokenizer call:

| Engine / Tokenizer | Wall Time (Mean ± 95% CI) | Throughput (`MB/s` ± 95% CI) | Throughput (`M tok/s`) | Speedup vs. Same-V / Qwen3.5 |
|---|---:|---:|---:|---:|
| **`CTOK-JA-v1 (12k · dashi)`** | **`0.530 ± 0.020 s`** | **`263.7 ± 9.7 MB/s`** | **`60.95 M/s`** | `3.81×` / `8.06×` |
| **`CTOK-JA-v2 (16k-JIS2 · dashi)`** | **`0.630 ± 0.018 s`** | **`221.9 ± 6.4 MB/s`** | **`49.02 M/s`** | **`3.21×`** / **`6.79×`** |
| *(Same-V Control)* `HF Rust: CombuTok-16k` | `2.025 ± 0.142 s` | `69.2 ± 4.6 MB/s` | `15.24 M/s` | `1.00×` / `2.12×` |
| `HF Rust: kototok-ime-8k` | `4.277 ± 0.082 s` | `32.7 ± 0.6 MB/s` | `8.63 M/s` | `0.47×` / `1.00×` |
| `HF Rust: Qwen3.5-4B` | `4.287 ± 0.283 s` | `32.7 ± 2.1 MB/s` | `7.42 M/s` | `0.47×` / `1.00×` |

*(Because JSONL I/O and binary shard serialization become shared fixed costs at ~`250+ MB/s`, E2E speedup narrows honestly from `9.0×` encode-only to `3.21×` same-vocab / `6.79×` vs. Qwen3.5.)*

---

## 3. Multi-Domain Compression & Honest Tradeoff Disclosure

> **Important Disclosure**: `ja_wiki_100k` comes from the same Japanese Wikipedia family used during Combu vocabulary training. `ja_ime_heldout` (`1,069` sentences from AJIMEE-200, DEV500, LREC-50, Everyday, Newwords, JIS2-Kanken), `english_prose` (`67.7k` chars), and `rust_python_code` (`156.4k` chars) are held-out / out-of-domain benchmarks.

| Tokenizer | Vocab ($V$) | JA Wiki *(in-domain)* | JA IME *(held-out)* | English Prose | Rust / Python Code | CTOK Byte-Fallback % *(Wiki / IME / EN / Code)* |
|---|---:|---:|---:|---:|---:|---:|
| **`CTOK-JA-v2 (16k-JIS2)`** | `16,384` | **`1.676`** | `1.628` | `1.207` | `1.200` | `0.04%` / `0.35%` / `0.25%` / `0.02%` |
| **`CTOK-JA-v1 (12k)`** | `12,288` | `1.597` | `1.551` | `1.207` | `1.192` | `0.25%` / `0.78%` / `0.27%` / `1.04%` |
| `Qwen3.5-4B` | `248,070` | `1.614` | **`1.683`** | **`2.557`** | **`2.672`** | *(byte-level BPE)* |
| `Qwen2.5-3B` | `151,665` | `1.339` | `1.362` | `2.550` | `2.649` | *(byte-level BPE)* |
| `kototok-ime-8k` | `8,697` | `1.368` | `1.421` | `1.418` | `1.316` | *(byte-level BPE)* |
| `zenz-v3.2-small` | `6,000` | `1.009` | `1.009` | `1.158` | `1.119` | *(char/subword)* |

**Key Tradeoff**: `CTOK-JA-v2` (`V = 16,384`) matches or approaches `Qwen3.5-4B` (`V = 248,070`) on Japanese (`+3.8%` on in-domain Wiki, `-3.3%` on held-out IME), while clearly outperforming all other compact Japanese IME tokenizers (`kototok-8k`, `zenz-v3.2`). The deliberate price of a 16k Japanese-only prototype is **`2.1×–2.2×` longer sequences on English prose and source code** compared to multilingual 152k–248k LLM tokenizers — addressed directly by our unified 64K CPU+CUDA [`CTOK (v1)` release spec](CTOK_V1_RELEASE_SPEC.md).

### Complete 8-Probe Table (All Probes Disclosed, Zero Cherry-Picking)

| Tokenizer | `思います` | `あります` | `しました` | `という` | `について` | `ことができます` | `よろしくお願いいたします` | `﨑山髙橋齋藤` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CTOK-JA-v2 (16k-JIS2)`** | `1` | `1` | `1` | `1` | `1` | `2` | `7` | **`6`** |
| `CTOK-JA-v1 (12k)` | `2` | `1` | `1` | `1` | `1` | `2` | `7` | `6` |
| `kototok-ime-8k` | `1` | `1` | `1` | `1` | `1` | `1` | `2` | `6` |
| `zenz-v3.2-small` | `4` | `4` | `4` | `3` | `4` | `7` | `12` | `6` |
| `Qwen2.5-3B` | `1` | `1` | `1` | `1` | `1` | `1` | `5` | `8` |
| `Qwen3.5-4B` | `1` | `1` | `1` | `1` | `1` | `1` | **`1`** | `10` |

*(Note on Japanese orthography: `CTOK-JA-v2`'s 100% single-token coverage of JIS-1 `2,965` / JIS-2 `3,390` / Mozc variants `787` is an **explicit vocabulary design property** rather than an emergent compression metric; byte-level BPE tokenizers remain lossless via multi-byte fallback.)*

---

## 4. Exact Parity, Lossless Roundtrip & Worst-Case Scaling Audits

### 4.1 100k-Sentence Exact ID Parity vs. HuggingFace `tokenizers`
- **`CTOK-JA-v1` vs. `HF CombuTok-12k`**: **`100,000 / 100,000 (100.00%)`** exact token-ID parity (`diff = 0`).
- **`CTOK-JA-v2` vs. `HF CombuTok-16k-JIS2`**: **`99,591 / 100,000 (99.59%)`** exact match (`diff = -416` tokens across `409` sentences). All observed discrepancies stem from adjacent ASCII/Japanese punctuation runs (e.g., `「ジェパディ!」`, `『ヘルプ!』`, `フイチン再見!（...）`) where `tok.rs::is_v2_punct` groups consecutive punctuation tokens into one chunk while the HF regex splits them individually, plus HF's `NFC` normalizer vs. `dashi::tok`'s raw lossless UTF-8.

### 4.2 Lossless Roundtrip (`decode(encode(x)) == x`)
- **`CTOK-JA-v1` & `CTOK-JA-v2`**: **`100,000 / 100,000`** JA Wikipedia sentences + **`8 / 8`** adversarial Unicode edge cases (`NFD combining dakuten`, `IVS U+E0100`, `CJK Ext-B surrogates 𠮷𩸽𠮟`, `CRLF/tabs`, `ZWJ emoji 👨‍👩‍👧‍👦`, `zero-width/BOM`, `fullwidth ASCII/digits`, `CJK Compatibility Ideographs 社髙﨑鷗醬蠟`) → **100.00% exact lossless roundtrip**.

### 4.3 Worst-Case Unpunctuated Scaling (`64 .. 8,192` chars)

| Pattern | Length (`chars`) | `CTOK-JA-v1` | `CTOK-JA-v2` | `HF Rust (16k-JIS2)` |
|---|---:|---:|---:|---:|
| Unpunctuated JA prose | `64` | `0.8 µs` (`12.5 ns/ch`) | `2.8 µs` (`43.8 ns/ch`) | `7.6 µs` (`118.8 ns/ch`) |
| Unpunctuated JA prose | `1,024` | `10.6 µs` (`10.4 ns/ch`) | `30.9 µs` (`30.2 ns/ch`) | `95.1 µs` (`92.9 ns/ch`) |
| Unpunctuated JA prose | `8,192` | **`68.6 µs` (`8.4 ns/ch`)** | **`197.5 µs` (`24.1 ns/ch`)** | `662.8 µs` (`80.9 ns/ch`) |
| Repeated hiragana (`あいうえお×N`) | `8,192` | **`59.2 µs` (`7.2 ns/ch`)** | **`66.2 µs` (`8.1 ns/ch`)** | `674.0 µs` (`82.3 ns/ch`) |

*(Because `tok.rs::encode_chunk` merges all non-overlapping occurrences of the highest-priority pair per pass, iteration count is bounded by the number of distinct active merge rules in the span rather than total span length — staying linear at `24.1 ns/ch` up to 8,192 unpunctuated Japanese characters while running `3.36×` faster than HF Rust. Adversarial worst-case $O(n^2)$ behavior remains theoretically possible on synthetic non-repeating spans with thousands of unique merge pairs.)*

---

## 5. Reproducing This Fair Benchmark Suite

```powershell
# 1. Build & run the Pure-Rust fair benchmark binary (ctok vs Rust tokenizers v0.21)
cargo run --release --manifest-path benches/fair-bench/Cargo.toml -- docs/results/ctok_fair_results.json

# 2. Re-render the SVG dashboard directly from measured JSON (Pure Rust, zero deps)
cargo run --release --bin ctok -- chart docs/results/ctok_fair_results.json docs/assets/ctok_speed_compression_benchmark.svg
```
