<h1 align="center">combu-tokenizer (<code>CTOK</code>)</h1>

<p align="center">
  <a href="https://github.com/Altena-Works/combu-tokenizer/releases/tag/v1.2.0"><img alt="Version v1.2.0" src="https://img.shields.io/badge/version-v1.2.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <img alt="Rust std-only" src="https://img.shields.io/badge/Rust-std--only-35505B?style=for-the-badge&labelColor=182D36&logo=rust&logoColor=white">
  <img alt="CUDA 13.3" src="https://img.shields.io/badge/CUDA-13.3-35505B?style=for-the-badge&labelColor=182D36&logo=nvidia&logoColor=white">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-35505B?style=for-the-badge&labelColor=182D36&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <a href="https://github.com/Altena-Works/combu-tokenizer/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Altena-Works/combu-tokenizer/ci.yml?branch=main&style=for-the-badge&labelColor=182D36&color=35505B&label=CI&logo=githubactions&logoColor=white"></a>
  <a href="docs/BENCHMARKS.md"><img alt="Docs Benchmarks" src="https://img.shields.io/badge/Docs-Benchmarks-35505B?style=for-the-badge&labelColor=182D36&logo=readthedocs&logoColor=white"></a>
  <a href="https://github.com/Altena-Works/combu-tokenizer/commits/main/"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Altena-Works/combu-tokenizer/main?style=for-the-badge&labelColor=182D36&color=35505B"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-35505B?style=for-the-badge&labelColor=182D36&logo=githubsponsors&logoColor=white"></a>
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> · <strong>日本語</strong>
</p>

日本語ファーストのバイリンガル Picky-SuperToken + 最小トークン数 DP トークナイザです。外部クレート非依存（`std` のみ）の Rust 実装、ビット単位で一致する CUDA 実装、および Python / Hugging Face バインディングを提供し、**8k / 16k / 32k / 64k / 128k / 256k** の 6 サイズを同梱しています。

- 正規表現を使わない有限状態プリトークナイザにより、バイリンガル SuperToken（日本語の句読点結合・英語フレーズ・短縮形・文末記号）を切り出します。全チャンクは最大 32 コードポイント／バイトに収まり（コード識別子・数字・演算子は分離維持）、最悪計算量 $O(N)$ を保証します。
- 厳密な最小トークン数 DP エンコーダ（BPE の中間ステッピングストーン無駄語彙ゼロ、頻度順タイブレーク）。
- バイトフォールバック無しの完全可逆設計：語彙外コードポイント、連続する 2〜7 桁の ASCII 数字列（SWAR ビット並列スキャン＋`u32` サイドチャネルの bit 31 に右詰めニブルパック、**追加語彙枠 0**）、および隣接する現代ハングル音節ペア（`U+AC00..=U+D7A3`、任意先頭スペース込み、**追加語彙枠 0**）を単一の `<UTF8_VEC>` トークンとして可逆エンコードします（`encode_v2` / `decode_v2`）。
- 語彙品質・形態素整合ゲート（`ctok audit --strict`）：句読点・不均衡括弧付着 **0**、漢字/カタカナ＋助詞過マージ語彙 **0**、長大過特化トークン **0**、複数桁数字語彙 **0**、不正 UTF-8 語彙 **0** を全 6 サイズで保証しつつ、公式 JGLUE 未見文で **パレートフロンティア #1**（`ctok_128k`: `2.14 ch/tok` / `ctok_256k`: `2.18 ch/tok`、Sudachi F1 `0.710–0.789` / UniDic F1 `0.735–0.798`、名詞＋助詞過マージ `2.3%–5.8%`）を達成。
- JIS 第 1〜2 水準漢字（`16k`）または JIS 第 1〜3 水準漢字（`32k〜256k`）を 1 トークンで網羅。複数桁数字は語彙枠を消費せず `ver = 5` の SWAR R2L-BitPack（`<UTF8_VEC>` サイドチャネル）で可逆処理、UTF-8 単一文字整合性 100%（不正 UTF-8 語彙 0 個）。
- オプションでトークンごとの 32 次元方向基底（`.glyph`、`KGLY` 形式）を利用可能。

> **想定用途:** CTOK は **新規の日本語／バイリンガル LLM 事前学習、エッジ／IME モデル、高速コーパス前処理** を目的としています（Qwen 等の既存学習済み重みへのそのまま差し替えには使えません）。語彙データの出典は [`models/NOTICE.md`](models/NOTICE.md)、リリース履歴は [`CHANGELOG.md`](CHANGELOG.md) を参照してください。

## モデル一覧

| モデル | 語彙数 | `.ctok`（リポジトリ同梱） | `.glyph`（GitHub Release） | 1 トークン漢字・CJK カバレッジ |
|---|---:|---:|---:|---|
| `models/ctok_8k/` | 8,192 | 79 KiB | 1.0 MiB | JIS 第 1 水準（2,965 / 2,965）+ JIS 第 2 水準上位 250 字 |
| `models/ctok_16k/` | 16,384 | 161 KiB | 2.0 MiB | JIS 第 1〜2 水準（6,355 / 6,355） |
| `models/ctok_32k/` | 32,768 | 364 KiB | 4.0 MiB | JIS 第 1〜3 水準（7,615 / 7,615） |
| `models/ctok_64k/` | 65,536 | 801 KiB | 8.0 MiB | JIS 第 1〜3 水準（7,615 / 7,615） |
| `models/ctok_128k/` | 131,072 | 1.62 MiB | 16.0 MiB | JIS 第 1〜3 水準（7,615 / 7,615） |
| `models/ctok_256k/` | 262,144 | 3.14 MiB | 32.0 MiB | JIS 第 1〜3 水準 + CJK（ZH / KO）+ コード |

全 6 サイズのオプション `.glyph`（`KGLY` 32 次元方向基底）ファイルは git リポジトリではなく [GitHub Releases](https://github.com/Altena-Works/combu-tokenizer/releases) のアセットとして配布しています。語彙は日本語 Wikipedia・Mozc 辞書データ・参照語彙から構築しています（詳細は [models/NOTICE.md](models/NOTICE.md) および [リリース仕様書](docs/CTOK_V1_RELEASE_SPEC.md) を参照）。

## パフォーマンス概要

Ryzen 9 9950X / RTX 4080 環境で全 22 トークナイザを同一 Rust ハーネスおよび CUDA RTX 4080 ハーネスで実測しました。
詳細な全軸比較表・計測条件・注意点は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** に掲載しています。

### 01 · CPU エンコードスループット（1 スレッド & 16 スレッド）
![CPU Encode Throughput](docs/assets/01_cpu_throughput.svg)

### 02 · 外部日本語パレートフロンティア（`JGLUE JNLI / JSTS`）
![Japanese Pareto Frontier](docs/assets/02_ja_pareto.svg)

### 03 · 外部英語パレートフロンティア（`OPUS-100 EN`）
![English Pareto Frontier](docs/assets/03_en_pareto.svg)

### 04 · マルチドメイン圧縮効率（EN · JA · 数学 · コード）
![Multi-Domain Compression](docs/assets/04_multidomain.svg)

### 05 · 学術的内在指標・構造整合性
![Intrinsic and Structural Integrity](docs/assets/05_intrinsic_integrity.svg)

### 06 · 外部 CJK 多言語ベンチマーク（`OPUS-100 JA / ZH / KO`）
![CJK Multilingual Benchmark](docs/assets/06_cjk_benchmark.svg)

### 07 · CUDA GPU トークナイザ比較（RTX 4080 + 公開論文ベースライン）
![CUDA GPU Tokenizer Comparison](docs/assets/07_cuda_comparison.svg)

| 指標 | `ctok_8k` | `ctok_16k` | `ctok_32k` | `ctok_64k` | `ctok_128k` | `ctok_256k` | `CALM3-65k` | `Qwen3.5-4B` (248k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU エンコード 1T / 16T (MiB/s) | **43.0 / 491** | 37.4 / 429 | 32.3 / 390 | 24.5 / 325 | 22.4 / 288 | 21.9 / 268 | 5.0 / 39.7 | 4.0 / 35.1 |
| 単文レイテンシ p50 (µs) | **3.6** | 4.2 | 4.8 | 5.6 | 6.2 | 6.0 | 28.1 | 29.2 |
| モデル読込時間 (ms) | **0.23** | 0.50 | 1.17 | 3.01 | 6.21 | 12.86 | 69.0 | 395.5 |
| JGLUE JNLI / JSTS 平均 (ch/t · B/t) | 1.60 · 4.73 | 1.74 · 5.14 | 2.00 · 5.92 | 2.26 · 6.66 | 2.49 · 7.36 | **2.52 · 7.43** | 2.05 · 6.06 | 1.78 · 5.25 |
| Google MGSM-JA (ch/t · B/t) | 1.60 · 4.46 | 1.73 · 4.82 | 1.96 · 5.48 | 2.17 · 6.06 | 2.31 · 6.46 | **2.40 · 6.71** | 1.87 · 5.22 | 1.64 · 4.59 |
| OPUS-100 EN (ch/tok) | 2.41 | 2.91 | 3.48 | 3.99 | 4.50 | **4.85** | 3.67 | 3.86 |
| OPUS-100 JA (ch/tok) | 1.44 | 1.55 | 1.78 | 1.96 | 2.14 | **2.20** | 1.97 | 1.76 |
| OPUS-100 ZH / KO (ch/tok) | — | — | — | — | 1.19 / 1.09 | **1.68 / 2.07** | 0.96 / 0.65 | 1.70 / 1.81 |
| GSM8K 数学 (ch/tok) | 2.23 | 2.62 | 2.97 | 3.26 | 3.51 | **4.17** | 2.77 | 2.89 |
| HumanEval Py / Rust (ch/tok) | 2.16 / 1.54 | 2.49 / 1.71 | 2.72 / 1.87 | 2.92 / 2.03 | 3.10 / 2.18 | **4.01 / 3.70** | 3.02 / 2.15 | 3.31 / 2.57 |
| 不正 UTF-8 語彙トークン数 | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** | 1,040 (1.60%) | 944 (0.38%) |
| 敵対的 1 MiB JA / ASCII (ms, 1T) | **8.3 / 9.5** | **8.9 / 10.9** | **9.8 / 13.2** | **11.1 / 13.6** | **12.3 / 17.2** | **13.1 / 18.6** | 277.7 / 672.8 | 299.7 / 471.0 |
| Unicode ストレス (6.6 KB · 可逆性) | **2,944 · PASS** | **2,934 · PASS** | **2,934 · PASS** | **2,874 · PASS** | **2,819 · PASS** | **2,799 · PASS** | 3,100 · FAIL | 3,293 · FAIL |
| CUDA RTX 4080, ordered E2E (GB/s, ×4) | **3.57** | 3.54 | 3.55 | 3.51 | 3.50 | 3.40 | — | — |
| CUDA RTX 4080, GPU-resident (GB/s, ×4) | **7.51** | 7.05 | 6.68 | 6.27 | 6.06 | 5.27 | — | — |

`kototok` (`8k / 200k / 264k`) との直接比較、Sudachi + UniDic 形態素境界クロス検証、Kneser-Ney trigram-LM `bits/byte`、敵対的 1 MiB テスト、Unicode ストレステスト、GPU 対 GPU 比較（`BlockBPE`, `GraphTok`, `LLBPE`, `TokTier`, `GPUTOK`）、およびデータリーク監査の詳細は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** をご覧ください。

HF 系トークナイザは語彙構成やパイプライン（正規化＋正規表現プリトークナイザ）が異なるため、速度比にはエンジン効率とトークナイザ設計の双方が反映されます。小型の CTOK（`8k〜64k`）は日本語効率と Rényi 効率バランスを重視し、`ctok_256k` は EN・JA・ZH・KO（ハングルビットパック）・数学（SWAR 数字パック）・Python/Rust コードまで全方位に拡張しています。

## リポジトリ構成

```text
combu-tokenizer/
├── crates/
│   ├── ctok/          # CPU トークナイザ（std のみ）: CombuTok, CtokDirBasis
│   ├── ctok-cuda/     # ctok_cuda.dll / libctok_cuda.so 動的ローダ（std のみ）
│   ├── ctok-train/    # 語彙学習・.ctok / tokenizer.json 出力・KGLY 生成・SVG チャート
│   └── ctok-cli/      # CLI バイナリ: ctok, pack_corpus_ctok, bench_ctok
├── cuda/
│   ├── ctok_cuda.h / ctok_cuda.cu   # CUDA エンジン（C ABI）+ ctok_cuda_bench
│   ├── build_cuda.ps1               # Windows ビルド -> target/cuda/
│   ├── bench_blockbpe_gpu.cu        # BlockBPE 再実装（ベースライン計測）
│   └── bench_rapids_nvtext.py       # RAPIDS nvtext BPE（ベースライン計測）
├── benches/fair-bench/              # Rust HF tokenizers との CPU 比較（別クレート）
├── python/                          # Python バインディング（PyO3/maturin）+ HF ラッパ
├── models/ctok_{8k,16k,32k,64k,128k,256k}/ # .ctok + .glyph + NOTICE.md
└── docs/
    ├── BENCHMARKS.md
    ├── CTOK_V1_RELEASE_SPEC.md
    ├── results/                     # 現行結果（results/legacy/ は未公開プロトタイプ）
    └── assets/
```

## クイックスタート

### CPU（外部クレート不要）

```sh
cargo test --workspace
cargo build --release --workspace

cargo run --release --bin ctok -- info   models/ctok_64k/ctok_64k.ctok models/ctok_64k/ctok_64k.glyph
cargo run --release --bin ctok -- audit  models/ctok_64k/ctok_64k.ctok --strict
cargo run --release --bin ctok -- encode models/ctok_64k/ctok_64k.ctok "日本のmeetingで🦀を処理します。"
```

```rust
use ctok::CombuTok;

let tok = CombuTok::load("models/ctok_64k/ctok_64k.ctok")?;
let enc = tok.encode_v2("𰻞𰻞亭で🦀");      // ids + <UTF8_VEC> サイドチャネル
assert_eq!(tok.decode_v2(&enc), "𰻞𰻞亭で🦀"); // 完全可逆
```

同梱モデル（`ver >= 4`）では `encode_v2` / `decode_v2`（または厳格版 `try_decode_v2`）を使用してください。ID のみを返す `encode` は `<UTF8_VEC>` のコードポイント情報を破棄します。

### Python & Hugging Face（`transformers`）

```sh
pip install ./python
# オプション: Hugging Face PreTrainedTokenizer ラッパ
pip install "./python[hf]"
```

```python
import ctok

tok = ctok.load("64k")                          # '8k'..'256k' または .ctok ファイルパス
ids = tok.encode("日本語のテキスト")              # tiktoken / HF 互換の int リスト
text = tok.decode(ids)

enc = tok.encode_v2("𰻞𰻞亭で🦀")                # 完全可逆（<UTF8_VEC> を保持）
assert tok.decode_v2(enc) == "𰻞𰻞亭で🦀"

batch = tok.encode_batch(["文1", "文2"])         # Rust Rayon 並列（GIL 解放）
out = tok(["短い", "少し長めの文です。"], padding=True)  # {"input_ids": ..., "attention_mask": ...}
```

Hugging Face `transformers` と組み合わせる場合：

```python
from ctok.hf import CtokHFTokenizer

tok = CtokHFTokenizer.from_pretrained("models/ctok_64k")
batch = tok(["日本語の文章です。", "CTOK is fast."], padding=True, return_tensors="pt")
```

### CUDA

CUDA Toolkit が必要です（Windows + MSVC + CUDA 13.3 で動作確認済み）。

```powershell
# Windows: target/cuda/ctok_cuda.dll と target/cuda/ctok_cuda_bench.exe をビルド
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

```sh
# Linux（未検証）: ctok-cuda 用共有ライブラリをビルド
nvcc -O3 -std=c++17 -arch=native --use_fast_math --shared -Xcompiler -fPIC \
     -DCTOK_CUDA_EXPORTS -o target/cuda/libctok_cuda.so cuda/ctok_cuda.cu
```

Rust ローダは `$CTOK_CUDA_LIB`、実行ファイルと同階層、`target/cuda/`、OS の検索パスの順にライブラリを探索します。

```sh
cargo run --release --bin ctok -- gpu-info
cargo run --release --bin ctok -- verify-gpu models/ctok_64k/ctok_64k.ctok [--file lines.txt] [--device N]
cargo run --release --bin ctok -- gpu-bench  models/ctok_64k/ctok_64k.ctok lines.txt [--device N]
cargo run --release --bin ctok -- encode models/ctok_64k/ctok_64k.ctok --gpu "日本語のテキスト"
```

### 語彙学習・エクスポート・コーパスパッキング

```sh
# モデル学習（"text" または "ex" フィールドを持つ日本語 JSONL コーパスが必要）
cargo run --release --bin ctok -- train --size 32k --wiki-jsonl corpus.jsonl \
    [--mozc-dict <dir>] [--mozc-single-kanji <dir>] [--qwen-tok <tokenizer.json>] --out-dir models/ctok_32k

# HF tokenizer.json（ver 1/2 系 BPE）を .ctok へ変換
cargo run --release --bin ctok -- export tokenizer.json out.ctok

# コーパスを 256 トークン単位の学習シャードにパック
cargo run --release --bin pack_corpus_ctok -- --input corpus.jsonl \
    --ctok models/ctok_64k/ctok_64k.ctok --out-dir packed --threads 16 --dedup
```

`--qwen-tok` を省略した場合、`ctok train` は Hugging Face キャッシュ（`$HF_HUB_CACHE`、`$HF_HOME/hub`、`~/.cache/huggingface/hub`）から Qwen の `tokenizer.json` を自動検出します。

### ベンチマーク

```sh
cargo run --release --bin bench_ctok -- --corpus lines.txt   # スモークテスト + マイクロベンチ
cargo run --release --manifest-path benches/fair-bench/Cargo.toml -- --help
```

`bench_ctok` の `hot-loop` 数値はキャッシュ常駐の 14 サンプルを再エンコードする最良ケースです。詳細は [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-bench_ctok-micro-benchmark-what-its-numbers-mean) を参照してください。

## ライセンス

Apache-2.0 — 詳細は [`LICENSE`](LICENSE) を参照してください。モデルファイルはサードパーティデータに由来します（出典・ライセンスの詳細は [リリース仕様書](docs/CTOK_V1_RELEASE_SPEC.md) および [`models/NOTICE.md`](models/NOTICE.md) を参照）。
