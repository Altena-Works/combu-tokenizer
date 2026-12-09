# CTOK Release Specification (16k / 32k / 64k)

This document describes what the current release contains, the `.ctok` / `.glyph` file formats,
the pretokenizer, and which release properties are verified and how. Measured performance is in
[`BENCHMARKS.md`](BENCHMARKS.md).

> Earlier prototypes (`CTOK-JA-v1` 12k `ver = 1`, `CTOK-JA-v2` 16k-JIS2 `ver = 2`, and a 64K
> `ver = 3` design) are **not released**. The loaders still accept `ver = 1..=3` files for
> backward compatibility, but no such model ships in this repository.

## 1. Release contents

| Model | `V` | Mode | `.ctok` | `.glyph` (`KGLY`, `V × 32` f32) |
|---|---:|---|---:|---:|
| `models/ctok_16k/` | 16,384 | Minimum-Token DP (`n_merges = 0`) | 176.8 KiB | 2,097,168 B |
| `models/ctok_32k/` | 32,768 | Minimum-Token DP (`n_merges = 0`) | 394.7 KiB | 4,194,320 B |
| `models/ctok_64k/` | 65,536 | Minimum-Token DP (`n_merges = 0`) | 884.6 KiB | 8,388,624 B |

All three: binary format `ver = 5` (DP + SuperToken), special tokens `<pad> = 0`, `<bos> = 1`,
`<rev_bos> = 2`, `<eos> = 3`, `<UTF8_VEC> = 4`, `flags = 3` (bit 0: piece lookup table, bit 1: DP mode).

Runtimes:

| Crate / file | Role | Dependencies |
|---|---|---|
| `crates/ctok` | CPU tokenizer (`CombuTok`, `CtokDirBasis`) | `std` only |
| `crates/ctok-cuda` | Runtime loader for the CUDA library (`dlopen` / `LoadLibraryA`) | `std` + `ctok` |
| `crates/ctok-train` | Vocabulary builder, `.ctok` / `tokenizer.json` export, `KGLY` builder, SVG renderer | `std` + `ctok` |
| `crates/ctok-cli` | `ctok`, `pack_corpus_ctok`, `bench_ctok` | workspace crates only |
| `cuda/ctok_cuda.cu` | CUDA engine with a C ABI (`cuda/ctok_cuda.h`) | CUDA toolkit (incl. CUB) |

## 2. Vocabulary composition (how it was built)

`ctok train --size 16k|32k|64k` (see `crates/ctok-train/src/builder.rs`) assembles:

1. 4 special tokens + `<UTF8_VEC>`.
2. ASCII, kana, punctuation/symbols, indentation runs and multi-character code operators.
3. Single-character kanji from the bundled JIS lists (`crates/ctok-train/data/jis{1,2,3}.txt`)
   and variant pairs (`variants.tsv`). Measured single-token coverage of the shipped models:
   - `ctok_16k`: JIS level 1 2,965/2,965, level 2 3,390/3,390, level 3 107/1,260.
   - `ctok_32k`, `ctok_64k`: all 2,965 + 3,390 + 1,260 kanji.
   - All three: 785/785 single characters listed in `variants.tsv`.
4. Japanese subwords learned by weighted BPE on Japanese JSONL corpora (`--wiki-jsonl`, plus
   optional `--extra-ja-jsonl` for balanced/polite Japanese).
5. Optional rare-kanji compounds from a Mozc dictionary (`--mozc-dict`): 2–4 kanji entries that
   contain a JIS level 2/3 kanji, plus low-cost 4-kanji compounds (capped at 200 / 900 / 2,000 for
   16k / 32k / 64k). This is a heuristic proxy for advanced (Kanken grade-1 level) vocabulary,
   **not** an official Kanken list.
6. Optional English words / identifiers harvested from the vocabulary of a reference BPE
   `tokenizer.json` (`--qwen-tok`, e.g. Qwen). Despite some identifiers in the code mentioning
   "OED", **no Oxford English Dictionary data is used**.

Every vocabulary entry is reachable by the merge list ("0-ghost"); this is what makes the
whole-chunk lookup table valid.

### Data provenance

The shipped models were trained from Japanese Wikipedia text, the Mozc OSS dictionary data, and
the vocabulary of a Qwen tokenizer. These upstream sources have their own licenses (e.g.
Wikipedia: CC BY-SA; Mozc: BSD-3-Clause with additional dictionary-data notices; Qwen: see the
model card of the release used). The repository's Apache-2.0 license covers the code; users who
redistribute the model files should review the upstream terms. The exact corpus snapshot is not
distributed, so retraining reproduces the procedure, not bit-identical files.

## 3. File formats (little-endian)

### `.ctok` (`ver = 5`, DP + SuperToken; `ver = 4` BPE also supported)

| Field | Type |
|---|---|
| magic `"CTOK"` | 4 bytes |
| `ver`, `V`, `pad_id`, `bos_id`, `rev_bos_id`, `eos_id` | 6 × u32 |
| `utf8_vec_id`, `flags` (bit 0: piece table valid, bit 1: DP mode) | 2 × u32 |
| vocabulary offsets | (`V` + 1) × u32 |
| vocabulary byte length, then UTF-8 bytes of all pieces | u32 + bytes |
| `n_merges` (`0` for `ver = 5` DP models; `< 65,535` for `ver = 4` BPE), then `n_merges` × (`a`, `b`, `ab`) | u32 + 3 × u16 each |

`ver = 1..=3` replace `utf8_vec_id` / `flags` with a 256 × u16 byte-fallback table.

### `.glyph` (`KGLY` v1)

magic `"KGLY"`, `ver = 1`, `V`, `dim = 32` (u32 each), then `V × dim` f32 row-major.
`CtokDirBasis::token_dir_vec` maps a token (and, for `<UTF8_VEC>`, its codepoint) to a
32-dim direction vector.

## 4. Encoding semantics

- `encode_v2` / `decode_v2` (use these for all shipped models, `ver >= 4`): every codepoint that
  is not a vocabulary character becomes one `<UTF8_VEC>` token, and its codepoint is appended to
  `utf8_codepoints`. The pair `(ids, utf8_codepoints)` decodes losslessly. No Unicode normalization
  is applied. Both `pack_corpus_ctok` (writing `packed_utf8_cps.u32` and
  `packed_utf8_block_offs.u64`) and `CtokCudaEngine::encode_batch_v2` preserve this lossless side
  channel.
- `encode` returns IDs only; for `ver >= 4` it drops the `<UTF8_VEC>` codepoints and is therefore
  lossy on out-of-vocabulary characters.
- No special tokens are added by either call.

### Pretokenizer (`ver = 5`, zero-regex FSM)

Identical rules are implemented in Rust (`pretokenize_v5_next`) and CUDA (`pretok_v5_next_chunk`).

ASCII bytes:

1. At line start, runs of spaces (≤ 16) or tabs (≤ 8) form one chunk.
2. `"\r\n"`, `"\r"`, or 1–4 `"\n"` form one chunk and reset the line-start state.
3. `'s 't 'm 'd 're 've 'll` (case-insensitive) after an ASCII letter and not followed by a letter.
4. A space followed by ASCII letters or `_` attaches to the identifier (`" word"`, `" foo_bar"`, ≤ 32 bytes).
5. A single space followed by a listed 2-byte code operator/bracket (`" =="`, `" ->"`, `" ()"`, …)
   or 1-byte operator/bracket/quote (`" {"`, `" ("`, `" ="`, `" &"`, `" \""`, …) forms one chunk.
6. Other space/tab runs (≤ 16); a trailing space before an ASCII letter/`_` is left for rule 4.
7. ASCII letter/`_` identifier runs (≤ 32); single ASCII digits.
8. 3-byte code ops (`... ..= ();`), 2-byte trailing punctuation+newline (`;\n ,\n {\n }\n )\n :\n`,
   resetting line-start state), 2-byte operators (`== != <= >= -> => :: && || += -= *= /= // /* */ ** << >> ?? ?.`),
   and 2-byte bracket/quote pairs (`() [] {} ); ), ). ){ ]; ], ]. }; }, ", "; ") "] "} ": ("`);
   otherwise 1 byte.

Non-ASCII codepoints:

8. Digits (incl. full-width) and listed punctuation/symbols: one codepoint per chunk.
9. Non-ASCII whitespace runs (≤ 8 codepoints).
10. Japanese-script runs (hiragana, katakana incl. half-width, CJK incl. Ext-A..Ext-H range up to
    U+323AF, compatibility ideographs, `ー 々 〆 ヵ ヶ ヽ ヾ ゝ ゞ`) of ≤ 32 codepoints; in `ver = 5`,
    a trailing Japanese punctuation mark (`、 。 ！ ？ ・ 「 」 『 』 （ ）`) attaches to the run
    when room remains within the 32-codepoint cap.
11. Anything else: one codepoint per chunk.

Consequence: every chunk has at most 32 codepoints, which bounds per-chunk Minimum-Token DP work on
CPU (`O(L²)` with `L ≤ 32`) and lets one CUDA warp process one chunk (`ctok_dp_chunk_kernel`).

## 5. Release properties and how they are verified

| Property | Verification | Where |
|---|---|---|
| Models load; `ver = 5`, `V`, special IDs, `flags = 3` as above; roundtrip on mixed samples; `KGLY` shape | `cargo test --workspace` (`test_bundled_ctok_16k_32k_64k_lineup`) | CI |
| `cargo clippy -D warnings`, `cargo fmt --check` clean; no external crates | CI | CI |
| Lossless roundtrip on 100k JA sentences + 8 adversarial Unicode cases | `benches/fair-bench` | [`BENCHMARKS.md` §1](BENCHMARKS.md) |
| JIS coverage numbers in §2 | Direct check of single-codepoint vocabulary entries against the bundled lists | this document |
| CPU ↔ CUDA token-ID & lossless identity | `ctok verify-gpu` (Rust CPU vs CUDA via `encode_batch_v2`) on 5,000 JA lines, 1,846 lines of Rust source (`crates/ctok/src/lib.rs`), and 8 mixed samples per model: 0 mismatches | [`BENCHMARKS.md` §2](BENCHMARKS.md); requires a CUDA GPU, not run in CI |

Not verified / out of scope for this release:

- CPU ↔ CUDA identity beyond the inputs listed above (no fuzzing).
- The CUDA library is built and tested on Windows only; the Linux build command in the README is
  provided but untested.
- `KGLY` glyph features are rasterized with Win32 GDI on Windows. On other platforms `ctok glyph` /
  `ctok train` fall back to deterministic structural Unicode-block bitmaps (differing from the
  GDI-rasterized `.glyph` files shipped in `models/`).
- No GPU-vs-GPU comparison against other tokenizers has been run for the published models.
