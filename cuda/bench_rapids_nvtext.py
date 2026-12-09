#!/usr/bin/env python3
"""Peer-Review Fair GPU-vs-GPU Baseline: Official NVIDIA RAPIDS cuDF / nvtext
(`nvtext::byte_pair_encoding` & `nvtext::subword_tokenize`) on the exact same GPU & corpus as CTOK-CUDA!"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cudf
import pylibcudf as plc
import rmm


def load_lines(path: Path, repeat: int = 1) -> tuple[list[str], int]:
    base = [ln.rstrip("\r\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines = base * repeat
    utf8_bytes = sum(len(s.encode("utf-8")) for s in lines)
    return lines, utf8_bytes


def bench_nvtext_bpe(label: str, lines: list[str], utf8_bytes: int, merge_pairs_list: list[str], iters: int = 10) -> None:
    import cupy as cp

    # Build official NVIDIA nvtext::BPEMergePairs table on GPU
    mp_col = cudf.Series(merge_pairs_list, dtype="object")._column.to_pylibcudf()
    merge_pairs = plc.nvtext.byte_pair_encode.BPEMergePairs(mp_col)

    # Pre-upload column for GPU-resident compute-only measurement
    s_gpu = cudf.Series(lines, dtype="object")
    col_gpu = s_gpu._column.to_pylibcudf()
    sep = plc.Scalar.from_py(" ")

    # Warmup
    for _ in range(3):
        out = plc.nvtext.byte_pair_encode.byte_pair_encoding(col_gpu, merge_pairs, sep)
    cp.cuda.runtime.deviceSynchronize()

    # 1. GPU-Resident Compute Only
    t0 = time.perf_counter()
    for _ in range(iters):
        out = plc.nvtext.byte_pair_encode.byte_pair_encoding(col_gpu, merge_pairs, sep)
    cp.cuda.runtime.deviceSynchronize()
    el_gpu = (time.perf_counter() - t0) / iters
    mb_s_gpu = (utf8_bytes / 1e6) / el_gpu

    # 2. Full H2D (host Python list -> cuDF GPU string col) + Compute + D2H
    t1 = time.perf_counter()
    for _ in range(5):
        s_tmp = cudf.Series(lines, dtype="object")
        c_tmp = s_tmp._column.to_pylibcudf()
        out_tmp = plc.nvtext.byte_pair_encode.byte_pair_encoding(c_tmp, merge_pairs, sep)
        _ = cudf.Series._from_column(cudf.core.column.ColumnBase.from_pylibcudf(out_tmp)).to_arrow()
    cp.cuda.runtime.deviceSynchronize()
    el_e2e = (time.perf_counter() - t1) / 5
    mb_s_e2e = (utf8_bytes / 1e6) / el_e2e

    print(
        f"[RAPIDS nvtext::byte_pair_encoding | {label}] lines={len(lines):,} ({utf8_bytes/1048576:.2f} MB) | "
        f"GPU-Resident={el_gpu*1e3:.3f} ms ({mb_s_gpu/1000:.2f} GB/s = {mb_s_gpu:.0f} MB/s) | "
        f"E2E(H2D+BPE+D2H)={el_e2e*1e3:.2f} ms ({mb_s_e2e:.0f} MB/s)",
        flush=True,
    )


def bench_nvtext_wordpiece(label: str, lines: list[str], utf8_bytes: int, vocab_list: list[str], iters: int = 10) -> None:
    import cupy as cp

    v_col = cudf.Series(vocab_list, dtype="object")._column.to_pylibcudf()
    wp_vocab = plc.nvtext.wordpiece_tokenize.WordPieceVocabulary(v_col)
    s_gpu = cudf.Series(lines, dtype="object")
    col_gpu = s_gpu._column.to_pylibcudf()

    for _ in range(3):
        _ = plc.nvtext.wordpiece_tokenize.wordpiece_tokenize(col_gpu, wp_vocab, 256)
    cp.cuda.runtime.deviceSynchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = plc.nvtext.wordpiece_tokenize.wordpiece_tokenize(col_gpu, wp_vocab, 256)
    cp.cuda.runtime.deviceSynchronize()
    el_gpu = (time.perf_counter() - t0) / iters
    mb_s_gpu = (utf8_bytes / 1e6) / el_gpu
    print(
        f"[RAPIDS nvtext::wordpiece_tokenize | {label}] lines={len(lines):,} ({utf8_bytes/1048576:.2f} MB) | "
        f"GPU-Resident={el_gpu*1e3:.3f} ms ({mb_s_gpu/1000:.2f} GB/s = {mb_s_gpu:.0f} MB/s)",
        flush=True,
    )


def main() -> None:
    import cupy as cp

    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"[RAPIDS cuDF {cudf.__version__}] GPU={props['name'].decode()} | SMs={props['multiProcessorCount']}", flush=True)

    ja_path = Path("/mnt/c/Users/nisim/AppData/Local/Temp/ja_wiki_100k_raw.txt")
    en_path = Path("/mnt/c/Users/nisim/AppData/Local/Temp/gpu-tokenizer-blockbpe/data/input/pride_and_prejudice.txt")
    gpt2_merges_p = Path("/mnt/c/Users/nisim/AppData/Local/Temp/gpu-tokenizer-blockbpe/data/gpt2_tokenizer/merges.txt")
    ctok16_tok_p = Path("/mnt/d/works/pnp/llm-ime/.build/combu_v4/combu_jis2_16k/tokenizer.json")

    # Load GPT-2 merges (50k)
    gpt2_merges = [
        ln.strip()
        for ln in gpt2_merges_p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    # Load Combu 16k-JIS2 merges (same-vocab control!)
    tj = json.loads(ctok16_tok_p.read_text(encoding="utf-8"))
    raw_merges = tj["model"]["merges"]
    ctok16_merges = [
        (f"{m[0]} {m[1]}" if isinstance(m, list) else str(m))
        for m in raw_merges
    ]
    # Filter out any merge containing whitespace in pieces (nvtext BPEMergePairs splits on space)
    ctok16_merges_clean = [m for m in ctok16_merges if len(m.split(" ")) == 2]
    print(f"Loaded merges: GPT-2={len(gpt2_merges):,} | Same-Vocab 16k-JIS2={len(ctok16_merges_clean):,}", flush=True)

    # 1. JA Wiki 100k (12.68 MB) & 400k (50.72 MB)
    ja_100k, ja_100k_b = load_lines(ja_path, 1)
    ja_400k, ja_400k_b = load_lines(ja_path, 4)
    bench_nvtext_bpe("Same-V 16k-JIS2 | JA 100k", ja_100k, ja_100k_b, ctok16_merges_clean)
    bench_nvtext_bpe("Same-V 16k-JIS2 | JA 400k", ja_400k, ja_400k_b, ctok16_merges_clean)
    bench_nvtext_bpe("GPT-2 50k       | JA 100k", ja_100k, ja_100k_b, gpt2_merges)

    # 2. English Prose (Pride & Prejudice repeated to ~14 MB)
    en_lines, en_b = load_lines(en_path, 20)
    bench_nvtext_bpe("GPT-2 50k       | EN 14MB", en_lines, en_b, gpt2_merges)

    # 3. Official RAPIDS 26.10 nvtext::wordpiece_tokenize (GPU WordPiece ceiling reference)
    try:
        vocab_dict = tj["model"]["vocab"]
        toks = [k for k, _ in sorted(vocab_dict.items(), key=lambda kv: kv[1])]
        if "[UNK]" not in vocab_dict:
            toks[0] = "[UNK]"
        bench_nvtext_wordpiece("WordPiece 16k   | JA 100k", ja_100k, ja_100k_b, toks)
        bench_nvtext_wordpiece("WordPiece 16k   | JA 400k", ja_400k, ja_400k_b, toks)
        bench_nvtext_wordpiece("WordPiece 16k   | EN 14MB", en_lines, en_b, toks)
    except Exception as e:
        print(f"[INFO] nvtext::wordpiece_tokenize skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
