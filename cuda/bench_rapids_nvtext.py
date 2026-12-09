#!/usr/bin/env python3
"""GPU baseline: NVIDIA RAPIDS `nvtext::byte_pair_encoding` (via pylibcudf) on a line corpus.

Caveats (read before comparing with CTOK-CUDA):
  * Output is a cuDF strings column of space-separated BPE pieces, not token IDs.
  * nvtext BPE applies merges to each row without CTOK's pretokenizer (only `separator` handling),
    so its segmentation is not identical to CTOK's.
  * "Same vocabulary" means: the merge list of a HF `tokenizer.json` (`--same-vocab-json`) with every
    merge whose pieces contain a space removed (nvtext's merge format is "a b"); the number of
    dropped merges is printed. The resulting merge set is therefore NOT identical.
  * GPU-resident time: strings column already on the GPU, timed with device synchronization.
  * "E2E" time here also includes building the cuDF column from a Python list (host-side string
    packing) and converting the output to Arrow, which CTOK-CUDA's E2E does not have to do.

Requires a Linux/WSL2 RAPIDS environment (cudf, pylibcudf, cupy).

Usage:
  python cuda/bench_rapids_nvtext.py --corpus ja_lines.txt --gpt2-merges merges.txt \
      [--same-vocab-json tokenizer.json] [--repeat 1 4] [--en-corpus en.txt --en-repeat 20]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cudf
import pylibcudf as plc


def load_lines(path: Path, repeat: int = 1) -> tuple[list[str], int]:
    base = [ln.rstrip("\r\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines = base * repeat
    utf8_bytes = sum(len(s.encode("utf-8")) for s in lines)
    return lines, utf8_bytes


def bench_nvtext_bpe(label: str, lines: list[str], utf8_bytes: int, merge_pairs_list: list[str], iters: int = 10) -> None:
    import cupy as cp

    mp_col = cudf.Series(merge_pairs_list, dtype="object")._column.to_pylibcudf()
    merge_pairs = plc.nvtext.byte_pair_encode.BPEMergePairs(mp_col)

    col_gpu = cudf.Series(lines, dtype="object")._column.to_pylibcudf()
    sep = plc.Scalar.from_py(" ")

    for _ in range(3):
        plc.nvtext.byte_pair_encode.byte_pair_encoding(col_gpu, merge_pairs, sep)
    cp.cuda.runtime.deviceSynchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        plc.nvtext.byte_pair_encode.byte_pair_encoding(col_gpu, merge_pairs, sep)
    cp.cuda.runtime.deviceSynchronize()
    el_gpu = (time.perf_counter() - t0) / iters

    t1 = time.perf_counter()
    for _ in range(5):
        c_tmp = cudf.Series(lines, dtype="object")._column.to_pylibcudf()
        out_tmp = plc.nvtext.byte_pair_encode.byte_pair_encoding(c_tmp, merge_pairs, sep)
        cudf.Series._from_column(cudf.core.column.ColumnBase.from_pylibcudf(out_tmp)).to_arrow()
    cp.cuda.runtime.deviceSynchronize()
    el_e2e = (time.perf_counter() - t1) / 5

    print(
        f"[RAPIDS nvtext::byte_pair_encoding | {label}] lines={len(lines):,} ({utf8_bytes / 1048576:.2f} MiB) | "
        f"GPU-resident={el_gpu * 1e3:.3f} ms ({utf8_bytes / 1e9 / el_gpu:.2f} GB/s) | "
        f"E2E incl. host column build + Arrow output={el_e2e * 1e3:.2f} ms ({utf8_bytes / 1e9 / el_e2e:.2f} GB/s)",
        flush=True,
    )


def main() -> None:
    import cupy as cp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="JA line corpus (one sample per line)")
    ap.add_argument("--gpt2-merges", type=Path, required=True, help="GPT-2 merges.txt")
    ap.add_argument("--same-vocab-json", type=Path, help="HF tokenizer.json whose merges are reused")
    ap.add_argument("--repeat", type=int, nargs="+", default=[1], help="corpus repeat factors")
    ap.add_argument("--en-corpus", type=Path, help="optional English text")
    ap.add_argument("--en-repeat", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    cp.cuda.Device(args.device).use()
    props = cp.cuda.runtime.getDeviceProperties(args.device)
    print(f"[RAPIDS cuDF {cudf.__version__}] GPU={props['name'].decode()} | SMs={props['multiProcessorCount']}", flush=True)

    gpt2_merges = [
        ln.strip()
        for ln in args.gpt2_merges.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    same_v: list[str] | None = None
    if args.same_vocab_json:
        tj = json.loads(args.same_vocab_json.read_text(encoding="utf-8"))
        raw = [(f"{m[0]} {m[1]}" if isinstance(m, list) else str(m)) for m in tj["model"]["merges"]]
        same_v = [m for m in raw if len(m.split(" ")) == 2]
        print(f"Same-vocab merges: kept {len(same_v):,} / {len(raw):,} (dropped {len(raw) - len(same_v):,} containing spaces)", flush=True)

    for rep in args.repeat:
        lines, nbytes = load_lines(args.corpus, rep)
        if same_v is not None:
            bench_nvtext_bpe(f"same-vocab merges | JA x{rep}", lines, nbytes, same_v)
        bench_nvtext_bpe(f"GPT-2 50k | JA x{rep}", lines, nbytes, gpt2_merges)

    if args.en_corpus:
        en_lines, en_b = load_lines(args.en_corpus, args.en_repeat)
        bench_nvtext_bpe(f"GPT-2 50k | EN x{args.en_repeat}", en_lines, en_b, gpt2_merges)


if __name__ == "__main__":
    main()
