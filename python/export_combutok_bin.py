#!/usr/bin/env python3
"""
Export `combutok-12k` (`tokenizer.json`) into zero-dependency binary `CTOK` (~180 KB)
for Pure-Rust `dashi::tok::CombuTok` (zero serde/regex crates, <0.5 ms load, bit-for-bit parity!).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

ROOT = Path(r"D:\works\pnp\llm-ime")
DEFAULT_IN = ROOT / r".build\combu_v4\combu_tokenizer_12k\tokenizer.json"
DEFAULT_OUT = ROOT / r".build\combu_v4\combu_tokenizer_12k\combutok_12k.ctok"


def export_ctok(tok_json_path: Path, out_path: Path, version: int | None = None) -> int:
    obj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = obj["model"]["vocab"]
    merges_raw = obj["model"]["merges"]
    V = len(vocab)
    # Auto-detect CTOK v2 (Combu-SuperBPE punct-isolated cross-script pre-tokenizer) from pre_tokenizer regex
    if version is None:
        pt_regex = str(((obj.get("pre_tokenizer") or {}).get("pattern") or {}).get("Regex", ""))
        version = 2 if ("、" in pt_regex and "\\u4e00" not in pt_regex) else 1
    id_to_piece = [""] * V
    for piece, tid in vocab.items():
        assert 0 <= tid < V, f"Out-of-range tid {tid} for {piece!r}"
        id_to_piece[tid] = piece

    pad_id = int(vocab.get("[PAD]", 0))
    bos_id = int(vocab.get("[BOS]", 1))
    rev_bos_id = int(vocab.get("[REV_BOS]", 2))
    eos_id = int(vocab.get("[EOS]", 3))

    byte_to_tok = [0] * 256
    for b in range(256):
        key = f"<0x{b:02X}>"
        assert key in vocab, f"Missing byte fallback token {key}"
        byte_to_tok[b] = int(vocab[key])

    # Build vocab string table (UTF-8 bytes)
    v_offsets = [0]
    v_bytes = bytearray()
    for tid in range(V):
        piece = id_to_piece[tid]
        # Special & <0xXX> tokens stored as empty string in decode/char map?
        # Store raw UTF-8 piece so Rust can inspect both char pieces and <0xXX> cleanly.
        pb = piece.encode("utf-8")
        v_bytes.extend(pb)
        v_offsets.append(len(v_bytes))

    # Build rank-ordered merge triples (a, b, ab)
    merges: list[tuple[int, int, int]] = []
    for m in merges_raw:
        if isinstance(m, (list, tuple)):
            a_s, b_s = m[0], m[1]
        else:
            a_s, b_s = m.split(" ", 1)
        ab_s = a_s + b_s
        if a_s in vocab and b_s in vocab and ab_s in vocab:
            merges.append((int(vocab[a_s]), int(vocab[b_s]), int(vocab[ab_s])))

    buf = bytearray()
    buf.extend(b"CTOK")
    buf.extend(struct.pack("<6I", version, V, pad_id, bos_id, rev_bos_id, eos_id))
    buf.extend(struct.pack("<256H", *byte_to_tok))
    buf.extend(struct.pack(f"<{V + 1}I", *v_offsets))
    buf.extend(struct.pack("<I", len(v_bytes)))
    buf.extend(v_bytes)
    buf.extend(struct.pack("<I", len(merges)))
    for a, b, ab in merges:
        buf.extend(struct.pack("<3H", a, b, ab))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(f"[CTOK v{version} Export] OK -> {out_path} ({len(buf)/1024:.1f} KB | V={V} merges={len(merges)})")
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--version", type=int, default=None, help="Force CTOK version (1=script-split, 2=punct-isolated SuperBPE)")
    args = ap.parse_args()
    export_ctok(args.input, args.output, version=args.version)


if __name__ == "__main__":
    main()
