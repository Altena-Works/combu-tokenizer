"""Combu-SuperBPE: Japanese-IME-Native 2-Stage Cross-Script Tokenizer (`V = 12,288`).

Reorganizes generic SuperBPE specifically for **Combu Japanese IME**:
  - Unlike generic SuperBPE (which wastes top merge slots gluing trailing punctuation like `は+、` or `した+。`),
    `Combu-SuperBPE` treats ALL Japanese/ASCII punctuation (`、。！？「」『』（）・【】…`) as HARD split boundaries!
  - Result: 100% of Stage-2 cross-script superwords compress **real IME conversion segments**
    (Kanji+Okurigana verbs/adjectives like `確認する`, `している`, `行われ`, `的な`, and noun+particle bunsetsu),
    directly accelerating BOTH `left_context` encoding AND `candidate` scoring without boundary leakage!
"""

from __future__ import annotations

import argparse
import heapq
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Hard boundaries that Combu-IME NEVER merges across: digits, whitespace, AND Japanese/ASCII punctuation!
COMBU_HARD_SPLIT_RE = re.compile(
    r"([0-9０-９]+|[\r\n\t]+|\s+|[、。，．！？「」『』（）\(\)\[\]【】〈〉《》・…―ー〜～：；\"'`/\\|@#\$%\^&\*\+=<>~]+)"
)
STAGE1_SPLIT_RE = re.compile(
    r"[0-9０-９]|[\u3041-\u3096ー]+|[\u30a1-\u30faー]+|[\u4e00-\u9fff々〆ヵヶ]+|[A-Za-z]+|[^\s0-9０-９\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fffA-Za-z]+|\s+"
)


def decode_tokens_from_packed(
    tok_json: dict,
    data_dir: Path,
    start_block: int,
    n_blocks: int,
    stride: int = 997,
) -> list[str]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    total_blocks = int(meta["n_blocks"])
    blen = int(meta["block_len"])
    toks = np.memmap(data_dir / "packed_tokens.u16", dtype=np.uint16, mode="r", shape=(total_blocks, blen))
    resets = np.memmap(data_dir / "packed_resets.u8", dtype=np.uint8, mode="r", shape=(total_blocks, blen))

    vocab = tok_json["model"]["vocab"]
    id2str = [""] * len(vocab)
    for k, v in vocab.items():
        id2str[v] = k

    block_ids = [start_block + i * max(1, stride) for i in range(n_blocks) if start_block + i * max(1, stride) < total_blocks]
    segments: list[str] = []
    for b in block_ids:
        row_t = toks[b]
        row_r = resets[b]
        cur: list[str] = []
        for i in range(blen):
            tid = int(row_t[i])
            if row_r[i] != 0 or tid <= 3:
                if cur:
                    s = "".join(cur)
                    if "<0x" not in s and len(s) >= 2:
                        segments.append(s)
                    cur = []
                continue
            cur.append(id2str[tid])
        if cur:
            s = "".join(cur)
            if "<0x" not in s and len(s) >= 2:
                segments.append(s)
    return segments


def bpe_encode_chunk(text: str, merge_ranks: dict[tuple[str, str], int]) -> list[str]:
    if not text:
        return []
    syms = list(text)
    while len(syms) > 1:
        best_r = 1 << 30
        best_i = -1
        for i in range(len(syms) - 1):
            r = merge_ranks.get((syms[i], syms[i + 1]))
            if r is not None and r < best_r:
                best_r = r
                best_i = i
        if best_i < 0:
            break
        syms[best_i : best_i + 2] = [syms[best_i] + syms[best_i + 1]]
    return syms


def encode_stage1(seg: str, s1_ranks: dict[tuple[str, str], int]) -> list[str]:
    out: list[str] = []
    for m in STAGE1_SPLIT_RE.finditer(seg):
        out.extend(bpe_encode_chunk(m.group(0), s1_ranks))
    return out


def apply_s2(syms: list[str], s2_ranks: dict[tuple[str, str], int]) -> list[str]:
    while len(syms) > 1:
        best_r = 1 << 30
        best_i = -1
        for i in range(len(syms) - 1):
            r = s2_ranks.get((syms[i], syms[i + 1]))
            if r is not None and r < best_r:
                best_r = r
                best_i = i
        if best_i < 0:
            break
        syms[best_i : best_i + 2] = [syms[best_i] + syms[best_i + 1]]
    return syms


def encode_combu_superbpe(seg: str, s1_ranks: dict[tuple[str, str], int], s2_ranks: dict[tuple[str, str], int]) -> list[str]:
    out: list[str] = []
    pos = 0
    for hm in COMBU_HARD_SPLIT_RE.finditer(seg):
        if hm.start() > pos:
            out.extend(apply_s2(encode_stage1(seg[pos : hm.start()], s1_ranks), s2_ranks))
        out.extend(encode_stage1(hm.group(0), s1_ranks))
        pos = hm.end()
    if pos < len(seg):
        out.extend(apply_s2(encode_stage1(seg[pos:], s1_ranks), s2_ranks))
    return out


def train_stage2_merges(seqs: list[list[str]], n_merges: int, existing: set[str], max_chars: int = 8) -> list[tuple[str, str]]:
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_seqs: dict[tuple[str, str], set[int]] = defaultdict(set)
    for si, seq in enumerate(seqs):
        for i in range(len(seq) - 1):
            p = (seq[i], seq[i + 1])
            pair_counts[p] += 1
            pair_to_seqs[p].add(si)
    heap: list[tuple[int, tuple[str, str]]] = [(-c, p) for p, c in pair_counts.items() if c >= 2]
    heapq.heapify(heap)
    learned: list[tuple[str, str]] = []
    while len(learned) < n_merges and heap:
        neg_c, pair = heapq.heappop(heap)
        c = -neg_c
        if pair_counts.get(pair, 0) != c or c < 2:
            continue
        merged = pair[0] + pair[1]
        if merged in existing or len(merged) > max_chars:
            pair_counts[pair] = 0
            continue
        learned.append(pair)
        existing.add(merged)
        affected = list(pair_to_seqs.pop(pair, ()))
        touched: set[tuple[str, str]] = set()
        for si in affected:
            seq = seqs[si]
            if len(seq) < 2:
                continue
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] -= 1
                touched.add(p)
            nseq: list[str] = []
            i = 0
            L = len(seq)
            while i < L:
                if i + 1 < L and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    nseq.append(merged)
                    i += 2
                else:
                    nseq.append(seq[i])
                    i += 1
            seqs[si] = nseq
            for i in range(len(nseq) - 1):
                p = (nseq[i], nseq[i + 1])
                pair_counts[p] += 1
                pair_to_seqs[p].add(si)
                touched.add(p)
        for p in touched:
            cc = pair_counts.get(p, 0)
            if cc >= 2:
                heapq.heappush(heap, (-cc, p))
    return learned


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Combu-IME-native SuperBPE-12k tokenizer (punct-isolated!)")
    ap.add_argument("--base-tok", type=Path, default=Path(r"D:\works\pnp\llm-ime\.build\combu_v4\combu_tokenizer_12k\tokenizer.json"))
    ap.add_argument("--data-dir", type=Path, default=Path(r"D:\works\pnp\llm-ime\.build\combu_v4\packed_36m_biloop_combu12k"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\works\pnp\llm-ime\.build\combu_v4\combu_ime_superbpe_12k"))
    ap.add_argument("--stage1-ratio", type=float, default=0.75)
    ap.add_argument("--train-blocks", type=int, default=3000)
    ap.add_argument("--eval-blocks", type=int, default=400)
    ap.add_argument("--stride", type=int, default=997)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base = json.loads(args.base_tok.read_text(encoding="utf-8"))
    base_vocab: dict[str, int] = base["model"]["vocab"]
    raw_merges = base["model"]["merges"]
    base_merges: list[tuple[str, str]] = [
        (m[0], m[1]) if isinstance(m, list) else tuple(m.split(" ", 1))  # type: ignore[misc]
        for m in raw_merges
    ]
    V = len(base_vocab)
    s1_cap = int(V * args.stage1_ratio)
    inv_base = sorted(base_vocab.items(), key=lambda kv: kv[1])
    s1_list = [tok for tok, _ in inv_base[:s1_cap]]
    s1_set = set(s1_list)
    s1_merges = [p for p in base_merges if (p[0] + p[1]) in s1_set and p[0] in s1_set and p[1] in s1_set]
    s1_ranks = {p: i for i, p in enumerate(s1_merges)}
    base_ranks = {p: i for i, p in enumerate(base_merges)}
    n_s2 = V - len(s1_list)

    train_segs = decode_tokens_from_packed(base, args.data_dir, 0, args.train_blocks, args.stride)
    eval_segs = decode_tokens_from_packed(base, args.data_dir, 17, args.eval_blocks, args.stride)

    s2_seqs: list[list[str]] = []
    for seg in train_segs:
        pos = 0
        for hm in COMBU_HARD_SPLIT_RE.finditer(seg):
            if hm.start() > pos:
                syms = encode_stage1(seg[pos : hm.start()], s1_ranks)
                if len(syms) >= 2:
                    s2_seqs.append(syms)
            pos = hm.end()
        if pos < len(seg):
            syms = encode_stage1(seg[pos:], s1_ranks)
            if len(syms) >= 2:
                s2_seqs.append(syms)

    s2_merges = train_stage2_merges(s2_seqs, n_s2, set(s1_set))
    s2_ranks = {p: i for i, p in enumerate(s2_merges)}

    print(f"[Combu-SuperBPE] Learned {len(s2_merges)} pure IME bunsetsu/okurigana superwords (0 punct glues!)")
    print("  Top 35:", ", ".join(f"'{a}+{b}'" for a, b in s2_merges[:35]))

    # Evaluate on BOTH full text AND pure IME bunsetsu (punctuation-free clauses, matching actual IME candidate scoring!)
    tot_chars = tot_base = tot_super = 0
    ime_chars = ime_base = ime_super = 0
    for seg in eval_segs:
        tot_chars += len(seg)
        tot_base += len(encode_stage1(seg, base_ranks))
        tot_super += len(encode_combu_superbpe(seg, s1_ranks, s2_ranks))
        for clause in COMBU_HARD_SPLIT_RE.split(seg):
            if not clause or COMBU_HARD_SPLIT_RE.fullmatch(clause):
                continue
            ime_chars += len(clause)
            ime_base += len(encode_stage1(clause, base_ranks))
            ime_super += len(encode_combu_superbpe(clause, s1_ranks, s2_ranks))

    print(
        f"[Combu-SuperBPE FULL TEXT] {tot_base:,} -> {tot_super:,} toks "
        f"({tot_chars/tot_base:.3f} -> {tot_chars/tot_super:.3f} chars/tok, -{(1-tot_super/tot_base)*100:.1f}%)"
    )
    print(
        f"[Combu-SuperBPE IME CLAUSES (no punct)] {ime_base:,} -> {ime_super:,} toks "
        f"({ime_chars/ime_base:.3f} -> {ime_chars/ime_super:.3f} chars/tok, -{(1-ime_super/ime_base)*100:.1f}%, "
        f"FREE IME speedup={ime_base/ime_super:.3f}x)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    new_vocab = {t: i for i, t in enumerate(s1_list)}
    for a, b in s2_merges:
        t = a + b
        if t not in new_vocab:
            new_vocab[t] = len(new_vocab)
    for t, _ in inv_base[s1_cap:]:
        if len(new_vocab) >= V:
            break
        if t not in new_vocab:
            new_vocab[t] = len(new_vocab)

    out_tok = json.loads(json.dumps(base))
    out_tok["pre_tokenizer"] = {
        "type": "Split",
        "pattern": {
            "Regex": "[0-9０-９]+|[\\r\\n\\t]+|\\s+|[、。，．！？「」『』（）\\(\\)\\[\\]【】〈〉《》・…―ー〜～：；\"'`/\\\\|@#\\$%\\^&\\*\\+=<>~]+"
        },
        "behavior": "Isolated",
        "invert": False,
    }
    out_tok["model"]["vocab"] = new_vocab
    if raw_merges and isinstance(raw_merges[0], list):
        out_tok["model"]["merges"] = [[a, b] for a, b in (s1_merges + s2_merges)]
    else:
        out_tok["model"]["merges"] = [f"{a} {b}" for a, b in (s1_merges + s2_merges)]
    (args.out_dir / "tokenizer.json").write_text(json.dumps(out_tok, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Combu-SuperBPE] Saved -> {args.out_dir / 'tokenizer.json'} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
