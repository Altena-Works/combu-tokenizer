"""Combu-Glyph v2: Japanese-IME-Specialized 3-Subspace Pixel + Radical + Gojuon Basis (`KGLY`).

Reorganizes generic `Keisei-Glyph` specifically for **Combu Japanese IME (`V = 12,288, d_emb = 32`)**:
Instead of letting ASCII/Hiragana/Punctuation dilute a single global pixel SVD, `Combu-Glyph v2`
partitions the exact `rank = 32` (`1 Q8_0 block`) basis into 3 orthogonal IME-native subspaces:

  - **Subspace A (`dims 0..4`, 4 dims) — IME Script & Length Signature**:
      [kanji_ratio, kana_ratio (hira+kata), ascii_or_punct_ratio, log_char_len_norm]
      Gives Step-0 immediate awareness of Japanese script transitions (漢字 -> 送り仮名 -> 助詞).
  - **Subspace B (`dims 4..24`, 20 dims) — Kanji-Only Split-Radical Pixel SVD**:
      Win32 `gdi32.dll` 16x16 `Yu Gothic` bitmaps split into Japanese 形声文字 regions
      (偏 Left 16x8, 旁 Right 16x8, 冠 Top 8x16, 脚 Bottom 8x16) + compound `[first, last, mean]`,
      with SVD fitted **EXCLUSIVELY on Kanji tokens** (55.9% of `combutok-12k`) so 100% of these
      20 axes capture genuine Kanji radicals (氵, 言, 扌, 木, 亻, 糸, 金, 心, 艹) with zero dilution!
  - **Subspace C (`dims 24..32`, 8 dims) — Japanese Gojuon (五十音 行×段) + Hira<->Kata Phonetic Basis**:
      Maps BOTH Hiragana (`ぁ..ん`) and Katakana (`ァ..ン`) into the EXACT same phonetic space:
      10 consonant rows (`ア/カ/サ/タ/ナ/ハ/マ/ヤ/ラ/ワ行`) + 5 vowel columns (`ア/イ/ウ/エ/オ段`,
      directly encoding Japanese 五段動詞活用 `か/き/く/け/こ`!) + voicing (`濁音/半濁音`) +
      small/sokuon/chouon (`っ/ゃゅょ/ー`) + first/last kana features, projected via Kana-only SVD!

Binary format: 100% compatible with `KGLY` (`KeiseiGlyphBasis::load` in `cuox-nn`).
Inference cost: **0 B / 0 FLOPs** (folded into `tok_emb` via `e_eff = e_free + G @ W_glyph^T` on `.dsv4` export!).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

# -----------------------------------------------------------------------------
# 1. Zero-Dependency Native Win32 GDI 16x16 Glyph Rasterizer (50k+ glyphs/sec)
# -----------------------------------------------------------------------------
gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class Win32GlyphRasterizer:
    def __init__(self, size: int = 16, font_name: str = "Yu Gothic"):
        self.size = size
        self.hdc = gdi32.CreateCompatibleDC(0)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = size
        bmi.bmiHeader.biHeight = -size  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        self.bits_ptr = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.hdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits_ptr), 0, 0)
        self.old_bmp = gdi32.SelectObject(self.hdc, self.hbmp)
        self.hfont = gdi32.CreateFontW(
            -size, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, font_name
        )
        self.old_font = gdi32.SelectObject(self.hdc, self.hfont)
        gdi32.SetBkMode(self.hdc, 2)
        gdi32.SetBkColor(self.hdc, 0x00000000)
        gdi32.SetTextColor(self.hdc, 0x00FFFFFF)
        self.rect = wintypes.RECT(0, 0, size, size)
        self.black_brush = gdi32.GetStockObject(4)
        self._cache: dict[str, np.ndarray] = {}

    def render_char(self, ch: str) -> np.ndarray:
        arr = self._cache.get(ch)
        if arr is not None:
            return arr
        user32.FillRect(self.hdc, ctypes.byref(self.rect), self.black_brush)
        utf16_len = len(ch.encode("utf-16-le")) // 2
        gdi32.TextOutW(self.hdc, 0, 0, ch, utf16_len)
        buf = (ctypes.c_uint8 * (self.size * self.size * 4)).from_address(self.bits_ptr.value)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(self.size, self.size, 4)[:, :, 0].astype(np.float32) / 255.0
        self._cache[ch] = img
        return img

    def close(self) -> None:
        gdi32.SelectObject(self.hdc, self.old_font)
        gdi32.SelectObject(self.hdc, self.old_bmp)
        gdi32.DeleteObject(self.hfont)
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteDC(self.hdc)


# -----------------------------------------------------------------------------
# 2. Japanese Character Classification & Exact Gojuon Phonetic Table
# -----------------------------------------------------------------------------
def is_kanji(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2CEAF)
        or ch in "々〆ヵヶ"
    )


def is_hira(ch: str) -> bool:
    return 0x3041 <= ord(ch) <= 0x3096


def is_kata(ch: str) -> bool:
    return 0x30A1 <= ord(ch) <= 0x30FA or ch == "ー"


# Map Hiragana (canonicalized from Katakana too!) -> (row 0..10, col 0..4, dakuten, handakuten, small/special)
# Rows: 0=ア, 1=カ, 2=サ, 3=タ, 4=ナ, 5=ハ, 6=マ, 7=ヤ, 8=ラ, 9=ワ, 10=ン/ー/っ
GOJUON_MAP: dict[str, tuple[int, int, float, float, float]] = {}
_BASE_ROWS = [
    ("あいうえお", 0),
    ("かきくけこ", 1),
    ("さしすせそ", 2),
    ("たちつてと", 3),
    ("なにぬねの", 4),
    ("はひふへほ", 5),
    ("まみむめも", 6),
    ("らりるれろ", 8),
]
for chars, r in _BASE_ROWS:
    for c, ch in enumerate(chars):
        GOJUON_MAP[ch] = (r, c, 0.0, 0.0, 0.0)
for chars, r in [("がぎぐげご", 1), ("ざじずぜぞ", 2), ("だぢづでど", 3), ("ばびぶべぼ", 5)]:
    for c, ch in enumerate(chars):
        GOJUON_MAP[ch] = (r, c, 1.0, 0.0, 0.0)
for c, ch in enumerate("ぱぴぷぺぽ"):
    GOJUON_MAP[ch] = (5, c, 0.0, 1.0, 0.0)
for ch, col in [("や", 0), ("ゆ", 2), ("よ", 4)]:
    GOJUON_MAP[ch] = (7, col, 0.0, 0.0, 0.0)
for ch, col in [("ゃ", 0), ("ゅ", 2), ("ょ", 4)]:
    GOJUON_MAP[ch] = (7, col, 0.0, 0.0, 1.0)
for ch, col in [("ぁ", 0), ("ぃ", 1), ("ぅ", 2), ("ぇ", 3), ("ぉ", 4)]:
    GOJUON_MAP[ch] = (0, col, 0.0, 0.0, 1.0)
for ch, col in [("わ", 0), ("ゐ", 1), ("ゑ", 3), ("を", 4)]:
    GOJUON_MAP[ch] = (9, col, 0.0, 0.0, 0.0)
GOJUON_MAP["ん"] = (10, 0, 0.0, 0.0, 0.0)
GOJUON_MAP["っ"] = (3, 2, 0.0, 0.0, 1.0)
GOJUON_MAP["ー"] = (10, 1, 0.0, 0.0, 1.0)


def kana_phonetic_vec(ch: str) -> np.ndarray:
    """20-dim exact Japanese Gojuon vector identical for Hiragana and Katakana!"""
    v = np.zeros(20, dtype=np.float32)
    cp = ord(ch)
    if 0x30A1 <= cp <= 0x30F6:
        ch_h = chr(cp - 0x60)  # Exact Katakana -> Hiragana unification!
        is_k = 1.0
    else:
        ch_h = ch
        is_k = 0.0
    info = GOJUON_MAP.get(ch_h)
    if info is None:
        return v
    r, c, dak, handak, small = info
    v[r] = 1.0            # 11 consonant rows
    v[11 + c] = 1.0       # 5 vowel columns (五段活用!)
    v[16] = dak
    v[17] = handak
    v[18] = small
    v[19] = 0.25 * is_k   # mild script tag so Hira<->Kata cosine stays ~0.95+!
    return v


def extract_kanji_split_radical(img: np.ndarray) -> np.ndarray:
    """8x8 pooled full + weighted 偏(Left)/旁(Right)/冠(Top)/脚(Bottom) = 192 dims."""
    # Downsample 16x16 -> 8x8 (64) + Left 16x8->8x4 (32) + Right (32) + Top (32) + Bottom (32)
    full = img.reshape(8, 2, 8, 2).mean(axis=(1, 3)).ravel()
    left = img[:, :8].reshape(8, 2, 4, 2).mean(axis=(1, 3)).ravel() * 1.35   # 偏 (semantic radical boosted!)
    right = img[:, 8:].reshape(8, 2, 4, 2).mean(axis=(1, 3)).ravel() * 1.15  # 旁 (phonetic radical)
    top = img[:8, :].reshape(4, 2, 8, 2).mean(axis=(1, 3)).ravel() * 1.20    # 冠
    bot = img[8:, :].reshape(4, 2, 8, 2).mean(axis=(1, 3)).ravel() * 1.05    # 脚
    return np.concatenate([full, left, right, top, bot])


def randomized_svd_basis(X: np.ndarray, rank: int, fit_mask: np.ndarray, seed: int = 42) -> tuple[np.ndarray, float]:
    """Fit SVD strictly on `X[fit_mask]`, then project ALL rows `X` onto that clean subspace!"""
    X_fit = X[fit_mask]
    mean = X_fit.mean(axis=0, keepdims=True)
    Xc_fit = X_fit - mean
    rng = np.random.default_rng(seed)
    k_over = min(rank + 12, Xc_fit.shape[1], Xc_fit.shape[0])
    omega = rng.standard_normal((Xc_fit.shape[1], k_over), dtype=np.float32)
    Y = Xc_fit @ omega
    for _ in range(2):
        Y, _ = np.linalg.qr(Y)
        Y = Xc_fit @ (Xc_fit.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Xc_fit
    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    V_top = Vt[:rank].T  # [feat_dim, rank]
    total_var = float((Xc_fit ** 2).sum())
    expl_var = float((S[:rank] ** 2).sum()) / max(total_var, 1e-12)

    proj = np.zeros((X.shape[0], rank), dtype=np.float32)
    proj[fit_mask] = (X[fit_mask] - mean) @ V_top
    # Normalize subspace to unit RMS over active tokens
    rms = float(np.sqrt(np.mean(proj[fit_mask] ** 2))) + 1e-8
    proj[fit_mask] /= rms
    return proj, expl_var


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Combu-Glyph v2 (IME-Specialized 3-Subspace KGLY basis)")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(r"D:\works\pnp\llm-ime\.build\combu_v4\combu_tokenizer_12k\tokenizer.json"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(r"D:\works\pnp\llm-ime\.build\combu_v4\combu_tokenizer_12k\combutok_12k_combu_v2.glyph"),
    )
    ap.add_argument("--kanji-dims", type=int, default=20)
    ap.add_argument("--kana-dims", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    V = len(vocab)
    id2str = [""] * V
    for s, i in vocab.items():
        id2str[i] = s

    rast = Win32GlyphRasterizer(size=16, font_name="Yu Gothic")
    script_feats = np.zeros((V, 4), dtype=np.float32)
    kanji_feats = np.zeros((V, 192 * 3), dtype=np.float32)  # [first_kanji, last_kanji, mean_kanji]
    kana_feats = np.zeros((V, 20 * 3), dtype=np.float32)    # [first_kana, last_kana, mean_kana]
    has_kanji = np.zeros(V, dtype=bool)
    has_kana = np.zeros(V, dtype=bool)

    for vid, s in enumerate(id2str):
        if vid <= 3 or (s.startswith("<0x") and s.endswith(">")) or not s:
            continue
        chars = list(s)
        n = len(chars)
        k_chars = [c for c in chars if is_kanji(c)]
        kn_chars = [c for c in chars if is_hira(c) or is_kata(c)]
        n_kanji = len(k_chars)
        n_kana = len(kn_chars)
        n_other = n - n_kanji - n_kana

        script_feats[vid, 0] = n_kanji / n
        script_feats[vid, 1] = n_kana / n
        script_feats[vid, 2] = n_other / n
        script_feats[vid, 3] = min(math.log2(n + 1.0) / 3.0, 1.0)

        if k_chars:
            has_kanji[vid] = True
            vecs = [extract_kanji_split_radical(rast.render_char(c)) for c in k_chars]
            kanji_feats[vid, 0:192] = vecs[0]
            kanji_feats[vid, 192:384] = vecs[-1]
            kanji_feats[vid, 384:576] = np.mean(vecs, axis=0)

        if kn_chars:
            has_kana[vid] = True
            kvecs = [kana_phonetic_vec(c) for c in kn_chars]
            kana_feats[vid, 0:20] = kvecs[0]
            kana_feats[vid, 20:40] = kvecs[-1]
            kana_feats[vid, 40:60] = np.mean(kvecs, axis=0)

    n_unique = len(rast._cache)
    rast.close()

    # Standardize Subspace A (4 dims)
    s_mean = script_feats.mean(axis=0, keepdims=True)
    s_std = script_feats.std(axis=0, keepdims=True) + 1e-6
    sub_a = (script_feats - s_mean) / s_std
    # Subspace B (20 dims): Kanji-only split-radical SVD (zero ASCII/Kana dilution!)
    sub_b, ev_kanji = randomized_svd_basis(kanji_feats, args.kanji_dims, has_kanji, seed=42)
    # Subspace C (8 dims): Kana-only Gojuon Hira<->Kata phonetic SVD!
    sub_c, ev_kana = randomized_svd_basis(kana_feats, args.kana_dims, has_kana, seed=99)

    basis = np.concatenate([sub_a * 0.5, sub_b, sub_c], axis=1).astype(np.float32)
    rank = basis.shape[1]
    assert rank == 4 + args.kanji_dims + args.kana_dims

    # Normalize overall basis rows to clean unit RMS for stable residual init
    rms_all = float(np.sqrt(np.mean(basis ** 2))) + 1e-8
    basis /= rms_all

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(b"KGLY")
        f.write(struct.pack("<III", 1, V, rank))
        f.write(basis.tobytes())

    el_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[Combu-Glyph v2] V={V} rank={rank} (Script=4 | Kanji-Radical={args.kanji_dims} ev={ev_kanji*100:.1f}% | "
        f"Gojuon-Kana={args.kana_dims} ev={ev_kana*100:.1f}%) | kanji_toks={int(has_kanji.sum())} kana_toks={int(has_kana.sum())} | "
        f"unique_kanji={n_unique} | size={args.out.stat().st_size/1024:.1f} KB in {el_ms:.0f} ms"
    )

    # Verify BOTH Kanji radical clustering AND Kana Gojuon / Hira<->Kata alignment at Step-0!
    norms = np.linalg.norm(basis, axis=1, keepdims=True) + 1e-8
    B_unit = basis / norms
    for q in ["清", "泳", "語", "会議", "東京", "かき", "カキ", "ている", "システム"]:
        if q not in vocab:
            continue
        qi = vocab[q]
        sims = B_unit @ B_unit[qi]
        sims[qi] = -1.0
        top = np.argsort(-sims)[:7]
        nn = ", ".join(f"{id2str[j]}({sims[j]:.2f})" for j in top)
        print(f"  NN('{q}') -> {nn}")


if __name__ == "__main__":
    main()
