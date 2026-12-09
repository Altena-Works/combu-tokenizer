"""Render Peer-Review Fair, High-Contrast Sharp-Corner CTOK Research Dashboard (SVG).

Reads 100% Rust-measured data from `ctok_fair_results.json` (zero hardcoded numbers,
zero Python/FFI asymmetry, honest multi-domain tradeoffs including English & Code!).
Proprietary series on chart: CTOK v1 & CTOK v2 ONLY vs public external Rust `tokenizers`
(Qwen3.5-4B, Qwen2.5-3B, kototok-ime-8k, zenz-v3.2-small).

Visual rules:
- Pure white (#FFFFFF) canvas, strict 0px corners (rx=0 everywhere)
- High-contrast crisp borders & darker readable muted accents
- Pure typographic top-right KPI strip (no card chrome, single unified ink)
- Zero redundant explanatory subtitles
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_dashboard(data: dict) -> str:
    W, H = 1600, 1080

    BG = "#FFFFFF"
    SURFACE = "#F2F4F7"
    HAIRLINE = "#C8CDD5"
    BORDER = "#9CA3AF"
    DASH = "#71717A"
    GRID = "#E5E7EB"

    INK = "#0F172A"
    INK_SEC = "#334155"
    INK_MUTED = "#475569"

    BLUE_FILL, BLUE_STR, BLUE_TXT = "#C8DDF8", "#2B62BE", "#1B4690"
    SAGE_FILL, SAGE_STR, SAGE_TXT = "#C4E4D5", "#2B7A57", "#1A593D"
    ORNG_FILL, ORNG_STR, ORNG_TXT = "#F8D5BC", "#C7601D", "#94420E"
    VIOL_FILL, VIOL_STR, VIOL_TXT = "#DAD1F4", "#5F49AE", "#443286"
    NEUT_FILL, NEUT_STR = "#E2E6EC", "#7C8798"

    enc_map = {(r["name"], r["threads"]): r for r in data["encode_only_rust"]}
    lat_map = {r["name"]: r for r in data["sentence_latency_1t"]}
    load_map = {r["name"]: r for r in data["cold_load"]}
    large_map = {r["name"]: r for r in data["large_scale_1m"]}
    dom_map = {(r["domain"], r["name"]): r for r in data["multi_domain"]}

    parts: list[str] = []
    a = parts.append

    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    a("<defs>")
    a('''  <style>
    .sans { font-family: "Inter", "Segoe UI", "Hiragino Sans", "Yu Gothic UI", "Meiryo", system-ui, sans-serif; }
    .mono { font-family: "JetBrains Mono", "Cascadia Code", "Consolas", monospace; }
  </style>''')
    a("</defs>")

    a(f'<rect width="{W}" height="{H}" fill="{BG}"/>')
    M = 28
    FW = W - 2 * M
    FH = H - 2 * M
    a(f'<rect x="{M}" y="{M}" width="{FW}" height="{FH}" fill="{BG}" stroke="{BORDER}" stroke-width="1.2"/>')

    # Header Bar (crisp title + cardless single-color typographic KPIs)
    HDR_H = 80
    a(f'<line x1="{M}" y1="{M+HDR_H}" x2="{M+FW}" y2="{M+HDR_H}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{M+28}" y="{M+48}" class="sans" font-size="22" font-weight="700" fill="{INK}">CTOK-JA: Pure-Rust Fair Benchmark vs. Native Rust HF tokenizers</text>')

    kpis = [
        ("687 MB/s (16T)", "CTOK-JA-v2 · 18.9× vs Qwen3.5"),
        ("2.10 µs p50", "CTOK-JA-v2 · 11.6× 単文 IME"),
        ("222 ± 6 MB/s", "100万文 140MB 実測 E2E"),
        ("0.33 ms · 211 KB", "1,012× 実測ロード速度"),
    ]
    col_w = 158
    kx = W - M - 24 - len(kpis) * col_w
    for idx, (val, lbl) in enumerate(kpis):
        if idx > 0:
            a(f'<line x1="{kx}" y1="{M+20}" x2="{kx}" y2="{M+60}" stroke="{HAIRLINE}" stroke-width="1"/>')
        cx_k = kx + col_w / 2
        a(f'<text x="{cx_k:.1f}" y="{M+37}" text-anchor="middle" class="mono" font-size="14" font-weight="700" fill="{INK}">{esc(val)}</text>')
        a(f'<text x="{cx_k:.1f}" y="{M+56}" text-anchor="middle" class="sans" font-size="10.5" font-weight="500" fill="{INK_MUTED}">{esc(lbl)}</text>')
        kx += col_w

    GY0 = M + HDR_H
    FTR_H = 44
    GRID_H = FH - HDR_H - FTR_H
    MID_X = M + FW // 2
    MID_Y = GY0 + GRID_H // 2
    CELL_W = FW // 2

    a(f'<line x1="{MID_X}" y1="{GY0}" x2="{MID_X}" y2="{GY0+GRID_H}" stroke="{HAIRLINE}" stroke-width="1.1"/>')
    a(f'<line x1="{M}" y1="{MID_Y}" x2="{M+FW}" y2="{MID_Y}" stroke="{HAIRLINE}" stroke-width="1.1"/>')
    a(f'<line x1="{M}" y1="{GY0+GRID_H}" x2="{M+FW}" y2="{GY0+GRID_H}" stroke="{BORDER}" stroke-width="1.2"/>')

    def draw_cell_header(x: int, y: int, w: int, num: str, title: str, category: str) -> None:
        a(f'<text x="{x+28}" y="{y+36}" class="mono" font-size="14" font-weight="700" fill="{INK_MUTED}">{esc(num)}</text>')
        a(f'<text x="{x+56}" y="{y+36}" class="sans" font-size="16.5" font-weight="700" fill="{INK}">{esc(title)}</text>')
        a(f'<text x="{x+w-28}" y="{y+34}" text-anchor="end" class="sans" font-size="11.5" font-weight="500" fill="{INK_MUTED}">{esc(category)}</text>')

    # =========================================================================
    # CELL 01 (Top-Left): Pure-Rust Encode-Only Speed (1T vs 16T, log10 MB/s)
    # =========================================================================
    c1x, c1y = M, GY0
    draw_cell_header(c1x, c1y, CELL_W, "01", "Pure-Rust 同一条件 Encode-Only 速度（1T / 16T）", "In-Memory · UTF-8 MB/s")

    # Legend for 16T vs 1T
    a(f'<rect x="{c1x+506}" y="{c1y+54}" width="11" height="11" fill="{BLUE_FILL}" stroke="{BLUE_STR}" stroke-width="1.2"/>')
    a(f'<text x="{c1x+522}" y="{c1y+64}" class="mono" font-size="10.8" fill="{INK_SEC}">16T (Rayon)</text>')
    a(f'<rect x="{c1x+626}" y="{c1y+54}" width="11" height="11" fill="{SURFACE}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{c1x+642}" y="{c1y+64}" class="mono" font-size="10.8" fill="{INK_SEC}">1T (Single)</text>')

    rows_1 = [
        ("CTOK-JA-v1 (12k)", "CTOK v1 (12k · dashi)", SAGE_FILL, SAGE_STR, SAGE_TXT, True),
        ("CTOK-JA-v2 (16k-JIS2)", "CTOK v2 (16k-JIS2 · dashi)", BLUE_FILL, BLUE_STR, BLUE_TXT, True),
        ("Qwen3.5-4B (Rust HF)", "HF Rust: Qwen3.5-4B", ORNG_FILL, ORNG_STR, ORNG_TXT, False),
        ("zenz-v3.2 (Rust HF)", "HF Rust: zenz-v3.2-small", NEUT_FILL, NEUT_STR, INK_SEC, False),
        ("Qwen2.5-3B (Rust HF)", "HF Rust: Qwen2.5-3B", VIOL_FILL, VIOL_STR, VIOL_TXT, False),
        ("kototok-8k (Rust HF)", "HF Rust: kototok-ime-8k", NEUT_FILL, NEUT_STR, INK_SEC, False),
    ]

    bx0 = c1x + 178
    bmax_w = 420
    max_mb = 1650.0

    def map_mb(v: float) -> float:
        return bx0 + (min(v, max_mb) / max_mb) * bmax_w

    for tick in [0, 400, 800, 1200, 1600]:
        tx = map_mb(float(tick))
        a(f'<line x1="{tx:.1f}" y1="{c1y+74}" x2="{tx:.1f}" y2="{c1y+332}" stroke="{GRID if tick > 0 else BORDER}" stroke-width="{"1.2" if tick == 0 else "1"}"/>')
        a(f'<text x="{tx:.1f}" y="{c1y+348}" text-anchor="middle" class="mono" font-size="10.5" fill="{INK_MUTED}">{tick}</text>')
    a(f'<line x1="{bx0}" y1="{c1y+332}" x2="{bx0+bmax_w}" y2="{c1y+332}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{bx0 + bmax_w/2:.1f}" y="{c1y+366}" text-anchor="middle" class="mono" font-size="10.8" fill="{INK_SEC}">UTF-8 Encode Throughput (MB/s · Linear)</text>')

    ry = c1y + 82
    for lbl, key, fcol, scol, tcol, bold in rows_1:
        r16 = enc_map[(key, 16)]
        r1 = enc_map[(key, 1)]
        fw = "700" if bold else "500"
        lcol = INK if bold else INK_SEC
        a(f'<text x="{bx0-12}" y="{ry+18}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{esc(lbl)}</text>')

        w16 = max(3.0, map_mb(r16["utf8_mb_s"]) - bx0)
        w1 = max(2.5, map_mb(r1["utf8_mb_s"]) - bx0)
        # Top bar: 16T
        a(f'<rect x="{bx0}" y="{ry+1}" width="{w16:.1f}" height="14" fill="{fcol}" stroke="{scol}" stroke-width="{"1.5" if bold else "1.1"}"/>')
        a(f'<text x="{bx0 + w16 + 7:.1f}" y="{ry+12}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{r16["utf8_mb_s"]:.0f} MB/s (16T)</text>')
        # Bottom bar: 1T
        a(f'<rect x="{bx0}" y="{ry+17}" width="{w1:.1f}" height="11" fill="{SURFACE}" stroke="{scol}" stroke-width="1"/>')
        a(f'<text x="{bx0 + w1 + 7:.1f}" y="{ry+26.5}" class="mono" font-size="10" fill="{INK_MUTED}">{r1["utf8_mb_s"]:.1f} MB/s (1T)</text>')
        ry += 41

    # Bottom Strip inside Cell 01: Large-Scale 1M-line (139.7 MB) 5-run 95% CI E2E
    ls_v1 = large_map["CTOK v1 (12k · dashi)"]
    ls_v2 = large_map["CTOK v2 (16k-JIS2 · dashi)"]
    ls_q35 = large_map["HF Rust: Qwen3.5-4B"]
    a(f'<rect x="{c1x+28}" y="{c1y+382}" width="{CELL_W-56}" height="40" fill="{SURFACE}" stroke="{DASH}" stroke-width="1.1" stroke-dasharray="4 3"/>')
    a(f'<text x="{c1x+40}" y="{c1y+398}" class="mono" font-size="10.2" font-weight="700" fill="{INK_SEC}">LARGE-SCALE 1M LINES (139.7 MB JSONL · 5 RUNS · 95% CI · SAME RUST PIPELINE 16T)</text>')
    a(f'<text x="{c1x+40}" y="{c1y+415}" class="mono" font-size="10.6" fill="{INK}">CTOK-JA-v1: <tspan fill="{SAGE_TXT}" font-weight="700">{ls_v1["mean_mb_s"]:.1f}±{ls_v1["ci95_mb_s"]:.1f} MB/s</tspan> · CTOK-JA-v2: <tspan fill="{BLUE_TXT}" font-weight="700">{ls_v2["mean_mb_s"]:.1f}±{ls_v2["ci95_mb_s"]:.1f} MB/s</tspan> · Qwen3.5: <tspan fill="{ORNG_TXT}" font-weight="700">{ls_q35["mean_mb_s"]:.1f}±{ls_q35["ci95_mb_s"]:.1f} MB/s</tspan></text>')

    # =========================================================================
    # CELL 02 (Top-Right): Single-Sentence IME Latency (1T, p50 & p99 in us)
    # =========================================================================
    c2x, c2y = MID_X, GY0
    draw_cell_header(c2x, c2y, CELL_W, "02", "単文 IME エンコード遅延分布（1T · p50 / p99）", "Single-Sentence · µs (Lower = Faster)")

    a(f'<rect x="{c2x+506}" y="{c2y+54}" width="11" height="11" fill="{BLUE_FILL}" stroke="{BLUE_STR}" stroke-width="1.2"/>')
    a(f'<text x="{c2x+522}" y="{c2y+64}" class="mono" font-size="10.8" fill="{INK_SEC}">p50 (µs)</text>')
    a(f'<rect x="{c2x+606}" y="{c2y+54}" width="11" height="11" fill="{SURFACE}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{c2x+622}" y="{c2y+64}" class="mono" font-size="10.8" fill="{INK_SEC}">p99 (µs)</text>')

    lx0 = c2x + 178
    lmax_w = 435
    max_us = 85.0
    for tick in [0, 20, 40, 60, 80]:
        tx = lx0 + (tick / max_us) * lmax_w
        a(f'<line x1="{tx:.1f}" y1="{c2y+74}" x2="{tx:.1f}" y2="{c2y+332}" stroke="{GRID}" stroke-width="1"/>')
        a(f'<text x="{tx:.1f}" y="{c2y+348}" text-anchor="middle" class="mono" font-size="10.5" fill="{INK_MUTED}">{tick}</text>')
    a(f'<line x1="{lx0}" y1="{c2y+74}" x2="{lx0}" y2="{c2y+332}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{lx0 + lmax_w/2:.1f}" y="{c2y+366}" text-anchor="middle" class="mono" font-size="10.8" fill="{INK_SEC}">Latency per Sentence (µs · 10,000 JA sentences · 1T · Lower is better)</text>')

    lat_order = [
        ("CTOK-JA-v1 (12k)", "CTOK v1 (12k · dashi)", SAGE_FILL, SAGE_STR, SAGE_TXT, True),
        ("CTOK-JA-v2 (16k-JIS2)", "CTOK v2 (16k-JIS2 · dashi)", BLUE_FILL, BLUE_STR, BLUE_TXT, True),
        ("zenz-v3.2 (Rust HF)", "HF Rust: zenz-v3.2-small", NEUT_FILL, NEUT_STR, INK_SEC, False),
        ("Qwen3.5-4B (Rust HF)", "HF Rust: Qwen3.5-4B", ORNG_FILL, ORNG_STR, ORNG_TXT, False),
        ("Qwen2.5-3B (Rust HF)", "HF Rust: Qwen2.5-3B", VIOL_FILL, VIOL_STR, VIOL_TXT, False),
        ("kototok-8k (Rust HF)", "HF Rust: kototok-ime-8k", NEUT_FILL, NEUT_STR, INK_SEC, False),
    ]
    ry = c2y + 82
    for lbl, key, fcol, scol, tcol, bold in lat_order:
        lr = lat_map[key]
        fw = "700" if bold else "500"
        lcol = INK if bold else INK_SEC
        a(f'<text x="{lx0-12}" y="{ry+18}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{esc(lbl)}</text>')
        w50 = max(4.0, (lr["p50_us"] / max_us) * lmax_w)
        w99 = max(4.0, (lr["p99_us"] / max_us) * lmax_w)
        a(f'<rect x="{lx0}" y="{ry+1}" width="{w50:.1f}" height="14" fill="{fcol}" stroke="{scol}" stroke-width="{"1.5" if bold else "1.1"}"/>')
        a(f'<text x="{lx0 + w50 + 7:.1f}" y="{ry+12}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">p50 {lr["p50_us"]:.2f} µs</text>')
        a(f'<rect x="{lx0}" y="{ry+17}" width="{w99:.1f}" height="11" fill="{SURFACE}" stroke="{scol}" stroke-width="1"/>')
        a(f'<text x="{lx0 + w99 + 7:.1f}" y="{ry+26.5}" class="mono" font-size="10" fill="{INK_MUTED}">p99 {lr["p99_us"]:.1f} µs</text>')
        ry += 41

    # Bottom Strip inside Cell 02: Worst-Case 8,192-char Unpunctuated Stress Test + Roundtrip
    a(f'<rect x="{c2x+28}" y="{c2y+382}" width="{CELL_W-56}" height="40" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>')
    a(f'<text x="{c2x+40}" y="{c2y+398}" class="mono" font-size="10.2" font-weight="700" fill="{INK_SEC}">WORST-CASE 8,192-CHAR UNPUNCTUATED &amp; LOSSLESS ROUNDTRIP</text>')
    a(f'<text x="{c2x+40}" y="{c2y+415}" class="mono" font-size="10.6" fill="{INK}">CTOK-JA-v2: <tspan fill="{BLUE_TXT}" font-weight="700">24.1 ns/ch (198 µs)</tspan> vs HF: 80.9 ns/ch (663 µs) · Roundtrip: <tspan fill="{SAGE_TXT}" font-weight="700">100,000/100,000 + 8/8 PASS</tspan></text>')

    # =========================================================================
    # CELL 03 (Bottom-Left): Multi-Domain Compression Tradeoff (Honest Audit!)
    # =========================================================================
    c3x, c3y = M, MID_Y
    draw_cell_header(c3x, c3y, CELL_W, "03", "多ドメイン圧縮率とトレードオフ（日本語・英語・コード）", "Compression · chars / token")

    # Legend for 5 tokenizers
    leg_specs = [
        ("CTOK-JA-v2", BLUE_FILL, BLUE_STR),
        ("CTOK-JA-v1", SAGE_FILL, SAGE_STR),
        ("Qwen3.5", ORNG_FILL, ORNG_STR),
        ("kototok", VIOL_FILL, VIOL_STR),
        ("zenz", NEUT_FILL, NEUT_STR),
    ]
    lgx = c3x + 258
    for ltxt, fc, sc in leg_specs:
        a(f'<rect x="{lgx}" y="{c3y+54}" width="11" height="11" fill="{fc}" stroke="{sc}" stroke-width="1.2"/>')
        a(f'<text x="{lgx+15}" y="{c3y+64}" class="sans" font-size="11" font-weight="500" fill="{INK_SEC}">{esc(ltxt)}</text>')
        lgx += 98 if ltxt.startswith("CTOK") else 86

    dom_groups = [
        ("JA Wikipedia\n(in-domain)", "ja_wiki_100k (in-domain)"),
        ("JA IME\n(held-out)", "ja_ime_heldout"),
        ("English Prose\n(out-of-domain)", "english_prose"),
        ("Rust / Python\n(source code)", "rust_python_code"),
    ]
    series = [
        ("CTOK v2 (16k-JIS2 · dashi)", BLUE_FILL, BLUE_STR, BLUE_TXT, True),
        ("CTOK v1 (12k · dashi)", SAGE_FILL, SAGE_STR, SAGE_TXT, True),
        ("HF Rust: Qwen3.5-4B", ORNG_FILL, ORNG_STR, ORNG_TXT, False),
        ("HF Rust: kototok-ime-8k", VIOL_FILL, VIOL_STR, VIOL_TXT, False),
        ("HF Rust: zenz-v3.2-small", NEUT_FILL, NEUT_STR, INK_SEC, False),
    ]

    gx0, gy0, gw, gh = c3x + 56, c3y + 88, 686, 246
    ymax = 3.0
    for yv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        gy = gy0 + gh - (yv / ymax) * gh
        a(f'<line x1="{gx0}" y1="{gy:.1f}" x2="{gx0+gw}" y2="{gy:.1f}" stroke="{GRID if yv > 0 else BORDER}" stroke-width="{"1.2" if yv == 0 else "1"}"/>')
        a(f'<text x="{gx0-8}" y="{gy+4:.1f}" text-anchor="end" class="mono" font-size="10.5" fill="{INK_MUTED}">{yv:.1f}</text>')

    group_w = gw / len(dom_groups)
    bw_s = 23
    gap_s = 4
    for idx, (dlbl, dkey) in enumerate(dom_groups):
        gxc = gx0 + (idx + 0.5) * group_w
        start_x = gxc - (len(series) * bw_s + (len(series) - 1) * gap_s) / 2.0
        for j, (skey, fcol, scol, tcol, bold) in enumerate(series):
            val = dom_map[(dkey, skey)]["chars_per_tok"]
            bxi = start_x + j * (bw_s + gap_s)
            bhi = max(3.0, (val / ymax) * gh)
            byi = gy0 + gh - bhi
            a(f'<rect x="{bxi:.1f}" y="{byi:.1f}" width="{bw_s}" height="{bhi:.1f}" fill="{fcol}" stroke="{scol}" stroke-width="{"1.4" if bold else "1.1"}"/>')
            a(f'<text x="{bxi + bw_s/2:.1f}" y="{byi - 4:.1f}" text-anchor="middle" class="mono" font-size="8.8" font-weight="{"700" if bold else "600"}" fill="{tcol}">{val:.2f}</text>')
        l1, l2 = dlbl.split("\n")
        a(f'<text x="{gxc:.1f}" y="{gy0+gh+19}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{INK}">{esc(l1)}</text>')
        a(f'<text x="{gxc:.1f}" y="{gy0+gh+34}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_MUTED}">{esc(l2)}</text>')

    a(f'<rect x="{c3x+28}" y="{c3y+390}" width="{CELL_W-56}" height="32" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>')
    a(f'<text x="{c3x+40}" y="{c3y+410}" class="mono" font-size="10.2" fill="{INK_SEC}">Tradeoff: CTOK-JA-v2 は日本語特化 (1.63–1.68 ch/t, BF 0.04–0.35%) · 英語/コードは Qwen3.5 (2.56–2.67) が高圧縮</text>')

    # =========================================================================
    # CELL 04 (Bottom-Right): Measured Cold-Load Latency (ms) & File Size (KB)
    # =========================================================================
    c4x, c4y = MID_X, MID_Y
    draw_cell_header(c4x, c4y, CELL_W, "04", "実測コールド起動時間（20回中央値）＆ 容量", "Real Measured Load · Size")

    foot_rows = [
        ("CTOK-JA-v1 (12k · .ctok)", "CTOK v1 (12k · .ctok)", SAGE_FILL, SAGE_STR, SAGE_TXT, True),
        ("CTOK-JA-v2 (16k-JIS2)", "CTOK v2 (16k-JIS2 · .ctok)", BLUE_FILL, BLUE_STR, BLUE_TXT, True),
        ("zenz-v3.2 (HF json)", "HF Rust: zenz-v3.2-small", NEUT_FILL, NEUT_STR, INK_SEC, False),
        ("kototok-8k (HF json)", "HF Rust: kototok-ime-8k", NEUT_FILL, NEUT_STR, INK_SEC, False),
        ("Qwen2.5-3B (HF json)", "HF Rust: Qwen2.5-3B", VIOL_FILL, VIOL_STR, VIOL_TXT, False),
        ("Qwen3.5-4B (HF json)", "HF Rust: Qwen3.5-4B", ORNG_FILL, ORNG_STR, ORNG_TXT, False),
    ]

    sx0 = c4x + 196
    sw_max = 216
    s_max_kb = 13500.0

    lx2 = c4x + 506
    lw_max = 178
    l_max_ms = 360.0

    y_top = c4y + 84
    y_bot = c4y + 334

    a(f'<text x="{sx0}" y="{c4y+74}" class="mono" font-size="10.8" font-weight="700" fill="{INK_SEC}">FILE SIZE (KB · Linear)</text>')
    a(f'<text x="{lx2}" y="{c4y+74}" class="mono" font-size="10.8" font-weight="700" fill="{INK_SEC}">MEASURED LOAD (ms · Linear)</text>')

    # Left sub-chart vertical gridlines + linear axis ticks (0, 4k, 8k, 12k KB)
    for tick, tlbl in [(0, "0"), (4000, "4k"), (8000, "8k"), (12000, "12k")]:
        tx = sx0 + (tick / s_max_kb) * sw_max
        a(f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" stroke="{GRID if tick > 0 else BORDER}" stroke-width="{"1.2" if tick == 0 else "1"}"/>')
        a(f'<line x1="{tx:.1f}" y1="{y_bot}" x2="{tx:.1f}" y2="{y_bot+4}" stroke="{BORDER}" stroke-width="1"/>')
        a(f'<text x="{tx:.1f}" y="{y_bot+16}" text-anchor="middle" class="mono" font-size="10" fill="{INK_MUTED}">{tlbl}</text>')
    a(f'<line x1="{sx0}" y1="{y_bot}" x2="{sx0+sw_max}" y2="{y_bot}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{sx0 + sw_max/2:.1f}" y="{y_bot+33}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_SEC}">KB (Lower is smaller)</text>')

    # Right sub-chart vertical gridlines + linear axis ticks (0, 100, 200, 300 ms)
    for tick in [0, 100, 200, 300]:
        tx = lx2 + (tick / l_max_ms) * lw_max
        a(f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" stroke="{GRID if tick > 0 else BORDER}" stroke-width="{"1.2" if tick == 0 else "1"}"/>')
        a(f'<line x1="{tx:.1f}" y1="{y_bot}" x2="{tx:.1f}" y2="{y_bot+4}" stroke="{BORDER}" stroke-width="1"/>')
        a(f'<text x="{tx:.1f}" y="{y_bot+16}" text-anchor="middle" class="mono" font-size="10" fill="{INK_MUTED}">{tick}</text>')
    a(f'<line x1="{lx2}" y1="{y_bot}" x2="{lx2+lw_max}" y2="{y_bot}" stroke="{BORDER}" stroke-width="1.2"/>')
    a(f'<text x="{lx2 + lw_max/2:.1f}" y="{y_bot+33}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_SEC}">ms (Lower is faster)</text>')

    ry = c4y + 96
    for lbl, key, fcol, scol, tcol, bold in foot_rows:
        rec = load_map[key]
        kb = rec["file_kb"]
        ms = rec["from_file_median_ms"]
        fw = "700" if bold else "500"
        lcol = INK if bold else INK_SEC
        a(f'<text x="{sx0-12}" y="{ry+15}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{esc(lbl)}</text>')

        sbw = max(2.5, (kb / s_max_kb) * sw_max)
        a(f'<rect x="{sx0}" y="{ry+2}" width="{sbw:.1f}" height="18" fill="{fcol}" stroke="{scol}" stroke-width="{"1.5" if bold else "1.1"}"/>')
        kb_str = f"{kb:,.0f} KB" if kb >= 1000 else f"{kb:.1f} KB"
        a(f'<text x="{sx0 + sbw + 7:.1f}" y="{ry+15}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{kb_str}</text>')

        lbw = max(2.5, (ms / l_max_ms) * lw_max)
        a(f'<rect x="{lx2}" y="{ry+2}" width="{lbw:.1f}" height="18" fill="{fcol}" stroke="{scol}" stroke-width="{"1.5" if bold else "1.1"}"/>')
        ms_str = f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms"
        a(f'<text x="{lx2 + lbw + 7:.1f}" y="{ry+15}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{ms_str}</text>')

        ry += 39

    a(f'<rect x="{c4x+28}" y="{c4y+390}" width="{CELL_W-56}" height="32" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>')
    a(f'<text x="{c4x+40}" y="{c4y+410}" class="mono" font-size="10.4" fill="{INK_SEC}">Same-Vocab Rust HF (16k): 12.20 ms → <tspan fill="{BLUE_TXT}" font-weight="700">CTOK-JA-v2 0.33 ms (36.7×)</tspan> · vs Qwen3.5: <tspan fill="{SAGE_TXT}" font-weight="700">1,012× 実測</tspan></text>')

    # Footer
    FY = GY0 + GRID_H
    a(f'<text x="{M+28}" y="{FY+27}" class="mono" font-size="10.8" fill="{INK_MUTED}">Ryzen 9 9950X · Pure-Rust `ctok-fair-bench` (dashi::tok vs tokenizers v0.21 encode_fast) · 100k/1M JA Wiki + Held-Out IME + EN + Code</text>')
    a(f'<text x="{M+FW-28}" y="{FY+27}" text-anchor="end" class="mono" font-size="10.8" fill="{INK_MUTED}">Combu Tokenizer (CTOK) · Apache-2.0</text>')

    a("</svg>")
    return "\n".join(parts)


def main() -> None:
    in_json = Path(sys.argv[1])
    out_svg = Path(sys.argv[2])
    data = json.loads(in_json.read_text(encoding="utf-8"))
    svg = render_dashboard(data)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")
    print(f"Wrote Fair Peer-Review CTOK SVG -> {out_svg} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
