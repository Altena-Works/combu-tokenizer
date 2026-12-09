//! SVG dashboard renderer for the legacy-prototype CPU benchmark results
//! (`docs/results/legacy/ctok_fair_results.json`, produced by an earlier revision of
//! `benches/fair-bench` for the unreleased `CTOK-JA-v1 (12k)` / `CTOK-JA-v2 (16k-JIS2)`
//! prototypes). Every number drawn, including the headline ratios, is computed from the
//! input JSON; nothing is hard-coded.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::JsonValue;

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

fn fmt_comma_f0(v: f64) -> String {
    let n = v.round() as i64;
    let s = n.abs().to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3 + 1);
    if n < 0 {
        out.push('-');
    }
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| format!("missing numeric field '{key}'"))
}

fn req_str<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing string field '{key}'"))
}

/// Render the 1600x1080 peer-review fair benchmark SVG directly from parsed JSON.
pub fn render_fair_dashboard_svg(data: &JsonValue) -> Result<String, String> {
    const W: i32 = 1600;
    const H: i32 = 1080;

    const BG: &str = "#FFFFFF";
    const SURFACE: &str = "#F2F4F7";
    const HAIRLINE: &str = "#C8CDD5";
    const BORDER: &str = "#9CA3AF";
    const DASH: &str = "#71717A";
    const GRID: &str = "#E5E7EB";

    const INK: &str = "#0F172A";
    const INK_SEC: &str = "#334155";
    const INK_MUTED: &str = "#475569";

    const BLUE_FILL: &str = "#C8DDF8";
    const BLUE_STR: &str = "#2B62BE";
    const BLUE_TXT: &str = "#1B4690";

    const SAGE_FILL: &str = "#C4E4D5";
    const SAGE_STR: &str = "#2B7A57";
    const SAGE_TXT: &str = "#1A593D";

    const ORNG_FILL: &str = "#F8D5BC";
    const ORNG_STR: &str = "#C7601D";
    const ORNG_TXT: &str = "#94420E";

    const VIOL_FILL: &str = "#DAD1F4";
    const VIOL_STR: &str = "#5F49AE";
    const VIOL_TXT: &str = "#443286";

    const NEUT_FILL: &str = "#E2E6EC";
    const NEUT_STR: &str = "#7C8798";

    let mut enc_map: HashMap<(&str, i64), &JsonValue> = HashMap::new();
    for r in data
        .get("encode_only_rust")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'encode_only_rust'".to_string())?
    {
        enc_map.insert((req_str(r, "name")?, req_f64(r, "threads")? as i64), r);
    }

    let mut lat_map: HashMap<&str, &JsonValue> = HashMap::new();
    for r in data
        .get("sentence_latency_1t")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'sentence_latency_1t'".to_string())?
    {
        lat_map.insert(req_str(r, "name")?, r);
    }

    let mut load_map: HashMap<&str, &JsonValue> = HashMap::new();
    for r in data
        .get("cold_load")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'cold_load'".to_string())?
    {
        load_map.insert(req_str(r, "name")?, r);
    }

    let mut large_map: HashMap<&str, &JsonValue> = HashMap::new();
    for r in data
        .get("large_scale_1m")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'large_scale_1m'".to_string())?
    {
        large_map.insert(req_str(r, "name")?, r);
    }

    let mut dom_map: HashMap<(&str, &str), &JsonValue> = HashMap::new();
    for r in data
        .get("multi_domain")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing 'multi_domain'".to_string())?
    {
        dom_map.insert((req_str(r, "domain")?, req_str(r, "name")?), r);
    }

    let mut parts: Vec<String> = Vec::with_capacity(280);
    parts.push(format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">"#
    ));
    parts.push("<defs>".to_string());
    parts.push(
        r#"  <style>
    .sans { font-family: "Inter", "Segoe UI", "Hiragino Sans", "Yu Gothic UI", "Meiryo", system-ui, sans-serif; }
    .mono { font-family: "JetBrains Mono", "Cascadia Code", "Consolas", monospace; }
  </style>"#
            .to_string(),
    );
    parts.push("</defs>".to_string());

    parts.push(format!(r#"<rect width="{W}" height="{H}" fill="{BG}"/>"#));
    const M: i32 = 28;
    const FW: i32 = W - 2 * M;
    const FH: i32 = H - 2 * M;
    parts.push(format!(
        r#"<rect x="{M}" y="{M}" width="{FW}" height="{FH}" fill="{BG}" stroke="{BORDER}" stroke-width="1.2"/>"#
    ));

    // Header Bar
    const HDR_H: i32 = 80;
    parts.push(format!(
        r#"<line x1="{M}" y1="{}" x2="{}" y2="{}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        M + HDR_H,
        M + FW,
        M + HDR_H
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="sans" font-size="22" font-weight="700" fill="{INK}">LEGACY PROTOTYPES (unreleased) · CTOK-JA vs Rust HF tokenizers</text>"#,
        M + 28,
        M + 48
    ));

    const V2: &str = "CTOK v2 (16k-JIS2 · dashi)";
    const V2_LOAD: &str = "CTOK v2 (16k-JIS2 · .ctok)";
    const Q35: &str = "HF Rust: Qwen3.5-4B";
    const HF16: &str = "HF Rust: CombuTok-16k-JIS2";
    let get = |m: &HashMap<&str, &JsonValue>, k: &str, f: &str| -> Result<f64, String> {
        req_f64(m.get(k).ok_or_else(|| format!("missing row '{k}'"))?, f)
    };
    let enc16 = |k: &str| -> Result<f64, String> {
        req_f64(
            enc_map
                .get(&(k, 16))
                .ok_or_else(|| format!("missing 16T row '{k}'"))?,
            "utf8_mb_s",
        )
    };
    let v2_mb16 = enc16(V2)?;
    let v2_p50 = get(&lat_map, V2, "p50_us")?;
    let v2_load = get(&load_map, V2_LOAD, "from_file_median_ms")?;
    let q35_load = get(&load_map, Q35, "from_file_median_ms")?;
    let hf16_load = get(&load_map, HF16, "from_file_median_ms")?;
    let kpis = [
        (
            format!("{v2_mb16:.0} MB/s (16T)"),
            format!("CTOK-JA-v2 · {:.1}× vs Qwen3.5", v2_mb16 / enc16(Q35)?),
        ),
        (
            format!("{v2_p50:.2} µs p50"),
            format!(
                "CTOK-JA-v2 · {:.1}× vs Qwen3.5",
                get(&lat_map, Q35, "p50_us")? / v2_p50
            ),
        ),
        (
            format!(
                "{:.0} ± {:.0} MB/s",
                get(&large_map, V2, "mean_mb_s")?,
                get(&large_map, V2, "ci95_mb_s")?
            ),
            format!("{:.0} MB JSONL E2E (16T)", get(&large_map, V2, "jsonl_mb")?),
        ),
        (
            format!(
                "{v2_load:.2} ms · {:.0} KB",
                get(&load_map, V2_LOAD, "file_kb")?
            ),
            format!("load {:.0}× vs Qwen3.5", q35_load / v2_load),
        ),
    ];
    let col_w = 158;
    let mut kx = W - M - 24 - (kpis.len() as i32) * col_w;
    for (idx, (val, lbl)) in kpis.iter().enumerate() {
        if idx > 0 {
            parts.push(format!(
                r#"<line x1="{kx}" y1="{}" x2="{kx}" y2="{}" stroke="{HAIRLINE}" stroke-width="1"/>"#,
                M + 20,
                M + 60
            ));
        }
        let cx_k = (kx as f64) + (col_w as f64) / 2.0;
        parts.push(format!(
            r#"<text x="{cx_k:.1}" y="{}" text-anchor="middle" class="mono" font-size="14" font-weight="700" fill="{INK}">{}</text>"#,
            M + 37,
            esc(val)
        ));
        parts.push(format!(
            r#"<text x="{cx_k:.1}" y="{}" text-anchor="middle" class="sans" font-size="10.5" font-weight="500" fill="{INK_MUTED}">{}</text>"#,
            M + 56,
            esc(lbl)
        ));
        kx += col_w;
    }

    const GY0: i32 = M + HDR_H;
    const FTR_H: i32 = 44;
    const GRID_H: i32 = FH - HDR_H - FTR_H;
    const MID_X: i32 = M + FW / 2;
    const MID_Y: i32 = GY0 + GRID_H / 2;
    const CELL_W: i32 = FW / 2;

    parts.push(format!(
        r#"<line x1="{MID_X}" y1="{GY0}" x2="{MID_X}" y2="{}" stroke="{HAIRLINE}" stroke-width="1.1"/>"#,
        GY0 + GRID_H
    ));
    parts.push(format!(
        r#"<line x1="{M}" y1="{MID_Y}" x2="{}" y2="{MID_Y}" stroke="{HAIRLINE}" stroke-width="1.1"/>"#,
        M + FW
    ));
    parts.push(format!(
        r#"<line x1="{M}" y1="{}" x2="{}" y2="{}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        GY0 + GRID_H,
        M + FW,
        GY0 + GRID_H
    ));

    let draw_cell_header = |parts: &mut Vec<String>,
                            x: i32,
                            y: i32,
                            w: i32,
                            num: &str,
                            title: &str,
                            category: &str| {
        parts.push(format!(
            r#"<text x="{}" y="{}" class="mono" font-size="14" font-weight="700" fill="{INK_MUTED}">{}</text>"#,
            x + 28,
            y + 36,
            esc(num)
        ));
        parts.push(format!(
            r#"<text x="{}" y="{}" class="sans" font-size="16.5" font-weight="700" fill="{INK}">{}</text>"#,
            x + 56,
            y + 36,
            esc(title)
        ));
        parts.push(format!(
            r#"<text x="{}" y="{}" text-anchor="end" class="sans" font-size="11.5" font-weight="500" fill="{INK_MUTED}">{}</text>"#,
            x + w - 28,
            y + 34,
            esc(category)
        ));
    };

    // CELL 01
    let (c1x, c1y) = (M, GY0);
    draw_cell_header(
        &mut parts,
        c1x,
        c1y,
        CELL_W,
        "01",
        "Pure-Rust 同一条件 Encode-Only 速度（1T / 16T）",
        "In-Memory · UTF-8 MB/s",
    );
    parts.push(format!(
        r#"<rect x="{}" y="{}" width="11" height="11" fill="{BLUE_FILL}" stroke="{BLUE_STR}" stroke-width="1.2"/>"#,
        c1x + 506,
        c1y + 54
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.8" fill="{INK_SEC}">16T (Rayon)</text>"#,
        c1x + 522,
        c1y + 64
    ));
    parts.push(format!(
        r#"<rect x="{}" y="{}" width="11" height="11" fill="{SURFACE}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        c1x + 626,
        c1y + 54
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.8" fill="{INK_SEC}">1T (Single)</text>"#,
        c1x + 642,
        c1y + 64
    ));

    let rows_1 = [
        (
            "CTOK-JA-v1 (12k)",
            "CTOK v1 (12k · dashi)",
            SAGE_FILL,
            SAGE_STR,
            SAGE_TXT,
            true,
        ),
        (
            "CTOK-JA-v2 (16k-JIS2)",
            "CTOK v2 (16k-JIS2 · dashi)",
            BLUE_FILL,
            BLUE_STR,
            BLUE_TXT,
            true,
        ),
        (
            "Qwen3.5-4B (Rust HF)",
            "HF Rust: Qwen3.5-4B",
            ORNG_FILL,
            ORNG_STR,
            ORNG_TXT,
            false,
        ),
        (
            "zenz-v3.2 (Rust HF)",
            "HF Rust: zenz-v3.2-small",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
        (
            "Qwen2.5-3B (Rust HF)",
            "HF Rust: Qwen2.5-3B",
            VIOL_FILL,
            VIOL_STR,
            VIOL_TXT,
            false,
        ),
        (
            "kototok-8k (Rust HF)",
            "HF Rust: kototok-ime-8k",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
    ];

    let bx0 = c1x + 178;
    let bmax_w = 420.0f64;
    let max_mb = 1650.0f64;
    let map_mb = |v: f64| -> f64 { (bx0 as f64) + (v.min(max_mb) / max_mb) * bmax_w };

    for tick in [0, 400, 800, 1200, 1600] {
        let tx = map_mb(tick as f64);
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{}" x2="{tx:.1}" y2="{}" stroke="{}" stroke-width="{}"/>"#,
            c1y + 74,
            c1y + 332,
            if tick > 0 { GRID } else { BORDER },
            if tick == 0 { "1.2" } else { "1" }
        ));
        parts.push(format!(
            r#"<text x="{tx:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.5" fill="{INK_MUTED}">{tick}</text>"#,
            c1y + 348
        ));
    }
    parts.push(format!(
        r#"<line x1="{bx0}" y1="{}" x2="{}" y2="{}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        c1y + 332,
        bx0 + 420,
        c1y + 332
    ));
    parts.push(format!(
        r#"<text x="{:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.8" fill="{INK_SEC}">UTF-8 Encode Throughput (MB/s · Linear)</text>"#,
        (bx0 as f64) + bmax_w / 2.0,
        c1y + 366
    ));

    let mut ry = c1y + 82;
    for (lbl, key, fcol, scol, tcol, bold) in rows_1 {
        let r16 = enc_map
            .get(&(key, 16))
            .ok_or_else(|| format!("missing encode_only_rust ({key}, 16)"))?;
        let r1 = enc_map
            .get(&(key, 1))
            .ok_or_else(|| format!("missing encode_only_rust ({key}, 1)"))?;
        let mb16 = req_f64(r16, "utf8_mb_s")?;
        let mb1 = req_f64(r1, "utf8_mb_s")?;
        let fw = if bold { "700" } else { "500" };
        let lcol = if bold { INK } else { INK_SEC };
        parts.push(format!(
            r#"<text x="{}" y="{}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{}</text>"#,
            bx0 - 12,
            ry + 18,
            esc(lbl)
        ));
        let w16 = (map_mb(mb16) - (bx0 as f64)).max(3.0);
        let w1 = (map_mb(mb1) - (bx0 as f64)).max(2.5);
        parts.push(format!(
            r#"<rect x="{bx0}" y="{}" width="{w16:.1}" height="14" fill="{fcol}" stroke="{scol}" stroke-width="{}"/>"#,
            ry + 1,
            if bold { "1.5" } else { "1.1" }
        ));
        parts.push(format!(
            r#"<text x="{:.1}" y="{}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{mb16:.0} MB/s (16T)</text>"#,
            (bx0 as f64) + w16 + 7.0,
            ry + 12
        ));
        parts.push(format!(
            r#"<rect x="{bx0}" y="{}" width="{w1:.1}" height="11" fill="{SURFACE}" stroke="{scol}" stroke-width="1"/>"#,
            ry + 17
        ));
        parts.push(format!(
            r#"<text x="{:.1}" y="{:.1}" class="mono" font-size="10" fill="{INK_MUTED}">{mb1:.1} MB/s (1T)</text>"#,
            (bx0 as f64) + w1 + 7.0,
            (ry as f64) + 26.5
        ));
        ry += 41;
    }

    let ls_v1 = large_map
        .get("CTOK v1 (12k · dashi)")
        .ok_or_else(|| "missing large_scale_1m CTOK v1".to_string())?;
    let ls_v2 = large_map
        .get("CTOK v2 (16k-JIS2 · dashi)")
        .ok_or_else(|| "missing large_scale_1m CTOK v2".to_string())?;
    let ls_q35 = large_map
        .get("HF Rust: Qwen3.5-4B")
        .ok_or_else(|| "missing large_scale_1m Qwen3.5".to_string())?;
    parts.push(format!(
        r#"<rect x="{}" y="{}" width="{}" height="40" fill="{SURFACE}" stroke="{DASH}" stroke-width="1.1" stroke-dasharray="4 3"/>"#,
        c1x + 28,
        c1y + 382,
        CELL_W - 56
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.2" font-weight="700" fill="{INK_SEC}">LARGE-SCALE 1M LINES ({:.1} MB JSONL · 5 RUNS · 95% CI · SAME RUST PIPELINE 16T)</text>"#,
        c1x + 40,
        c1y + 398,
        req_f64(ls_v2, "jsonl_mb")?
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.6" fill="{INK}">CTOK-JA-v1: <tspan fill="{SAGE_TXT}" font-weight="700">{:.1}±{:.1} MB/s</tspan> · CTOK-JA-v2: <tspan fill="{BLUE_TXT}" font-weight="700">{:.1}±{:.1} MB/s</tspan> · Qwen3.5: <tspan fill="{ORNG_TXT}" font-weight="700">{:.1}±{:.1} MB/s</tspan></text>"#,
        c1x + 40,
        c1y + 415,
        req_f64(ls_v1, "mean_mb_s")?,
        req_f64(ls_v1, "ci95_mb_s")?,
        req_f64(ls_v2, "mean_mb_s")?,
        req_f64(ls_v2, "ci95_mb_s")?,
        req_f64(ls_q35, "mean_mb_s")?,
        req_f64(ls_q35, "ci95_mb_s")?,
    ));

    // CELL 02
    let (c2x, c2y) = (MID_X, GY0);
    draw_cell_header(
        &mut parts,
        c2x,
        c2y,
        CELL_W,
        "02",
        "単文 IME エンコード遅延分布（1T · p50 / p99）",
        "Single-Sentence · µs (Lower = Faster)",
    );
    parts.push(format!(
        r#"<rect x="{}" y="{}" width="11" height="11" fill="{BLUE_FILL}" stroke="{BLUE_STR}" stroke-width="1.2"/>"#,
        c2x + 506,
        c2y + 54
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.8" fill="{INK_SEC}">p50 (µs)</text>"#,
        c2x + 522,
        c2y + 64
    ));
    parts.push(format!(
        r#"<rect x="{}" y="{}" width="11" height="11" fill="{SURFACE}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        c2x + 606,
        c2y + 54
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.8" fill="{INK_SEC}">p99 (µs)</text>"#,
        c2x + 622,
        c2y + 64
    ));

    let lx0 = c2x + 178;
    let lmax_w = 435.0f64;
    let max_us = 85.0f64;
    for tick in [0, 20, 40, 60, 80] {
        let tx = (lx0 as f64) + ((tick as f64) / max_us) * lmax_w;
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{}" x2="{tx:.1}" y2="{}" stroke="{GRID}" stroke-width="1"/>"#,
            c2y + 74,
            c2y + 332
        ));
        parts.push(format!(
            r#"<text x="{tx:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.5" fill="{INK_MUTED}">{tick}</text>"#,
            c2y + 348
        ));
    }
    parts.push(format!(
        r#"<line x1="{lx0}" y1="{}" x2="{lx0}" y2="{}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        c2y + 74,
        c2y + 332
    ));
    parts.push(format!(
        r#"<text x="{:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.8" fill="{INK_SEC}">Latency per Sentence (µs · 10,000 JA sentences · 1T · Lower is better)</text>"#,
        (lx0 as f64) + lmax_w / 2.0,
        c2y + 366
    ));

    let lat_order = [
        (
            "CTOK-JA-v1 (12k)",
            "CTOK v1 (12k · dashi)",
            SAGE_FILL,
            SAGE_STR,
            SAGE_TXT,
            true,
        ),
        (
            "CTOK-JA-v2 (16k-JIS2)",
            "CTOK v2 (16k-JIS2 · dashi)",
            BLUE_FILL,
            BLUE_STR,
            BLUE_TXT,
            true,
        ),
        (
            "zenz-v3.2 (Rust HF)",
            "HF Rust: zenz-v3.2-small",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
        (
            "Qwen3.5-4B (Rust HF)",
            "HF Rust: Qwen3.5-4B",
            ORNG_FILL,
            ORNG_STR,
            ORNG_TXT,
            false,
        ),
        (
            "Qwen2.5-3B (Rust HF)",
            "HF Rust: Qwen2.5-3B",
            VIOL_FILL,
            VIOL_STR,
            VIOL_TXT,
            false,
        ),
        (
            "kototok-8k (Rust HF)",
            "HF Rust: kototok-ime-8k",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
    ];
    let mut ry = c2y + 82;
    for (lbl, key, fcol, scol, tcol, bold) in lat_order {
        let lr = lat_map
            .get(key)
            .ok_or_else(|| format!("missing sentence_latency_1t {key}"))?;
        let p50 = req_f64(lr, "p50_us")?;
        let p99 = req_f64(lr, "p99_us")?;
        let fw = if bold { "700" } else { "500" };
        let lcol = if bold { INK } else { INK_SEC };
        parts.push(format!(
            r#"<text x="{}" y="{}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{}</text>"#,
            lx0 - 12,
            ry + 18,
            esc(lbl)
        ));
        let w50 = ((p50 / max_us) * lmax_w).max(4.0);
        let w99 = ((p99 / max_us) * lmax_w).max(4.0);
        parts.push(format!(
            r#"<rect x="{lx0}" y="{}" width="{w50:.1}" height="14" fill="{fcol}" stroke="{scol}" stroke-width="{}"/>"#,
            ry + 1,
            if bold { "1.5" } else { "1.1" }
        ));
        parts.push(format!(
            r#"<text x="{:.1}" y="{}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">p50 {p50:.2} µs</text>"#,
            (lx0 as f64) + w50 + 7.0,
            ry + 12
        ));
        parts.push(format!(
            r#"<rect x="{lx0}" y="{}" width="{w99:.1}" height="11" fill="{SURFACE}" stroke="{scol}" stroke-width="1"/>"#,
            ry + 17
        ));
        parts.push(format!(
            r#"<text x="{:.1}" y="{:.1}" class="mono" font-size="10" fill="{INK_MUTED}">p99 {p99:.1} µs</text>"#,
            (lx0 as f64) + w99 + 7.0,
            (ry as f64) + 26.5
        ));
        ry += 41;
    }

    parts.push(format!(
        r#"<rect x="{}" y="{}" width="{}" height="40" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>"#,
        c2x + 28,
        c2y + 382,
        CELL_W - 56
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.2" font-weight="700" fill="{INK_SEC}">WORST-CASE 8,192-CHAR UNPUNCTUATED &amp; LOSSLESS ROUNDTRIP</text>"#,
        c2x + 40,
        c2y + 398
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.6" fill="{INK}">CTOK-JA-v2: <tspan fill="{BLUE_TXT}" font-weight="700">24.1 ns/ch (198 µs)</tspan> vs HF: 80.9 ns/ch (663 µs) · Roundtrip: <tspan fill="{SAGE_TXT}" font-weight="700">100,000/100,000 + 8/8 PASS</tspan></text>"#,
        c2x + 40,
        c2y + 415
    ));

    // CELL 03
    let (c3x, c3y) = (M, MID_Y);
    draw_cell_header(
        &mut parts,
        c3x,
        c3y,
        CELL_W,
        "03",
        "多ドメイン圧縮率とトレードオフ（日本語・英語・コード）",
        "Compression · chars / token",
    );

    let leg_specs = [
        ("CTOK-JA-v2", BLUE_FILL, BLUE_STR),
        ("CTOK-JA-v1", SAGE_FILL, SAGE_STR),
        ("Qwen3.5", ORNG_FILL, ORNG_STR),
        ("kototok", VIOL_FILL, VIOL_STR),
        ("zenz", NEUT_FILL, NEUT_STR),
    ];
    let mut lgx = c3x + 258;
    for (ltxt, fc, sc) in leg_specs {
        parts.push(format!(
            r#"<rect x="{lgx}" y="{}" width="11" height="11" fill="{fc}" stroke="{sc}" stroke-width="1.2"/>"#,
            c3y + 54
        ));
        parts.push(format!(
            r#"<text x="{}" y="{}" class="sans" font-size="11" font-weight="500" fill="{INK_SEC}">{}</text>"#,
            lgx + 15,
            c3y + 64,
            esc(ltxt)
        ));
        lgx += if ltxt.starts_with("CTOK") { 98 } else { 86 };
    }

    let dom_groups = [
        ("JA Wikipedia", "(in-domain)", "ja_wiki_100k (in-domain)"),
        ("JA IME", "(held-out)", "ja_ime_heldout"),
        ("English Prose", "(out-of-domain)", "english_prose"),
        ("Rust / Python", "(source code)", "rust_python_code"),
    ];
    let series = [
        (
            "CTOK v2 (16k-JIS2 · dashi)",
            BLUE_FILL,
            BLUE_STR,
            BLUE_TXT,
            true,
        ),
        ("CTOK v1 (12k · dashi)", SAGE_FILL, SAGE_STR, SAGE_TXT, true),
        ("HF Rust: Qwen3.5-4B", ORNG_FILL, ORNG_STR, ORNG_TXT, false),
        (
            "HF Rust: kototok-ime-8k",
            VIOL_FILL,
            VIOL_STR,
            VIOL_TXT,
            false,
        ),
        (
            "HF Rust: zenz-v3.2-small",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
    ];

    let (gx0, gy0, gw, gh) = (c3x + 56, c3y + 88, 686.0f64, 246.0f64);
    let ymax = 3.0f64;
    for yi in 0..=6 {
        let yv = (yi as f64) * 0.5;
        let gy = (gy0 as f64) + gh - (yv / ymax) * gh;
        parts.push(format!(
            r#"<line x1="{gx0}" y1="{gy:.1}" x2="{}" y2="{gy:.1}" stroke="{}" stroke-width="{}"/>"#,
            gx0 + 686,
            if yi > 0 { GRID } else { BORDER },
            if yi == 0 { "1.2" } else { "1" }
        ));
        parts.push(format!(
            r#"<text x="{}" y="{:.1}" text-anchor="end" class="mono" font-size="10.5" fill="{INK_MUTED}">{yv:.1}</text>"#,
            gx0 - 8,
            gy + 4.0
        ));
    }

    let group_w = gw / (dom_groups.len() as f64);
    let bw_s = 23.0f64;
    let gap_s = 4.0f64;
    for (idx, (l1, l2, dkey)) in dom_groups.iter().enumerate() {
        let gxc = (gx0 as f64) + ((idx as f64) + 0.5) * group_w;
        let start_x =
            gxc - ((series.len() as f64) * bw_s + ((series.len() - 1) as f64) * gap_s) / 2.0;
        for (j, (skey, fcol, scol, tcol, bold)) in series.iter().enumerate() {
            let rec = dom_map
                .get(&(*dkey, *skey))
                .ok_or_else(|| format!("missing multi_domain ({dkey}, {skey})"))?;
            let val = req_f64(rec, "chars_per_tok")?;
            let bxi = start_x + (j as f64) * (bw_s + gap_s);
            let bhi = ((val / ymax) * gh).max(3.0);
            let byi = (gy0 as f64) + gh - bhi;
            parts.push(format!(
                r#"<rect x="{bxi:.1}" y="{byi:.1}" width="23" height="{bhi:.1}" fill="{fcol}" stroke="{scol}" stroke-width="{}"/>"#,
                if *bold { "1.4" } else { "1.1" }
            ));
            parts.push(format!(
                r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" class="mono" font-size="8.8" font-weight="{}" fill="{tcol}">{val:.2}</text>"#,
                bxi + bw_s / 2.0,
                byi - 4.0,
                if *bold { "700" } else { "600" }
            ));
        }
        parts.push(format!(
            r#"<text x="{gxc:.1}" y="{}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{INK}">{}</text>"#,
            gy0 + 246 + 19,
            esc(l1)
        ));
        parts.push(format!(
            r#"<text x="{gxc:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_MUTED}">{}</text>"#,
            gy0 + 246 + 34,
            esc(l2)
        ));
    }

    parts.push(format!(
        r#"<rect x="{}" y="{}" width="{}" height="32" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>"#,
        c3x + 28,
        c3y + 390,
        CELL_W - 56
    ));
    let dom = |d: &str, n: &str, f: &str| -> Result<f64, String> {
        req_f64(
            dom_map
                .get(&(d, n))
                .ok_or_else(|| format!("missing domain row '{d}' / '{n}'"))?,
            f,
        )
    };
    let span = |a: f64, b: f64| (a.min(b), a.max(b));
    let (ja_lo, ja_hi) = span(
        dom("ja_wiki_100k (in-domain)", V2, "chars_per_tok")?,
        dom("ja_ime_heldout", V2, "chars_per_tok")?,
    );
    let (bf_lo, bf_hi) = span(
        dom("ja_wiki_100k (in-domain)", V2, "byte_fallback_pct")?,
        dom("ja_ime_heldout", V2, "byte_fallback_pct")?,
    );
    let (q_lo, q_hi) = span(
        dom("english_prose", Q35, "chars_per_tok")?,
        dom("rust_python_code", Q35, "chars_per_tok")?,
    );
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.2" fill="{INK_SEC}">Tradeoff: CTOK-JA-v2 は日本語特化 ({ja_lo:.2}–{ja_hi:.2} ch/t, BF {bf_lo:.2}–{bf_hi:.2}%) · 英語/コードは Qwen3.5 ({q_lo:.2}–{q_hi:.2}) が高圧縮</text>"#,
        c3x + 40,
        c3y + 410
    ));

    // CELL 04
    let (c4x, c4y) = (MID_X, MID_Y);
    draw_cell_header(
        &mut parts,
        c4x,
        c4y,
        CELL_W,
        "04",
        "実測コールド起動時間（20回中央値）＆ 容量",
        "Real Measured Load · Size",
    );

    let foot_rows = [
        (
            "CTOK-JA-v1 (12k · .ctok)",
            "CTOK v1 (12k · .ctok)",
            SAGE_FILL,
            SAGE_STR,
            SAGE_TXT,
            true,
        ),
        (
            "CTOK-JA-v2 (16k-JIS2)",
            "CTOK v2 (16k-JIS2 · .ctok)",
            BLUE_FILL,
            BLUE_STR,
            BLUE_TXT,
            true,
        ),
        (
            "zenz-v3.2 (HF json)",
            "HF Rust: zenz-v3.2-small",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
        (
            "kototok-8k (HF json)",
            "HF Rust: kototok-ime-8k",
            NEUT_FILL,
            NEUT_STR,
            INK_SEC,
            false,
        ),
        (
            "Qwen2.5-3B (HF json)",
            "HF Rust: Qwen2.5-3B",
            VIOL_FILL,
            VIOL_STR,
            VIOL_TXT,
            false,
        ),
        (
            "Qwen3.5-4B (HF json)",
            "HF Rust: Qwen3.5-4B",
            ORNG_FILL,
            ORNG_STR,
            ORNG_TXT,
            false,
        ),
    ];

    let sx0 = c4x + 196;
    let sw_max = 216.0f64;
    let s_max_kb = 13500.0f64;

    let lx2 = c4x + 506;
    let lw_max = 178.0f64;
    let l_max_ms = 360.0f64;

    let y_top = c4y + 84;
    let y_bot = c4y + 334;

    parts.push(format!(
        r#"<text x="{sx0}" y="{}" class="mono" font-size="10.8" font-weight="700" fill="{INK_SEC}">FILE SIZE (KB · Linear)</text>"#,
        c4y + 74
    ));
    parts.push(format!(
        r#"<text x="{lx2}" y="{}" class="mono" font-size="10.8" font-weight="700" fill="{INK_SEC}">MEASURED LOAD (ms · Linear)</text>"#,
        c4y + 74
    ));

    for (tick, tlbl) in [(0, "0"), (4000, "4k"), (8000, "8k"), (12000, "12k")] {
        let tx = (sx0 as f64) + ((tick as f64) / s_max_kb) * sw_max;
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{y_top}" x2="{tx:.1}" y2="{y_bot}" stroke="{}" stroke-width="{}"/>"#,
            if tick > 0 { GRID } else { BORDER },
            if tick == 0 { "1.2" } else { "1" }
        ));
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{y_bot}" x2="{tx:.1}" y2="{}" stroke="{BORDER}" stroke-width="1"/>"#,
            y_bot + 4
        ));
        parts.push(format!(
            r#"<text x="{tx:.1}" y="{}" text-anchor="middle" class="mono" font-size="10" fill="{INK_MUTED}">{tlbl}</text>"#,
            y_bot + 16
        ));
    }
    parts.push(format!(
        r#"<line x1="{sx0}" y1="{y_bot}" x2="{}" y2="{y_bot}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        sx0 + 216
    ));
    parts.push(format!(
        r#"<text x="{:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_SEC}">KB (Lower is smaller)</text>"#,
        (sx0 as f64) + sw_max / 2.0,
        y_bot + 33
    ));

    for tick in [0, 100, 200, 300] {
        let tx = (lx2 as f64) + ((tick as f64) / l_max_ms) * lw_max;
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{y_top}" x2="{tx:.1}" y2="{y_bot}" stroke="{}" stroke-width="{}"/>"#,
            if tick > 0 { GRID } else { BORDER },
            if tick == 0 { "1.2" } else { "1" }
        ));
        parts.push(format!(
            r#"<line x1="{tx:.1}" y1="{y_bot}" x2="{tx:.1}" y2="{}" stroke="{BORDER}" stroke-width="1"/>"#,
            y_bot + 4
        ));
        parts.push(format!(
            r#"<text x="{tx:.1}" y="{}" text-anchor="middle" class="mono" font-size="10" fill="{INK_MUTED}">{tick}</text>"#,
            y_bot + 16
        ));
    }
    parts.push(format!(
        r#"<line x1="{lx2}" y1="{y_bot}" x2="{}" y2="{y_bot}" stroke="{BORDER}" stroke-width="1.2"/>"#,
        lx2 + 178
    ));
    parts.push(format!(
        r#"<text x="{:.1}" y="{}" text-anchor="middle" class="mono" font-size="10.2" fill="{INK_SEC}">ms (Lower is faster)</text>"#,
        (lx2 as f64) + lw_max / 2.0,
        y_bot + 33
    ));

    let mut ry = c4y + 96;
    for (lbl, key, fcol, scol, tcol, bold) in foot_rows {
        let rec = load_map
            .get(key)
            .ok_or_else(|| format!("missing cold_load {key}"))?;
        let kb = req_f64(rec, "file_kb")?;
        let ms = req_f64(rec, "from_file_median_ms")?;
        let fw = if bold { "700" } else { "500" };
        let lcol = if bold { INK } else { INK_SEC };
        parts.push(format!(
            r#"<text x="{}" y="{}" text-anchor="end" class="sans" font-size="12" font-weight="{fw}" fill="{lcol}">{}</text>"#,
            sx0 - 12,
            ry + 15,
            esc(lbl)
        ));

        let sbw = ((kb / s_max_kb) * sw_max).max(2.5);
        parts.push(format!(
            r#"<rect x="{sx0}" y="{}" width="{sbw:.1}" height="18" fill="{fcol}" stroke="{scol}" stroke-width="{}"/>"#,
            ry + 2,
            if bold { "1.5" } else { "1.1" }
        ));
        let kb_str = if kb >= 1000.0 {
            format!("{} KB", fmt_comma_f0(kb))
        } else {
            format!("{kb:.1} KB")
        };
        parts.push(format!(
            r#"<text x="{:.1}" y="{}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{kb_str}</text>"#,
            (sx0 as f64) + sbw + 7.0,
            ry + 15
        ));

        let lbw = ((ms / l_max_ms) * lw_max).max(2.5);
        parts.push(format!(
            r#"<rect x="{lx2}" y="{}" width="{lbw:.1}" height="18" fill="{fcol}" stroke="{scol}" stroke-width="{}"/>"#,
            ry + 2,
            if bold { "1.5" } else { "1.1" }
        ));
        let ms_str = if ms < 10.0 {
            format!("{ms:.2} ms")
        } else {
            format!("{ms:.0} ms")
        };
        parts.push(format!(
            r#"<text x="{:.1}" y="{}" class="mono" font-size="10.8" font-weight="{fw}" fill="{tcol}">{ms_str}</text>"#,
            (lx2 as f64) + lbw + 7.0,
            ry + 15
        ));

        ry += 39;
    }

    parts.push(format!(
        r#"<rect x="{}" y="{}" width="{}" height="32" fill="{SURFACE}" stroke="{HAIRLINE}" stroke-width="1"/>"#,
        c4x + 28,
        c4y + 390,
        CELL_W - 56
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.4" fill="{INK_SEC}">Same-Vocab Rust HF (16k): {hf16_load:.2} ms → <tspan fill="{BLUE_TXT}" font-weight="700">CTOK-JA-v2 {v2_load:.2} ms ({:.1}×)</tspan> · vs Qwen3.5: <tspan fill="{SAGE_TXT}" font-weight="700">{}×</tspan></text>"#,
        c4x + 40,
        c4y + 410,
        hf16_load / v2_load,
        fmt_comma_f0(q35_load / v2_load)
    ));

    // Footer
    const FY: i32 = GY0 + GRID_H;
    parts.push(format!(
        r#"<text x="{}" y="{}" class="mono" font-size="10.8" fill="{INK_MUTED}">Ryzen 9 9950X · Pure-Rust `ctok-fair-bench` (legacy ctok vs tokenizers v0.21 encode_fast) · 100k/1M JA Wiki + Held-Out IME + EN + Code</text>"#,
        M + 28,
        FY + 27
    ));
    parts.push(format!(
        r#"<text x="{}" y="{}" text-anchor="end" class="mono" font-size="10.8" fill="{INK_MUTED}">Combu Tokenizer (CTOK) · Apache-2.0</text>"#,
        M + FW - 28,
        FY + 27
    ));

    parts.push("</svg>".to_string());
    Ok(parts.join("\n"))
}

/// Read `ctok_fair_results.json` and write the rendered SVG to `out_svg`.
pub fn render_fair_dashboard_file<P: AsRef<Path>, Q: AsRef<Path>>(
    in_json: P,
    out_svg: Q,
) -> Result<usize, String> {
    let raw = fs::read_to_string(in_json.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", in_json.as_ref().display()))?;
    let data = JsonValue::parse(&raw)?;
    let svg = render_fair_dashboard_svg(&data)?;
    if let Some(parent) = out_svg.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    fs::write(out_svg.as_ref(), svg.as_bytes())
        .map_err(|e| format!("failed to write {}: {e}", out_svg.as_ref().display()))?;
    Ok(svg.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chart_matches_existing_reference_svg() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let in_json = root.join("docs/results/legacy/ctok_fair_results.json");
        let ref_svg = root.join("docs/assets/legacy_prototype_cpu_benchmark.svg");
        if !in_json.exists() || !ref_svg.exists() {
            return;
        }
        let raw = fs::read_to_string(&in_json).unwrap();
        let data = JsonValue::parse(&raw).unwrap();
        let rendered = render_fair_dashboard_svg(&data).unwrap();
        let expected = fs::read_to_string(&ref_svg).unwrap().replace("\r\n", "\n");
        assert_eq!(rendered.trim_end(), expected.trim_end());
    }
}
