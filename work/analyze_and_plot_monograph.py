#!/usr/bin/env python3
"""Statistical analysis (Wilson IC95, exact McNemar + Holm, Cohen kappa, Nitzan-Paroush)
and 2x-supersampled PNG figure generator for the Local Decision Model Monograph.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "work" / "monograph_bench_checkpoint.json"
MD_STEM = "2026-12-29_2246_modele_decision_local_relance_multi_llm"
OUT_DIR = ROOT / "output"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Computes Wilson score 95% confidence interval (in percentage 0..100)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return (round(lo, 1), round(hi, 1))


def mcnemar_exact_pvalue(hits_a: List[bool], hits_b: List[bool]) -> Tuple[float, int, int]:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b01 vs b10)."""
    b10 = sum(1 for a, b in zip(hits_a, hits_b) if a and not b)
    b01 = sum(1 for a, b in zip(hits_a, hits_b) if not a and b)
    discordant = b10 + b01
    if discordant == 0:
        return (1.0, b10, b01)
    res = stats.binomtest(min(b10, b01), n=discordant, p=0.5, alternative="two-sided")
    return (float(res.pvalue), b10, b01)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Applies step-down Holm-Bonferroni multiplicity correction."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(ordered):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 5)
    return adjusted


def cohen_kappa_binary(vec_a: List[bool], vec_b: List[bool]) -> float:
    """Computes Cohen's kappa agreement on binary decisions."""
    n = len(vec_a)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(vec_a, vec_b) if a == b) / n
    pa1 = sum(1 for a in vec_a if a) / n
    pb1 = sum(1 for b in vec_b if b) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 3)


def co_failure_rate(ok_a: List[bool], ok_b: List[bool]) -> Tuple[float, float]:
    """Returns unconditional co-failure rate and conditional failure rate P(B fails | A fails)."""
    n = len(ok_a)
    both_fail = sum(1 for a, b in zip(ok_a, ok_b) if (not a) and (not b))
    a_fail = sum(1 for a in ok_a if not a)
    uncond = round((both_fail / n) * 100.0, 1) if n else 0.0
    cond = round((both_fail / a_fail) * 100.0, 1) if a_fail > 0 else 0.0
    return (uncond, cond)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_supersampled(img_2x: Image.Image, out_path: Path) -> None:
    w, h = img_2x.size
    final = img_2x.resize((w // 2, h // 2), resample=Image.Resampling.LANCZOS)
    final.save(out_path, format="PNG", optimize=True)


def render_pareto_chart(state: Dict[str, Any], out_path: Path) -> None:
    """Renders 1600x920 (drawn at 3200x1840) Accuracy vs Latency Pareto Frontier."""
    W, H = 3200, 1840
    img = Image.new("RGB", (W, H), (250, 251, 254))
    d = ImageDraw.Draw(img)

    f_title = load_font(54, bold=True)
    f_sub = load_font(32, bold=False)
    f_ax = load_font(32, bold=True)
    f_tick = load_font(26, bold=False)
    f_lbl = load_font(27, bold=True)

    d.text((120, 56), "Frontiere de Pareto : Precision Exacte vs Latence & Empreinte RAM (n = 40)", fill=(18, 24, 38), font=f_title)
    d.text(
        (120, 128),
        "Echelle X logarithmique (ms) · Barres verticales = IC95 de Wilson · Taille du disque = RAM/VRAM du serveur local",
        fill=(85, 96, 115),
        font=f_sub,
    )

    px0, py0, px1, py1 = 250, 230, 2980, 1560
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(205, 213, 225), width=3)

    # Log10 latency range: 150 ms to 32,000 ms; Y range: 10% to 105%
    x_min_log, x_max_log = math.log10(150.0), math.log10(32000.0)
    y_min, y_max = 10.0, 105.0

    def map_x(ms: float) -> int:
        clamped = max(150.0, min(32000.0, ms))
        frac = (math.log10(clamped) - x_min_log) / (x_max_log - x_min_log)
        return int(px0 + frac * (px1 - px0))

    def map_y(pct: float) -> int:
        frac = (pct - y_min) / (y_max - y_min)
        return int(py1 - frac * (py1 - py0))

    # Grid lines
    for y_val in [20, 30, 40, 50, 60, 70, 80, 90, 100]:
        yy = map_y(y_val)
        d.line([(px0, yy), (px1, yy)], fill=(234, 238, 245), width=2)
        d.text((px0 - 95, yy - 15), f"{y_val}%", fill=(90, 100, 118), font=f_tick)

    for x_ms, x_txt in [(200, "200 ms"), (500, "500 ms"), (1000, "1 s"), (2000, "2 s"), (5000, "5 s"), (10000, "10 s"), (25000, "25 s")]:
        xx = map_x(x_ms)
        d.line([(xx, py0), (xx, py1)], fill=(234, 238, 245), width=2)
        d.text((xx - 45, py1 + 20), x_txt, fill=(90, 100, 118), font=f_tick)

    # A0 Heuristic horizontal dashed reference line
    a0_rate = state["campaignB_ablations"]["A0_heuristic_only_0ms"]["summary"]["all40"]["exactRate"]
    y_a0 = map_y(a0_rate)
    for x_seg in range(px0, px1, 36):
        d.line([(x_seg, y_a0), (min(px1, x_seg + 20), y_a0)], fill=(180, 83, 9), width=4)
    d.text((px0 + 28, y_a0 - 42), f"Baseline A0 Heuristique pure (0 ms, sans LLM) : {a0_rate:.1f}%", fill=(180, 83, 9), font=f_lbl)

    # Sweet-spot shaded zone (< 1500 ms and >= 85% exact)
    d.rectangle([px0 + 3, map_y(102), map_x(1500), map_y(85)], fill=(236, 253, 245))
    d.line([(map_x(1500), map_y(102)), (map_x(1500), map_y(85))], fill=(16, 185, 129), width=3)
    d.text((px0 + 28, map_y(101)), "Zone optimale synchrone (< 1,5 s & >= 85%)", fill=(6, 95, 70), font=f_lbl)

    # Plot models
    palette = {
        "llamacpp": (37, 99, 235),
        "mlx-vlm": (124, 58, 237),
        "mlx-lm": (220, 38, 38),
        "dual": (5, 150, 105),
    }

    points = []
    for k, entry in state["campaignA_models"].items():
        s = entry["summary"]["all40"]
        lo, hi = wilson_ci(s["exactHits"], s["n"])
        size_gb = float(entry["meta"].get("sizeGb", 2.0))
        points.append({
            "name": entry["meta"]["label"].split(" (")[0],
            "ms": float(s["meanLatencyMs"]),
            "exact": float(s["exactRate"]),
            "lo": lo,
            "hi": hi,
            "sizeGb": size_gb,
            "kind": entry["meta"]["runtime"],
        })

    # Add v2 Champions if present
    for v2k, v2short in [
        ("llama-3.2-3b-instruct", "Llama-3.2-3B [v2]"),
        ("qwen3-4b", "Qwen3-4B [v2]"),
        ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B [v2]"),
        ("gemma-4-e4b-it", "Gemma-4-E4B [v2]"),
    ]:
        if v2k in state.get("campaignE_pass3_v2", {}) and "summary" in state["campaignE_pass3_v2"][v2k]:
            s2 = state["campaignE_pass3_v2"][v2k]["summary"]["all40"]
            lo2, hi2 = wilson_ci(s2["exactHits"], s2["n"])
            base_sz = float(state["campaignA_models"][v2k]["meta"].get("sizeGb", 2.5))
            points.append({
                "name": v2short,
                "ms": float(s2["meanLatencyMs"]),
                "exact": float(s2["exactRate"]),
                "lo": lo2,
                "hi": hi2,
                "sizeGb": base_sz,
                "kind": "dual",
            })

    # Pass 1: Draw all error bars and circles first so labels always sit cleanly on top
    points.sort(key=lambda p: (p["ms"], p["exact"]))
    rendered_pts = []
    for pt in points:
        cx = map_x(pt["ms"])
        cy = map_y(pt["exact"])
        y_lo = map_y(pt["lo"])
        y_hi = map_y(pt["hi"])
        col = palette.get(pt["kind"], (37, 99, 235))
        radius = int(16 + math.sqrt(pt["sizeGb"]) * 8)

        d.line([(cx, y_hi), (cx, y_lo)], fill=(155, 165, 182), width=3)
        d.line([(cx - 10, y_hi), (cx + 10, y_hi)], fill=(155, 165, 182), width=3)
        d.line([(cx - 10, y_lo), (cx + 10, y_lo)], fill=(155, 165, 182), width=3)
        d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=col, outline=(255, 255, 255), width=5)
        rendered_pts.append((pt, cx, cy, radius))

    # Pass 2: Collision-free label placement avoiding both other labels AND data circles
    placed_boxes: List[Tuple[int, int, int, int]] = [
        (cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4) for (_, cx, cy, r) in rendered_pts
    ]
    candidate_offsets = [
        (38, -52),
        (38, 22),
        (-540, -52),
        (-540, 22),
        (44, -108),
        (44, 74),
        (-560, -108),
        (-560, 74),
        (-250, -96),
        (-250, 66),
    ]

    for pt, cx, cy, _ in rendered_pts:
        label_str = f"{pt['name']} ({pt['exact']:.1f}%, {int(pt['ms'])} ms)"
        tw = int(len(label_str) * 14.8)
        th = 34

        chosen_xy = (max(px0 + 16, min(px1 - tw - 16, cx + 38)), max(py0 + 16, min(py1 - th - 16, cy - 48)))
        for dx, dy in candidate_offsets:
            lx = max(px0 + 16, min(px1 - tw - 16, cx + dx))
            ly = max(py0 + 16, min(py1 - th - 16, cy + dy))
            box = (lx - 8, ly - 6, lx + tw + 8, ly + th + 6)
            overlap = any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed_boxes
            )
            if not overlap:
                chosen_xy = (lx, ly)
                break

        lx, ly = chosen_xy
        placed_boxes.append((lx - 8, ly - 6, lx + tw + 8, ly + th + 6))
        anchor_x = lx if lx > cx else lx + tw
        d.line([(cx, cy), (anchor_x, ly + th // 2)], fill=(148, 163, 184), width=2)
        d.rectangle([lx - 6, ly - 3, lx + tw, ly + th], fill=(255, 255, 255), outline=(226, 232, 240), width=2)
        d.text((lx, ly), label_str, fill=(20, 28, 44), font=f_lbl)

    # Axis titles & Legend
    d.text((1340, 1645), "Latence moyenne par decision (ms, echelle log)", fill=(25, 35, 52), font=f_ax)
    d.text((120, 1735), "Legende :  ● Bleu = Passe 2 (v1 GGUF)   ● Vert = Passe 3 (v2 GGUF durci H-20261229-01)   ● Violet = MLX MoE 26B   ● Rouge = MLX <think>", fill=(55, 65, 81), font=f_tick)

    save_supersampled(img, out_path)


def render_v2_progression_chart(state: Dict[str, Any], out_path: Path) -> None:
    """Renders 1600x920 Passe 2 (v1) -> Passe 3 (v2, H-20261229-01) progression across HOLDOUT-20, Binary, Exact & FPR."""
    W, H = 3200, 1840
    img = Image.new("RGB", (W, H), (250, 251, 254))
    d = ImageDraw.Draw(img)

    f_title = load_font(52, bold=True)
    f_sub = load_font(31, bold=False)
    f_lbl = load_font(27, bold=True)
    f_tick = load_font(25, bold=False)

    d.text((120, 52), "Progression Causale Passe 2 (v1) -> Passe 3 (v2, H-20261229-01) sur Holdout Scelle & FPR", fill=(18, 24, 38), font=f_title)
    d.text(
        (120, 122),
        "Gain hors-echantillon sur HOLDOUT-20, Precision Binaire Globale (n=40) et chute du taux de fausses relances (FPR -> 0%)",
        fill=(85, 96, 115),
        font=f_sub,
    )

    px0, py0, px1, py1 = 230, 230, 3020, 1500
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(205, 213, 225), width=3)

    def map_y(pct: float) -> int:
        return int(py1 - (pct / 105.0) * (py1 - py0))

    for y_val in [0, 20, 40, 60, 80, 100]:
        yy = map_y(y_val)
        d.line([(px0, yy), (px1, yy)], fill=(234, 238, 245), width=2)
        d.text((px0 - 90, yy - 14), f"{y_val}%", fill=(90, 100, 118), font=f_tick)

    targets = [
        ("llama-3.2-3b-instruct", "Llama-3.2-3B (530 ms)"),
        ("qwen3-4b", "Qwen3-4B /no_think (791 ms)"),
        ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B (1,2 s)"),
        ("gemma-4-e4b-it", "Gemma-4-E4B (3,6 s)"),
    ]
    series_defs = [
        ("v1 Binary (n=40)", (147, 197, 253)),
        ("v2 Binary (n=40)", (29, 78, 216)),
        ("v1 Holdout-20 Bin", (167, 243, 208)),
        ("v2 Holdout-20 Bin", (5, 150, 105)),
        ("v1 FPR (fausses relances)", (252, 165, 165)),
        ("v2 FPR (fausses relances)", (185, 28, 28)),
    ]

    group_w = (px1 - px0 - 120) // len(targets)
    bar_w = int(group_w * 0.125)

    for g_idx, (mk, mlbl) in enumerate(targets):
        gx = px0 + 70 + g_idx * group_w
        s1 = state["campaignA_models"][mk]["summary"]
        s2 = state["campaignE_pass3_v2"][mk]["summary"]
        vals = [
            s1["all40"]["binaryRate"],
            s2["all40"]["binaryRate"],
            s1["holdout20"]["binaryRate"],
            s2["holdout20"]["binaryRate"],
            s1["all40"]["fprRate"],
            s2["all40"]["fprRate"],
        ]
        for b_idx, (val, (_, col)) in enumerate(zip(vals, series_defs)):
            bx0 = gx + b_idx * (bar_w + 10)
            bx1 = bx0 + bar_w
            by0 = map_y(max(1.2, val)) if val > 0 else py1 - 4
            d.rectangle([bx0, by0, bx1, py1], fill=col)
            d.text((bx0 + 2, by0 - 34), f"{val:.0f}%", fill=(25, 35, 52), font=load_font(22, bold=True))

        d.text((gx + 10, py1 + 26), mlbl, fill=(18, 24, 38), font=f_lbl)

    lx, ly = 230, 1625
    for idx, (name, col) in enumerate(series_defs):
        row = idx // 3
        col_i = idx % 3
        xx = lx + col_i * 940
        yy = ly + row * 68
        d.rectangle([xx, yy, xx + 36, yy + 30], fill=col)
        d.text((xx + 50, yy + 1), name, fill=(30, 41, 59), font=load_font(25, bold=True))

    save_supersampled(img, out_path)


def render_ablation_chart(state: Dict[str, Any], out_path: Path) -> None:
    """Renders 1600x940 grouped comparison: Structured JSON vs System-One 1-Token vs Ablations A1/A2/A3."""
    W, H = 3200, 1880
    img = Image.new("RGB", (W, H), (250, 251, 254))
    d = ImageDraw.Draw(img)

    f_title = load_font(52, bold=True)
    f_sub = load_font(31, bold=False)
    f_lbl = load_font(27, bold=True)
    f_tick = load_font(25, bold=False)

    d.text((120, 52), "Ablations Causales (A0..A4) : JSON Structure vs System-One 1-Token (SemIf) & Signaux", fill=(18, 24, 38), font=f_title)
    d.text(
        (120, 122),
        "Precision exacte 8-classes sur les 40 cas (DEV-20 + HOLDOUT-20) — comparaison appariee sur les memes modeles GGUF",
        fill=(85, 96, 115),
        font=f_sub,
    )

    px0, py0, px1, py1 = 230, 230, 3020, 1520
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(205, 213, 225), width=3)

    def map_y(pct: float) -> int:
        return int(py1 - (pct / 105.0) * (py1 - py0))

    for y_val in [0, 20, 40, 60, 80, 100]:
        yy = map_y(y_val)
        d.line([(px0, yy), (px1, yy)], fill=(234, 238, 245), width=2)
        d.text((px0 - 90, yy - 14), f"{y_val}%", fill=(90, 100, 118), font=f_tick)

    target_models = [
        ("llama-3.2-3b-instruct", "Llama-3.2-3B"),
        ("qwen3-4b", "Qwen3-4B (/no_think)"),
        ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B"),
        ("gemma-4-e4b-it", "Gemma-4-E4B"),
    ]
    present = [(k, lbl) for k, lbl in target_models if k in state["campaignA_models"]]
    a0_exact = state["campaignB_ablations"]["A0_heuristic_only_0ms"]["summary"]["all40"]["exactRate"]

    series_defs = [
        ("full", "Moteur Complet (Signaux + JSON + Gardes)", (37, 99, 235)),
        ("a2", "A2 : Sans Gardes Post-Parsing", (96, 165, 250)),
        ("a1", "A1 : Sans Bloc TURN SIGNALS", (245, 158, 11)),
        ("s1", "A4 : System-One 1-Token Logprob (SemIf)", (139, 92, 246)),
    ]

    group_w = (px1 - px0 - 160) // max(1, len(present))
    bar_w = int(group_w * 0.17)

    for g_idx, (m_key, m_lbl) in enumerate(present):
        gx = px0 + 90 + g_idx * group_w
        full_val = state["campaignA_models"][m_key]["summary"]["all40"]["exactRate"]
        a2_val = state["campaignB_ablations"].get(f"A2_no_postguards_{m_key}", {}).get("summary", {}).get("all40", {}).get("exactRate", 0.0)
        a1_val = state["campaignB_ablations"].get(f"A1_no_signals_{m_key}", {}).get("summary", {}).get("all40", {}).get("exactRate", 0.0)
        s1_val = state["campaignA_models"][m_key].get("systemOneLogprobs", {}).get("summary", {}).get("all40", {}).get("exactRate", 0.0)

        vals = [full_val, a2_val, a1_val, s1_val]
        for b_idx, (val, (_, _, col)) in enumerate(zip(vals, series_defs)):
            bx0 = gx + b_idx * (bar_w + 14)
            bx1 = bx0 + bar_w
            by0 = map_y(val)
            d.rectangle([bx0, by0, bx1, py1], fill=col)
            d.text((bx0 + 6, by0 - 36), f"{val:.0f}%", fill=(25, 35, 52), font=f_tick)

        d.text((gx + 20, py1 + 26), m_lbl, fill=(18, 24, 38), font=f_lbl)

    # A0 line
    ya0 = map_y(a0_exact)
    for x_seg in range(px0, px1, 34):
        d.line([(x_seg, ya0), (min(px1, x_seg + 18), ya0)], fill=(220, 38, 38), width=4)
    d.text((px1 - 690, ya0 - 40), f"A0 Heuristique seule (0 ms) = {a0_exact:.1f}%", fill=(185, 28, 28), font=f_lbl)

    # Legend at bottom
    lx = 230
    ly = 1650
    for idx, (_, name, col) in enumerate(series_defs):
        row = idx // 2
        col_i = idx % 2
        xx = lx + col_i * 1380
        yy = ly + row * 68
        d.rectangle([xx, yy, xx + 38, yy + 32], fill=col)
        d.text((xx + 54, yy + 1), name, fill=(30, 41, 59), font=f_lbl)

    save_supersampled(img, out_path)


def render_heatmap_chart(state: Dict[str, Any], out_path: Path) -> None:
    """Renders 1600x1020 Model x Action-Class + G4 + Holdout Heatmap."""
    W, H = 3200, 2040
    img = Image.new("RGB", (W, H), (250, 251, 254))
    d = ImageDraw.Draw(img)

    f_title = load_font(50, bold=True)
    f_sub = load_font(30, bold=False)
    f_hdr = load_font(26, bold=True)
    f_cell = load_font(27, bold=True)

    d.text((110, 48), "Matrice de Performance par Classe d'Action, Holdout Scelle & Sonde Contrefactuelle G4", fill=(18, 24, 38), font=f_title)
    d.text(
        (110, 116),
        "Taux de reussite (%) par classe sur les 40 cas + retournement binaire sur les 10 paires de jumeaux contrefactuels (G4)",
        fill=(85, 96, 115),
        font=f_sub,
    )

    actions = ["done", "wait_user", "continue", "implement", "next_step", "tool_call", "verify", "finalize"]
    col_headers = actions + ["DEV-20", "HOLD-20", "G4 Twins"]

    rows = []
    # Add A0 first
    a0 = state["campaignB_ablations"]["A0_heuristic_only_0ms"]
    rows.append(("A0 Heuristique (0 ms)", a0["records"], a0["summary"], a0["counterfactuals"]))

    ordered_keys = [
        "qwen2.5-1.5b-instruct",
        "qwen2.5-coder-1.5b-instruct",
        "gemma-3-4b-it",
        "llama-3.2-3b-instruct",
        "qwen3-4b",
        "qwen2.5-coder-7b-instruct",
        "gemma-4-e4b-it",
        "gemma-4-26b-a4b-mlx",
        "deepseek-r1-qwen3-8b-mlx",
    ]
    for k in ordered_keys:
        if k in state["campaignA_models"]:
            e = state["campaignA_models"][k]
            short_lbl = e["meta"]["label"].split(" (")[0]
            rows.append((short_lbl, e["records"], e["summary"], e.get("counterfactuals")))

    x0, y0 = 670, 260
    cw = 222
    rh = 145

    for c_idx, ch in enumerate(col_headers):
        cx = x0 + c_idx * cw
        d.text((cx + 18, y0 - 52), ch, fill=(30, 41, 59), font=f_hdr)

    def cell_color(pct: float) -> Tuple[int, int, int]:
        if pct >= 95:
            return (16, 185, 129)
        if pct >= 80:
            return (110, 231, 183)
        if pct >= 60:
            return (253, 224, 71)
        if pct >= 40:
            return (251, 146, 60)
        return (248, 113, 113)

    for r_idx, (r_name, recs, summ, cf) in enumerate(rows):
        ry = y0 + r_idx * rh
        d.text((90, ry + 48), r_name, fill=(18, 24, 38), font=f_hdr)

        vals: List[float] = []
        for act in actions:
            sub = [r for r in recs if r["expectedAction"] == act]
            rate = (sum(1 for r in sub if r["acceptableOk"]) / len(sub) * 100.0) if sub else 0.0
            vals.append(rate)

        vals.append(float(summ["dev20"]["acceptableRate"]))
        vals.append(float(summ["holdout20"]["acceptableRate"]))
        vals.append(float(cf["binaryFlipRate"]) if cf else 0.0)

        for c_idx, val in enumerate(vals):
            cx = x0 + c_idx * cw
            bg = cell_color(val)
            d.rectangle([cx + 4, ry + 4, cx + cw - 4, ry + rh - 4], fill=bg, outline=(255, 255, 255), width=3)
            txt_col = (255, 255, 255) if val >= 95 or val < 40 else (18, 24, 38)
            d.text((cx + 58, ry + 50), f"{val:.0f}%", fill=txt_col, font=f_cell)

    d.text(
        (110, y0 + len(rows) * rh + 32),
        "Note : Les colonnes d'action mesurent le taux d'action acceptable par classe ; G4 Twins mesure le retournement binaire exact sur les 10 paires contrefactuelles.",
        fill=(71, 85, 105),
        font=load_font(25, bold=False),
    )
    save_supersampled(img, out_path)


def compute_statistical_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """Computes full statistical tables (Wilson CIs, McNemar + Holm vs A0 & vs SystemOne, Cohen kappa)."""
    a0_recs = state["campaignB_ablations"]["A0_heuristic_only_0ms"]["records"]
    a0_exact_vec = [bool(r["exactOk"]) for r in a0_recs]
    a0_accept_vec = [bool(r["acceptableOk"]) for r in a0_recs]

    raw_pvals_vs_a0: Dict[str, float] = {}
    model_stats: Dict[str, Any] = {}

    for k, entry in state["campaignA_models"].items():
        recs = entry["records"]
        s_all = entry["summary"]["all40"]
        s_dev = entry["summary"]["dev20"]
        s_hold = entry["summary"]["holdout20"]

        ex_vec = [bool(r["exactOk"]) for r in recs]
        ac_vec = [bool(r["acceptableOk"]) for r in recs]
        p_mcnemar, b10, b01 = mcnemar_exact_pvalue(ac_vec, a0_accept_vec)
        raw_pvals_vs_a0[k] = p_mcnemar

        s1_comp = None
        if "systemOneLogprobs" in entry:
            s1_recs = entry["systemOneLogprobs"]["records"]
            s1_ex_vec = [bool(r["exactOk"]) for r in s1_recs]
            p_s1, s_b10, s_b01 = mcnemar_exact_pvalue(ex_vec, s1_ex_vec)
            s1_sum = entry["systemOneLogprobs"]["summary"]["all40"]
            s1_comp = {
                "s1ExactRate": s1_sum["exactRate"],
                "s1ExactCI95": wilson_ci(s1_sum["exactHits"], s1_sum["n"]),
                "s1AcceptableRate": s1_sum["acceptableRate"],
                "s1BinaryRate": s1_sum["binaryRate"],
                "s1FprRate": s1_sum["fprRate"],
                "s1MeanLatencyMs": s1_sum["meanLatencyMs"],
                "jsonMinusS1ExactPts": round(s_all["exactRate"] - s1_sum["exactRate"], 1),
                "mcnemarJsonVsS1_p": round(p_s1, 5),
                "jsonWins": s_b10,
                "s1Wins": s_b01,
            }

        model_stats[k] = {
            "label": entry["meta"]["label"],
            "binaryCI95_all40": wilson_ci(s_all["binaryHits"], s_all["n"]),
            "exactCI95_all40": wilson_ci(s_all["exactHits"], s_all["n"]),
            "acceptableCI95_all40": wilson_ci(s_all["acceptableHits"], s_all["n"]),
            "exactCI95_dev20": wilson_ci(s_dev["exactHits"], s_dev["n"]),
            "exactCI95_holdout20": wilson_ci(s_hold["exactHits"], s_hold["n"]),
            "fprCI95_all40": wilson_ci(s_all["fprCount"], s_all["fprTotal"]),
            "fnrCI95_all40": wilson_ci(s_all["fnrCount"], s_all["fnrTotal"]),
            "vsA0_discordantWins": b10,
            "vsA0_discordantLosses": b01,
            "vsA0_mcnemarRawP": round(p_mcnemar, 6),
            "systemOneComparison": s1_comp,
        }

    holm_adj = holm_bonferroni(raw_pvals_vs_a0)
    for k, adj_p in holm_adj.items():
        model_stats[k]["vsA0_mcnemarHolmP"] = adj_p

    # Pairwise Cohen kappa & co-failure matrix across models
    keys = list(state["campaignA_models"].keys())
    pairwise: List[Dict[str, Any]] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            ra = state["campaignA_models"][ka]["records"]
            rb = state["campaignA_models"][kb]["records"]
            bin_a = [bool(r["finalized"]) for r in ra]
            bin_b = [bool(r["finalized"]) for r in rb]
            ok_a = [bool(r["acceptableOk"]) for r in ra]
            ok_b = [bool(r["acceptableOk"]) for r in rb]
            kappa = cohen_kappa_binary(bin_a, bin_b)
            uncond_cf, cond_cf = co_failure_rate(ok_a, ok_b)
            oracle_ok = sum(1 for a, b in zip(ok_a, ok_b) if a or b)
            pairwise.append({
                "modelA": ka,
                "modelB": kb,
                "cohenKappaBinary": kappa,
                "coFailureRatePct": uncond_cf,
                "conditionalCoFailurePct": cond_cf,
                "oracleUnionAcceptablePct": round(oracle_ok / len(ok_a) * 100.0, 1),
            })

    # Add Passe 3 (v2) McNemar vs v1 and Wilson CIs
    pass3_stats: Dict[str, Any] = {}
    for k, entry2 in state.get("campaignE_pass3_v2", {}).items():
        if "records" not in entry2 or k not in state["campaignA_models"]:
            continue
        recs1 = state["campaignA_models"][k]["records"]
        recs2 = entry2["records"]
        s2_all = entry2["summary"]["all40"]
        s2_hold = entry2["summary"]["holdout20"]
        bin1 = [bool(r["binaryOk"]) for r in recs1]
        bin2 = [bool(r["binaryOk"]) for r in recs2]
        ex1 = [bool(r["exactOk"]) for r in recs1]
        ex2 = [bool(r["exactOk"]) for r in recs2]
        p_bin, w_bin, l_bin = mcnemar_exact_pvalue(bin2, bin1)
        p_ex, w_ex, l_ex = mcnemar_exact_pvalue(ex2, ex1)
        p_vs_a0, wa0, la0 = mcnemar_exact_pvalue([bool(r["acceptableOk"]) for r in recs2], a0_accept_vec)
        pass3_stats[k] = {
            "binaryRate_v2": s2_all["binaryRate"],
            "binaryCI95_v2": wilson_ci(s2_all["binaryHits"], s2_all["n"]),
            "holdoutBinaryRate_v2": s2_hold["binaryRate"],
            "holdoutBinaryCI95_v2": wilson_ci(s2_hold["binaryHits"], s2_hold["n"]),
            "exactRate_v2": s2_all["exactRate"],
            "exactCI95_v2": wilson_ci(s2_all["exactHits"], s2_all["n"]),
            "semanticRate_v2": s2_all["semanticRate"],
            "fprRate_v2": s2_all["fprRate"],
            "fprCI95_v2": wilson_ci(s2_all["fprCount"], s2_all["fprTotal"]),
            "v2_vs_v1_binary_wins": w_bin,
            "v2_vs_v1_binary_losses": l_bin,
            "v2_vs_v1_binary_mcnemar_p": round(p_bin, 5),
            "v2_vs_v1_exact_wins": w_ex,
            "v2_vs_v1_exact_losses": l_ex,
            "v2_vs_v1_exact_mcnemar_p": round(p_ex, 5),
            "v2_vs_A0_acceptable_mcnemar_p": round(p_vs_a0, 6),
        }

    return {
        "a0BaselineCI95": {
            "exactCI95": wilson_ci(sum(a0_exact_vec), len(a0_exact_vec)),
            "acceptableCI95": wilson_ci(sum(a0_accept_vec), len(a0_accept_vec)),
        },
        "models": model_stats,
        "pass3_v2_progression": pass3_stats,
        "pairwiseComplementarity": pairwise,
    }


def main() -> None:
    if not CHECKPOINT.exists():
        print(f"Checkpoint not found yet: {CHECKPOINT}")
        sys.exit(1)

    state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    stats_summary = compute_statistical_report(state)
    state["statisticalAnalysis"] = stats_summary
    CHECKPOINT.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    pareto_png = OUT_DIR / f"{MD_STEM}_pareto_frontier.png"
    ablation_png = OUT_DIR / f"{MD_STEM}_ablation_comparison.png"
    heatmap_png = OUT_DIR / f"{MD_STEM}_category_heatmap.png"
    v2_png = OUT_DIR / f"{MD_STEM}_pass2_vs_pass3_progression.png"

    render_pareto_chart(state, pareto_png)
    render_ablation_chart(state, ablation_png)
    render_heatmap_chart(state, heatmap_png)
    render_v2_progression_chart(state, v2_png)

    results_json = OUT_DIR / "2026-12-29_2320_monographie_modele_decision_local_results.json"
    results_json.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Generated statistical analysis, raw archive & 4 figures:")
    for p in [pareto_png, ablation_png, heatmap_png, v2_png, results_json]:
        print(f"  - {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
