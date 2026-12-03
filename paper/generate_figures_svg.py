#!/usr/bin/env python3
"""Zero-dependency pure-Python vector SVG generator for Figures 8-11 of the CinLM paper.

Produces crisp publication-grade SVG figures directly from verified RTX 5070 Ti
experimental results (no C-extension DLL dependencies, works on Windows App Control,
macOS, and Linux). Matches the exact IEEE palette in `paper/cinlm_ieee_preliminary.tex`.

Outputs:
    paper/figs/{probe_speed,pareto_sealed,ctx8k,plato_scale}.svg
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import List, Tuple

OUT_DIR = Path(__file__).resolve().parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CIN_BLUE = "#2F5D9E"
CIN_TEAL = "#2B7A78"
CIN_ORANGE = "#D9822B"
CIN_GREEN = "#3C8D5A"
CIN_GRAY = "#8A8F98"
CIN_LIGHT = "#DDE3EC"
CIN_RED = "#C53030"
DARK = "#1A202C"
MUTED = "#4A5568"
GRID = "#CBD5E0"


def _svg_wrap(w: int, h: int, body: List[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            "  <style>",
            '    text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1A202C; }',
            "    .title { font-size: 13px; font-weight: 700; }",
            "    .axis { font-size: 10.5px; fill: #4A5568; }",
            "    .tick { font-size: 10px; fill: #4A5568; }",
            "    .val { font-size: 10px; font-weight: 700; }",
            "    .val-m { font-size: 9.8px; fill: #4A5568; }",
            "    .leg { font-size: 10px; fill: #2D3748; }",
            "  </style>",
            f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def make_fig8_probe_speed_svg() -> Path:
    W, H = 980, 340
    b: List[str] = []

    # ---- Panel A: Blackwell speedup (x=20..495) ----
    ax_x0, ax_y0, ax_w, ax_h = 165, 52, 235, 220
    b.append(f'<text class="title" x="20" y="28">A | Aceleração na RTX 5070 Ti (BF16, BPB idêntico)</text>')
    # grid & x-axis (0..100%)
    for pct in (0, 25, 50, 75, 100):
        gx = ax_x0 + (pct / 100.0) * ax_w
        b.append(f'<line x1="{gx:.1f}" y1="{ax_y0}" x2="{gx:.1f}" y2="{ax_y0 + ax_h}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{gx:.1f}" y="{ax_y0 + ax_h + 16}" text-anchor="middle">{pct}%</text>')
    b.append(f'<line x1="{ax_x0}" y1="{ax_y0}" x2="{ax_x0}" y2="{ax_y0 + ax_h}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{ax_x0}" y1="{ax_y0 + ax_h}" x2="{ax_x0 + ax_w + 80}" y2="{ax_y0 + ax_h}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<text class="axis" x="{ax_x0 + ax_w / 2:.1f}" y="{ax_y0 + ax_h + 38}" text-anchor="middle">Tempo relativo ao baseline (%)</text>')

    rows = [
        ("Avaliação dev", "(120 casos, B=32)", 100.0, 15.64, "356,9 s (31,5 tok/s)", "55,8 s (6,4× | 203,7 tok/s)"),
        ("MoE roteado", "(Prefill T=2.048)", 100.0, 52.04, "105,3 ms", "54,8 ms (1,92×)"),
        ("Prefill total", "(B=1, T=2.048)", 100.0, 68.81, "187,6 ms", "129,1 ms (1,45×)"),
    ]
    for i, (l1, l2, base_p, opt_p, base_t, opt_t) in enumerate(rows):
        cy = ax_y0 + 36 + i * 70
        b.append(f'<text class="tick" x="{ax_x0 - 8}" y="{cy - 2}" text-anchor="end" style="fill:{DARK};font-weight:600">{escape(l1)}</text>')
        b.append(f'<text class="tick" x="{ax_x0 - 8}" y="{cy + 11}" text-anchor="end">{escape(l2)}</text>')
        bw = (base_p / 100.0) * ax_w
        ow = (opt_p / 100.0) * ax_w
        b.append(f'<rect x="{ax_x0}" y="{cy - 18}" width="{bw:.1f}" height="16" fill="{CIN_LIGHT}" stroke="#718096" stroke-width="0.6"/>')
        b.append(f'<rect x="{ax_x0}" y="{cy + 2}" width="{ow:.1f}" height="16" fill="{CIN_BLUE}"/>')
        b.append(f'<text class="val-m" x="{ax_x0 + bw + 6:.1f}" y="{cy - 6}">{escape(base_t)}</text>')
        b.append(f'<text class="val" x="{ax_x0 + ow + 6:.1f}" y="{cy + 14}" style="fill:{CIN_BLUE}">{escape(opt_t)}</text>')

    # Legend A
    b.append(f'<rect x="285" y="294" width="12" height="10" fill="{CIN_LIGHT}" stroke="#718096" stroke-width="0.6"/>')
    b.append('<text class="leg" x="302" y="303">Referência PyTorch</text>')
    b.append(f'<rect x="285" y="311" width="12" height="10" fill="{CIN_BLUE}"/>')
    b.append('<text class="leg" x="302" y="320">Otimizado (_grouped_mm)</text>')

    # ---- Panel B: Feedback probe A/B/C/D (x=545..955) ----
    bx0, by0, bw0, bh0 = 565, 52, 380, 210
    b.append('<text class="title" x="530" y="28">B | Sonda de feedback A/B/C/D (99 falhas, pesos congelados)</text>')
    for yv in (0, 5, 10, 15, 20, 25):
        gy = by0 + bh0 - (yv / 28.0) * bh0
        b.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw0}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{bx0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv}%</text>')
    b.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh0}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{bx0}" y1="{by0 + bh0}" x2="{bx0 + bw0}" y2="{by0 + bh0}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<text class="axis" transform="translate(525,{by0 + bh0 / 2:.1f}) rotate(-90)" text-anchor="middle">Desempenho em 99 falhas (%)</text>')

    conds = [
        ("A", "Baseline", 0.0, 1.68, CIN_GRAY),
        ("B", "Reflexão", 4.04, 5.72, CIN_ORANGE),
        ("C", "Feedback s/ sol.", 6.06, 7.74, CIN_ORANGE),
        ("D", "Solução dem.", 19.19, 22.90, CIN_GREEN),
    ]
    for i, (c0, c1, pr, ms, col) in enumerate(conds):
        cx = bx0 + 48 + i * 94
        ph = (pr / 28.0) * bh0
        mh = (ms / 28.0) * bh0
        b.append(f'<rect x="{cx - 26}" y="{by0 + bh0 - ph:.1f}" width="24" height="{max(ph, 1.5):.1f}" fill="{col}"/>')
        b.append(f'<rect x="{cx + 2}" y="{by0 + bh0 - mh:.1f}" width="24" height="{mh:.1f}" fill="{CIN_LIGHT}" stroke="#4A5568" stroke-width="0.6"/>')
        b.append(f'<text class="val" x="{cx - 14}" y="{by0 + bh0 - ph - 5:.1f}" text-anchor="middle" style="fill:{col}">{pr:.1f}%</text>'.replace(".", ","))
        b.append(f'<text class="val-m" x="{cx + 14}" y="{by0 + bh0 - mh - 5:.1f}" text-anchor="middle">{ms:.1f}%</text>'.replace(".", ","))
        b.append(f'<text class="tick" x="{cx}" y="{by0 + bh0 + 16}" text-anchor="middle" style="fill:{DARK};font-weight:700">{c0}</text>')
        b.append(f'<text class="tick" x="{cx}" y="{by0 + bh0 + 29}" text-anchor="middle">{escape(c1)}</text>')

    b.append(f'<rect x="650" y="106" width="132" height="34" rx="4" fill="#FFF7ED" stroke="{CIN_ORANGE}" stroke-width="0.9"/>')
    b.append(f'<text class="val" x="716" y="121" text-anchor="middle" style="fill:{CIN_ORANGE}">C − B = +2,0 pp</text>')
    b.append(f'<text class="tick" x="716" y="134" text-anchor="middle" style="fill:{CIN_ORANGE}">(SDPO descartado)</text>')
    b.append(f'<line x1="740" y1="140" x2="782" y2="200" stroke="{CIN_ORANGE}" stroke-width="1.1"/>')

    # Legend B
    b.append(f'<rect x="{bx0 + 10}" y="{by0 + 8}" width="11" height="10" fill="{CIN_GREEN}"/>')
    b.append(f'<text class="leg" x="{bx0 + 26}" y="{by0 + 17}">Taxa de aprovação (%)</text>')
    b.append(f'<rect x="{bx0 + 10}" y="{by0 + 24}" width="11" height="10" fill="{CIN_LIGHT}" stroke="#4A5568" stroke-width="0.6"/>')
    b.append(f'<text class="leg" x="{bx0 + 26}" y="{by0 + 33}">Nota média (%)</text>')

    out = OUT_DIR / "probe_speed.svg"
    out.write_text(_svg_wrap(W, H, b), encoding="utf-8")
    return out


def make_fig9_pareto_sealed_svg() -> Path:
    W, H = 980, 355
    b: List[str] = []

    # ---- Panel A: Pareto scatter (x=65..475, y=50..285) ----
    ax0, ay0, aw, ah = 68, 50, 405, 235
    xmin, xmax = 0.8772, 0.8852
    ymin, ymax = 13.8, 22.8

    def sx(v: float) -> float:
        return ax0 + ((v - xmin) / (xmax - xmin)) * aw

    def sy(v: float) -> float:
        return ay0 + ah - ((v - ymin) / (ymax - ymin)) * ah

    b.append('<text class="title" x="20" y="28">A | Fronteira de Pareto no teste selado (80 casos inéditos)</text>')
    # Zero-forgetting shaded band
    x_ref = sx(0.87897)
    b.append(f'<rect x="{ax0}" y="{ay0}" width="{x_ref - ax0:.1f}" height="{ah}" fill="#E6F4EA" opacity="0.65"/>')
    b.append(f'<line x1="{x_ref:.1f}" y1="{ay0}" x2="{x_ref:.1f}" y2="{ay0 + ah}" stroke="{CIN_GRAY}" stroke-dasharray="4,3" stroke-width="1.1"/>')
    b.append(f'<text class="val" x="{ax0 + 6}" y="{ay0 + ah - 22}" style="fill:{CIN_GREEN}">Sem esquecimento</text>')
    b.append(f'<text class="tick" x="{ax0 + 6}" y="{ay0 + ah - 9}" style="fill:{CIN_GREEN}">(ΔBPB ≤ 0)</text>')

    for xv in (0.878, 0.880, 0.882, 0.884):
        gx = sx(xv)
        b.append(f'<line x1="{gx:.1f}" y1="{ay0}" x2="{gx:.1f}" y2="{ay0 + ah}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{gx:.1f}" y="{ay0 + ah + 16}" text-anchor="middle">{xv:.3f}</text>'.replace(".", ","))
    for yv in (14, 16, 18, 20, 22):
        gy = sy(yv)
        b.append(f'<line x1="{ax0}" y1="{gy:.1f}" x2="{ax0 + aw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{ax0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv}%</text>')
    b.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<text class="axis" x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 38}" text-anchor="middle">BPB na Wikipédia PT-BR (menor é melhor)</text>')
    b.append(f'<text class="axis" transform="translate(22,{ay0 + ah / 2:.1f}) rotate(-90)" text-anchor="middle">Macro conversação — selado (%)</text>')

    pts = [
        ("V0 Base", 0.87897, 15.28, CIN_GRAY, 10, 4, "start", False),
        ("V6 Router", 0.87916, 17.01, CIN_TEAL, 10, 4, "start", False),
        ("V5 Exp-LoRA", 0.87881, 18.06, CIN_TEAL, 10, -2, "start", False),
        ("V5_ACT_DPO (21,2% | J=0,2118)", 0.87822, 21.18, CIN_GREEN, 12, 4, "start", True),
        ("V3 ACT-DPO", 0.88321, 18.23, CIN_ORANGE, -10, 12, "end", False),
        ("V2 Broad SFT", 0.88415, 19.96, CIN_BLUE, -10, 4, "end", False),
        ("V4 SimPO", 0.88367, 20.66, CIN_BLUE, -10, -7, "end", False),
    ]
    for name, bpb, macro, col, dx, dy, anc, bold in pts:
        px, py = sx(bpb), sy(macro)
        r = 7.0 if bold else 4.8
        b.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        cls = "val" if bold else "tick"
        st = f' style="fill:{col}"' if bold else f' style="fill:{DARK}"'
        b.append(f'<text class="{cls}" x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}"{st}>{escape(name)}</text>')

    # ---- Panel B: Hygiene counts (x=545..955) ----
    bx0, by0, bw, bh = 555, 50, 400, 235
    b.append('<text class="title" x="515" y="28">B | Higiene conversacional no teste selado (80 casos)</text>')
    for yv in (0, 5, 10, 15):
        gy = by0 + bh - (yv / 17.0) * bh
        b.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{bx0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv}</text>')
    b.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<text class="axis" transform="translate(518,{by0 + bh / 2:.1f}) rotate(-90)" text-anchor="middle">Ocorrências (menor é melhor)</text>')

    hyg = [
        ("V0", 10, 14),
        ("V6", 5, 11),
        ("V5", 2, 7),
        ("V2", 1, 6),
        ("V3", 6, 2),
        ("V4", 4, 2),
        ("V5+DPO", 5, 4),
    ]
    for i, (lbl, rep, para) in enumerate(hyg):
        cx = bx0 + 30 + i * 56
        rh = (rep / 17.0) * bh
        ph = (para / 17.0) * bh
        b.append(f'<rect x="{cx - 18}" y="{by0 + bh - rh:.1f}" width="16" height="{rh:.1f}" fill="{CIN_ORANGE}"/>')
        b.append(f'<rect x="{cx + 1}" y="{by0 + bh - ph:.1f}" width="16" height="{ph:.1f}" fill="{CIN_BLUE}"/>')
        b.append(f'<text class="val" x="{cx - 10}" y="{by0 + bh - rh - 4:.1f}" text-anchor="middle" style="fill:{CIN_ORANGE}">{rep}</text>')
        b.append(f'<text class="val" x="{cx + 9}" y="{by0 + bh - ph - 4:.1f}" text-anchor="middle" style="fill:{CIN_BLUE}">{para}</text>')
        fw = "700" if lbl == "V5+DPO" else "400"
        b.append(f'<text class="tick" x="{cx}" y="{by0 + bh + 16}" text-anchor="middle" style="fill:{DARK};font-weight:{fw}">{lbl}</text>')

    b.append(f'<rect x="790" y="58" width="11" height="10" fill="{CIN_ORANGE}"/>')
    b.append('<text class="leg" x="806" y="67">Loops de repetição</text>')
    b.append(f'<rect x="790" y="75" width="11" height="10" fill="{CIN_BLUE}"/>')
    b.append('<text class="leg" x="806" y="84">Prefixo "Para "</text>')

    out = OUT_DIR / "pareto_sealed.svg"
    out.write_text(_svg_wrap(W, H, b), encoding="utf-8")
    return out


def make_fig10_ctx8k_svg() -> Path:
    W, H = 980, 340
    b: List[str] = []

    # ---- Panel A: Logit margin across 512..7168 ----
    ax0, ay0, aw, ah = 62, 50, 445, 220
    dists = ["512", "1.280", "2.048", "3.072", "4.096", "6.144", "7.168"]
    m_before = [7.295, 7.452, 7.380, 7.428, 7.224, 7.705, 7.437]
    m_after = [9.016, 9.295, 9.287, 9.363, 9.420, 9.601, 9.310]
    ymin, ymax = 6.0, 10.6

    def sx(i: float) -> float:
        return ax0 + 25 + i * ((aw - 50) / 6.0)

    def sy(v: float) -> float:
        return ay0 + ah - ((v - ymin) / (ymax - ymin)) * ah

    b.append('<text class="title" x="18" y="28">A | Recordação contrafactual até 7.168 tokens (28× SWA, 100% acerto)</text>')
    x_ext = sx(1.5)
    b.append(f'<rect x="{x_ext:.1f}" y="{ay0}" width="{ax0 + aw - x_ext:.1f}" height="{ah}" fill="{CIN_LIGHT}" opacity="0.55"/>')
    b.append(f'<text class="tick" x="{(x_ext + ax0 + aw) / 2:.1f}" y="{ay0 + 15}" text-anchor="middle">Além do contexto original de 2.048 tokens</text>')

    for yv in (6, 7, 8, 9, 10):
        gy = sy(yv)
        b.append(f'<line x1="{ax0}" y1="{gy:.1f}" x2="{ax0 + aw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{ax0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv}</text>')
    b.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')

    pts_b = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(m_before))
    pts_a = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(m_after))
    b.append(f'<polyline fill="none" stroke="{CIN_GRAY}" stroke-width="2" stroke-dasharray="5,3" points="{pts_b}"/>')
    b.append(f'<polyline fill="none" stroke="{CIN_BLUE}" stroke-width="2.4" points="{pts_a}"/>')
    for i, (dl, vb, va) in enumerate(zip(dists, m_before, m_after)):
        px = sx(i)
        b.append(f'<circle cx="{px:.1f}" cy="{sy(vb):.1f}" r="3.6" fill="{CIN_GRAY}"/>')
        b.append(f'<rect x="{px - 3.6:.1f}" y="{sy(va) - 3.6:.1f}" width="7.2" height="7.2" fill="{CIN_BLUE}"/>')
        b.append(f'<text class="val" x="{px:.1f}" y="{sy(va) - 9:.1f}" text-anchor="middle" style="fill:{CIN_BLUE}">+{va:.2f}</text>'.replace(".", ","))
        b.append(f'<text class="tick" x="{px:.1f}" y="{ay0 + ah + 16}" text-anchor="middle">{dl}</text>')

    b.append(f'<text class="axis" x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 38}" text-anchor="middle">Distância chave–consulta (tokens)</text>')
    b.append(f'<text class="axis" transform="translate(20,{ay0 + ah / 2:.1f}) rotate(-90)" text-anchor="middle">Margem média de logit</text>')

    b.append(f'<line x1="{ax0 + 12}" y1="{ay0 + ah - 32}" x2="{ax0 + 32}" y2="{ay0 + ah - 32}" stroke="{CIN_GRAY}" stroke-width="2" stroke-dasharray="4,2"/>')
    b.append(f'<text class="leg" x="{ax0 + 38}" y="{ay0 + ah - 28}">YaRN zero-shot (0 passos)</text>')
    b.append(f'<line x1="{ax0 + 12}" y1="{ay0 + ah - 14}" x2="{ax0 + 32}" y2="{ay0 + ah - 14}" stroke="{CIN_BLUE}" stroke-width="2.4"/>')
    b.append(f'<text class="leg" x="{ax0 + 38}" y="{ay0 + ah - 10}">YaRN + LoRA Global (80 passos, 0,071%)</text>')

    # ---- Panel B: BPB 2K vs 8K ----
    bx0, by0, bw, bh = 590, 50, 365, 220
    bmin, bmax = 0.870, 0.899

    def syb(v: float) -> float:
        return by0 + bh - ((v - bmin) / (bmax - bmin)) * bh

    b.append('<text class="title" x="550" y="28">B | BPB Wikipédia PT-BR (7 artigos, 312,8 KB)</text>')
    for yv in (0.875, 0.880, 0.885, 0.890, 0.895):
        gy = syb(yv)
        b.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{bx0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv:.3f}</text>'.replace(".", ","))
    b.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{DARK}" stroke-width="1"/>')

    bars = [
        ("V5+DPO", "2K orig.", 0.87822, CIN_TEAL, False),
        ("YaRN 0-sh", "W=2.048", 0.89341, CIN_GRAY, False),
        ("YaRN 0-sh", "W=8.192", 0.88608, "#A0AEC0", False),
        ("8K LoRA", "W=2.048", 0.88334, CIN_BLUE, False),
        ("8K LoRA", "W=8.192", 0.87712, CIN_GREEN, True),
    ]
    for i, (t1, t2, v, col, bold) in enumerate(bars):
        cx = bx0 + 38 + i * 72
        top = syb(v)
        b.append(f'<rect x="{cx - 22}" y="{top:.1f}" width="44" height="{by0 + bh - top:.1f}" fill="{col}"/>')
        cls = "val" if bold else "val-m"
        st = f' style="fill:{CIN_GREEN}"' if bold else ""
        b.append(f'<text class="{cls}" x="{cx}" y="{top - 6:.1f}" text-anchor="middle"{st}>{v:.4f}</text>'.replace(".", ","))
        b.append(f'<text class="tick" x="{cx}" y="{by0 + bh + 15}" text-anchor="middle" style="fill:{DARK};font-weight:{"700" if bold else "400"}">{t1}</text>')
        b.append(f'<text class="tick" x="{cx}" y="{by0 + bh + 28}" text-anchor="middle">{t2}</text>')

    out = OUT_DIR / "ctx8k.svg"
    out.write_text(_svg_wrap(W, H, b), encoding="utf-8")
    return out


def make_fig11_plato_scale_svg() -> Path:
    W, H = 980, 345
    b: List[str] = []

    # ---- Panel A: Canonical vs Paraphrase ----
    ax0, ay0, aw, ah = 60, 50, 435, 220
    b.append('<text class="title" x="18" y="28">A | Plato\'s Key em escala (N=200: 140 cal. / 60 teste)</text>')
    for yv in (0, 20, 40, 60, 80):
        gy = ay0 + ah - (yv / 82.0) * ah
        b.append(f'<line x1="{ax0}" y1="{gy:.1f}" x2="{ax0 + aw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{ax0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{yv}%</text>')
    b.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{DARK}" stroke-width="1"/>')
    b.append(f'<text class="axis" transform="translate(18,{ay0 + ah / 2:.1f}) rotate(-90)" text-anchor="middle">Acerto em 60 fatos (%)</text>')

    groups: List[Tuple[str, str, float, float]] = [
        ("Doador", "Qwen2.5", 45.0, 70.0),
        ("Baseline", "V5+DPO", 40.0, 45.0),
        ("Procrustes", "(k=64)", 35.0, 21.7),
        ("Controle", "Permut.", 26.7, -1.0),
        ("Controle", "Haar", 16.7, -1.0),
    ]
    for i, (g1, g2, cv, pv) in enumerate(groups):
        cx = ax0 + 44 + i * 86
        ch = (cv / 82.0) * ah
        b.append(f'<rect x="{cx - 24}" y="{ay0 + ah - ch:.1f}" width="22" height="{ch:.1f}" fill="{CIN_BLUE}"/>')
        b.append(f'<text class="val" x="{cx - 13}" y="{ay0 + ah - ch - 4:.1f}" text-anchor="middle" style="fill:{CIN_BLUE}">{cv:.1f}</text>'.replace(".", ","))
        if pv >= 0:
            ph = (pv / 82.0) * ah
            pcol = CIN_RED if i == 2 else CIN_ORANGE
            b.append(f'<rect x="{cx + 2}" y="{ay0 + ah - ph:.1f}" width="22" height="{ph:.1f}" fill="{pcol}"/>')
            b.append(f'<text class="val" x="{cx + 13}" y="{ay0 + ah - ph - 4:.1f}" text-anchor="middle" style="fill:{pcol}">{pv:.1f}</text>'.replace(".", ","))
        b.append(f'<text class="tick" x="{cx}" y="{ay0 + ah + 15}" text-anchor="middle" style="fill:{DARK};font-weight:600">{g1}</text>')
        b.append(f'<text class="tick" x="{cx}" y="{ay0 + ah + 28}" text-anchor="middle">{g2}</text>')

    b.append(f'<rect x="330" y="102" width="142" height="36" rx="4" fill="#FFF5F5" stroke="{CIN_RED}" stroke-width="0.9"/>')
    b.append(f'<text class="val" x="401" y="117" text-anchor="middle" style="fill:{CIN_RED}">p = 0,00012</text>')
    b.append(f'<text class="tick" x="401" y="131" text-anchor="middle" style="fill:{CIN_RED}">Paráfrases: +0 / −14</text>')
    b.append(f'<line x1="340" y1="138" x2="294" y2="202" stroke="{CIN_RED}" stroke-width="1.2"/>')

    b.append(f'<rect x="348" y="58" width="11" height="10" fill="{CIN_BLUE}"/>')
    b.append('<text class="leg" x="364" y="67">Canônico (60)</text>')
    b.append(f'<rect x="348" y="75" width="11" height="10" fill="{CIN_ORANGE}"/>')
    b.append('<text class="leg" x="364" y="84">Paráfrase inédita (60)</text>')

    # ---- Panel B: Engram L7 write scaling (dual axis) ----
    bx0, by0, bw, bh = 580, 50, 325, 220
    b.append('<text class="title" x="540" y="28">B | Escrita fechada Engram L7 (pinv W_v)</text>')
    ms = [0, 5, 10, 13]
    ret = [24, 19, 17, 17]
    dbpb = [0.0, 1.14, 2.16, 2.34]  # x10^-3

    def sxm(m: float) -> float:
        return bx0 + 22 + (m / 13.0) * (bw - 44)

    def syr(v: float) -> float:
        return by0 + bh - ((v - 12.5) / (26.5 - 12.5)) * bh

    def syd(v: float) -> float:
        return by0 + bh - ((v + 0.15) / (2.95 + 0.15)) * bh

    for yv in (14, 18, 22, 24):
        gy = syr(yv)
        b.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        b.append(f'<text class="tick" x="{bx0 - 8}" y="{gy + 3:.1f}" text-anchor="end" style="fill:{CIN_BLUE}">{yv}</text>')
    for dv in (0.0, 1.0, 2.0, 2.5):
        gy = syd(dv)
        b.append(f'<text class="tick" x="{bx0 + bw + 8}" y="{gy + 3:.1f}" text-anchor="start" style="fill:{CIN_RED}">+{dv:.1f}</text>'.replace(".", ","))

    b.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{CIN_BLUE}" stroke-width="1.1"/>')
    b.append(f'<line x1="{bx0 + bw}" y1="{by0}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{CIN_RED}" stroke-width="1.1"/>')
    b.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{DARK}" stroke-width="1"/>')

    pr_pts = " ".join(f"{sxm(m):.1f},{syr(r):.1f}" for m, r in zip(ms, ret))
    pd_pts = " ".join(f"{sxm(m):.1f},{syd(d):.1f}" for m, d in zip(ms, dbpb))
    b.append(f'<polyline fill="none" stroke="{CIN_BLUE}" stroke-width="2.3" points="{pr_pts}"/>')
    b.append(f'<polyline fill="none" stroke="{CIN_RED}" stroke-width="2.1" stroke-dasharray="5,3" points="{pd_pts}"/>')

    for m, r, d in zip(ms, ret, dbpb):
        px = sxm(m)
        b.append(f'<circle cx="{px:.1f}" cy="{syr(r):.1f}" r="4.2" fill="{CIN_BLUE}"/>')
        b.append(f'<text class="val" x="{px:.1f}" y="{syr(r) - 8:.1f}" text-anchor="middle" style="fill:{CIN_BLUE}">{r}/24</text>')
        b.append(f'<rect x="{px - 3.6:.1f}" y="{syd(d) - 3.6:.1f}" width="7.2" height="7.2" fill="{CIN_RED}"/>')
        if m > 0:
            dy = 15 if m < 13 else -9
            b.append(f'<text class="val" x="{px:.1f}" y="{syd(d) + dy:.1f}" text-anchor="middle" style="fill:{CIN_RED}">+{d:.2f}</text>'.replace(".", ","))
        b.append(f'<text class="tick" x="{px:.1f}" y="{by0 + bh + 16}" text-anchor="middle">{m}</text>')

    b.append(f'<rect x="615" y="222" width="235" height="28" rx="4" fill="#FFF5F5" stroke="{CIN_RED}" stroke-width="0.9"/>')
    b.append(f'<text class="val" x="732" y="240" text-anchor="middle" style="fill:{CIN_RED}">Sucesso direto nos editados: 0/5, 0/10, 0/13 (0%)</text>')

    b.append(f'<text class="axis" x="{bx0 + bw / 2:.1f}" y="{by0 + bh + 38}" text-anchor="middle">Nº de fatos escritos na Engram L7 (M)</text>')
    b.append(f'<text class="axis" transform="translate(540,{by0 + bh / 2:.1f}) rotate(-90)" text-anchor="middle" style="fill:{CIN_BLUE}">Fatos não-editados retidos (/24)</text>')
    b.append(f'<text class="axis" transform="translate(956,{by0 + bh / 2:.1f}) rotate(90)" text-anchor="middle" style="fill:{CIN_RED}">ΔBPB colateral (×10⁻³)</text>')

    out = OUT_DIR / "plato_scale.svg"
    out.write_text(_svg_wrap(W, H, b), encoding="utf-8")
    return out


def generate_all_svgs() -> List[Path]:
    return [
        make_fig8_probe_speed_svg(),
        make_fig9_pareto_sealed_svg(),
        make_fig10_ctx8k_svg(),
        make_fig11_plato_scale_svg(),
    ]


if __name__ == "__main__":
    outs = generate_all_svgs()
    print(f"Generated {len(outs)} pure-Python vector SVG figures in: {OUT_DIR}")
    for p in outs:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
