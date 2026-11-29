#!/usr/bin/env python3
"""Generate all 7 IEEE vector PDF figures for `paper/cinlm_ieee_preliminary.tex`.

Uses ONLY real, logged experimental data from the CinLM-1B-A200M runs (including
all 201 SFT log points from step 1 to step 2,000, zero missing/interpolated steps,
and fixed unclipped labels in Figure 5).

Usage:
    python paper/generate_figures.py
Outputs:
    paper/figs/{arquitetura,sft_loss,bpb,rsi,recall,ablacao,plato}.pdf
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CIN_BLUE = "#2F5D9E"
CIN_TEAL = "#2B7A78"
CIN_ORANGE = "#D9822B"
CIN_GREEN = "#3C8D5A"
CIN_GRAY = "#8A8F98"
CIN_LIGHT = "#E6EBF2"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
    }
)

# Exact 201 logged SFT points (step, sft_loss, lr_1e5) from step 1 to step 2000
SFT_LOG: List[Tuple[int, float, float]] = [
    (1, 3.02791, 0.03), (10, 2.99829, 0.30), (20, 2.68305, 0.60), (30, 2.75562, 0.90),
    (40, 2.81727, 1.20), (50, 2.58900, 1.50), (60, 2.55646, 1.80), (70, 2.48203, 2.10),
    (80, 2.44383, 2.40), (90, 2.33163, 2.70), (100, 2.45289, 3.00), (110, 2.35391, 3.00),
    (120, 2.48825, 3.00), (130, 2.44789, 3.00), (140, 2.25549, 3.00), (150, 2.39086, 3.00),
    (160, 2.38874, 2.99), (170, 2.36909, 2.99), (180, 2.33940, 2.99), (190, 2.40942, 2.99),
    (200, 2.38765, 2.98), (210, 2.27955, 2.98), (220, 2.14362, 2.97), (230, 2.21648, 2.97),
    (240, 2.18039, 2.97), (250, 2.30308, 2.96), (260, 2.16151, 2.96), (270, 2.23164, 2.95),
    (280, 2.24292, 2.94), (290, 2.12608, 2.94), (300, 2.33442, 2.93), (310, 2.07924, 2.92),
    (320, 2.23686, 2.92), (330, 2.15598, 2.91), (340, 2.37541, 2.90), (350, 2.15649, 2.89),
    (360, 1.85650, 2.88), (370, 1.93846, 2.87), (380, 1.87930, 2.86), (390, 2.14659, 2.85),
    (400, 2.05536, 2.84), (410, 2.07645, 2.83), (420, 2.06749, 2.82), (430, 2.04061, 2.81),
    (440, 1.97647, 2.80), (450, 2.14736, 2.79), (460, 1.99448, 2.78), (470, 2.08614, 2.77),
    (480, 1.78823, 2.75), (490, 1.86262, 2.74), (500, 1.96959, 2.73), (510, 2.09341, 2.71),
    (520, 1.83883, 2.70), (530, 1.76033, 2.69), (540, 2.01491, 2.67), (550, 1.89765, 2.66),
    (560, 1.74144, 2.64), (570, 1.72055, 2.63), (580, 1.66512, 2.61), (590, 1.62581, 2.60),
    (600, 1.63690, 2.58), (610, 1.71636, 2.57), (620, 1.83490, 2.55), (630, 1.79185, 2.53),
    (640, 1.94026, 2.52), (650, 1.77168, 2.50), (660, 1.74970, 2.48), (670, 1.69885, 2.47),
    (680, 1.62431, 2.45), (690, 1.82163, 2.43), (700, 1.90277, 2.41), (710, 1.71899, 2.39),
    (720, 1.58173, 2.38), (730, 1.66802, 2.36), (740, 1.69724, 2.34), (750, 1.73175, 2.32),
    (760, 1.86636, 2.30), (770, 1.58428, 2.28), (780, 1.78713, 2.26), (790, 1.66049, 2.24),
    (800, 1.72097, 2.22), (810, 1.58998, 2.20), (820, 1.55547, 2.18), (830, 1.85520, 2.16),
    (840, 1.72637, 2.14), (850, 1.68912, 2.12), (860, 1.68170, 2.10), (870, 1.53775, 2.08),
    (880, 1.70735, 2.06), (890, 1.62011, 2.04), (900, 1.80966, 2.02), (910, 1.79518, 2.00),
    (920, 1.63376, 1.98), (930, 1.61541, 1.96), (940, 1.60491, 1.94), (950, 1.54016, 1.92),
    (960, 1.58904, 1.89), (970, 1.73687, 1.87), (980, 1.72293, 1.85), (990, 1.56214, 1.83),
    (1000, 1.73838, 1.81), (1010, 1.69379, 1.79), (1020, 1.57396, 1.77), (1030, 1.62035, 1.75),
    (1040, 1.54519, 1.72), (1050, 1.78254, 1.70), (1060, 2.08116, 1.68), (1070, 2.23988, 1.66),
    (1080, 2.12485, 1.64), (1090, 2.06632, 1.62), (1100, 2.13559, 1.59), (1110, 2.23236, 1.57),
    (1120, 1.88501, 1.55), (1130, 2.09554, 1.53), (1140, 2.31426, 1.51), (1150, 1.94802, 1.49),
    (1160, 1.87351, 1.47), (1170, 2.15279, 1.45), (1180, 2.23618, 1.42), (1190, 1.98008, 1.40),
    (1200, 2.19777, 1.38), (1210, 2.03982, 1.36), (1220, 2.14919, 1.34), (1230, 2.16209, 1.32),
    (1240, 2.09048, 1.30), (1250, 1.98654, 1.28), (1260, 2.16636, 1.26), (1270, 2.20185, 1.24),
    (1280, 2.28730, 1.22), (1290, 2.12079, 1.20), (1300, 2.12774, 1.18), (1310, 2.00798, 1.16),
    (1320, 2.06735, 1.14), (1330, 2.23697, 1.12), (1340, 2.00447, 1.10), (1350, 1.99833, 1.08),
    (1360, 1.95658, 1.06), (1370, 2.08917, 1.05), (1380, 1.99629, 1.03), (1390, 2.10148, 1.01),
    (1400, 2.16372, 0.99), (1410, 2.13270, 0.97), (1420, 2.05437, 0.96), (1430, 2.15019, 0.94),
    (1440, 2.02762, 0.92), (1450, 1.84207, 0.90), (1460, 2.10102, 0.89), (1470, 2.11627, 0.87),
    (1480, 2.06808, 0.85), (1490, 2.22589, 0.84), (1500, 1.87157, 0.82), (1510, 2.04313, 0.81),
    (1520, 1.99574, 0.79), (1530, 2.30796, 0.77), (1540, 2.01922, 0.76), (1550, 2.02455, 0.75),
    (1560, 1.90666, 0.73), (1570, 2.03333, 0.72), (1580, 2.01001, 0.70), (1590, 2.09891, 0.69),
    (1600, 2.16576, 0.68), (1610, 1.96701, 0.66), (1620, 1.87576, 0.65), (1630, 1.96827, 0.64),
    (1640, 1.84391, 0.62), (1650, 1.76158, 0.61), (1660, 1.76489, 0.60), (1670, 1.78690, 0.59),
    (1680, 1.86390, 0.58), (1690, 1.97730, 0.57), (1700, 1.96937, 0.56), (1710, 1.69351, 0.55),
    (1720, 1.68915, 0.54), (1730, 1.76602, 0.53), (1740, 1.86206, 0.52), (1750, 1.86108, 0.51),
    (1760, 1.64640, 0.50), (1770, 1.94379, 0.49), (1780, 1.70090, 0.49), (1790, 1.74612, 0.48),
    (1800, 1.72187, 0.47), (1810, 2.62268, 0.46), (1820, 2.27900, 0.46), (1830, 2.03202, 0.45),
    (1840, 2.08899, 0.45), (1850, 2.06247, 0.44), (1860, 2.02768, 0.44), (1870, 2.06083, 0.43),
    (1880, 2.09453, 0.43), (1890, 2.24884, 0.42), (1900, 2.09423, 0.42), (1910, 2.20675, 0.41),
    (1920, 2.08125, 0.41), (1930, 2.01006, 0.41), (1940, 2.26074, 0.41), (1950, 2.23476, 0.40),
    (1960, 2.17544, 0.40), (1970, 2.13293, 0.40), (1980, 2.13849, 0.40), (1990, 2.08583, 0.40),
    (2000, 1.99855, 0.40),
]


def make_fig1_arquitetura() -> None:
    fig, ax = plt.subplots(figsize=(3.55, 2.85))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    ax.text(0.1, 7.85, "A | Organização das 20 camadas", fontsize=8.5, fontweight="bold")
    for l in range(20):
        x = 0.25 + l * 0.47
        is_global = (l % 4 == 3)
        color = CIN_BLUE if is_global else "#DDE3EC"
        ax.add_patch(patches.Rectangle((x, 6.75), 0.36, 0.65, facecolor=color, edgecolor="#4A5568", lw=0.6))
        if l in (1, 7):
            ax.add_patch(patches.Circle((x + 0.18, 7.55), 0.13, facecolor=CIN_ORANGE, edgecolor="none"))
        if l in (0, 3, 7, 11, 15, 19):
            ax.text(x + 0.18, 6.48, str(l), ha="center", va="top", fontsize=7)

    # Legend row
    ax.add_patch(patches.Rectangle((0.25, 5.85), 0.32, 0.25, facecolor="#DDE3EC", edgecolor="#4A5568", lw=0.6))
    ax.text(0.68, 5.97, "SWA: 256", va="center", fontsize=7.5)
    ax.add_patch(patches.Rectangle((3.1, 5.85), 0.32, 0.25, facecolor=CIN_BLUE, edgecolor="#4A5568", lw=0.6))
    ax.text(3.53, 5.97, "Global", va="center", fontsize=7.5)
    ax.add_patch(patches.Rectangle((5.7, 5.85), 0.32, 0.25, facecolor=CIN_ORANGE, edgecolor="none"))
    ax.text(6.13, 5.97, "Engram (L1, L7)", va="center", fontsize=7.5)

    ax.text(0.1, 5.25, "B | Percurso do token em um bloco", fontsize=8.5, fontweight="bold")
    boxes = [
        (4.15, "Engram* • consulta de memória", CIN_ORANGE),
        (2.85, "Atenção • contexto local ou global", CIN_BLUE),
        (1.55, "MoE • 1 fixo + 2 de 16 roteados", CIN_TEAL),
    ]
    for y, label, col in boxes:
        ax.add_patch(patches.FancyBboxPatch((1.0, y), 6.8, 0.78, boxstyle="round,pad=0.06,rounding_size=0.12",
                                            facecolor="white", edgecolor=col, lw=1.2))
        ax.text(4.4, y + 0.39, label, ha="center", va="center", fontsize=8)
        ax.text(8.2, y + 0.39, "+", ha="center", va="center", fontsize=11, fontweight="bold", color=col)
        ax.annotate("", xy=(4.4, y - 0.05), xytext=(4.4, y - 0.45),
                    arrowprops=dict(arrowstyle="<-", color="#333333", lw=1.0))

    ax.text(4.4, 0.72, "Fluxo residual atualizado", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.25, 0.15, "* Apenas camadas 1 e 7 (índices iniciados em zero).", fontsize=7, color="#555555")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "arquitetura.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_sft_loss() -> None:
    steps = np.array([r[0] for r in SFT_LOG])
    losses = np.array([r[1] for r in SFT_LOG])
    lrs = np.array([r[2] for r in SFT_LOG])
    kernel = np.ones(9) / 9.0
    ma = np.convolve(losses, kernel, mode="valid")
    ma_steps = steps[4:-4]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.55, 2.75), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(steps, losses, color="#B0BEC5", lw=0.85, label="Registro (201 pts)")
    ax1.plot(ma_steps, ma, color=CIN_BLUE, lw=1.6, label="Média móvel (9)")
    ax1.axvline(1060, color=CIN_ORANGE, ls="--", lw=0.9)
    ax1.text(1085, 1.48, "passo 1.060", fontsize=7, color=CIN_ORANGE)
    ax1.scatter([870, 2000], [1.53775, 1.99855], color=[CIN_GREEN, CIN_ORANGE], s=18, zorder=5)
    ax1.annotate("mín. 1,54 (870)", xy=(870, 1.538), xytext=(470, 1.45), fontsize=6.8, color=CIN_GREEN)
    ax1.annotate("final 2,00", xy=(2000, 1.999), xytext=(1640, 2.72), fontsize=6.8, color=CIN_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=CIN_ORANGE, lw=0.7))
    ax1.set_ylabel("Loss SFT")
    ax1.set_ylim(1.38, 3.15)
    ax1.legend(frameon=False, fontsize=7, loc="upper right")
    ax1.grid(axis="y", ls=":", alpha=0.45)

    ax2.plot(steps, lrs, color=CIN_TEAL, lw=1.4)
    ax2.fill_between(steps, 0, lrs, color=CIN_TEAL, alpha=0.14)
    ax2.set_ylabel(r"LR ($10^{-5}$)")
    ax2.set_xlabel("Passo de otimização")
    ax2.set_ylim(0, 3.35)
    ax2.set_xlim(0, 2050)
    ax2.grid(axis="y", ls=":", alpha=0.45)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "sft_loss.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_bpb() -> None:
    models = [
        ("Tucano 1.1B", 0.6722, False),
        ("Tucano 160M", 0.8113, False),
        ("CinLM 1B Base", 0.8380, True),
        ("CinLM 1B SFT", 0.8819, True),
        ("Qwen3 0.6B", 0.8961, False),
        ("CinLM 1B RSI", 0.9029, True),
        ("Qwen2.5 0.5B", 0.9258, False),
        ("CinLM 260M", 0.9650, True),
        ("SmolLM2 360M", 1.2116, False),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(models))[::-1]
    vals = [m[1] for m in models]
    cols = [CIN_BLUE if m[2] else (CIN_TEAL if "Tucano" in m[0] else CIN_GRAY) for m in models]
    ax1.barh(y, vals, color=cols, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels([m[0] for m in models], fontsize=7.8)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.018, yi, f"{v:.4f}".replace(".", ","), va="center", fontsize=7.2)
    ax1.set_xlim(0, 1.45)
    ax1.set_xlabel("Bits por byte (menor é melhor)")
    ax1.set_title("A | Comparação no mesmo corpus", loc="left", fontsize=8.5, fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.45)

    pts = [
        ("CinLM 260M", 1.229e9, 0.9650, CIN_BLUE, "o", (8, 4)),
        ("CinLM 1B", 2.0e9, 0.8380, CIN_BLUE, "o", (8, -10)),
        ("Tucano 160M", 169e9, 0.8113, CIN_TEAL, "s", (-46, 6)),
        ("Tucano 1.1B", 250e9, 0.6722, CIN_TEAL, "s", (6, -9)),
        ("SmolLM2 360M", 4e12, 1.2116, CIN_GRAY, "^", (-62, 5)),
        ("Qwen2.5 0.5B", 18e12, 0.9258, CIN_GRAY, "^", (-54, 7)),
        ("Qwen3 0.6B", 36e12, 0.8961, CIN_GRAY, "^", (-62, -13)),
    ]
    for name, tok, bpb, col, mk, ofs in pts:
        ax2.scatter([tok], [bpb], color=col, marker=mk, s=42, zorder=4)
        ax2.annotate(name, (tok, bpb), xytext=ofs, textcoords="offset points", fontsize=7.2)
    ax2.set_xscale("log")
    ax2.set_xlim(7e8, 8e13)
    ax2.set_ylim(0.60, 1.28)
    ax2.set_xticks([1e9, 1e10, 1e11, 1e12, 1e13])
    ax2.set_xticklabels(["1B", "10B", "100B", "1T", "10T"])
    ax2.set_xlabel("Tokens de pré-treino (escala log)")
    ax2.set_ylabel("BPB")
    ax2.set_title("B | Volume de pré-treinamento", loc="left", fontsize=8.5, fontweight="bold")
    ax2.grid(True, which="major", ls=":", alpha=0.45)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "bpb.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_rsi() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.55, 3.0), sharex=True)
    x_a = [0, 1, 2, 3]
    tot_a = [7.5, 60.0, 55.0, 70.0]
    json_a = [0.0, 90.0, 0.0, 100.0]

    x_b = [0, 1, 2]
    tot_b = [7.5, 45.0, 65.0]
    json_b = [0.0, 80.0, 80.0]

    ax1.axhline(47.5, color=CIN_GRAY, ls=":", lw=1.0)
    ax1.text(2.35, 41.5, "Qwen: 47,5", fontsize=7, color="#555555")
    ax1.plot(x_a, tot_a, "-o", color=CIN_ORANGE, lw=1.6, ms=4.5, label="A: sem replay")
    ax1.plot(x_b, tot_b, "-s", color=CIN_BLUE, lw=1.6, ms=4.5, label="B: com replay")
    ax1.scatter([1], [72.5], marker="D", facecolor="white", edgecolor=CIN_ORANGE, lw=1.4, s=36, zorder=5)
    ax1.annotate("72,5: calc. + outra semente", xy=(1, 72.5), xytext=(0.15, 87), fontsize=6.8,
                 arrowprops=dict(arrowstyle="->", color=CIN_ORANGE, lw=0.7))
    ax1.text(2.06, 68, "65", fontsize=7.2, color=CIN_BLUE, fontweight="bold")
    ax1.text(2.96, 75, "70", fontsize=7.2, color=CIN_ORANGE, fontweight="bold")
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_title("A | Total (40 tarefas)", loc="left", fontsize=8.2, fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.45)

    ax2.plot(x_a, json_a, "-o", color=CIN_ORANGE, lw=1.6, ms=4.5, label="A: sem replay")
    ax2.plot(x_b, json_b, "-s", color=CIN_BLUE, lw=1.6, ms=4.5, label="B: com replay")
    ax2.annotate("queda a zero", xy=(2, 0), xytext=(2.05, 30), fontsize=7, color=CIN_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=CIN_ORANGE, lw=0.7))
    ax2.set_ylim(-5, 108)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["SFT (R0)", "R1", "R2", "R3"])
    ax2.set_xlabel("Rodada de pós-treino")
    ax2.set_ylabel("Pass@1 (%)")
    ax2.set_title("B | Extração JSON (10 tarefas)", loc="left", fontsize=8.2, fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(frameon=False, fontsize=7.3, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.45))

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "rsi.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5_recall() -> None:
    dists = ["128", "384", "768", "1.280"]
    accs = [75.0, 100.0, 75.0, 100.0]
    margins = ["+1,04", "+2,12", "+1,86", "+1,27"]
    x = np.arange(len(dists))

    fig, ax = plt.subplots(figsize=(3.55, 2.25))
    ax.axvspan(-0.5, 0.5, color="#E5E9F0", zorder=0)
    ax.text(0.0, 114, "SWA 256", ha="center", va="center", fontsize=7, color="#4A5568")

    ax.bar(x, accs, width=0.52, color=CIN_BLUE, zorder=3)
    for xi, acc, m in zip(x, accs, margins):
        # Place percentage AND logit margin cleanly ABOVE bar so no text ever clips
        ax.text(xi, acc + 3.0, f"{int(acc)}%\n({m})", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1A202C")

    ax.set_xticks(x)
    ax.set_xticklabels(dists)
    ax.set_xlabel("Distância chave–consulta (tokens)")
    ax.set_ylabel("Acerto (%)")
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=1)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "recall.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_ablacao() -> None:
    labels = ["Sem atenção global", "Sem Engram", "Modelo intacto"]
    probs = [21.0, 22.7, 30.6]
    cols = [CIN_GRAY, CIN_ORANGE, CIN_BLUE]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(3.55, 1.75))
    ax.barh(y, probs, color=cols, height=0.55)
    for yi, p in zip(y, probs):
        ax.text(p + 0.7, yi, f"{p:.1f}%".replace(".", ","), va="center", fontsize=7.8, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 38)
    ax.set_xlabel('Probabilidade do token " Brasília" (%)')
    ax.grid(axis="x", ls=":", alpha=0.45)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "ablacao.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig7_plato() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.55, 3.05), gridspec_kw={"height_ratios": [1.0, 1.55]})
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 3.0)
    ax1.axis("off")
    ax1.text(0.0, 2.65, "A | Traduzir representações", fontsize=8.3, fontweight="bold")
    for x, txt, col in [
        (0.1, "Qwen L12\n1.536 dim.", CIN_GRAY),
        (3.55, "PCA + rotação\n64 dim.", CIN_ORANGE),
        (7.0, "CinLM L5\n768 dim.", CIN_BLUE),
    ]:
        ax1.add_patch(patches.FancyBboxPatch((x, 1.15), 2.8, 1.05, boxstyle="round,pad=0.06,rounding_size=0.15",
                                             facecolor="white", edgecolor=col, lw=1.2))
        ax1.text(x + 1.4, 1.67, txt, ha="center", va="center", fontsize=7.5)
    ax1.annotate("", xy=(3.48, 1.67), xytext=(2.95, 1.67), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax1.annotate("", xy=(6.93, 1.67), xytext=(6.40, 1.67), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax1.text(5.0, 0.55, "90 pares de calibração • 30 fatos de teste\nSem atualizar os pesos na etapa de transplante.",
             ha="center", va="center", fontsize=7, color="#444444")

    conds = ["Escrita Engram*", "Fatos trocados", "Rotação aleatória", "Transplante", "Receptor", "Doador"]
    hits = [11, 3, 1, 13, 10, 13]
    cols = [CIN_TEAL, "#CBD5E0", "#CBD5E0", CIN_BLUE, "#90A4AE", CIN_GRAY]
    y = np.arange(len(conds))
    ax2.barh(y, hits, color=cols, height=0.6)
    for yi, h in zip(y, hits):
        ax2.text(h + 0.35, yi, f"{h}/30", va="center", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(conds, fontsize=7.6)
    ax2.set_xlim(0, 16.5)
    ax2.set_xlabel("Acertos de 30 fatos")
    ax2.set_title("B | Resultado e controles", loc="left", fontsize=8.3, fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.45)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "plato.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_arquitetura()
    make_fig2_sft_loss()
    make_fig3_bpb()
    make_fig4_rsi()
    make_fig5_recall()
    make_fig6_ablacao()
    make_fig7_plato()
    print(f"Generated 7 IEEE vector PDF figures in: {OUT_DIR}")


if __name__ == "__main__":
    main()
