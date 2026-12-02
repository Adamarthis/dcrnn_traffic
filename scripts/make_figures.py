"""Схематичні рисунки для статті (дані не потрібні): python scripts/make_figures.py --out figs"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from src.graph import line_graph_adjacency

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="figs"); ap.add_argument("--lang", default="uk", choices=["uk", "en"]); a = ap.parse_args()
EN = {
 "а) Спрямований дорожній граф: вузли — перехрестя,\nребра — спрямовані сегменти": "(a) Directed road graph: nodes are junctions,\nedges are directed segments",
 "б) Похідний граф: вузол — спрямоване ребро,\nдуга e→e′, якщо кінець e збігається з початком e′": "(b) Derived graph: nodes are directed edges,\narc e→e′ if the head of e is the tail of e′",
 "5 хв": "5 min", "10 хв": "10 min", "15 хв": "15 min",
 "вхідне вікно: 12 кроків × 5 хв = 60 хв (лише відомі на момент t дані)": "input window: 12 steps × 5 min = 60 min (data known at time t only)",
 "момент прогнозу t": "forecast time t", "цілі: t+1, t+2, t+3": "targets: t+1, t+2, t+3",
 "Навчальна (70 %)": "Training (70%)", "Валід.\n(10 %)": "Val.\n(10%)", "Тестова (20 %)": "Test (20%)",
 "приклад, що перетинає межу розбиття,\nвідкидається": "a sample crossing a split boundary\nis discarded",
 "приклад повністю всередині розбиття": "a sample fully inside a split",
 "час (хронологічний порядок, без перемішування)": "time (chronological order, no shuffling)",
 "кодувальник (12 кроків; показано 3)": "encoder (12 steps; 3 shown)", "декодувальник (3 кроки)": "decoder (3 steps)", "стан H": "state H",
 "вхід кроку: попередній прогноз або (при scheduled sampling) факт": "step input: previous forecast or (scheduled sampling) ground truth",
}
from matplotlib.axes import Axes
TR = (lambda t: EN.get(t, t)) if a.lang == "en" else (lambda t: t)
_text, _title = Axes.text, Axes.set_title
Axes.text = lambda self, x, y, s, *aa, **k: _text(self, x, y, TR(s), *aa, **k)
Axes.set_title = lambda self, label, *aa, **k: _title(self, TR(label), *aa, **k)
os.makedirs(a.out, exist_ok=True)


def fig_line_graph():
    pos = {0: (0, 1), 1: (2, 1), 2: (4, 1), 3: (2, -0.6), 4: (4, -0.6)}
    edges = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 4)]
    A = line_graph_adjacency(edges)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    # ліворуч — дорожній граф
    for i, (u, v) in enumerate(edges):
        ax[0].add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                        color="#1f4e79", shrinkA=11, shrinkB=11))
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        dx, dy = (0.25, 0) if pos[u][0] == pos[v][0] else (0, 0.18)
        ax[0].text(mx + dx, my + dy, f"e{i+1}", color="#c00000", ha="center", va="center", fontsize=10, fontweight="bold")
    for k, (x, y) in pos.items():
        ax[0].scatter([x], [y], s=380, c="white", edgecolors="black", zorder=3)
        ax[0].text(x, y, str(k + 1), ha="center", va="center", zorder=4)
    ax[0].set_title("а) Спрямований дорожній граф: вузли — перехрестя,\nребра — спрямовані сегменти", fontsize=9)
    # праворуч — похідний граф (вузол = ребро)
    lpos = {0: (0, 0.9), 1: (1.8, 1.5), 2: (1.8, 0.3), 3: (3.6, 0.3), 4: (3.6, 1.5)}
    for x in range(len(edges)):
        for y in range(len(edges)):
            if A[x, y]:
                ax[1].add_patch(FancyArrowPatch(lpos[x], lpos[y], arrowstyle="-|>", mutation_scale=14, lw=1.5,
                                                color="#1f4e79", shrinkA=14, shrinkB=14))
    for k, (x, y) in lpos.items():
        ax[1].scatter([x], [y], s=520, c="#fde9d9", edgecolors="#c00000", zorder=3)
        ax[1].text(x, y, f"e{k+1}", ha="center", va="center", zorder=4, color="#c00000", fontweight="bold")
    ax[1].set_title("б) Похідний граф: вузол — спрямоване ребро,\nдуга e→e′, якщо кінець e збігається з початком e′", fontsize=9)
    for x_ in ax:
        x_.set_aspect("equal"); x_.axis("off"); x_.set_xlim(-0.8, 4.8); x_.set_ylim(-1.3, 2.1)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig1_line_graph.png"), dpi=220); plt.close(fig)


def fig_sample():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for i in range(12):
        ax.add_patch(Rectangle((i, 0), 0.92, 1, fc="#bdd7ee", ec="#1f4e79"))
        ax.text(i + 0.46, 0.5, f"t−{11-i}" if i < 11 else "t", ha="center", va="center", fontsize=8)
    for j, lab in enumerate(["5 хв", "10 хв", "15 хв"]):
        ax.add_patch(Rectangle((12.4 + j, 0), 0.92, 1, fc="#f8cbad", ec="#c00000"))
        ax.text(12.86 + j, 0.5, f"t+{j+1}", ha="center", va="center", fontsize=8)
        ax.text(12.86 + j, 1.25, lab, ha="center", fontsize=8, color="#c00000")
    ax.annotate("", xy=(0, -0.35), xytext=(12, -0.35), arrowprops=dict(arrowstyle="<->", lw=1.2))
    ax.text(6, -0.75, "вхідне вікно: 12 кроків × 5 хв = 60 хв (лише відомі на момент t дані)", ha="center", fontsize=9)
    ax.plot([12.2, 12.2], [-1.0, 1.6], color="k", ls="--", lw=1); ax.text(12.1, 1.8, "момент прогнозу t", ha="right", fontsize=9)
    ax.text(14.35, -0.75, "цілі: t+1, t+2, t+3", ha="center", fontsize=9)
    ax.set_xlim(-0.3, 16.2); ax.set_ylim(-1.1, 2.1); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig2_sample.png"), dpi=220); plt.close(fig)


def fig_split():
    fig, ax = plt.subplots(figsize=(10, 2.5))
    segs = [(0, 70, "Навчальна (70 %)", "#c6e0b4"), (70, 10, "Валід.\n(10 %)", "#ffe699"), (80, 20, "Тестова (20 %)", "#f4b183")]
    for x, w, lab, c in segs:
        ax.add_patch(Rectangle((x, 0), w, 1, fc=c, ec="black")); ax.text(x + w / 2, 0.5, lab, ha="center", va="center")
    for x in (70, 80):
        ax.plot([x, x], [-0.5, 1.0], color="k", lw=1.5)
    for x0, x1 in ((20, 35), (74.2, 79.2), (88, 97)):
        ax.add_patch(Rectangle((x0, -0.45), x1 - x0, 0.22, fc="#bdd7ee", ec="#1f4e79"))
    ax.text(28, -0.72, "приклад повністю всередині розбиття", ha="center", fontsize=8)
    ax.text(75, 1.3, "приклад, що перетинає межу розбиття,\nвідкидається", ha="center", fontsize=8, color="#c00000")
    ax.add_patch(Rectangle((66.5, -0.45), 7, 0.22, fc="white", ec="#c00000", ls="--")); ax.text(70, -0.34, "×", ha="center", va="center", color="#c00000", fontsize=10)
    ax.annotate("", xy=(100, -1.05), xytext=(0, -1.05), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(50, -1.35, "час (хронологічний порядок, без перемішування)", ha="center", fontsize=9)
    ax.set_xlim(-2, 102); ax.set_ylim(-1.6, 1.9); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig3_split.png"), dpi=220); plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="black")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
    for i in range(3):
        box(0.2 + i * 1.6, 0.2, 1.3, 0.9, "DCGRU 1", "#bdd7ee")
        box(0.2 + i * 1.6, 1.4, 1.3, 0.9, "DCGRU 2", "#9dc3e6")
    ax.text(2.5, 2.65, "кодувальник (12 кроків; показано 3)", ha="center", fontsize=9)
    for i, lab in enumerate(["X(t−2)", "X(t−1)", "X(t)"]):
        ax.text(0.85 + i * 1.6, -0.12, lab, ha="center", fontsize=8.5)
        if i < 2:
            for yy in (0.65, 1.85):
                ax.add_patch(FancyArrowPatch((1.52 + i * 1.6, yy), (1.78 + i * 1.6, yy), arrowstyle="-|>", mutation_scale=9, lw=1))
    for j in range(3):
        box(6.3 + j * 1.6, 0.2, 1.3, 0.9, "DCGRU 1", "#f8cbad")
        box(6.3 + j * 1.6, 1.4, 1.3, 0.9, "DCGRU 2", "#f4b183")
        ax.text(6.95 + j * 1.6, 2.6, f"ŷ(t+{j+1})", ha="center", fontsize=9, color="#c00000")
        ax.annotate("", xy=(6.95 + j * 1.6, 2.5), xytext=(6.95 + j * 1.6, 2.3), arrowprops=dict(arrowstyle="->"))
    ax.text(8.7, 2.95, "декодувальник (3 кроки)", ha="center", fontsize=9)
    ax.add_patch(FancyArrowPatch((4.9, 1.25), (6.2, 1.25), arrowstyle="-|>", mutation_scale=16, lw=2, color="#1f4e79"))
    ax.text(5.55, 1.45, "стан H", ha="center", fontsize=9)
    ax.text(8.7, -0.15, "вхід кроку: попередній прогноз або (при scheduled sampling) факт", ha="center", fontsize=8)
    ax.set_xlim(-0.2, 11.3); ax.set_ylim(-0.5, 3.2); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig4_architecture.png"), dpi=220); plt.close(fig)


for f in (fig_line_graph, fig_sample, fig_split, fig_arch):
    f()
print("готово:", sorted(os.listdir(a.out)))
