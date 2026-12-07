"""Graphical abstract for the merged leak-free paper (Elsevier: wide panel, readable at 13 x 5 cm).

Left: three audit findings as stat tiles. Right: per-angle test accuracy of the no-STN MixUp model under grey
test-time corners (standard protocol) and black corners (as in training), and of the same model trained with
randomised corner fill under grey corners. Numbers come from results_macros.tex and aws_results/, nothing
is typed in by hand.

Usage:  python scripts/make_graphical_abstract.py --results aws_results \
            --macros ../submission_merged/latex_source/results_macros.tex --out ../submission_merged/latex_source/figures
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from make_paper_figures import load_per_angle, runs_for  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
INK, INK2, GRID, TILE = "#1a1a1a", "#5c5c5c", "#e6e6e6", "#f3f3f3"


def macros(path):
    pat = re.compile(r"res@(.+?)\\endcsname\{(.*)\}\s*$")
    return {m.group(1): m.group(2) for line in open(path, encoding="utf-8") for m in [pat.search(line)] if m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="aws_results")
    ap.add_argument("--macros", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = macros(a.macros)
    data, angles = load_per_angle(a.results)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(13 / 2.54 * 1.6, 5 / 2.54 * 1.6))   # 13 x 5 cm aspect, scaled for legibility
    fig.text(0.012, 0.95, "Rotation robustness of dermoscopic classifiers: how much is the evaluation?",
             fontsize=11, weight="bold", color=INK, va="top")

    tiles = [
        (f"{R['lit.rot.split.lesion']} of {R['lit.rot.nft']}", "published rotation studies\nsplit HAM10000 by lesion"),
        (f"{R['leak.pct']}%", "of validation images share a\nlesion with training (image split)"),
        (f"{R['prob.cnn.auc.r2']} vs {R['prob.full.auc.r2']}", "melanoma AUC (exploratory): plain\nCNNs vs the CNN-transformer hybrid"),
    ]
    for i, (big, small) in enumerate(tiles):
        y0 = 0.62 - i * 0.27
        ax = fig.add_axes((0.012, y0, 0.27, 0.235))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=TILE, lw=0))
        ax.text(0.05, 0.70, big, fontsize=14, weight="bold", color=INK, va="center")
        ax.text(0.05, 0.30, small, fontsize=7.6, color=INK2, va="center", linespacing=1.15)

    ax = fig.add_axes((0.36, 0.20, 0.60, 0.59))
    series = [("nostnmix", "mean_nearest", BLUE, "-", "Grey test corners (standard protocol)"),
              ("nostnmix", "black_nearest", ORANGE, "--", "Black test corners (as in training)"),
              ("rfillmix", "mean_nearest", AQUA, ":", "Trained with random corner fill, grey test corners")]
    a_ = np.append(angles, 360.0)
    label_y = {}
    for prefix, proto, color, ls, label in series:
        runs = runs_for(data, prefix)
        acc = np.array([[data[r][proto][x] for x in angles] for r in runs]).mean(0)
        m = np.append(acc, acc[0])
        ax.plot(a_, m, color=color, ls=ls, lw=2.0)
        label_y[label] = (m, color, len(runs))
    ax.set_xlim(0, 360)
    ax.set_ylim(20, 102)
    ax.set_xticks(range(0, 361, 90))
    ax.set_xlabel("Rotation angle (degrees)")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # direct labels in text ink next to a short colour key (identity never by colour alone)
    for (label, (m, color, n)), (ty, key_ls) in zip(label_y.items(), [(30, "-"), (98, "--"), (91, ":")]):
        ax.plot([112, 126], [ty, ty], color=color, ls=key_ls, lw=2.0)
        ax.text(130, ty, label, fontsize=7.6, color=INK, va="center")
    ax.set_title(f"MixUp-trained model (no STN): an apparent {R['nostnmix.grey.rrd.r0']}% collapse at oblique "
                 f"angles\ncomes from the test-time corner fill; randomising the fill in training removes it",
                 fontsize=8.6, color=INK, loc="left")
    fig.text(0.012, 0.025, "Leak-free, multi-seed re-evaluation at 24 angles under five rotation protocols",
             fontsize=7.2, color=INK2)
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"graphical_abstract.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote graphical_abstract to", a.out)


if __name__ == "__main__":
    main()
