"""Figures for the merged leak-free paper, built only from the fetched cloud results in aws_results/.

  fig_protocol_curves.pdf  per-angle test accuracy under the standard (mean-grey corner) protocol vs the
                           training-matched black-corner protocol, for four configurations
  fig_remedy_curves.pdf    the same two protocols for the full model and the no-STN MixUp model, trained
                           with black corner fill (as reported) and with randomised corner fill (remedy)

Both: mean over seeds with a shaded min-max band. Per-angle accuracies are read from every evaluation's
metrics.json (aws_results/*/metrics.json with a "protocols" block), so all seeds of an arm are used.

Usage:  python scripts/make_paper_figures.py --results aws_results --out ../submission_merged/latex_source/figures
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (dataviz reference palette)
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
PROTOS = [("mean_nearest", "Grey corners (standard protocol)", BLUE, "-"),
          ("black_nearest", "Black corners (as in training)", ORANGE, "--")]


def load_per_angle(results):
    """run -> protocol -> {angle: acc}, merged over every evaluation job."""
    out, angles = {}, None
    for f in sorted(glob.glob(os.path.join(results, "*", "metrics.json"))):
        d = json.load(open(f))
        if not isinstance(d.get("runs"), dict) and isinstance(d.get("protocols"), dict) \
                and isinstance(d["protocols"].get("runs"), dict):
            d = d["protocols"]   # merged eval jobs (stn_eval*, mix_eval*) nest the protocol block
        if not isinstance(d.get("runs"), dict):
            continue
        for run, r in d["runs"].items():
            if not isinstance(r, dict) or "protocols" not in r:
                continue
            angles = np.array(d["angles"], float)
            for p, v in r["protocols"].items():
                if "per_angle" in v:
                    out.setdefault(run, {})[p] = {float(a): x["acc"] for a, x in v["per_angle"].items()}
    return out, angles


def runs_for(data, prefix):
    names = ["full_s1_tf4"] + [f"full_s{s}" for s in range(2, 6)] if prefix == "full" else \
        [f"{prefix}_s{s}" for s in range(1, 6)]
    return [n for n in names if n in data]


def panel_grid(data, angles, groups, fname, out, ylim, protos=PROTOS):
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for ax, (prefix, title) in zip(axes.flat, groups):
        runs = runs_for(data, prefix)
        for key, label, color, ls in protos:
            acc = np.array([[data[r][key][a] for a in angles] for r in runs])
            a_ = np.append(angles, 360.0)
            m = np.append(acc.mean(0), acc.mean(0)[0])
            lo, hi = np.append(acc.min(0), acc.min(0)[0]), np.append(acc.max(0), acc.max(0)[0])
            ax.fill_between(a_, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(a_, m, color=color, ls=ls, lw=1.6, marker="o", ms=2.6, label=label)
        ax.set_title(f"{title} (n={len(runs)})", fontsize=8.5, color=INK, loc="left")
        ax.set_ylim(*ylim)
        ax.set_xticks(range(0, 361, 45))
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Rotation angle (degrees)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{fname}.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="aws_results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, angles = load_per_angle(a.results)
    panel_grid(data, angles, [("full", "Fusion + STN"), ("vit", "ViT-only"),
                              ("stnmix", "STN + MixUp"), ("nostnmix", "No STN + MixUp")],
               "fig_protocol_curves", a.out, (20, 90))
    panel_grid(data, angles, [("full", "Fusion + STN, black fill in training"),
                              ("rfill", "Fusion + STN, random fill in training"),
                              ("nostnmix", "No STN + MixUp, black fill in training"),
                              ("rfillmix", "No STN + MixUp, random fill in training")],
               "fig_remedy_curves", a.out, (20, 90),
               protos=[(k, ("Black corners" if k == "black_nearest" else lab), c, ls) for k, lab, c, ls in PROTOS])
    print("wrote figures to", a.out)


if __name__ == "__main__":
    main()
