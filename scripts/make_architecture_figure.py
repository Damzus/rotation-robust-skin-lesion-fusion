"""Draw Fig. 1 (gated EfficientNet-B0 / ViT-B/16 fusion with a shared STN) as a vector PDF.

Every label follows models/skin_lesion_model.py: the STN's localisation network reads the
EfficientNet input and one affine grid warps both branch inputs (grid_sample, zero padding);
EfficientNet features are globally average-pooled, ViT tokens mean-pooled; both are projected
to 512 dimensions; a two-layer gate MLP (1024 -> 256 -> 1) gives a per-sample scalar g; the
classifier is 1024 -> 512 -> 7. Parameter counts exclude EfficientNet-B0's unused ImageNet
classifier and the ViT pooler (not instantiated).

  python scripts/make_architecture_figure.py --out ../submission_merged/latex_source/figures
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})

INK = "#1f2328"
EDGE = "#5b6470"
SHARED = "#eef0f3"
CNN = "#dbe9fb"     # light tint of the paper's blue  (#257de0)
VIT = "#fde5d8"     # light tint of the paper's orange (#f47230)
FUSE = "#e6f2e6"


def box(ax, x, y, w, h, title, sub=None, fill=SHARED, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                linewidth=0.7, edgecolor=EDGE, facecolor=fill))
    if isinstance(sub, (list, tuple)):     # title plus several sub-lines, spread over the box height
        step = h / (len(sub) + 1)
        ax.text(x, y + h / 2 - step * 0.75, title, ha="center", va="center", color=INK, fontsize=8)
        for i, s in enumerate(sub):
            ax.text(x, y + h / 2 - step * (1.75 + i), s, ha="center", va="center", color=INK, fontsize=7.2)
    elif sub:
        ax.text(x, y + 0.085, title, ha="center", va="center", color=INK, fontsize=8, fontweight="bold" if bold else "normal")
        ax.text(x, y - 0.105, sub, ha="center", va="center", color=INK, fontsize=7.2)
    else:
        ax.text(x, y, title, ha="center", va="center", color=INK, fontsize=8, fontweight="bold" if bold else "normal")


def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, linewidth=0.7, color=EDGE,
                                 shrinkA=0, shrinkB=0, **kw))


def line(ax, pts):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=EDGE, linewidth=0.7, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    W, H = 4.3, 6.1
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    cx, lx, rx = W / 2, 1.08, W - 1.08
    bw, sw, h = 3.6, 1.72, 0.42     # full-width box, branch box, box height

    y = [5.78, 5.08, 4.33, 3.68, 3.03, 2.29, 1.50, 0.92, 0.34]
    box(ax, cx, y[0], bw, 0.34, r"Dermoscopic image, $224\times224$")
    box(ax, cx, y[1], bw, 0.52, "Spatial transformer network (shared)",
        r"$\theta=\mathrm{loc}(x_e)\in\mathbb{R}^{2\times3}$;  $\tilde{x}=\mathrm{GridSample}(x,\mathrm{AffineGrid}(\theta))$ for both inputs")
    arrow(ax, (cx, y[0] - 0.17), (cx, y[1] + 0.26))

    box(ax, lx, y[2], sw, h + 0.06, "EfficientNet-B0 encoder", "ImageNet, 4.0M parameters", fill=CNN)
    box(ax, rx, y[2], sw, h + 0.06, "ViT-B/16 encoder", "ImageNet-21k, 85.8M parameters", fill=VIT)
    for x in (lx, rx):
        line(ax, [(cx, y[1] - 0.26), (cx, y[1] - 0.40), (x, y[1] - 0.40)])
        arrow(ax, (x, y[1] - 0.40), (x, y[2] + (h + 0.06) / 2))

    box(ax, lx, y[3], sw, h, "Global average pool", r"$f_e\in\mathbb{R}^{1280}$", fill=CNN)
    box(ax, rx, y[3], sw, h, "Mean over 197 tokens", r"$f_v\in\mathbb{R}^{768}$", fill=VIT)
    box(ax, lx, y[4], sw, h, "Linear projection", r"$z_e\in\mathbb{R}^{512}$", fill=CNN)
    box(ax, rx, y[4], sw, h, "Linear projection", r"$z_v\in\mathbb{R}^{512}$", fill=VIT)
    for x in (lx, rx):
        arrow(ax, (x, y[2] - (h + 0.06) / 2), (x, y[3] + h / 2))
        arrow(ax, (x, y[3] - h / 2), (x, y[4] + h / 2))

    gw, gh = 1.62, 0.62
    box(ax, cx, y[5], gw, gh, "Scalar gate",
        [r"$g=\sigma\left(\mathrm{MLP}_g([z_e\,\Vert\,z_v])\right)$", r"$\mathrm{MLP}_g$: $1024\!\rightarrow\!256\!\rightarrow\!1$"],
        fill=FUSE)
    box(ax, cx, y[6], bw, h, "Gated fusion", r"$z=[\,g\,z_e\;\Vert\;(1-g)\,z_v\,]\in\mathbb{R}^{1024}$", fill=FUSE)
    # z_e and z_v run down the sides: each feeds the gate from its side and continues into the fusion
    for x, xs in ((lx, cx - gw / 2), (rx, cx + gw / 2)):
        line(ax, [(x, y[4] - h / 2), (x, y[5])])
        arrow(ax, (x, y[5]), (xs, y[5]))
        arrow(ax, (x, y[5]), (x, y[6] + h / 2))
    arrow(ax, (cx, y[5] - gh / 2), (cx, y[6] + h / 2))
    ax.text(cx + 0.06, ((y[5] - gh / 2) + (y[6] + h / 2)) / 2, r"$g$", fontsize=8, color=INK, va="center")

    box(ax, cx, y[7], bw, h, "Classifier", r"$1024\!\rightarrow\!512\!\rightarrow\!7$, ReLU, dropout 0.3")
    box(ax, cx, y[8], bw, 0.34, "Seven class logits (softmax)", bold=False)
    arrow(ax, (cx, y[6] - h / 2), (cx, y[7] + h / 2))
    arrow(ax, (cx, y[7] - h / 2), (cx, y[8] + 0.17))

    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_architecture.{ext}"), dpi=300)
    print("wrote", os.path.join(a.out, "fig_architecture.pdf"))


if __name__ == "__main__":
    main()
