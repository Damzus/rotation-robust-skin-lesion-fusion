"""
Paper 3 (CMIG revision) — offline analysis of the Phase A outputs (no GPU needed).

Reads the files written by eval_paper3_phaseA.py and gradcam_rotation_consistency.py and reports:

  1. Reproduction check: standard-condition acc@0 / RRD_24 per seed vs Table I.
  2. Bootstrap CIs for the consistency-minus-baseline difference in acc@0 and RRD_24:
       - image bootstrap (seeds fixed, images resampled, paired across arms), and
       - hierarchical bootstrap (seeds resampled, then images).
  3. Corner-fill control: per-arm rotation profile under "standard" (mean fill), "disk" and,
     with --black-dir, "black" fill; non-cardinal minus cardinal gap; paired seed tests.
  4. Prediction stability (flip rate, correct-lost rate, JS divergence) under each fill.
  5. Grad-CAM rotation consistency per seed and arm, paired t-test, and a figure for seed 1.

Usage:
  python scripts/analyze_paper3_phaseA.py --eval-dir <phaseA>/eval --gradcam-dir <phaseA>/gradcam \
      --val-dir data/val --out-dir runs/phaseA_analysis
"""
import os
import json
import argparse

import numpy as np
from scipy import stats

SEEDS = [0, 1, 2, 3, 7, 42]
ARMS = {"baseline": "0.0", "consistency": "0.05"}
CARDINAL = {0, 90, 180, 270}


def tag(lam, seed):
    return f"cons_l{lam}_kl_continuous_stnon_s{seed}"


def load_eval(eval_dir):
    """{arm: [npz per seed]} with every file checked to share the same image order."""
    data, ref_paths = {}, None
    for arm, lam in ARMS.items():
        data[arm] = []
        for s in SEEDS:
            d = dict(np.load(os.path.join(eval_dir, f"{tag(lam, s)}.npz")))
            if ref_paths is None:
                ref_paths = d["paths"]
            assert (d["paths"] == ref_paths).all(), f"image order mismatch in {tag(lam, s)}"
            data[arm].append(d)
    return data


def correct_matrix(d, cond):
    """(angles, images) boolean correctness for one checkpoint under one condition."""
    ci = list(d["conditions"]).index(cond)
    return d["probs"][ci].astype(np.float32).argmax(-1) == d["labels"][None, :]


def acc_and_rrd(correct, weights=None):
    """correct: (..., angles, images). Accuracy per angle (optionally image-weighted) -> acc0, RRD."""
    if weights is None:
        acc = correct.mean(-1) * 100
    else:
        acc = (correct * weights).sum(-1) / weights.sum() * 100
    a0 = acc[..., 0]
    rrd = ((a0[..., None] - acc[..., 1:]) / a0[..., None] * 100).max(-1)
    return a0, rrd, acc


def bootstrap(corr_b, corr_c, n_boot, rng, hierarchical):
    """corr_*: (seeds, angles, images). Returns CI arrays for (d_acc0, d_rrd)."""
    n_seeds, _, n_img = corr_b.shape
    d_acc, d_rrd = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(np.float32)
        seeds = rng.integers(0, n_seeds, n_seeds) if hierarchical else np.arange(n_seeds)
        ab, rb, _ = acc_and_rrd(corr_b[seeds], w)
        ac, rc, _ = acc_and_rrd(corr_c[seeds], w)
        d_acc[b] = ac.mean() - ab.mean()
        d_rrd[b] = rc.mean() - rb.mean()
    return d_acc, d_rrd


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)],
            "p_le_0": float((x <= 0).mean()), "p_ge_0": float((x >= 0).mean())}


def paired(a, b):
    t = stats.ttest_rel(b, a)
    return {"baseline": [float(v) for v in a], "consistency": [float(v) for v in b],
            "baseline_mean": float(np.mean(a)), "consistency_mean": float(np.mean(b)),
            "p_paired_t": float(t.pvalue), "seeds_consistency_better": None}


def corner_section(sources, angles):
    """sources: [(cond, data)] -- each condition read from the eval set that contains it."""
    out = {}
    noncard = np.array([a not in CARDINAL for a in angles])
    for cond, data in sources:
        per_arm, metrics = {}, {}
        for arm in ARMS:
            accs, rrds = [], []
            for d in data[arm]:
                _, rrd, acc = acc_and_rrd(correct_matrix(d, cond))
                accs.append(acc)
                rrds.append(float(rrd))
            accs = np.array(accs)                          # (seeds, angles)
            gap = accs[:, noncard].mean(1) - accs[:, ~noncard].mean(1)
            per_arm[arm] = {
                "mean_acc_by_angle": {str(a): float(v) for a, v in zip(angles, accs.mean(0))},
                "worst_angle_of_mean_curve": int(angles[int(accs.mean(0).argmin())]),
                "noncardinal_minus_cardinal_pp": {"per_seed": gap.tolist(), "mean": float(gap.mean()),
                                                  "p_vs_0": float(stats.ttest_1samp(gap, 0).pvalue)},
            }
            metrics[arm] = {"rrd_24": rrds, "acc_0": accs[:, 0].tolist(),
                            "mean_acc": accs.mean(1).tolist(), "worst_acc": accs.min(1).tolist()}
        res = {}
        for m, lower_better in (("rrd_24", True), ("acc_0", False), ("mean_acc", False),
                                ("worst_acc", False)):
            b, c = metrics["baseline"][m], metrics["consistency"][m]
            r = paired(b, c)
            r["baseline_std"], r["consistency_std"] = float(np.std(b, ddof=1)), float(np.std(c, ddof=1))
            r["seeds_consistency_better"] = int(sum((y < x) if lower_better else (y > x)
                                                    for x, y in zip(b, c)))
            res[m] = r
        out[cond] = {"arms": per_arm, **res}
    return out


def _js(p, q, eps=1e-8):
    p, q = p + eps, q + eps
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def stability_section(sources):
    """Prediction stability under rotation: how often, and how much, the output changes.

    flip_rate      share of (image, rotated angle) pairs whose class differs from the 0-degree one
    correct_lost   share of images correct at 0 degrees that are wrong at theta (mean over theta)
    js_divergence  mean Jensen-Shannon divergence between p(theta) and p(0)
    Unlike RRD_24 these do not net out errors gained against errors lost, and they average over
    angles rather than taking a maximum.
    """
    out = {}
    for cond, data in sources:
        per = {arm: {"flip_rate": [], "correct_lost": [], "js_divergence": []} for arm in ARMS}
        for arm in ARMS:
            for d in data[arm]:
                ci = list(d["conditions"]).index(cond)
                p = d["probs"][ci].astype(np.float64)
                p /= p.sum(-1, keepdims=True)
                pred = p.argmax(-1)
                ok0 = pred[0] == d["labels"]
                per[arm]["flip_rate"].append(float((pred[1:] != pred[0]).mean() * 100))
                per[arm]["correct_lost"].append(
                    float(((pred[1:] != d["labels"]) & ok0[None]).sum(1).mean() / ok0.sum() * 100))
                per[arm]["js_divergence"].append(float(_js(p[1:], p[0][None]).mean()))
        res = {}
        for m in ("flip_rate", "correct_lost", "js_divergence"):
            b, c = per["baseline"][m], per["consistency"][m]
            r = paired(b, c)
            r["baseline_std"], r["consistency_std"] = float(np.std(b, ddof=1)), float(np.std(c, ddof=1))
            r["seeds_consistency_better"] = int(sum(y < x for x, y in zip(b, c)))
            res[m] = r
        out[cond] = res
    return out


def gradcam_section(gc_dir):
    vals = {arm: [] for arm in ARMS}
    by_angle = {arm: [] for arm in ARMS}
    for arm, lam in ARMS.items():
        for s in SEEDS:
            with open(os.path.join(gc_dir, f"{tag(lam, s)}.json")) as fh:
                j = json.load(fh)
            vals[arm].append(j["mean_corr_rotated"])
            by_angle[arm].append([j["mean_corr_by_angle"][str(a)] for a in j["angles"]])
    res = paired(vals["baseline"], vals["consistency"])
    res["seeds_consistency_better"] = int(sum(c > b for b, c in zip(vals["baseline"], vals["consistency"])))
    res["mean_corr_by_angle"] = {arm: np.mean(by_angle[arm], 0).tolist() for arm in ARMS}
    res["angles"] = j["angles"]
    return res


def gradcam_figure(gc_dir, val_dir, out_path, n_rows=4, seed=1):
    """Seed-1 aligned maps for both arms: images where the baseline's map moves most under
    rotation relative to the consistency model's (largest correlation gap), plus their inputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    b = np.load(os.path.join(gc_dir, f"{tag(ARMS['baseline'], seed)}.npz"))
    c = np.load(os.path.join(gc_dir, f"{tag(ARMS['consistency'], seed)}.npz"))
    assert (b["paths"] == c["paths"]).all()
    angles = list(b["angles"])
    show = [angles.index(a) for a in (0, 45, 90, 135, 180)]
    gap = np.nanmean(c["corr"][1:], 0) - np.nanmean(b["corr"][1:], 0)
    picks = np.argsort(-np.nan_to_num(gap, nan=-9))[:n_rows]

    fig, axes = plt.subplots(2 * n_rows, len(show) + 1, figsize=(1.7 * (len(show) + 1), 3.5 * n_rows))
    for r, i in enumerate(picks):
        img = Image.open(os.path.join(val_dir, str(b["paths"][i]))).convert("RGB").resize((112, 112))
        for k, (name, d) in enumerate((("baseline", b), ("consistency", c))):
            row = 2 * r + k
            axes[row, 0].imshow(img)
            axes[row, 0].set_ylabel(name, fontsize=8)
            for col, ai in enumerate(show, start=1):
                axes[row, col].imshow(img)
                axes[row, col].imshow(d["maps"][ai, i].astype(np.float32), cmap="jet", alpha=0.45,
                                      vmin=0, vmax=1)
                r_val = d["corr"][ai, i]
                axes[row, col].set_title(f"{angles[ai]}°  r={r_val:.2f}" if ai else "0° (ref)",
                                         fontsize=7)
            for ax in axes[row]:
                ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Grad-CAM (EfficientNet branch) rotated back to the upright frame, seed 1", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Analyse Paper 3 Phase A outputs")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--gradcam-dir", required=True)
    ap.add_argument("--black-dir", default=None, help="eval_black/ outputs (black corner fill)")
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = load_eval(args.eval_dir)
    angles = [int(a) for a in data["baseline"][0]["angles"]]
    report = {"n_images": int(len(data["baseline"][0]["labels"])), "angles": angles}

    corr = {arm: np.stack([correct_matrix(d, "standard") for d in data[arm]]) for arm in ARMS}
    repro = {}
    for arm in ARMS:
        a0, rrd, _ = acc_and_rrd(corr[arm])
        repro[arm] = {"acc0": a0.tolist(), "rrd_24": rrd.tolist(),
                      "acc0_mean": float(a0.mean()), "acc0_std": float(a0.std(ddof=1)),
                      "rrd_mean": float(rrd.mean()), "rrd_std": float(rrd.std(ddof=1))}
    a_b, r_b, _ = acc_and_rrd(corr["baseline"])
    a_c, r_c, _ = acc_and_rrd(corr["consistency"])
    repro["p_paired_t"] = {"acc0": float(stats.ttest_rel(a_c, a_b).pvalue),
                           "rrd_24": float(stats.ttest_rel(r_c, r_b).pvalue)}
    report["reproduction_standard"] = repro

    boot = {}
    for name, hier in (("image", False), ("hierarchical", True)):
        d_acc, d_rrd = bootstrap(corr["baseline"], corr["consistency"], args.n_boot, rng, hier)
        boot[name] = {"delta_acc0_pp": ci(d_acc), "delta_rrd24_pp": ci(d_rrd)}
    report["bootstrap"] = {"n_boot": args.n_boot, **boot}

    sources = [("standard", data), ("disk", data)]
    if args.black_dir:
        sources.append(("black", load_eval(args.black_dir)))
    report["corner_control"] = corner_section(sources, angles)
    report["prediction_stability"] = stability_section(sources)
    report["gradcam"] = gradcam_section(args.gradcam_dir)
    gradcam_figure(args.gradcam_dir, args.val_dir, os.path.join(args.out_dir, "fig_gradcam_rotation.png"))

    with open(os.path.join(args.out_dir, "phaseA_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
