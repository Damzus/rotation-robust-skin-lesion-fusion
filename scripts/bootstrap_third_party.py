"""Lesion-clustered paired bootstrap of RRD_max differences between protocols, within each third-party model.

Reads aws_results/ext_eval/out/protocol_preds_<model>.npz (written by eval_third_party.py). The test images are
ordered as in eval_third_party.py (sorted class directories, sorted file stems within each), which is rebuilt
from the lesion split CSV so that every image can be mapped to its lesion. Lesions, not images, are resampled,
because images of one lesion are not independent. make_results.py imports lesion_draws() and paired_rrd_diff().

Usage:  python scripts/bootstrap_third_party.py [--n-boot 5000] [--out aws_results/ext_eval/bootstrap.json]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MODELS = ["ext_effb0", "ext_vitb", "ext_vitl", "ext_convnextv2l"]
REF = "black_nearest"


def rrd_max(correct):            # correct: [n_angles, n_images] bool; angle 0 first
    acc = correct.mean(1)
    return float(((acc[0] - acc[1:]) / acc[0] * 100).max())


def lesion_draws(split_csv, n_boot, seed=0):
    """Return (labels in evaluation order, list of n_boot index arrays resampling whole lesions)."""
    df = pd.read_csv(split_csv)
    test = df[df.split == "test"].sort_values(["dx", "image_id"]).reset_index(drop=True)
    classes = sorted(test.dx.unique())
    _, lesion_idx = np.unique(test.lesion_id.values, return_inverse=True)
    members = [np.flatnonzero(lesion_idx == k) for k in range(lesion_idx.max() + 1)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
             for _ in range(n_boot)]
    return np.array([classes.index(c) for c in test.dx]), draws, len(members)


def paired_rrd_diff(preds_a, preds_b, labels, draws):
    """RRD_max(a) - RRD_max(b): point estimate, 95% percentile CI, two-sided bootstrap p."""
    ca, cb = preds_a == labels[None, :], preds_b == labels[None, :]
    diffs = np.array([rrd_max(ca[:, i]) - rrd_max(cb[:, i]) for i in draws])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"a": rrd_max(ca), "b": rrd_max(cb), "diff": rrd_max(ca) - rrd_max(cb),
            "ci95": [float(lo), float(hi)], "p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="aws_results/ext_eval")
    ap.add_argument("--split", default="splits/ham_lesion_split_s0.csv")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    labels, draws, n_les = lesion_draws(a.split, a.n_boot, a.seed)
    report = {"n_boot": a.n_boot, "n_lesions": n_les, "reference": REF, "models": {}}
    for m in MODELS:
        d = np.load(os.path.join(a.root, "out", f"protocol_preds_{m}.npz"))
        assert np.array_equal(d["labels"], labels), "image order mismatch"
        res = {p: paired_rrd_diff(d[p], d[REF], labels, draws)
               for p in d.files if p not in ("labels", "angles", REF)}
        report["models"][m] = res
        print(f"\n{m}  ({REF} RRDmax {next(iter(res.values()))['b']:.2f})")
        for p, r in res.items():
            print(f"  {p:16s} {r['a']:6.2f}  diff {r['diff']:+6.2f}  95% CI [{r['ci95'][0]:+6.2f}, "
                  f"{r['ci95'][1]:+6.2f}]  p={r['p']:.4f}")
    out = a.out or os.path.join(a.root, "bootstrap.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
