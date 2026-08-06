"""Stratified split of a flat ImageFolder into train/val/test subfolders.

Used for the Paper 2 domain-adaptation experiment: the zero-shot external set
(isic2019_ext, a flat ImageFolder of class subdirs) is split per-class into
train/val/test so scripts/train.py (which expects <data-dir>/train and /val)
can fine-tune on it and a held-out test partition can be evaluated separately.

Usage:
  python scripts/split_imagefolder.py --src <flat ImageFolder> --out <root> \
      --ratios 0.7 0.15 0.15 --seed 1
"""
import os
import argparse
import shutil
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description="Stratified train/val/test split of a flat ImageFolder")
    ap.add_argument("--src", required=True, help="Flat ImageFolder root (class subdirs of images)")
    ap.add_argument("--out", required=True, help="Output root (will contain train/, val/, test/)")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    assert abs(sum(args.ratios) - 1.0) < 1e-6, f"ratios must sum to 1, got {args.ratios}"
    rng = random.Random(args.seed)
    splits = ("train", "val", "test")
    classes = sorted(d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d)))
    for sp in splits:
        for c in classes:
            os.makedirs(os.path.join(args.out, sp, c), exist_ok=True)

    totals = defaultdict(int)
    for c in classes:
        cdir = os.path.join(args.src, c)
        files = [f for f in os.listdir(cdir)
                 if os.path.isfile(os.path.join(cdir, f)) and not f.startswith(".")]
        rng.shuffle(files)
        n = len(files)
        n_tr = int(args.ratios[0] * n)
        n_va = int(args.ratios[1] * n)
        parts = {"train": files[:n_tr], "val": files[n_tr:n_tr + n_va], "test": files[n_tr + n_va:]}
        for sp in splits:
            for f in parts[sp]:
                shutil.copy2(os.path.join(cdir, f), os.path.join(args.out, sp, c, f))
            totals[sp] += len(parts[sp])
        print(f"{c:8s} n={n:6d} -> train {len(parts['train'])}, val {len(parts['val'])}, test {len(parts['test'])}")
    print(f"TOTAL train={totals['train']} val={totals['val']} test={totals['test']}")


if __name__ == "__main__":
    main()
