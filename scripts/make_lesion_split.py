"""Lesion-level (grouped) train/val/test split of HAM10000.

HAM10000 holds 10,015 images of 7,470 lesions, so several images can show the same
lesion. Splitting by image lets photos of one lesion land in both training and
evaluation (39.5% of the old 80/20 val set had a lesion also present in train).
This script assigns whole lesions to one split, stratified by diagnosis.

Steps:
  1. StratifiedGroupKFold(5) on lesion_id -> one fold (~20%) becomes test.
  2. StratifiedGroupKFold(8) on the remainder -> one fold (~10% of all) becomes val.
  3. Everything else is train (~70%).

Outputs a CSV (image_id, lesion_id, dx, split). With --materialize, also builds
<out>/{train,val,test}/<dx>/<image>.jpg as symlinks (or copies with --copy) to the
source images, which is the ImageFolder layout train.py expects.

Usage:
  python scripts/make_lesion_split.py --metadata HAM10000_metadata.csv \
      --image-dirs data/train data/val --csv splits/ham_lesion_split_s0.csv \
      [--materialize data_lesion --copy] [--split-seed 0]
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def index_images(image_dirs):
    """Map image_id -> path for every image file found under the given dirs (recursive)."""
    found = {}
    for root_dir in image_dirs:
        for root, _, files in os.walk(root_dir):
            for fn in files:
                stem, ext = os.path.splitext(fn)
                if ext.lower() in (".jpg", ".jpeg", ".png"):
                    found[stem] = os.path.join(root, fn)
    return found


def grouped_split(image_ids, lesion_ids, labels, seed):
    """Return a dict image_index -> 'train'|'val'|'test', with no lesion shared across splits."""
    idx = np.arange(len(image_ids))
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trval_idx, test_idx = next(sgkf_test.split(idx, labels, groups=lesion_ids))

    sgkf_val = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(sgkf_val.split(trval_idx, labels[trval_idx], groups=lesion_ids[trval_idx]))
    train_idx, val_idx = trval_idx[tr_rel], trval_idx[va_rel]

    assignment = {}
    for name, part in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for i in part:
            assignment[int(i)] = name
    return assignment


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="HAM10000_metadata.csv (image_id, lesion_id, dx)")
    ap.add_argument("--image-dirs", nargs="+", required=True, help="Dirs searched recursively for <image_id>.jpg")
    ap.add_argument("--csv", required=True, help="Output split CSV")
    ap.add_argument("--split-seed", type=int, default=0, help="Seed of the split itself (keep fixed across training seeds)")
    ap.add_argument("--materialize", default=None, help="Optional output root for an ImageFolder train/val/test tree")
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking (needed on Windows)")
    ap.add_argument("--from-csv", action="store_true",
                    help="Do not recompute: read the assignment from --csv (exact reproduction on another "
                         "machine, independent of the scikit-learn version) and only --materialize it.")
    args = ap.parse_args()

    if args.from_csv:
        if not args.materialize:
            sys.exit("--from-csv only makes sense with --materialize")
        paths = index_images(args.image_dirs)
        with open(args.csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        missing = [r["image_id"] for r in rows if r["image_id"] not in paths]
        if missing:
            sys.exit(f"{len(missing)} split images not found under {args.image_dirs} (e.g. {missing[:3]})")
        counts = Counter()
        for r in rows:
            dst_dir = os.path.join(args.materialize, r["split"], r["dx"])
            os.makedirs(dst_dir, exist_ok=True)
            src = os.path.abspath(paths[r["image_id"]])
            dst = os.path.join(dst_dir, os.path.basename(src))
            if not os.path.lexists(dst):
                shutil.copy2(src, dst) if args.copy else os.symlink(src, dst)
            counts[r["split"]] += 1
        print(f"materialized {dict(counts)} from {args.csv} under {args.materialize}")
        return

    with open(args.metadata, newline="") as fh:
        rows = list(csv.DictReader(fh))
    paths = index_images(args.image_dirs)

    missing = [r["image_id"] for r in rows if r["image_id"] not in paths]
    if missing:
        sys.exit(f"{len(missing)} metadata images not found under {args.image_dirs} (e.g. {missing[:3]})")

    image_ids = np.array([r["image_id"] for r in rows])
    lesion_ids = np.array([r["lesion_id"] for r in rows])
    labels = np.array([r["dx"] for r in rows])

    assignment = grouped_split(image_ids, lesion_ids, labels, args.split_seed)

    # Hard guarantee: no lesion in more than one split.
    lesion_splits = {}
    for i, les in enumerate(lesion_ids):
        lesion_splits.setdefault(les, set()).add(assignment[i])
    leaked = [les for les, s in lesion_splits.items() if len(s) > 1]
    if leaked:
        sys.exit(f"BUG: {len(leaked)} lesions span multiple splits")

    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "lesion_id", "dx", "split"])
        for i in range(len(image_ids)):
            w.writerow([image_ids[i], lesion_ids[i], labels[i], assignment[i]])

    n = len(image_ids)
    classes = sorted(set(labels))
    print(f"split_seed={args.split_seed}  images={n}  lesions={len(lesion_splits)}  lesions_in_2+_splits=0")
    print("split   images   share  lesions  " + "  ".join(f"{c:>5s}" for c in classes))
    for name in ("train", "val", "test"):
        sel = [i for i in range(n) if assignment[i] == name]
        cnt = Counter(labels[sel])
        les = len({lesion_ids[i] for i in sel})
        print(f"{name:6s} {len(sel):7d}  {100 * len(sel) / n:5.1f}%  {les:7d}  "
              + "  ".join(f"{cnt[c]:5d}" for c in classes))
    print(f"wrote {args.csv}")

    if args.materialize:
        for i in range(n):
            dst_dir = os.path.join(args.materialize, assignment[i], labels[i])
            os.makedirs(dst_dir, exist_ok=True)
            src = os.path.abspath(paths[image_ids[i]])
            dst = os.path.join(dst_dir, os.path.basename(src))
            if os.path.lexists(dst):
                continue
            if args.copy:
                shutil.copy2(src, dst)
            else:
                os.symlink(src, dst)
        print(f"materialized ImageFolder tree under {args.materialize} ({'copies' if args.copy else 'symlinks'})")


if __name__ == "__main__":
    main()
