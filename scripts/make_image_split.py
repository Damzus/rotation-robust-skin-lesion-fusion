"""Image-level (NOT lesion-grouped) train/val/test split of HAM10000, for the leakage control.

Common practice with HAM10000 is to split by image, stratified by diagnosis. Because the dataset holds
10,015 images of 7,470 lesions, this lets photos of one lesion fall in both training and test. This
script reproduces that practice deliberately, with the same split sizes as the lesion-grouped split
(so the two differ only in whether lesions are grouped), and writes the same CSV format
(image_id, lesion_id, dx, split) that make_lesion_split.py --from-csv materialises.

Usage:
  python scripts/make_image_split.py --lesion-csv splits/ham_lesion_split_s0.csv \
      --csv splits/ham_image_split_s0.csv [--split-seed 0]
"""
import argparse
import csv
from collections import Counter

from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lesion-csv", required=True, help="Lesion-grouped split CSV: source of metadata and split sizes")
    ap.add_argument("--csv", required=True, help="Output image-level split CSV")
    ap.add_argument("--split-seed", type=int, default=0)
    a = ap.parse_args()

    with open(a.lesion_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    sizes = Counter(r["split"] for r in rows)
    ids = [r["image_id"] for r in rows]
    dx = [r["dx"] for r in rows]

    rest, test = train_test_split(ids, test_size=sizes["test"], stratify=dx, random_state=a.split_seed)
    dx_of = dict(zip(ids, dx))
    train, val = train_test_split(rest, test_size=sizes["val"], stratify=[dx_of[i] for i in rest],
                                  random_state=a.split_seed)
    split_of = {**{i: "train" for i in train}, **{i: "val" for i in val}, **{i: "test" for i in test}}

    with open(a.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "lesion_id", "dx", "split"])
        for r in rows:
            w.writerow([r["image_id"], r["lesion_id"], r["dx"], split_of[r["image_id"]]])

    lesions = {s: {r["lesion_id"] for r in rows if split_of[r["image_id"]] == s} for s in ("train", "val", "test")}
    leaked_test = sum(1 for r in rows if split_of[r["image_id"]] == "test" and r["lesion_id"] in lesions["train"])
    print(f"split_seed={a.split_seed} sizes={dict(Counter(split_of.values()))} "
          f"test images whose lesion is also in train: {leaked_test}/{sizes['test']} "
          f"({100 * leaked_test / sizes['test']:.1f}%)")


if __name__ == "__main__":
    main()
