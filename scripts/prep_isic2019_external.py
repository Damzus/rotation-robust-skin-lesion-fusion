"""
Paper 3 — build a *leakage-free* ISIC 2019 external test set for zero-shot rotation eval.

ISIC 2019's training set is BCN20000 + HAM10000 + MSK, so HAM10000 images physically live
inside it. This script:
  1. Reads the ISIC 2019 ground-truth one-hot CSV and maps its 8 diagnosis columns onto the
     7 HAM class names (SCC merged into `akiec` or dropped; UNK always dropped).
  2. **Subtracts every image whose ISIC id also appears in the HAM10000 metadata** (the
     de-contamination step), leaving BCN20000 + MSK only — a genuinely external set.
  3. Writes an ImageFolder layout  <out>/<class>/<image>.jpg  consumable by eval_external.py.

The number of removed (HAM-overlap) images is logged — that count is reported in the paper as
evidence the external set is leakage-free.

Usage:
  python scripts/prep_isic2019_external.py \
      --isic-images   /path/ISIC_2019_Training_Input \
      --isic-gt       /path/ISIC_2019_Training_GroundTruth.csv \
      --ham-metadata  ../OrganizeImage/HAM10000_metadata.csv \
      --out           data_external/isic2019_ext \
      --merge-scc                      # optional: fold SCC into akiec instead of dropping
"""
import os
import argparse
import shutil
import pandas as pd

# ISIC 2019 GT column -> HAM class name. 'SCC' and 'UNK' handled separately below.
ISIC_TO_HAM = {
    "MEL": "mel",
    "NV": "nv",
    "BCC": "bcc",
    "AK": "akiec",   # ISIC "AK" (actinic keratosis) <-> HAM "akiec"
    "BKL": "bkl",
    "DF": "df",
    "VASC": "vasc",
}


def _ham_image_ids(ham_metadata_path):
    """Return the set of ISIC image ids contained in HAM10000 (for subtraction)."""
    df = pd.read_csv(ham_metadata_path)
    col = "image_id" if "image_id" in df.columns else "image"
    return set(df[col].astype(str).str.strip())


def _resolve_label(row, merge_scc):
    """Pick the one-hot diagnosis for an ISIC 2019 row, mapped to a HAM class (or None)."""
    # Find the column with value 1.0 among the diagnosis columns.
    active = [c for c in row.index if c not in ("image",) and float(row[c]) == 1.0]
    if not active:
        return None
    dx = active[0]
    if dx in ISIC_TO_HAM:
        return ISIC_TO_HAM[dx]
    if dx == "SCC":
        return "akiec" if merge_scc else None
    return None  # UNK or anything unexpected


def main():
    ap = argparse.ArgumentParser(description="Build HAM-subtracted ISIC 2019 external test set")
    ap.add_argument("--isic-images", required=True, help="Dir of ISIC_2019 training images (.jpg)")
    ap.add_argument("--isic-gt", required=True, help="ISIC_2019_Training_GroundTruth.csv")
    ap.add_argument("--ham-metadata", required=True, help="HAM10000_metadata.csv (for subtraction)")
    ap.add_argument("--out", required=True, help="Output ImageFolder root")
    ap.add_argument("--merge-scc", action="store_true", help="Fold SCC into akiec (default: drop SCC)")
    args = ap.parse_args()

    ham_ids = _ham_image_ids(args.ham_metadata)
    print(f"HAM10000 image ids loaded for subtraction: {len(ham_ids)}")

    gt = pd.read_csv(args.isic_gt)
    if "image" not in gt.columns:
        raise ValueError(f"Expected an 'image' column in {args.isic_gt}; got {list(gt.columns)}")

    copied, removed_overlap, dropped_label, missing = 0, 0, 0, 0
    per_class = {}
    for _, row in gt.iterrows():
        image_id = str(row["image"]).strip()

        # De-contamination: skip anything that is also a HAM10000 image.
        if image_id in ham_ids:
            removed_overlap += 1
            continue

        label = _resolve_label(row, args.merge_scc)
        if label is None:
            dropped_label += 1
            continue

        src = os.path.join(args.isic_images, image_id + ".jpg")
        if not os.path.isfile(src):
            missing += 1
            continue

        dest_dir = os.path.join(args.out, label)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dest_dir, image_id + ".jpg"))
        copied += 1
        per_class[label] = per_class.get(label, 0) + 1

    print("\n=== ISIC 2019 external (HAM-subtracted) ===")
    print(f"  Removed (HAM overlap)   : {removed_overlap}")
    print(f"  Dropped (SCC/UNK/other) : {dropped_label}")
    print(f"  Missing image files     : {missing}")
    print(f"  Copied to external set  : {copied}")
    print(f"  Per-class counts        : {dict(sorted(per_class.items()))}")
    print(f"  Output root             : {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
