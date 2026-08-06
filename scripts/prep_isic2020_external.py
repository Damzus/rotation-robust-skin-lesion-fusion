"""
Paper 3 revision — build a *leakage-free* ISIC 2020 external test set for zero-shot rotation eval
(fourth dataset, answering the reviewer request for validation on more datasets).

The SIIM-ISIC 2020 training set (33,126 images) carries a granular `diagnosis` column. Most rows
are `unknown` (biopsy not performed) and are dropped. The clinically unambiguous diagnoses map onto
three HAM10000 classes:

  nevus                                                     -> nv
  melanoma                                                  -> mel
  seborrheic keratosis / lichenoid keratosis / solar lentigo -> bkl
      (HAM's bkl is defined as "benign keratosis-like lesions: solar lentigines / seborrheic
       keratoses and lichen-planus-like keratoses", so all three ISIC 2020 subtypes fold into bkl)

Ambiguous or non-HAM diagnoses (`lentigo NOS`, `cafe-au-lait macule`,
`atypical melanocytic proliferation`, `unknown`) are dropped rather than force-mapped.

Leakage guard: although ISIC 2020 is a distinct collection from HAM10000 (ISIC 2018), any image
whose id also appears in the HAM10000 metadata is subtracted, and the removed count is logged so
the paper can report the external set as leakage-controlled — mirroring prep_isic2019_external.py.

Output is an ImageFolder layout  <out>/<class>/<image>.jpg  consumable by eval_external.py.

Usage:
  python scripts/prep_isic2020_external.py \
      --isic-images   /path/ISIC_2020_Training_JPEG/train \
      --isic-gt       /path/ISIC_2020_Training_GroundTruth_v2.csv \
      --ham-metadata  OrganizeImage/HAM10000_metadata.csv \
      --out           data_external/isic2020_ext
"""
import os
import argparse
import shutil
import pandas as pd

# ISIC 2020 `diagnosis` value (lower-cased) -> HAM class name. Everything not listed is dropped.
ISIC2020_TO_HAM = {
    "nevus": "nv",
    "melanoma": "mel",
    "seborrheic keratosis": "bkl",
    "lichenoid keratosis": "bkl",
    "solar lentigo": "bkl",
}


def _ham_image_ids(ham_metadata_path):
    """Return the set of ISIC image ids contained in HAM10000 (for subtraction)."""
    df = pd.read_csv(ham_metadata_path)
    col = "image_id" if "image_id" in df.columns else "image"
    return set(df[col].astype(str).str.strip())


def _image_col(df):
    for c in ("image_name", "image", "image_id"):
        if c in df.columns:
            return c
    raise ValueError(f"No image-id column found in ground truth; got {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser(description="Build HAM-subtracted ISIC 2020 external test set")
    ap.add_argument("--isic-images", required=True, help="Dir of ISIC 2020 training images (.jpg)")
    ap.add_argument("--isic-gt", required=True, help="ISIC_2020_Training_GroundTruth(_v2).csv")
    ap.add_argument("--ham-metadata", required=True, help="HAM10000_metadata.csv (for subtraction)")
    ap.add_argument("--out", required=True, help="Output ImageFolder root")
    args = ap.parse_args()

    ham_ids = _ham_image_ids(args.ham_metadata)
    print(f"HAM10000 image ids loaded for subtraction: {len(ham_ids)}")

    gt = pd.read_csv(args.isic_gt)
    img_col = _image_col(gt)
    if "diagnosis" not in gt.columns:
        raise ValueError(f"Expected a 'diagnosis' column in {args.isic_gt}; got {list(gt.columns)}")

    copied, removed_overlap, dropped_label, missing = 0, 0, 0, 0
    per_class = {}
    for _, row in gt.iterrows():
        image_id = str(row[img_col]).strip()

        # De-contamination: skip anything that is also a HAM10000 image.
        if image_id in ham_ids:
            removed_overlap += 1
            continue

        dx = str(row["diagnosis"]).strip().lower()
        label = ISIC2020_TO_HAM.get(dx)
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

    print("\n=== ISIC 2020 external (HAM-subtracted, nv/mel/bkl) ===")
    print(f"  Removed (HAM overlap)      : {removed_overlap}")
    print(f"  Dropped (unknown/ambiguous): {dropped_label}")
    print(f"  Missing image files        : {missing}")
    print(f"  Copied to external set     : {copied}")
    print(f"  Per-class counts           : {dict(sorted(per_class.items()))}")
    print(f"  Output root                : {os.path.abspath(args.out)}")
    if copied < 500:
        print("  WARNING: fewer mappable images than expected — check --isic-images / --isic-gt.")


if __name__ == "__main__":
    main()
