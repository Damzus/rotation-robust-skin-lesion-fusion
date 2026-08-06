"""
Paper 3 — build a PH2 external test set (secondary, same-modality corroboration).

PH2 (200 dermoscopic images, Pedro Hispano Hospital) ships images under
  <ph2_root>/PH2 Dataset images/IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp
and a metadata table with the clinical diagnosis. The 3 PH2 diagnoses collapse onto the two
shared HAM classes:
  common nevus, atypical nevus  ->  nv
  melanoma                      ->  mel

This yields a clinically meaningful **melanoma-vs-nevus** rotation-robustness probe. PH2 is an
independent source (not in HAM/ISIC archive), so there is no leakage. Output is an ImageFolder
layout  <out>/<class>/<image>.bmp  consumable by eval_external.py.

Usage:
  python scripts/prep_ph2_external.py \
      --ph2-root  /path/PH2Dataset \
      --metadata  /path/PH2_dataset.xlsx   # xlsx or csv with an id column + diagnosis
      --out       data_external/ph2
"""
import os
import argparse
import shutil
import glob
import pandas as pd


def _load_metadata(path):
    if path.lower().endswith((".xlsx", ".xls")):
        # PH2_dataset.xlsx has a ~12-row legend block above the real table. Pick the skiprows
        # whose HEADER actually carries the diagnosis columns ("Melanoma"/"Nevus") — keying on
        # column names (not just "IMD appears in col 0") avoids latching onto the legend block,
        # where the IMD ids are already visible but the diagnosis headers are not yet aligned.
        for skip in range(0, 20):
            try:
                df = pd.read_excel(path, skiprows=skip)
            except Exception:
                continue
            names = " ".join(str(c).lower() for c in df.columns)
            imd = df.iloc[:, 0].astype(str).str.contains("IMD", na=False).sum()
            if "melanoma" in names and ("nevus" in names or "nevi" in names) and imd >= 100:
                return df
        return pd.read_excel(path)
    return pd.read_csv(path)


def _diagnosis_to_class(row):
    """Map a PH2 metadata row to 'nv' or 'mel'. Handles indicator-column or text-label formats."""
    joined = " ".join(str(v).strip().lower() for v in row.values)
    # Indicator-column format: an 'X' under one of the three diagnosis columns.
    cols = {str(c).strip().lower(): row[c] for c in row.index}
    def marked(name):
        return any(name in k and str(v).strip().upper() == "X" for k, v in cols.items())
    if marked("melanoma"):
        return "mel"
    if marked("common nevus") or marked("atypical nevus") or marked("nevus"):
        return "nv"
    # Text-label fallback.
    if "melanoma" in joined:
        return "mel"
    if "nevus" in joined or "nevi" in joined:
        return "nv"
    return None


def _find_image(ph2_root, imd_id):
    """Locate the dermoscopic .bmp for an IMD id anywhere under the PH2 tree."""
    hits = glob.glob(os.path.join(ph2_root, "**", f"{imd_id}*ermoscopic*", f"{imd_id}*.bmp"),
                     recursive=True)
    if not hits:
        hits = glob.glob(os.path.join(ph2_root, "**", f"{imd_id}.bmp"), recursive=True)
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description="Build PH2 external test set (nv vs mel)")
    ap.add_argument("--ph2-root", required=True, help="Root of the PH2 dataset (images tree)")
    ap.add_argument("--metadata", required=True, help="PH2 metadata (.xlsx or .csv)")
    ap.add_argument("--out", required=True, help="Output ImageFolder root")
    args = ap.parse_args()

    df = _load_metadata(args.metadata)
    id_col = df.columns[0]  # first column holds the IMD id in PH2 distributions

    copied, missing, dropped = 0, 0, 0
    per_class = {}
    for _, row in df.iterrows():
        imd_id = str(row[id_col]).strip()
        if not imd_id.upper().startswith("IMD"):
            continue
        label = _diagnosis_to_class(row)
        if label is None:
            dropped += 1
            continue
        src = _find_image(args.ph2_root, imd_id)
        if src is None:
            missing += 1
            continue
        dest_dir = os.path.join(args.out, label)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dest_dir, imd_id + ".bmp"))
        copied += 1
        per_class[label] = per_class.get(label, 0) + 1

    print("\n=== PH2 external (nv vs mel) ===")
    print(f"  Dropped (no diagnosis) : {dropped}")
    print(f"  Missing image files    : {missing}")
    print(f"  Copied to external set : {copied}")
    print(f"  Per-class counts       : {dict(sorted(per_class.items()))}")
    print(f"  Output root            : {os.path.abspath(args.out)}")
    if copied < 150:
        print("  ⚠️  Expected ~200 PH2 images — check --ph2-root / --metadata format.")


if __name__ == "__main__":
    main()
