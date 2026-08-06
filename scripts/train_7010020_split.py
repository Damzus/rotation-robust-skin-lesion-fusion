"""
Retrain under 70/10/20 HAM10000 split for controlled baseline comparison.

Creates a fresh stratified 70/10/20 split of the combined train+val data,
writes temp split directories, retrains the model for 100 epochs, and
evaluates on the held-out 20% test set with rotation robustness metrics.

Submit via Azure ML (submit_7010020_azureml.py) for GPU execution.
Expected time on NC6s_v3: ~2-3 hours.
"""
import argparse
import os
import sys
import json
import shutil
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default=None,
                    help="Root folder containing train/ and val/ subdirs. "
                         "Defaults to <project_root>/data if not set.")
args = parser.parse_args()

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_data_root    = args.data_dir if args.data_dir else os.path.join(_project_root, "data")

TRAIN_DIR = os.path.join(_data_root, "train")
VAL_DIR   = os.path.join(_data_root, "val")
OUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "split_7010020")
CLASSES   = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEED      = 42

os.makedirs(OUT_DIR, exist_ok=True)


def collect_all(train_dir, val_dir):
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        for d in (train_dir, val_dir):
            folder = os.path.join(d, cls)
            if not os.path.isdir(folder):
                continue
            for f in os.listdir(folder):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(folder, f))
                    labels.append(idx)
    return paths, labels


def write_split(paths, labels, split_dir):
    """Copy selected images into split_dir/<class>/ structure."""
    shutil.rmtree(split_dir, ignore_errors=True)
    os.makedirs(split_dir, exist_ok=True)
    for cls in CLASSES:
        os.makedirs(os.path.join(split_dir, cls), exist_ok=True)
    for path, label in zip(paths, labels):
        cls = CLASSES[label]
        dst = os.path.join(split_dir, cls, os.path.basename(path))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)


print("Collecting all 10,015 images...")
all_paths, all_labels = collect_all(TRAIN_DIR, VAL_DIR)
print(f"Total: {len(all_paths)}")

# 70/10/20 stratified split
p_tv, p_test, l_tv, l_test = train_test_split(
    all_paths, all_labels, test_size=0.20, stratify=all_labels, random_state=SEED
)
p_train, p_val, l_train, l_val = train_test_split(
    p_tv, l_tv, test_size=0.125, stratify=l_tv, random_state=SEED
)
print(f"70/10/20 => train={len(p_train)}, val={len(p_val)}, test={len(p_test)}")

# Write split directories
tmp_root = os.path.join(OUT_DIR, "data")
train_split_dir = os.path.join(tmp_root, "train")
val_split_dir   = os.path.join(tmp_root, "val")
test_split_dir  = os.path.join(tmp_root, "test")

print("Writing train split...")
write_split(p_train, l_train, train_split_dir)
print("Writing val split...")
write_split(p_val, l_val, val_split_dir)
print("Writing test split...")
write_split(p_test, l_test, test_split_dir)

# Save split metadata
meta = {
    "seed": SEED,
    "train": len(p_train), "val": len(p_val), "test": len(p_test),
    "test_paths": [os.path.basename(p) for p in p_test],
    "test_labels": l_test,
}
with open(os.path.join(OUT_DIR, "split_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"Split written to {tmp_root}")
print(f"Next step: run train.py with --data-dir {tmp_root} --epochs 100 --label-smoothing 0.025 --stn")
print("Or submit via scripts/submit_7010020_azureml.py (update COMMAND to include --data-dir flag).")
