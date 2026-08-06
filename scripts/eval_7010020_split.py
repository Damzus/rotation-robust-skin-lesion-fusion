"""
70/10/20 split evaluation — for controlled baseline comparison.

Combines the existing stratified 80/20 train+val images, creates a fresh
70/10/20 stratified split (random_state=42), and evaluates the trained
seed=1 model on the held-out 20% test partition.

Outputs: split_7010020_results.json
"""
import argparse
import os
import sys
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.skin_lesion_model import SkinLesionModel
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

parser = argparse.ArgumentParser()
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
parser.add_argument("--data-dir", default=None,
                    help="Root folder containing train/ and val/ subdirs.")
parser.add_argument("--checkpoint", default=None,
                    help="Path to model checkpoint (.pth). Defaults to azure-ml-backup/best_model_seed1.pth.")
parser.add_argument("--out-path", default=None,
                    help="Output JSON path. Defaults to scripts/split_7010020_results.json.")
args = parser.parse_args()

_data_root = args.data_dir if args.data_dir else os.path.join(_project_root, "data")
CHECKPOINT = (args.checkpoint if args.checkpoint
              else os.path.join(_project_root, "..", "azure-ml-backup", "best_model_seed1.pth"))
TRAIN_DIR  = os.path.join(_data_root, "train")
VAL_DIR    = os.path.join(_data_root, "val")
OUT_PATH   = (args.out_path if args.out_path
              else os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_7010020_results.json"))
BATCH      = 8
CLASSES    = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEED       = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class FlatDualDataset(Dataset):
    """Dataset from flat list of (path, label) pairs with dual transforms."""
    def __init__(self, items, transform_e=None, transform_v=None):
        self.items = items
        self.transform_e = transform_e
        self.transform_v = transform_v

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        img_e = self.transform_e(img) if self.transform_e else img
        img_v = self.transform_v(img) if self.transform_v else img
        return img_e, img_v, label


def collect_all_items(train_dir, val_dir):
    """Collect all image paths and labels from both train and val directories."""
    all_paths, all_labels = [], []
    for cls_idx, cls_name in enumerate(CLASSES):
        for split_dir in (train_dir, val_dir):
            folder = os.path.join(split_dir, cls_name)
            if not os.path.exists(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    all_paths.append(os.path.join(folder, fname))
                    all_labels.append(cls_idx)
    return all_paths, all_labels


def compute_ece(probs, labels, n_bins=15):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            ece += abs(conf[m].mean() - accs[m].mean()) * m.mean()
    return float(ece)


def evaluate(model, loader):
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs_e, imgs_v, lbls in tqdm(loader, desc="Inference"):
            logits = model(imgs_e.to(device), imgs_v.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_preds.extend(preds)
            all_labels.extend(lbls.numpy())
            all_probs.extend(probs)
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    acc  = float((all_preds == all_labels).mean() * 100)
    f1   = float(f1_score(all_labels, all_preds, average="weighted"))
    prec = float(precision_score(all_labels, all_preds, average="weighted", zero_division=0))
    rec  = float(recall_score(all_labels, all_preds, average="weighted", zero_division=0))
    ece  = compute_ece(all_probs, all_labels)
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec, "ece": ece}


def evaluate_rotation(model, items, tf_e, tf_v, angles):
    """Evaluate at given rotation angles using same test items."""
    from torchvision.transforms import functional as TF
    results = {}
    for angle in angles:
        preds_all, labels_all = [], []
        ds = FlatDualDataset(items, tf_e, tf_v)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
        with torch.no_grad():
            for imgs_e, imgs_v, lbls in tqdm(loader, desc=f"  Rot {angle}°", leave=False):
                imgs_e = torch.stack([TF.rotate(img, angle) for img in imgs_e])
                imgs_v = torch.stack([TF.rotate(img, angle) for img in imgs_v])
                logits = model(imgs_e.to(device), imgs_v.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()
                preds_all.extend(preds)
                labels_all.extend(lbls.numpy())
        acc = float((np.array(preds_all) == np.array(labels_all)).mean() * 100)
        results[angle] = acc
        print(f"  {angle:>4}°: {acc:.2f}%")
    return results


# ── load model ────────────────────────────────────────────────────────────────
print(f"Loading: {CHECKPOINT}")
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
sd   = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
stn  = any("stn_loc" in k for k in sd.keys())
model = SkinLesionModel(7, 512, stn_enabled=stn)
model.load_state_dict(sd)
model.to(device).eval()
print(f"STN={stn}")


# ── build 70/10/20 split ──────────────────────────────────────────────────────
print("\nCollecting all images from train + val...")
all_paths, all_labels = collect_all_items(TRAIN_DIR, VAL_DIR)
print(f"Total images: {len(all_paths)}")

# First split off 20% test
paths_tv, paths_test, labels_tv, labels_test = train_test_split(
    all_paths, all_labels, test_size=0.20, stratify=all_labels, random_state=SEED
)
# Then split remaining 80% into 70% train / 10% val (i.e., 87.5/12.5 of the 80%)
paths_train, paths_val, labels_train, labels_val = train_test_split(
    paths_tv, labels_tv, test_size=0.125, stratify=labels_tv, random_state=SEED
)
print(f"Split: train={len(paths_train)}, val={len(paths_val)}, test={len(paths_test)}")
# Verify approximate ratio
total = len(all_paths)
print(f"Ratios: {len(paths_train)/total:.2%} / {len(paths_val)/total:.2%} / {len(paths_test)/total:.2%}")


# ── evaluate on test set ──────────────────────────────────────────────────────
tf_e = get_efficientnet_transforms(image_size=224, train=False)
tf_v = get_vit_transforms(image_size=224, train=False)

test_items = list(zip(paths_test, labels_test))
test_ds = FlatDualDataset(test_items, tf_e, tf_v)
test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)

print("\nEvaluating on 20% test partition...")
metrics = evaluate(model, test_loader)
print(f"\n{'='*50}")
print(f"Test Accuracy : {metrics['accuracy']:.2f}%")
print(f"Weighted F1   : {metrics['f1']:.4f}")
print(f"Precision     : {metrics['precision']:.4f}")
print(f"Recall        : {metrics['recall']:.4f}")
print(f"ECE           : {metrics['ece']:.4f}")
print(f"{'='*50}\n")

# Rotation evaluation at 6 canonical angles
print("Rotation robustness (6 canonical angles)...")
rotation_angles = [0, 45, 90, 135, 180, 270]
rot_scores = evaluate_rotation(model, test_items, tf_e, tf_v, rotation_angles)

acc_0 = rot_scores.get(0, metrics['accuracy'])
rrd = {a: float((acc_0 - rot_scores[a]) / acc_0 * 100) for a in rotation_angles if a != 0}
rrd_max = max(rrd.values())
print(f"\nRRD_max: {rrd_max:.2f}% (at {max(rrd, key=rrd.get)}°)")

# ── save ──────────────────────────────────────────────────────────────────────
out = {
    "split": {"train": len(paths_train), "val": len(paths_val), "test": len(paths_test),
               "total": total},
    "test_metrics": metrics,
    "rotation_accuracy": rot_scores,
    "rrd": rrd,
    "rrd_max": rrd_max,
}
with open(OUT_PATH, "w") as f:
    json.dump(out, f, indent=2)
print(f"Saved: {OUT_PATH}")
