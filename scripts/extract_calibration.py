"""
Calibration extraction script.
Loads seed=1 checkpoint, runs val set, extracts logits, applies temperature scaling,
computes reliability diagram bin data and per-class ECE.
Outputs: calibration_results.json (bin data ready for TikZ)
"""
import os
import sys
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.skin_lesion_model import SkinLesionModel
from utils.transforms import get_efficientnet_transforms, get_vit_transforms
from PIL import Image
from torch.utils.data import Dataset


class DualTransformDataset(Dataset):
    def __init__(self, root_dir, transform_e=None, transform_v=None):
        self.transform_e = transform_e
        self.transform_v = transform_v
        self.classes = sorted(os.listdir(root_dir))
        self.image_paths, self.labels = [], []
        for idx, cls in enumerate(self.classes):
            folder = os.path.join(root_dir, cls)
            for img_name in os.listdir(folder):
                self.image_paths.append(os.path.join(folder, img_name))
                self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img_e = self.transform_e(img) if self.transform_e else img
        img_v = self.transform_v(img) if self.transform_v else img
        return img_e, img_v, self.labels[idx]

CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "..", "azure-ml-backup", "best_model_seed1.pth")
VAL_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "val")
OUT_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "calibration_results.json")
T_FIXED    = 0.850   # reported temperature from paper
N_BINS     = 10
BATCH      = 16
CLASSES    = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ── load model ────────────────────────────────────────────────────────────────
print(f"Loading checkpoint: {CHECKPOINT}")
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
stn_present = any("stn_loc" in k for k in state_dict.keys())
print(f"STN detected: {stn_present}")

model = SkinLesionModel(num_classes=7, fusion_dim=512, stn_enabled=stn_present)
model.load_state_dict(state_dict)
model.to(device).eval()


# ── validation loader ─────────────────────────────────────────────────────────
tf_e = get_efficientnet_transforms(image_size=224, train=False)
tf_v = get_vit_transforms(image_size=224, train=False)
val_ds = DualTransformDataset(VAL_DIR, transform_e=tf_e, transform_v=tf_v)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                        num_workers=0, pin_memory=False)
print(f"Val set: {len(val_ds)} images, classes={val_ds.classes}")


# ── collect logits ────────────────────────────────────────────────────────────
all_logits, all_labels = [], []
with torch.no_grad():
    for imgs_e, imgs_v, lbls in tqdm(val_loader, desc="Inference"):
        imgs_e, imgs_v = imgs_e.to(device), imgs_v.to(device)
        logits = model(imgs_e, imgs_v)
        all_logits.append(logits.cpu())
        all_labels.append(lbls)

all_logits = torch.cat(all_logits, dim=0)   # (N, 7)
all_labels = torch.cat(all_labels, dim=0).numpy()  # (N,)
print(f"Collected logits: {all_logits.shape}")


# ── optimise temperature on val set ──────────────────────────────────────────
from scipy.optimize import minimize_scalar
labels_t = torch.tensor(all_labels, dtype=torch.long)

def nll(temp):
    scaled = all_logits / temp
    log_sm = torch.log_softmax(scaled, dim=1)
    return -log_sm[torch.arange(len(labels_t)), labels_t].mean().item()

res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
T_opt = float(res.x)
print(f"Optimised temperature: {T_opt:.4f}  (paper reports T={T_FIXED})")


# ── softmax probs raw and scaled ──────────────────────────────────────────────
probs_raw   = torch.softmax(all_logits, dim=1).numpy()          # (N, 7)
probs_Topt  = torch.softmax(all_logits / T_opt, dim=1).numpy()
probs_Tfixed = torch.softmax(all_logits / T_FIXED, dim=1).numpy()


# ── ECE helper ────────────────────────────────────────────────────────────────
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


ece_raw    = compute_ece(probs_raw, all_labels)
ece_Topt   = compute_ece(probs_Topt, all_labels)
ece_Tfixed = compute_ece(probs_Tfixed, all_labels)
acc_raw = float((probs_raw.argmax(1) == all_labels).mean() * 100)
print(f"Accuracy (raw): {acc_raw:.2f}%")
print(f"ECE raw: {ece_raw:.4f}")
print(f"ECE T_opt={T_opt:.4f}: {ece_Topt:.4f}")
print(f"ECE T_fixed={T_FIXED}: {ece_Tfixed:.4f}")


# ── reliability diagram bin data (10 bins, max-confidence bucketing) ──────────
def reliability_bins(probs, labels, n_bins=10):
    conf  = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs  = (preds == labels).astype(float)
    bins  = np.linspace(0, 1, n_bins + 1)
    mean_confs, frac_corrects, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            mean_confs.append(float(conf[m].mean()))
            frac_corrects.append(float(accs[m].mean()))
            counts.append(int(m.sum()))
        else:
            mean_confs.append(float((lo + hi) / 2))
            frac_corrects.append(None)
            counts.append(0)
    return mean_confs, frac_corrects, counts

mc_raw,    fc_raw,    cnt_raw    = reliability_bins(probs_raw, all_labels, N_BINS)
mc_scaled, fc_scaled, cnt_scaled = reliability_bins(probs_Tfixed, all_labels, N_BINS)


# ── per-class ECE ─────────────────────────────────────────────────────────────
def per_class_ece(probs, labels, n_bins=15):
    """Compute ECE per class using one-vs-rest binary calibration."""
    results = {}
    for c, cls_name in enumerate(CLASSES):
        cls_probs = probs[:, c]
        cls_true  = (labels == c).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        ece_c = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (cls_probs > lo) & (cls_probs <= hi)
            if m.sum() > 0:
                ece_c += abs(cls_probs[m].mean() - cls_true[m].mean()) * m.mean()
        results[cls_name] = float(ece_c)
    return results

pc_ece_raw    = per_class_ece(probs_raw, all_labels)
pc_ece_scaled = per_class_ece(probs_Tfixed, all_labels)

print("\nPer-class ECE (raw):")
for k, v in pc_ece_raw.items():
    print(f"  {k}: {v:.4f}")
print(f"\nPer-class ECE (T={T_FIXED}):")
for k, v in pc_ece_scaled.items():
    print(f"  {k}: {v:.4f}")


# ── save results ──────────────────────────────────────────────────────────────
out = {
    "accuracy_pct": acc_raw,
    "T_optimised": T_opt,
    "T_fixed": T_FIXED,
    "ece_raw": ece_raw,
    "ece_T_opt": ece_Topt,
    "ece_T_fixed": ece_Tfixed,
    "reliability_raw": {
        "mean_conf": mc_raw,
        "frac_correct": fc_raw,
        "counts": cnt_raw,
    },
    "reliability_scaled": {
        "mean_conf": mc_scaled,
        "frac_correct": fc_scaled,
        "counts": cnt_scaled,
    },
    "per_class_ece_raw": pc_ece_raw,
    "per_class_ece_scaled": pc_ece_scaled,
}

with open(OUT_PATH, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved: {OUT_PATH}")
