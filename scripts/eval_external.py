"""
Paper 3 — zero-shot external rotation-robustness evaluation.

Loads a HAM10000-trained checkpoint and evaluates it on an external ImageFolder
(ISIC2019-ext primary, PH2 secondary) WITHOUT any fine-tuning. The external set usually
contains a *subset* of the 7 HAM classes, so the model's 7-way softmax is **collapsed** to the
columns of the classes actually present (renormalised), and argmax is taken over that subset —
e.g. PH2 becomes a melanoma-vs-nevus probe. The full 24-angle rotation curve and RRD are
reported in the same JSON shape as the in-domain rotation results, so aggregate_paper3_results.py
can consume in-domain and external runs uniformly.

Usage:
  python scripts/eval_external.py \
      --checkpoint runs/paper3/<tag>/best_model.pth \
      --data-dir   data_external/isic2019_ext \
      --dataset    isic2019_ext \
      --out-dir    runs/paper3_external/<tag>_isic2019
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train import DualTransformDataset, compute_ece
from scripts.ensemble_inference import load_model
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

# Default HAM class order (ImageFolder sorts alphabetically; matches training-time ordering).
DEFAULT_MODEL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CARDINAL = [45, 90, 135, 180, 270]


def ham_source_priors(model_classes):
    """Source (training) class priors from the HAM10000 metadata that ships in the code snapshot.
    HAM's stratified 80/20 split preserves proportions, so full-HAM priors proxy the train priors."""
    import csv
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "OrganizeImage", "HAM10000_metadata.csv")
    counts = {c: 0 for c in model_classes}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            dx = (row.get("dx") or "").strip()
            if dx in counts:
                counts[dx] += 1
    total = sum(counts.values()) or 1
    return np.array([counts[c] / total for c in model_classes], dtype=np.float64)


@torch.no_grad()
def _collapsed_preds_probs(model, imgs_e, imgs_v, model_cols):
    """Restrict the 7-way logits to the external classes, renormalise, return preds+probs."""
    logits = model(imgs_e, imgs_v)
    sub = logits[:, model_cols]                      # (B, n_ext)
    probs = torch.softmax(sub, dim=1)                # renormalised over present classes
    preds = probs.argmax(dim=1)
    return preds, probs


@torch.no_grad()
def evaluate_at_angle(model, loader, device, model_cols, angle):
    """Accuracy + (preds, labels, probs) at a single rotation angle, with class collapse."""
    all_preds, all_labels, all_probs = [], [], []
    for imgs_e, imgs_v, labels in loader:
        if angle != 0:
            imgs_e = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_e])
            imgs_v = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_v])
        imgs_e, imgs_v = imgs_e.to(device), imgs_v.to(device)
        preds, probs = _collapsed_preds_probs(model, imgs_e, imgs_v, model_cols)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    probs = np.array(all_probs)
    acc = 100.0 * (preds == labels).mean()
    return acc, preds, labels, probs


def main():
    ap = argparse.ArgumentParser(description="Zero-shot external rotation-robustness eval")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True, help="External ImageFolder root (class subdirs)")
    ap.add_argument("--dataset", required=True, help="Name tag, e.g. isic2019_ext or ph2")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--model-classes", nargs="+", default=DEFAULT_MODEL_CLASSES,
                    help="Class order the checkpoint was trained on (default: 7 HAM classes).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.checkpoint, num_classes=len(args.model_classes), device=device)

    tf_e = get_efficientnet_transforms(image_size=224, train=False)
    tf_v = get_vit_transforms(image_size=224, train=False)
    ds = DualTransformDataset(args.data_dir, transform_e=tf_e, transform_v=tf_v)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=True)

    ext_classes = list(ds.classes)
    missing = [c for c in ext_classes if c not in args.model_classes]
    if missing:
        raise ValueError(f"External classes {missing} are not in --model-classes {args.model_classes}")
    model_cols = [args.model_classes.index(c) for c in ext_classes]
    print(f"External '{args.dataset}': {len(ds)} imgs, classes={ext_classes} -> model cols {model_cols}")

    src_prior = ham_source_priors(args.model_classes)[model_cols]  # aligned to ext_classes
    print(f"Source (HAM) priors over {ext_classes}: {np.round(src_prior, 4).tolist()}")

    # 24-angle sweep (every 15°): raw + prior-corrected accuracy. Prior correction re-weights the
    # collapsed softmax by (target_prior / source_prior) to counter class-prior shift, isolating how
    # much of the OOD accuracy drop is decision-threshold miscalibration versus feature failure.
    angles = list(range(0, 360, 15))
    rotation_scores, rotation_scores_corr = {}, {}
    detail0 = None
    ratio = None
    tgt_prior = None
    for angle in tqdm(angles, desc=f"{args.dataset} rotation sweep"):
        acc, preds, labels, probs = evaluate_at_angle(model, loader, device, model_cols, angle)
        rotation_scores[angle] = float(acc)
        if ratio is None:
            tgt_counts = np.bincount(labels, minlength=len(ext_classes)).astype(np.float64)
            tgt_prior = tgt_counts / max(tgt_counts.sum(), 1)
            ratio = np.divide(tgt_prior, src_prior, out=np.zeros_like(tgt_prior), where=src_prior > 0)
        probs_adj = probs * ratio[None, :]
        probs_adj = probs_adj / np.clip(probs_adj.sum(axis=1, keepdims=True), 1e-12, None)
        preds_adj = probs_adj.argmax(axis=1)
        rotation_scores_corr[angle] = float(100.0 * (preds_adj == labels).mean())
        if angle == 0:
            f1 = float(f1_score(labels, preds, average="weighted"))
            f1_adj = float(f1_score(labels, preds_adj, average="weighted"))
            bal = float(100.0 * balanced_accuracy_score(labels, preds))
            bal_adj = float(100.0 * balanced_accuracy_score(labels, preds_adj))
            ece = float(compute_ece(labels, probs))
            per_class_auc = {}
            for j, c in enumerate(ext_classes):
                try:
                    per_class_auc[c] = float(roc_auc_score((labels == j).astype(int), probs[:, j]))
                except Exception:
                    per_class_auc[c] = float("nan")
            detail0 = {
                "acc_0": float(acc), "acc_0_prior_corrected": rotation_scores_corr[0],
                "balanced_acc_0": bal, "balanced_acc_0_prior_corrected": bal_adj,
                "f1_0": f1, "f1_0_prior_corrected": f1_adj,
                "ece_0": ece, "per_class_auc": per_class_auc,
                "target_prior": tgt_prior.tolist(), "source_prior": src_prior.tolist(),
            }
            np.savez(os.path.join(args.out_dir, f"{args.dataset}_probs0.npz"),
                     probs=probs, labels=labels, classes=np.array(ext_classes))

    def _rrd(scores):
        a0 = scores[0]
        if a0 <= 0:
            return None, None
        rc = max((a0 - scores[a]) / a0 * 100 for a in CARDINAL)
        r24 = max((a0 - v) / a0 * 100 for k, v in scores.items() if k != 0)
        return rc, r24

    rrd_cardinal, rrd_24 = _rrd(rotation_scores)
    rrd_cardinal_corr, rrd_24_corr = _rrd(rotation_scores_corr)
    worst_angle = min(rotation_scores, key=rotation_scores.get)

    out = {
        "dataset": args.dataset,
        "checkpoint": args.checkpoint,
        "external_classes": ext_classes,
        "n_samples": len(ds),
        "rotation_scores": {str(k): v for k, v in rotation_scores.items()},
        "rotation_scores_prior_corrected": {str(k): v for k, v in rotation_scores_corr.items()},
        "rrd_cardinal": rrd_cardinal,
        "rrd_24": rrd_24,
        "rrd_cardinal_prior_corrected": rrd_cardinal_corr,
        "rrd_24_prior_corrected": rrd_24_corr,
        "worst_angle": int(worst_angle),
        **(detail0 or {}),
    }
    out_path = os.path.join(args.out_dir, f"{args.dataset}_external_results.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n[{args.dataset}] acc@0deg raw={rotation_scores[0]:.2f}%  prior-corrected={rotation_scores_corr[0]:.2f}%  "
          f"balanced={detail0['balanced_acc_0']:.2f}%->{detail0['balanced_acc_0_prior_corrected']:.2f}%  "
          f"RRD_24 raw={rrd_24:.2f}% corr={rrd_24_corr:.2f}%")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
