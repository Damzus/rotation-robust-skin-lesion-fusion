"""
Ensemble inference: Load multiple trained models and average predictions.
Usage: python scripts/ensemble_inference.py --checkpoints path1 path2 path3 --val-dir data/val
"""

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.skin_lesion_model import SkinLesionModel
from scripts.train import DualTransformDataset, compute_ece
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, precision_recall_fscore_support
)


def load_model(checkpoint_path, num_classes=7, fusion_dim=512, device='cuda'):
    """Load a trained SkinLesionModel from checkpoint, auto-detecting STN."""
    ckpt = torch.load(checkpoint_path, map_location=device)

    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        state_dict = ckpt['model_state']
    else:
        state_dict = ckpt

    stn_present = any('stn_loc' in key for key in state_dict.keys())
    if stn_present:
        print(f"  ↳ {checkpoint_path}: STN detected, enabling STN")

    model = SkinLesionModel(num_classes=num_classes, fusion_dim=fusion_dim, stn_enabled=stn_present)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def ensemble_predict(models, imgs_e_batch, imgs_v_batch):
    """Average softmax probabilities across all models."""
    probs_list = []
    with torch.no_grad():
        for model in models:
            logits = model(imgs_e_batch, imgs_v_batch)
            probs_list.append(torch.softmax(logits, dim=1))
    return torch.stack(probs_list, dim=0).mean(dim=0)


def evaluate_ensemble(models, val_loader, device, classes):
    """Evaluate ensemble: accuracy, F1, per-class AUC, ECE, confusion matrix."""
    all_preds, all_labels, all_probs = [], [], []

    for imgs_e, imgs_v, labels in tqdm(val_loader, desc="Ensemble eval"):
        imgs_e, imgs_v, labels = imgs_e.to(device), imgs_v.to(device), labels.to(device)
        avg_probs = ensemble_predict(models, imgs_e, imgs_v)
        preds = avg_probs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(avg_probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = 100.0 * (all_preds == all_labels).mean()
    f1 = f1_score(all_labels, all_preds, average='weighted')
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    ece = compute_ece(all_labels, all_probs)

    # Per-class AUC
    per_class_auc = {}
    for cls in range(all_probs.shape[1]):
        cls_true = (all_labels == cls).astype(int)
        try:
            auc = float(roc_auc_score(cls_true, all_probs[:, cls]))
        except Exception:
            auc = float('nan')
        per_class_auc[classes[cls]] = auc

    print(f"\n{'='*55}")
    print(f"Ensemble Accuracy : {accuracy:.2f}%")
    print(f"Weighted F1       : {f1:.4f}")
    print(f"Precision         : {precision:.4f}")
    print(f"Recall            : {recall:.4f}")
    print(f"ECE               : {ece:.4f}")
    print("Per-class ROC-AUC :")
    for cls_name, auc in per_class_auc.items():
        print(f"  {cls_name}: {auc:.4f}")
    print(f"{'='*55}\n")

    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'ece': ece,
        'per_class_auc': per_class_auc,
        'preds': all_preds,
        'labels': all_labels,
        'probs': all_probs,
    }


def evaluate_ensemble_rotation(models, val_loader, device, angles):
    """Evaluate ensemble accuracy at each rotation angle."""
    rotation_scores = {}
    for angle in angles:
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs_e, imgs_v, labels in val_loader:
                imgs_e_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_e])
                imgs_v_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_v])
                imgs_e_rot, imgs_v_rot = imgs_e_rot.to(device), imgs_v_rot.to(device)
                avg_probs = ensemble_predict(models, imgs_e_rot, imgs_v_rot)
                preds = avg_probs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        acc = 100.0 * (np.array(all_preds) == np.array(all_labels)).mean()
        rotation_scores[angle] = float(acc)
        print(f"  Rotation {angle:>3}°: {acc:.2f}%")
    return rotation_scores


def plot_confusion_matrix(cm, classes, out_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_rotation_curve(rotation_scores, out_path):
    xs = sorted(rotation_scores.keys())
    ys = [rotation_scores[x] for x in xs]
    plt.figure()
    plt.plot(xs, ys, marker='o')
    plt.xlabel('Rotation angle (deg)')
    plt.ylabel('Accuracy (%)')
    plt.title('Ensemble Accuracy vs Rotation')
    plt.grid(True)
    plt.savefig(out_path)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ensemble inference from multiple checkpoints")
    parser.add_argument('--checkpoints', type=str, nargs='+', required=True)
    parser.add_argument('--val-dir', type=str, default='data/val')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--out-dir', type=str, default='runs/ensemble')
    parser.add_argument('--eval-rotation', action='store_true', help='Also evaluate rotation robustness')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device: {device}")

    print(f"Loading {len(args.checkpoints)} models...")
    models = []
    for ckpt_path in args.checkpoints:
        model = load_model(ckpt_path, device=device)
        models.append(model)
        print(f"  Loaded {ckpt_path}")

    print(f"\nLoading validation data from {args.val_dir}...")
    transform_e = get_efficientnet_transforms(image_size=224, train=False)
    transform_v = get_vit_transforms(image_size=224, train=False)

    val_ds = DualTransformDataset(args.val_dir, transform_e=transform_e, transform_v=transform_v)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                            shuffle=False, pin_memory=True)

    classes = val_ds.classes
    results = evaluate_ensemble(models, val_loader, device, classes)

    # Confusion matrix
    cm = confusion_matrix(results['labels'], results['preds'])
    plot_confusion_matrix(cm, classes, os.path.join(args.out_dir, 'confusion_ensemble.png'))
    print(f"Confusion matrix saved to {args.out_dir}/confusion_ensemble.png")

    # Rotation evaluation
    rotation_scores = {}
    if args.eval_rotation:
        print("\nRotation robustness evaluation (every 15°):")
        angles = list(range(0, 360, 15))
        rotation_scores = evaluate_ensemble_rotation(models, val_loader, device, angles)
        plot_rotation_curve(rotation_scores, os.path.join(args.out_dir, 'rotation_ensemble.png'))
        acc_0 = rotation_scores.get(0, 0)
        if acc_0 > 0:
            rrd_max = max((acc_0 - a) / acc_0 * 100 for a in rotation_scores.values())
            print(f"Max RRD: {rrd_max:.2f}%")

    # Save JSON results (exclude large arrays)
    out = {
        'accuracy': results['accuracy'],
        'f1': results['f1'],
        'precision': results['precision'],
        'recall': results['recall'],
        'ece': results['ece'],
        'per_class_auc': results['per_class_auc'],
        'confusion_matrix': cm.tolist(),
        'rotation_scores': rotation_scores,
    }
    with open(os.path.join(args.out_dir, 'ensemble_results.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f"Results saved to {args.out_dir}/ensemble_results.json")
