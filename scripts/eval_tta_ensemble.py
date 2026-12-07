"""
Paper 3 — measure the accuracy/robustness of TTA and ensembling on this paper's own checkpoints.

The manuscript currently justifies its headline claim (single-pass consistency removes a six- to
eighteen-fold inference overhead) by citing the prior hybrid model's reported TTA/ensemble results.
That number is unverifiable for a reader. This script measures it directly instead.

Neither existing script covers the needed case: tta_infer.py averages TTA views only at the
canonical orientation, and ensemble_inference.py sweeps rotations but has no TTA. Here both compose
-- for every test rotation theta in the 24-angle grid, the image is rotated by theta, each TTA view
is then applied on top, softmax outputs are averaged over views *and* over ensemble members, and
accuracy is recorded. RRD is computed from that curve, so the resulting numbers are directly
comparable to the single-pass RRD_24 in Table I.

Note the expected interaction: TTA over cardinal rotations {0,90,180,270} makes the averaged
prediction exactly invariant at cardinal *test* angles (the view set is closed under those
rotations) while leaving intermediate angles unprotected -- the same cardinal-vs-continuous effect
the paper reports for the training objective.

Usage:
  python scripts/eval_tta_ensemble.py --checkpoints A.pth [B.pth C.pth] \
      --val-dir data/val --out-dir runs/tta/<tag> --tta-angles 0,90,180,270 --hflip --vflip
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.ensemble_inference import load_model
from scripts.eval_paper3_phaseA import BLACK_E, BLACK_V, sorted_dataset

CARDINAL = [45, 90, 135, 180, 270]


def build_views(tta_angles, hflip, vflip):
    """(angle, hflip, vflip) triples. Empty tta_angles and no flips => single canonical view.

    The view set is additive, not a cross product: the reference six-view scheme is
    {0, 90, 180, 270, hflip, vflip}, i.e. four rotations plus two flips of the upright image --
    six forward passes, not the twenty-four a cross product would give.
    """
    views = [(a, False, False) for a in (tta_angles or [0])]
    if hflip:
        views.append((0, True, False))
    if vflip:
        views.append((0, False, True))
    return views


def apply_view(imgs, angle, hflip, vflip):
    out = imgs
    if angle:
        out = transforms.functional.rotate(out, angle)
    if hflip:
        out = transforms.functional.hflip(out)
    if vflip:
        out = transforms.functional.vflip(out)
    return out


@torch.no_grad()
def accuracy_at(models, loader, device, views, theta, black_fill=False):
    """Rotate the batch by theta, average softmax over TTA views and ensemble members.
    black_fill fills the corners exposed by theta with black instead of the normalisation mean
    (see eval_paper3_phaseA.py); the TTA views are cardinal/flips and expose no corners."""
    labels_all, preds_all = [], []
    for imgs_e, imgs_v, labels in loader:
        imgs_e, imgs_v = imgs_e.to(device), imgs_v.to(device)
        if theta:
            imgs_e = transforms.functional.rotate(imgs_e, theta, fill=BLACK_E if black_fill else None)
            imgs_v = transforms.functional.rotate(imgs_v, theta, fill=BLACK_V if black_fill else None)
        acc_probs = None
        for angle, hf, vf in views:
            ve = apply_view(imgs_e, angle, hf, vf)
            vv = apply_view(imgs_v, angle, hf, vf)
            for model in models:
                probs = torch.softmax(model(ve, vv), dim=1)
                acc_probs = probs if acc_probs is None else acc_probs + probs
        preds = (acc_probs / (len(views) * len(models))).argmax(dim=1)
        labels_all.append(labels.numpy())
        preds_all.append(preds.cpu().numpy())
    labels_all = np.concatenate(labels_all)
    preds_all = np.concatenate(preds_all)
    return 100.0 * (preds_all == labels_all).mean(), labels_all, preds_all


def main():
    ap = argparse.ArgumentParser(description="TTA/ensemble rotation evaluation for Paper 3")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tta-angles", default="", help="Comma list, e.g. 0,90,180,270. Empty = no TTA.")
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--vflip", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--black-fill", action="store_true",
                    help="Fill corners exposed by the test rotation with black (fair-fill protocol)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Low-priority nodes are preempted and the whole job restarts; the output directory is a
    # persistent mount, so an evaluation that already finished is not repeated.
    if os.path.exists(os.path.join(args.out_dir, "tta_ensemble_results.json")):
        print(f"already done, skipping: {args.out_dir}")
        return
    device = torch.device(args.device)

    tta_angles = [int(a) for a in args.tta_angles.split(",") if a.strip()]
    views = build_views(tta_angles, args.hflip, args.vflip)

    # Sorted order so per-image predictions line up with the Phase A outputs.
    ds = sorted_dataset(args.val_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=True)

    models = [load_model(c, num_classes=len(ds.classes), device=device) for c in args.checkpoints]
    passes = len(views) * len(models)
    print(f"{len(models)} model(s) x {len(views)} view(s) = {passes} forward passes/prediction")

    rotation_scores, f1_0, preds_by_angle = {}, None, []
    for theta in range(0, 360, 15):
        acc, labels, preds = accuracy_at(models, loader, device, views, theta, args.black_fill)
        rotation_scores[theta] = float(acc)
        preds_by_angle.append(preds)
        if theta == 0:
            f1_0 = float(f1_score(labels, preds, average="weighted"))
        print(f"  theta={theta:3d}  acc={acc:.2f}%")

    a0 = rotation_scores[0]
    rrd_24 = max((a0 - v) / a0 * 100 for k, v in rotation_scores.items() if k != 0)
    rrd_card = max((a0 - rotation_scores[k]) / a0 * 100 for k in CARDINAL)
    preds_by_angle = np.stack(preds_by_angle)             # (angles, images)
    flip_rate = float((preds_by_angle[1:] != preds_by_angle[0]).mean() * 100)
    np.savez_compressed(os.path.join(args.out_dir, "predictions.npz"), preds=preds_by_angle,
                        labels=labels, angles=np.arange(0, 360, 15),
                        paths=np.asarray([os.path.relpath(p, args.val_dir).replace(os.sep, "/")
                                          for p in ds.image_paths]))

    out = {
        "black_fill": args.black_fill,
        "flip_rate": flip_rate,
        "checkpoints": args.checkpoints,
        "n_models": len(models),
        "tta_views": [{"angle": a, "hflip": h, "vflip": v} for a, h, v in views],
        "passes_per_prediction": passes,
        "n_samples": len(ds),
        "acc_0": a0,
        "f1_0": f1_0,
        "rotation_scores": {str(k): v for k, v in rotation_scores.items()},
        "rrd_24": rrd_24,
        "rrd_cardinal": rrd_card,
        "worst_angle": int(min(rotation_scores, key=rotation_scores.get)),
    }
    path = os.path.join(args.out_dir, "tta_ensemble_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nacc@0={a0:.2f}%  F1={f1_0:.4f}  RRD_24={rrd_24:.2f}%  "
          f"RRD_cardinal={rrd_card:.2f}%  flip={flip_rate:.2f}%  ({passes} passes/prediction)")
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
