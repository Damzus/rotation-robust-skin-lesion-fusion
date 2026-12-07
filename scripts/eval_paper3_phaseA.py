"""
Paper 3 (CMIG revision) — per-image rotation evaluation with a corner-artefact control.

Two reviewer-facing gaps are closed here, on the existing checkpoints, without retraining:

  1. Confidence intervals. The six-seed paired t-tests treat each seed's accuracy as one number;
     a reader cannot see the sampling uncertainty over the 2,003 validation images. This script
     saves the per-image softmax output at every test angle, so paired bootstrap intervals over
     images (and over seeds x images) can be computed offline.

  2. Corner artefact. Test-time rotation is applied to the normalised tensor with fill 0, so at
     non-cardinal angles the corners are filled with the normalisation mean while at cardinal
     angles they are not. Part of the intermediate-angle dip could therefore be a reaction to
     the filled corners rather than to orientation. The "disk" condition masks every image,
     at every angle including 0, to the inscribed circle, so all orientations expose exactly
     the same support and the corners are identical. If the dip survives the mask, it is an
     orientation effect.

The "standard" condition reproduces the protocol behind Table I exactly (fp32, tensor rotation,
fill 0, 24 angles at 15-degree steps), so acc@0 doubles as a sanity check against the paper.

Usage:
  python scripts/eval_paper3_phaseA.py --checkpoints A.pth B.pth --tags tagA tagB \
      --val-dir data/val --out-dir runs/phaseA
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train import DualTransformDataset
from scripts.ensemble_inference import load_model
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

CONDITIONS = ("standard", "disk", "black")

# "black" fills the exposed corners with pixel value 0 (black) instead of the normalisation mean.
# Training augmentation (RandomRotation on the PIL image) fills with black in both arms, whereas
# the consistency term and the standard protocol rotate the normalised tensor and fill with the
# mean -- a corner appearance only the consistency arm meets in training. Black is the fill both
# arms have seen. In normalised units black is -mean/std per channel.
BLACK_E = [-m / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
BLACK_V = [-1.0, -1.0, -1.0]   # ViT branch normalises with mean 0.5, std 0.5


def disk_mask(size, device):
    """(1,1,H,W) mask of the circle inscribed in the image frame."""
    c = (size - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device),
                            indexing="ij")
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (size / 2.0) ** 2).float()[None, None]


def sorted_dataset(val_dir):
    """DualTransformDataset with a deterministic (sorted) sample order, so outputs from
    different checkpoints and jobs line up image-for-image."""
    ds = DualTransformDataset(val_dir,
                              transform_e=get_efficientnet_transforms(image_size=224, train=False),
                              transform_v=get_vit_transforms(image_size=224, train=False))
    order = sorted(range(len(ds.image_paths)), key=lambda i: ds.image_paths[i])
    ds.image_paths = [ds.image_paths[i] for i in order]
    ds.labels = [ds.labels[i] for i in order]
    return ds


@torch.no_grad()
def probs_at(model, loader, device, theta, mask, black=False):
    """Softmax outputs for every image rotated by theta; mask (or None) applied after rotation.
    Interpolation is torchvision's default (nearest), as in the protocol behind Table I."""
    out = []
    for imgs_e, imgs_v, _ in loader:
        imgs_e, imgs_v = imgs_e.to(device), imgs_v.to(device)
        if theta:
            imgs_e = transforms.functional.rotate(imgs_e, theta, fill=BLACK_E if black else None)
            imgs_v = transforms.functional.rotate(imgs_v, theta, fill=BLACK_V if black else None)
        if mask is not None:
            imgs_e, imgs_v = imgs_e * mask, imgs_v * mask
        out.append(torch.softmax(model(imgs_e, imgs_v), dim=1).cpu())
    return torch.cat(out).numpy()


def rrd(scores):
    a0 = scores[0]
    return max((a0 - v) / a0 * 100 for k, v in scores.items() if k != 0)


def main():
    ap = argparse.ArgumentParser(description="Paper 3 per-image rotation eval + corner control")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", required=True, help="One output name per checkpoint")
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--angle-step", type=int, default=15)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Smoke test: first N images only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if len(args.tags) != len(args.checkpoints):
        ap.error("--tags must match --checkpoints one-to-one")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    conditions = [c for c in args.conditions.split(",") if c]
    angles = list(range(0, 360, args.angle_step))

    ds = sorted_dataset(args.val_dir)
    if args.limit:
        ds.image_paths, ds.labels = ds.image_paths[:args.limit], ds.labels[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=True)
    labels = np.asarray(ds.labels)
    rel_paths = [os.path.relpath(p, args.val_dir).replace(os.sep, "/") for p in ds.image_paths]
    mask = disk_mask(224, device)

    for ckpt, tag in zip(args.checkpoints, args.tags):
        # Skip checkpoints finished before a preemption restarted the job (persistent mount).
        if os.path.exists(os.path.join(args.out_dir, f"{tag}.json")):
            print(f"[{tag}] already done, skipping")
            continue
        model = load_model(ckpt, num_classes=len(ds.classes), device=device)
        probs = np.zeros((len(conditions), len(angles), len(ds), len(ds.classes)), dtype=np.float16)
        summary = {"checkpoint": ckpt, "tag": tag, "n_samples": len(ds), "conditions": {}}
        for ci, cond in enumerate(conditions):
            scores = {}
            for ai, theta in enumerate(angles):
                p = probs_at(model, loader, device, theta, mask if cond == "disk" else None,
                             black=(cond == "black"))
                probs[ci, ai] = p
                scores[theta] = float(100.0 * (p.argmax(1) == labels).mean())
            worst = min(scores, key=scores.get)
            summary["conditions"][cond] = {
                "acc_0": scores[0], "rrd_24": rrd(scores), "worst_angle": int(worst),
                "rotation_scores": {str(k): v for k, v in scores.items()},
            }
            print(f"[{tag}] {cond:8} acc@0={scores[0]:.2f}%  RRD_24={rrd(scores):.2f}%  "
                  f"worst={worst} ({scores[worst]:.2f}%)")
        np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), probs=probs, labels=labels,
                            paths=np.asarray(rel_paths), angles=np.asarray(angles),
                            conditions=np.asarray(conditions), classes=np.asarray(ds.classes))
        with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
