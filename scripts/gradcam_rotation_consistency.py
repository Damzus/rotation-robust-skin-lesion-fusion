"""
Paper 3 (CMIG revision) — does consistency training make the model *look* at the same place
regardless of orientation?

Accuracy curves show that predictions are more stable under rotation; they do not show why.
This script measures the spatial counterpart. For each image and each test angle theta:

  1. the input is rotated by theta (same tensor rotation as the accuracy protocol);
  2. Grad-CAM is computed on the EfficientNet feature map w.r.t. the predicted class;
  3. because that map lives in the STN-canonicalised frame, it is warped back to the input frame
     with the inverse of the predicted STN affine;
  4. it is rotated by -theta into the upright frame and compared with the theta=0 map
     (Pearson correlation inside the inscribed disk, the only region present at every angle).

A rotation-consistent model should give correlations near 1 at every angle. Results are paired
by seed (lambda=0 vs lambda=0.05) so they can be tested the same way as Table I.

Scope: Grad-CAM covers the EfficientNet branch only; the ViT branch has no spatial feature map
of the same kind and is not visualised.

Usage:
  python scripts/gradcam_rotation_consistency.py --checkpoints A.pth B.pth --tags tagA tagB \
      --val-dir data/val --out-dir runs/gradcam [--save-maps-for tagA tagB]
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.ensemble_inference import load_model
from scripts.eval_paper3_phaseA import disk_mask, sorted_dataset

ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
MAP_SIZE = 112   # resolution of the maps saved for the figure


def stratified_indices(labels, per_class):
    """First `per_class` images of each class in sorted-path order: deterministic and balanced."""
    idx = []
    for c in sorted(set(labels)):
        idx.extend([i for i, l in enumerate(labels) if l == c][:per_class])
    return idx


def forward_with_fmap(model, x_e, x_v):
    """SkinLesionModel forward that also returns the EfficientNet feature map and STN affine."""
    theta = None
    if getattr(model, "stn_enabled", False):
        theta = model.stn_loc(x_e).view(-1, 2, 3)
        x_e = F.grid_sample(x_e, F.affine_grid(theta, x_e.size(), align_corners=False),
                            align_corners=False)
        x_v = F.grid_sample(x_v, F.affine_grid(theta, x_v.size(), align_corners=False),
                            align_corners=False)
    fmap = model.efficientnet.extract_features(x_e)
    fmap.retain_grad()
    ef_p = model.ef_proj(fmap.mean([2, 3]))
    hidden = model.vit(pixel_values=x_v).last_hidden_state
    vf_p = model.vf_proj(hidden[:, 0, :] if model.vit_pool == "cls" else hidden.mean(dim=1))
    g = model.gate(torch.cat([ef_p, vf_p], dim=1))
    logits = model.classifier(torch.cat([g * ef_p, (1.0 - g) * vf_p], dim=1))
    return logits, fmap, theta


def to_input_frame(cam, theta):
    """Warp a map from the STN output frame back to the input frame (inverse affine)."""
    if theta is None:
        return cam
    full = torch.cat([theta, theta.new_tensor([0.0, 0.0, 1.0]).expand(len(theta), 1, 3)], dim=1)
    inv = torch.linalg.inv(full)[:, :2, :]
    return F.grid_sample(cam, F.affine_grid(inv, cam.size(), align_corners=False),
                         align_corners=False)


def gradcam_batch(model, x_e, x_v):
    """Batched Grad-CAM (eval mode: samples are independent, so one backward serves all)."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits, fmap, theta = forward_with_fmap(model, x_e, x_v)
        preds = logits.argmax(1)
        logits.gather(1, preds[:, None]).sum().backward()
    weights = fmap.grad.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((weights * fmap).sum(dim=1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x_e.shape[-2:], mode="bilinear", align_corners=False)
    cam = to_input_frame(cam, None if theta is None else theta.detach())
    return cam, preds.detach()


def masked_pearson(a, b, mask):
    """Row-wise Pearson correlation of (B,1,H,W) maps inside mask; NaN where a map is flat."""
    m = mask.flatten().bool()
    a = a.flatten(1)[:, m]
    b = b.flatten(1)[:, m]
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    den = a.norm(dim=1) * b.norm(dim=1)
    r = (a * b).sum(1) / den
    r[den == 0] = float("nan")
    return r


def main():
    ap = argparse.ArgumentParser(description="Paper 3 Grad-CAM rotation consistency")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--save-maps-for", nargs="*", default=[],
                    help="Tags whose aligned maps are saved (downsampled) for the figure")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if len(args.tags) != len(args.checkpoints):
        ap.error("--tags must match --checkpoints one-to-one")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    ds = sorted_dataset(args.val_dir)
    idx = stratified_indices(ds.labels, args.per_class)
    labels = np.asarray([ds.labels[i] for i in idx])
    rel_paths = [os.path.relpath(ds.image_paths[i], args.val_dir).replace(os.sep, "/") for i in idx]
    mask = disk_mask(224, device)[0]

    for ckpt, tag in zip(args.checkpoints, args.tags):
        model = load_model(ckpt, num_classes=len(ds.classes), device=device)
        for p in model.parameters():
            p.requires_grad_(True)
        corr = np.full((len(ANGLES), len(idx)), np.nan, dtype=np.float32)
        preds_all = np.zeros((len(ANGLES), len(idx)), dtype=np.int64)
        keep = tag in args.save_maps_for
        maps = np.zeros((len(ANGLES), len(idx), MAP_SIZE, MAP_SIZE), dtype=np.float16) if keep else None

        for start in range(0, len(idx), args.batch_size):
            batch = [ds[i] for i in idx[start:start + args.batch_size]]
            x_e = torch.stack([b[0] for b in batch]).to(device)
            x_v = torch.stack([b[1] for b in batch]).to(device)
            sl = slice(start, start + len(batch))
            ref = None
            for ai, theta in enumerate(ANGLES):
                xe = transforms.functional.rotate(x_e, theta) if theta else x_e
                xv = transforms.functional.rotate(x_v, theta) if theta else x_v
                cam, preds = gradcam_batch(model, xe, xv)
                if theta:
                    cam = transforms.functional.rotate(cam, -theta)
                if ref is None:
                    ref = cam
                corr[ai, sl] = masked_pearson(cam, ref, mask).cpu().numpy()
                preds_all[ai, sl] = preds.cpu().numpy()
                if keep:
                    m = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None]
                    maps[ai, sl] = F.interpolate(m, size=(MAP_SIZE, MAP_SIZE), mode="bilinear",
                                                 align_corners=False)[:, 0].cpu().numpy()

        per_angle = {str(a): float(np.nanmean(corr[ai])) for ai, a in enumerate(ANGLES)}
        non_zero = [np.nanmean(corr[ai]) for ai, a in enumerate(ANGLES) if a]
        summary = {
            "checkpoint": ckpt, "tag": tag, "n_images": len(idx), "angles": ANGLES,
            "mean_corr_by_angle": per_angle,
            "mean_corr_rotated": float(np.mean(non_zero)),
            "pred_agreement_rotated": float((preds_all[1:] == preds_all[0]).mean()),
            "acc_0": float(100.0 * (preds_all[0] == labels).mean()),
        }
        print(f"[{tag}] mean CAM corr (rotated)={summary['mean_corr_rotated']:.3f}  "
              f"pred agreement={summary['pred_agreement_rotated']:.3f}  acc@0={summary['acc_0']:.2f}%")
        save = dict(corr=corr, preds=preds_all, labels=labels, paths=np.asarray(rel_paths),
                    angles=np.asarray(ANGLES))
        if keep:
            save["maps"] = maps
        np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **save)
        with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
