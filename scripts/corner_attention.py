"""Does a model look at the corners that rotation exposes? Grad-CAM mass on the filled corner regions.

For each fusion-family checkpoint (EfficientNet branch Grad-CAM, as in visualize_stn_gradcam.py), each
test image is rotated by an oblique angle under the grey (mean_nearest, standard) and black
(black_nearest, training-matched) protocols of eval_rotation_protocols.py. The corner region is the part
of the network input that is fill rather than image: the rotated support mask, warped through the model's
own STN when it has one. Reported per checkpoint x protocol x angle:

  cam_corner_frac   share of (ReLU) Grad-CAM mass inside the corner region, averaged over images
  area_corner_frac  share of the image area that is corner (the value a spatially uniform map would give)
  enrichment        cam_corner_frac / area_corner_frac  (>1 = corners attract more attention than their area)
  ..._changed       the same, restricted to images whose prediction differs from the 0-degree prediction

Usage (cloud job):
  python scripts/corner_attention.py --test-dir /data/ham_lesion/test \
      --run full_s1=fusion-stn=ckpt/full_s1.pth --run nostnmix_s1=fusion=ckpt/nostnmix_s1.pth --out out/metrics.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from eval_rotation_protocols import load_split, make_inputs, rotate, disk_mask  # noqa: E402

PROTOCOLS = ["mean_nearest", "black_nearest"]


def forward_with_fmap(model, xe, xv):
    """Fusion forward (with or without STN) returning logits, the EfficientNet feature map and the
    sampling grid the STN applied (None without STN)."""
    grid = None
    if getattr(model, "stn_enabled", False):
        theta = model.stn_loc(xe).view(-1, 2, 3)
        grid = F.affine_grid(theta, xe.size(), align_corners=False)
        xe = F.grid_sample(xe, grid, align_corners=False)
        xv = F.grid_sample(xv, F.affine_grid(theta, xv.size(), align_corners=False), align_corners=False)
    fmap = model.efficientnet.extract_features(xe)
    ef = fmap.mean([2, 3])
    vt = model.vit(pixel_values=xv).last_hidden_state
    vf = vt[:, 0, :] if getattr(model, "vit_pool", "mean") == "cls" else vt.mean(dim=1)
    ef_p, vf_p = model.ef_proj(ef), model.vf_proj(vf)
    g = model.gate(torch.cat([ef_p, vf_p], dim=1))
    logits = model.classifier(torch.cat([g * ef_p, (1.0 - g) * vf_p], dim=1))
    return logits, fmap, grid


def cam_batch(model, xe, xv):
    """Per-image Grad-CAM (224x224, unnormalised ReLU map), predictions and the STN grid."""
    with torch.enable_grad():
        logits, fmap, grid = forward_with_fmap(model, xe, xv)
        fmap.retain_grad()
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()   # samples are independent in eval mode
    w = fmap.grad.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=xe.shape[-2:], mode="bilinear", align_corners=False)
    return cam.detach(), pred.detach(), (grid.detach() if grid is not None else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=MODE=CKPT")
    ap.add_argument("--angles", nargs="+", type=float, default=[15, 30, 45])
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, imgs, labels = load_split(a.test_dir)
    mask = disk_mask(device)
    report = {"angles": a.angles, "protocols": PROTOCOLS, "n": int(len(labels)), "runs": {}}
    for spec in a.run:
        name, mode, path = spec.split("=", 2)
        t0 = time.time()
        model = T.build_model(mode, num_classes=len(classes), fusion_dim=512, stn_enabled=(mode == "fusion-stn"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        del ck
        res = {}
        for proto in PROTOCOLS:
            res[proto] = {}
            for ang in a.angles:
                cf, af, ch = [], [], []
                for i in range(0, imgs.size(0), a.bs):
                    x01 = imgs[i:i + a.bs].to(device).float() / 255.0
                    with torch.no_grad():
                        xe0, xv0 = make_inputs(x01, 0.0, proto, mask)
                        p0 = forward_with_fmap(model, xe0, xv0)[0].argmax(1)
                    xe, xv = make_inputs(x01, ang, proto, mask)
                    xe.requires_grad_(True)   # lets autograd reach the feature map with frozen weights
                    cam, pred, grid = cam_batch(model, xe, xv)
                    support = rotate(torch.ones_like(x01[:, :1]), ang, "nearest")   # 1 = image, 0 = fill
                    if grid is not None:
                        support = F.grid_sample(support, grid, align_corners=False)
                    corner = (support < 0.5).float()
                    mass = cam.sum(dim=[1, 2, 3]).clamp_min(1e-12)
                    cf.append(((cam * corner).sum(dim=[1, 2, 3]) / mass).cpu())
                    af.append(corner.mean(dim=[1, 2, 3]).cpu())
                    ch.append((pred != p0).cpu())
                cf, af, ch = torch.cat(cf).numpy(), torch.cat(af).numpy(), torch.cat(ch).numpy()
                r = {"cam_corner_frac": float(cf.mean()), "area_corner_frac": float(af.mean()),
                     "enrichment": float(cf.mean() / max(af.mean(), 1e-9)), "n_changed": int(ch.sum())}
                if ch.any():
                    r["cam_corner_frac_changed"] = float(cf[ch].mean())
                    r["enrichment_changed"] = float(cf[ch].mean() / max(af[ch].mean(), 1e-9))
                res[proto][str(ang)] = r
                print(f"  {name:12s} {proto:13s} {ang:5.1f}  cam {r['cam_corner_frac']:.3f}  area {r['area_corner_frac']:.3f}"
                      f"  enrich {r['enrichment']:.2f}  changed {r['n_changed']}", flush=True)
        report["runs"][name] = {"mode": mode, "results": res}
        print(f"== {name} [{time.time() - t0:.0f}s]", flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
