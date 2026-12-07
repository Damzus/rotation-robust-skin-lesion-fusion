"""Rotation-evaluation protocol study: is the oblique-angle accuracy drop real, or an
artefact of how rotated images are produced?

The standard sweep (train.evaluate_rotation_curve) rotates the NORMALISED tensor with
nearest-neighbour sampling, so the exposed corners take value 0 = the channel mean (grey).
Training augmentation (RandomRotation on PIL) instead fills corners with BLACK. Only the
cardinal angles (90/180/270) expose no corners and need no interpolation. This script
re-evaluates trained checkpoints under several protocols, all on the GPU:

  mean_nearest   rotate normalised tensor, nearest, mean-grey corners  (= standard protocol)
  black_nearest  rotate [0,1] image, nearest, black corners            (= training-time fill)
  black_bilinear rotate [0,1] image, bilinear, black corners
  black_bicubic  rotate [0,1] image, bicubic (clamped), black corners  (higher-order kernel, R1 #5)
  disk_bilinear  black_bilinear + inscribed-disk mask applied at EVERY angle incl. 0 deg, so all
                 angles share identical image support (no corner content at all)

Held-out fills (opt-in via --protocols; neither is a fixed fill of the random-fill training arms):
  white_nearest   rotate [0,1] image, nearest, white corners
  reflect_nearest rotate [0,1] image, nearest, corners filled by reflecting the image (no constant colour)

Per protocol: accuracy, balanced accuracy and melanoma recall per angle, agreement with the
protocol's own 0-deg prediction, RRDmax over 23 non-zero angles, and cardinal vs oblique means.
fp16 autocast is used for speed; mean_nearest is the reproduction check against the stored
fp32 sweep of the original run.

Optional --tta-protocols P [P ...]: additionally score six-view test-time augmentation
(identity, rot90, rot180, rot270, hflip, vflip; softmax averaged), applied on top of each
input angle of protocol P. The views are interpolation-free, so they add no corner content
beyond what protocol P already produced. Stored under "tta6_<P>".

Usage (cloud job):
  python scripts/eval_rotation_protocols.py --test-dir /data/ham_lesion/test \
      --run full_s2=fusion-stn=ckpt/full_s2.pth [--run ...] --out out/metrics.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402

EFF_MEAN, EFF_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # utils/transforms.py EfficientNet
VIT_MEAN, VIT_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)                # google/vit-base-patch16-224
PROTOCOLS = ["mean_nearest", "black_nearest", "black_bilinear", "black_bicubic", "disk_bilinear"]
HELDOUT_PROTOCOLS = ["white_nearest", "reflect_nearest"]
CARDINAL = {90.0, 180.0, 270.0}


def load_split(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    imgs, labels = [], []
    for ci, c in enumerate(classes):
        for fn in sorted(os.listdir(os.path.join(root, c))):
            im = Image.open(os.path.join(root, c, fn)).convert("RGB")
            if im.size != (224, 224):
                im = im.resize((224, 224), Image.BILINEAR)
            imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
            labels.append(ci)
    return classes, torch.stack(imgs), np.array(labels)   # uint8 [N,3,224,224]


def norm(x01, mean, std):
    m = torch.tensor(mean, device=x01.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x01.device).view(1, 3, 1, 1)
    return (x01 - m) / s


def rotate(x, angle_deg, mode, padding="zeros"):
    """Rotate a float batch about its centre; out-of-image samples become 0 (or per `padding`)."""
    if angle_deg % 360 == 0:
        return x
    a = math.radians(angle_deg)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0],
                          [math.sin(a), math.cos(a), 0.0]], device=x.device, dtype=x.dtype)
    grid = F.affine_grid(theta.unsqueeze(0).expand(x.size(0), 2, 3), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding, align_corners=False)


def disk_mask(device, size=224):
    yy, xx = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
    c = (size - 1) / 2
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (size / 2) ** 2).float().view(1, 1, size, size)


def make_inputs(x01, angle, protocol, mask):
    """Return (efficientnet_input, vit_input) for one protocol/angle."""
    if protocol == "mean_nearest":   # rotate already-normalised tensors -> corners = channel mean
        return (rotate(norm(x01, EFF_MEAN, EFF_STD), angle, "nearest"),
                rotate(norm(x01, VIT_MEAN, VIT_STD), angle, "nearest"))
    if protocol == "white_nearest":
        r = 1.0 - rotate(1.0 - x01, angle, "nearest")
        return norm(r, EFF_MEAN, EFF_STD), norm(r, VIT_MEAN, VIT_STD)
    if protocol == "reflect_nearest":
        r = rotate(x01, angle, "nearest", padding="reflection")
        return norm(r, EFF_MEAN, EFF_STD), norm(r, VIT_MEAN, VIT_STD)
    mode = {"black_nearest": "nearest", "black_bilinear": "bilinear",
            "black_bicubic": "bicubic", "disk_bilinear": "bilinear"}[protocol]
    r = rotate(x01, angle, mode)
    if protocol == "black_bicubic":
        r = r.clamp(0, 1)
    if protocol == "disk_bilinear":
        r = r * mask
    return norm(r, EFF_MEAN, EFF_STD), norm(r, VIT_MEAN, VIT_STD)


@torch.no_grad()
def predict(model, imgs_u8, angle, protocol, mask, device, bs=64):
    preds = []
    for i in range(0, imgs_u8.size(0), bs):
        x01 = imgs_u8[i:i + bs].to(device, non_blocking=True).float() / 255.0
        xe, xv = make_inputs(x01, angle, protocol, mask)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            preds.append(model(xe, xv).argmax(1).cpu())
    return torch.cat(preds).numpy()


TTA_VIEWS = (lambda x: x, lambda x: torch.rot90(x, 1, (2, 3)), lambda x: torch.rot90(x, 2, (2, 3)),
             lambda x: torch.rot90(x, 3, (2, 3)), lambda x: x.flip(3), lambda x: x.flip(2))


@torch.no_grad()
def predict_tta(model, imgs_u8, angle, protocol, mask, device, bs=64):
    """Six-view TTA prediction (mean softmax) for inputs rotated by `angle` under `protocol`."""
    preds = []
    for i in range(0, imgs_u8.size(0), bs):
        x01 = imgs_u8[i:i + bs].to(device, non_blocking=True).float() / 255.0
        xe, xv = make_inputs(x01, angle, protocol, mask)
        prob = 0
        for v in TTA_VIEWS:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                prob = prob + torch.softmax(model(v(xe), v(xv)).float(), 1)
        preds.append(prob.argmax(1).cpu())
    return torch.cat(preds).numpy()


def summarise(preds, labels, angles, mel):
    n_cls = int(labels.max()) + 1
    per = {}
    for ai, a in enumerate(angles):
        c = preds[ai] == labels
        rec = [float(c[labels == k].mean()) for k in range(n_cls)]
        per[str(a)] = {"acc": float(100 * c.mean()), "balanced_acc": float(100 * np.mean(rec)),
                       "mel_recall": rec[mel], "agreement_vs_0": float((preds[ai] == preds[0]).mean())}
    acc = np.array([per[str(a)]["acc"] for a in angles])
    card = [per[str(a)]["acc"] for a in angles if a in CARDINAL]
    obl = [per[str(a)]["acc"] for a in angles if a not in CARDINAL and a != 0]
    return {"per_angle": per, "acc_0": float(acc[0]), "rrd_max": float(((acc[0] - acc[1:]) / acc[0] * 100).max()),
            "worst_acc": float(acc.min()), "mean_acc": float(acc.mean()),
            "cardinal_mean_acc": float(np.mean(card)), "oblique_mean_acc": float(np.mean(obl)),
            "oblique_minus_cardinal": float(np.mean(obl) - np.mean(card)),
            "mean_agreement": float(np.mean([per[str(a)]["agreement_vs_0"] for a in angles[1:]])),
            "mel_recall_min": float(min(per[str(a)]["mel_recall"] for a in angles))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=MODE=CKPT")
    ap.add_argument("--rotation-step", type=int, default=15)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS, choices=PROTOCOLS + HELDOUT_PROTOCOLS,
                    help="single-pass protocols to score (default: all five)")
    ap.add_argument("--tta-protocols", nargs="*", default=[], choices=PROTOCOLS,
                    help="also score six-view TTA on top of these protocols (6x the cost per protocol)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, imgs, labels = load_split(args.test_dir)
    mel = classes.index("mel")
    angles = [float(a) for a in range(0, 360, args.rotation_step)]
    mask = disk_mask(device)
    imgs = imgs.to(device)   # ~300 MB as uint8
    print(f"test: {len(labels)} images, {len(angles)} angles, protocols {args.protocols}, tta {args.tta_protocols}")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    report = {"classes": classes, "angles": angles, "n": int(len(labels)), "protocols": args.protocols, "tta_protocols": args.tta_protocols, "runs": {}}
    for spec in args.run:
        name, mode, path = spec.split("=", 2)
        t0 = time.time()
        model = T.build_model(mode, num_classes=len(classes), fusion_dim=512, stn_enabled=(mode == "fusion-stn"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        del ck
        res, all_preds = {}, {}
        for p in args.protocols:
            preds = np.stack([predict(model, imgs, a, p, mask, device) for a in angles])
            all_preds[p] = preds.astype(np.int8)
            res[p] = summarise(preds, labels, angles, mel)
        for p in args.tta_protocols:
            preds = np.stack([predict_tta(model, imgs, a, p, mask, device) for a in angles])
            all_preds[f"tta6_{p}"] = preds.astype(np.int8)
            res[f"tta6_{p}"] = summarise(preds, labels, angles, mel)
        report["runs"][name] = {"mode": mode, "checkpoint": path, "protocols": res}
        np.savez_compressed(os.path.join(out_dir, f"protocol_preds_{name}.npz"), labels=labels, angles=angles, **all_preds)
        print(f"\n== {name} ({mode}) [{time.time() - t0:.0f}s]")
        print(f"   {'protocol':15s} {'acc0':>6s} {'RRDmax':>7s} {'worst':>6s} {'card':>6s} {'obliq':>6s} {'obl-card':>8s} {'agree':>6s}")
        for p in res:
            s = res[p]
            print(f"   {p:15s} {s['acc_0']:6.2f} {s['rrd_max']:7.2f} {s['worst_acc']:6.2f} {s['cardinal_mean_acc']:6.2f} "
                  f"{s['oblique_mean_acc']:6.2f} {s['oblique_minus_cardinal']:+8.2f} {s['mean_agreement']:6.3f}")
        del model
        torch.cuda.empty_cache()
        with open(args.out + ".partial", "w") as fh:   # survives a crash mid-way
            json.dump(report, fh, indent=1)

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    os.remove(args.out + ".partial")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
