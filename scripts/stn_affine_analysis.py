"""What does the STN actually do to rotated inputs? (R3 #3 'examine the learned affine
transforms'; R1 #1/#6 'why the STN fails to learn a de-rotating map').

For each STN checkpoint, every test image is rotated to each angle (same GPU rotation as
eval_rotation_protocols.py) and the localizer's affine theta = [A | t] is recorded. From A:
  stn_rotation_deg : atan2(A10, A00), the rotation the STN applies
  stn_scale        : sqrt(|det A|), isotropic zoom
  identity_dev     : ||A - I||_F, distance from "do nothing"
  shift            : ||t||, translation (normalised coords)
A perfect canonicaliser would apply a rotation that cancels the input rotation, i.e.
stn_rotation tracks the input angle (up to the sign convention of affine_grid). The report
gives, per angle, the circular mean of stn_rotation and the circular correlation between input
angle and stn_rotation across all images and angles.

Usage (cloud job):
  python scripts/stn_affine_analysis.py --test-dir /data/ham_lesion/test \
      --run full_s1=ckpt/full_s1.pth [--run ...] --out out/stn_affine.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from eval_rotation_protocols import load_split, make_inputs, disk_mask  # noqa: E402


def circ_mean_deg(a):
    r = np.deg2rad(a)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def circ_corr(a_deg, b_deg):
    """Fisher-Lee circular correlation between two angle samples."""
    a, b = np.deg2rad(a_deg), np.deg2rad(b_deg)
    am, bm = np.arctan2(np.sin(a).mean(), np.cos(a).mean()), np.arctan2(np.sin(b).mean(), np.cos(b).mean())
    sa, sb = np.sin(a - am), np.sin(b - bm)
    den = np.sqrt((sa ** 2).sum() * (sb ** 2).sum())
    return float((sa * sb).sum() / den) if den > 0 else float("nan")


@torch.no_grad()
def thetas(model, imgs, angle, protocol, mask, device, bs=128):
    out = []
    for i in range(0, imgs.size(0), bs):
        x01 = imgs[i:i + bs].to(device).float() / 255.0
        xe, _ = make_inputs(x01, angle, protocol, mask)
        out.append(model.stn_loc(xe).view(-1, 2, 3).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=CKPT")
    ap.add_argument("--protocol", default="mean_nearest", help="rotation protocol (see eval_rotation_protocols.py)")
    ap.add_argument("--rotation-step", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, imgs, _ = load_split(args.test_dir)
    imgs = imgs.to(device)
    mask = disk_mask(device)
    angles = [float(a) for a in range(0, 360, args.rotation_step)]
    report = {"protocol": args.protocol, "angles": angles, "n": int(imgs.size(0)), "runs": {}}

    for spec in args.run:
        name, path = spec.split("=", 1)
        model = T.build_model("fusion-stn", num_classes=len(classes), fusion_dim=512, stn_enabled=True)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        del ck
        per, all_in, all_rot = {}, [], []
        for a in angles:
            th = thetas(model, imgs, a, args.protocol, mask, device)
            A, t = th[:, :, :2], th[:, :, 2]
            rot = np.rad2deg(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
            per[str(a)] = {
                "stn_rotation_circmean_deg": circ_mean_deg(rot),
                "stn_rotation_abs_mean_deg": float(np.abs(rot).mean()),
                "stn_scale_mean": float(np.sqrt(np.abs(np.linalg.det(A))).mean()),
                "identity_dev_mean": float(np.linalg.norm(A - np.eye(2), axis=(1, 2)).mean()),
                "shift_mean": float(np.linalg.norm(t, axis=1).mean()),
            }
            all_in.append(np.full(len(rot), a))
            all_rot.append(rot)
        rho = circ_corr(np.concatenate(all_in), np.concatenate(all_rot))
        report["runs"][name] = {"per_angle": per, "circular_corr_input_vs_stn_rotation": rho}
        print(f"\n== {name}: circular corr(input angle, STN rotation) = {rho:+.3f}")
        print(f"   {'angle':>6s} {'STN rot (circ mean)':>20s} {'|rot| mean':>11s} {'scale':>6s} {'|A-I|':>6s} {'shift':>6s}")
        for a in angles[::3]:
            s = per[str(a)]
            print(f"   {a:6.0f} {s['stn_rotation_circmean_deg']:20.2f} {s['stn_rotation_abs_mean_deg']:11.2f} "
                  f"{s['stn_scale_mean']:6.3f} {s['identity_dev_mean']:6.3f} {s['shift_mean']:6.3f}")
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
