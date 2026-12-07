"""Store unrotated test-set softmax probabilities for trained checkpoints.

Needed for threshold-free melanoma metrics (melanoma-vs-rest AUC, sensitivity at fixed
specificity) and for the direction of miscalibration (mean confidence vs accuracy); the
protocol study stores argmax predictions only. Inputs are prepared exactly as the 0-degree
input of eval_rotation_protocols.py (resize to 224, ToTensor, per-branch normalisation).

Usage (cloud job):
  python scripts/eval_probs.py --test-dir /data/ham_lesion/test \
      --run full_s2=fusion-stn=ckpt/full_s2.pth [--run ...] --out out/probs.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from eval_rotation_protocols import load_split, make_inputs  # noqa: E402


@torch.no_grad()
def probs(model, imgs_u8, device, bs=64):
    out = []
    for i in range(0, imgs_u8.size(0), bs):
        x01 = imgs_u8[i:i + bs].to(device).float() / 255.0
        xe, xv = make_inputs(x01, 0.0, "black_nearest", None)   # angle 0: plain normalisation
        out.append(torch.softmax(model(xe, xv).float(), 1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=MODE=CKPT")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, imgs, labels = load_split(a.test_dir)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    summary = {"classes": classes, "n": int(len(labels)), "runs": {}}
    for spec in a.run:
        name, mode, path = spec.split("=", 2)
        model = T.build_model(mode, num_classes=len(classes), fusion_dim=512, stn_enabled=(mode == "fusion-stn"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        p = probs(model, imgs, device)
        np.savez_compressed(os.path.join(out_dir, f"probs_{name}.npz"), labels=labels, probs=p.astype(np.float32))
        acc = float((p.argmax(1) == labels).mean() * 100)
        conf = float(p.max(1).mean() * 100)
        summary["runs"][name] = {"mode": mode, "acc": acc, "mean_conf": conf}
        print(f"{name:14s} acc {acc:6.2f}  mean max-prob {conf:6.2f}")
        del model
        torch.cuda.empty_cache()
    with open(a.out, "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
