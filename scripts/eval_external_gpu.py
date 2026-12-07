"""Zero-shot external evaluation (ISIC 2019 / ISIC 2020) of HAM10000-trained checkpoints, on GPU.

Same class-collapse rule as eval_external.py: the 7-way logits are restricted to the classes
present in the external set and re-softmaxed, so e.g. ISIC 2020 becomes a 3-way nv/mel/bkl task.
Rotation uses the GPU implementation and protocols of eval_rotation_protocols.py
(mean_nearest = standard tensor-rotation protocol; black_nearest = training-matched fill).

Reported per dataset x protocol x angle: accuracy, balanced accuracy, per-class recall,
melanoma-vs-rest AUC (collapsed probabilities), agreement with the 0-deg prediction; plus
RRDmax over the evaluated angles. Addresses R3 #2 (low RRD can coexist with poor discrimination)
by reporting discrimination (balanced acc, AUC) next to stability for the NEW leak-free models.

Usage (cloud job):
  python scripts/eval_external_gpu.py --data isic2019=/data/ext/isic2019_ext_224 \
      --data isic2020=/data/ext/isic2020_ext_224 --run full_s2=fusion-stn=ckpt/x.pth \
      --angles 0 15 30 45 60 75 90 --out out/external_full_s2.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from eval_rotation_protocols import load_split, make_inputs, disk_mask  # noqa: E402

MODEL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
PROTOCOLS = ["mean_nearest", "black_nearest"]


@torch.no_grad()
def collapsed_probs(model, imgs, angle, protocol, mask, cols, device, bs=64):
    out = []
    for i in range(0, imgs.size(0), bs):
        x01 = imgs[i:i + bs].to(device, non_blocking=True).float() / 255.0
        xe, xv = make_inputs(x01, angle, protocol, mask)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(xe, xv)
        out.append(torch.softmax(logits.float()[:, cols], dim=1).cpu())
    return torch.cat(out).numpy()


def summarise(probs_by_angle, labels, angles, ext_classes):
    n_cls = len(ext_classes)
    mel = ext_classes.index("mel") if "mel" in ext_classes else None
    p0 = probs_by_angle[0].argmax(1)
    per = {}
    for a, probs in zip(angles, probs_by_angle):
        pred = probs.argmax(1)
        c = pred == labels
        rec = [float(c[labels == k].mean()) if (labels == k).any() else float("nan") for k in range(n_cls)]
        r = {"acc": float(100 * c.mean()), "balanced_acc": float(100 * np.nanmean(rec)),
             "per_class_recall": dict(zip(ext_classes, rec)), "agreement_vs_0": float((pred == p0).mean())}
        if mel is not None:
            r["mel_auc"] = float(roc_auc_score((labels == mel).astype(int), probs[:, mel]))
            r["mel_recall"] = rec[mel]
        per[str(a)] = r
    acc = np.array([per[str(a)]["acc"] for a in angles])
    return {"per_angle": per, "acc_0": float(acc[0]), "balanced_acc_0": per[str(angles[0])]["balanced_acc"],
            "mel_auc_0": per[str(angles[0])].get("mel_auc"),
            "rrd_max": float(((acc[0] - acc[1:]) / acc[0] * 100).max()) if len(acc) > 1 else None,
            "mean_agreement": float(np.mean([per[str(a)]["agreement_vs_0"] for a in angles[1:]])) if len(angles) > 1 else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--run", action="append", required=True, metavar="NAME=MODE=CKPT")
    ap.add_argument("--angles", nargs="+", type=float, default=[0, 15, 30, 45, 60, 75, 90])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.angles[0] != 0:
        sys.exit("--angles must start with 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask = disk_mask(device)
    datasets = {}
    for spec in args.data:
        name, root = spec.split("=", 1)
        classes, imgs, labels = load_split(root)
        bad = [c for c in classes if c not in MODEL_CLASSES]
        if bad:
            sys.exit(f"{name}: classes {bad} not in model classes")
        datasets[name] = (classes, imgs.to(device), labels, [MODEL_CLASSES.index(c) for c in classes])
        print(f"{name}: {len(labels)} images, classes {classes}")

    report = {"angles": args.angles, "protocols": PROTOCOLS,
              "datasets": {k: {"classes": v[0], "n": int(len(v[2]))} for k, v in datasets.items()}, "runs": {}}
    for spec in args.run:
        name, mode, path = spec.split("=", 2)
        t0 = time.time()
        model = T.build_model(mode, num_classes=len(MODEL_CLASSES), fusion_dim=512, stn_enabled=(mode == "fusion-stn"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        del ck
        res = {}
        for dname, (classes, imgs, labels, cols) in datasets.items():
            res[dname] = {}
            for p in PROTOCOLS:
                probs = [collapsed_probs(model, imgs, a, p, mask, cols, device) for a in args.angles]
                res[dname][p] = summarise(probs, labels, args.angles, classes)
                s = res[dname][p]
                print(f"  {name:12s} {dname:9s} {p:14s} acc0 {s['acc_0']:6.2f}  bal0 {s['balanced_acc_0']:6.2f}  "
                      f"melAUC0 {s['mel_auc_0'] if s['mel_auc_0'] is None else round(s['mel_auc_0'], 3)}  "
                      f"RRDmax {s['rrd_max']:5.2f}  agree {s['mean_agreement']:.3f}")
        report["runs"][name] = {"mode": mode, "results": res}
        print(f"== {name} done [{time.time() - t0:.0f}s]")
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
