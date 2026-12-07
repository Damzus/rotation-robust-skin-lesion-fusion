"""Leakage analysis for checkpoints trained on the OLD image-level 80/20 split.

The old split (data/train 8012 / data/val 2003) was made per image, and 791 val images
(39.5%) show a lesion that also has an image in train. This script evaluates existing
checkpoints ONCE over the whole old val set (clean + a rotation sweep), keeps per-image
predictions, and then reports metrics separately for:
  leaked : val images whose lesion_id also occurs in old train
  clean  : val images whose lesion_id does not
  all    : the full old val set (sanity check vs the originally reported accuracy)

Because the clean subset is ~78% nevus, plain accuracy is not comparable across subsets.
Reported alongside it:
  balanced_acc   : mean per-class recall (each class weighted equally)
  std_acc        : class-standardised accuracy, i.e. per-class recall weighted by the class
                   mix of the FULL val set, so both subsets are scored on the same class mix
  rrd_max        : max over angles of (acc0 - acc_theta)/acc0 * 100 (plain accuracy, as in the paper)
  agreement      : mean over angles of the fraction of predictions equal to the 0-deg prediction
Gaps (leaked - clean) get 95% bootstrap CIs, resampling LESIONS within each subset.

Usage (cloud job):
  python scripts/eval_leakage.py --metadata HAM10000_metadata.csv --old-train data/train \
      --old-val data/val --checkpoint seed1=ckpt/best_model_seed1.pth \
      --checkpoint seed42=ckpt/best_model_seed42.pth --out out/metrics.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.skin_lesion_model import SkinLesionModel  # noqa: E402
from utils.transforms import get_efficientnet_transforms, get_vit_transforms  # noqa: E402
import train as T  # noqa: E402  (reuses compute_metrics, evaluate_rotation_curve, checkpoint loader)


class ListDataset(Dataset):
    """Dual-transform dataset over an explicit file list (same output as train.DualTransformDataset)."""

    def __init__(self, image_paths, labels, classes, tf_e, tf_v):
        self.image_paths, self.labels, self.classes = list(image_paths), list(labels), list(classes)
        self.tf_e, self.tf_v = tf_e, tf_v

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        img = Image.open(self.image_paths[i]).convert("RGB")
        return self.tf_e(img), self.tf_v(img), self.labels[i]


def list_imagefolder(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for fn in sorted(os.listdir(os.path.join(root, c))):
            paths.append(os.path.join(root, c, fn))
            labels.append(ci)
    return classes, paths, labels


def subset_metrics(preds, labels, angles, mask, class_weights):
    """preds: [A, N] predicted class per angle; labels: [N]; mask: bool [N]."""
    p, y = preds[:, mask], labels[mask]
    n_cls = len(class_weights)
    out = {"n": int(mask.sum()), "class_counts": [int((y == c).sum()) for c in range(n_cls)], "per_angle": {}}
    acc_by_angle = []
    for ai, a in enumerate(angles):
        correct = p[ai] == y
        recall = np.array([correct[y == c].mean() if (y == c).any() else np.nan for c in range(n_cls)])
        present = ~np.isnan(recall)
        w = class_weights * present
        rec = {
            "acc": float(100 * correct.mean()),
            "balanced_acc": float(100 * np.nanmean(recall)),
            "std_acc": float(100 * np.nansum(recall * w) / w.sum()),
            "per_class_recall": [None if np.isnan(r) else float(r) for r in recall],
            "agreement_vs_0": float((p[ai] == p[0]).mean()),
        }
        out["per_angle"][str(a)] = rec
        acc_by_angle.append(rec["acc"])
    acc0 = acc_by_angle[0]
    out["rrd_max"] = float(max((acc0 - v) / acc0 * 100 for v in acc_by_angle[1:])) if acc0 > 0 else None
    out["mean_agreement"] = float(np.mean([out["per_angle"][str(a)]["agreement_vs_0"] for a in angles[1:]]))
    for k in ("acc", "balanced_acc", "std_acc"):
        out[f"{k}_0"] = out["per_angle"][str(angles[0])][k]
        out[f"{k}_mean_over_angles"] = float(np.mean([out["per_angle"][str(a)][k] for a in angles]))
    return out


def summary_stats(preds, labels, idx, class_weights, n_angles):
    """Fast scalar stats for one bootstrap draw over image indices idx."""
    p, y = preds[:, idx], labels[idx]
    n_cls = len(class_weights)
    correct = p == y[None, :]
    acc = 100 * correct.mean(axis=1)                       # [A]
    rec = np.array([[correct[a, y == c].mean() if (y == c).any() else np.nan for c in range(n_cls)]
                    for a in range(n_angles)])             # [A, C]
    present = ~np.isnan(rec)
    w = class_weights[None, :] * present
    std_acc = 100 * np.nansum(rec * w, axis=1) / w.sum(axis=1)
    bal = 100 * np.nanmean(rec, axis=1)
    rrd = float(((acc[0] - acc[1:]) / acc[0] * 100).max()) if acc[0] > 0 else np.nan
    return {"acc_0": acc[0], "std_acc_0": std_acc[0], "balanced_acc_0": bal[0],
            "std_acc_mean": std_acc.mean(), "rrd_max": rrd}


def bootstrap_gap(preds, labels, lesions, leaked_mask, class_weights, n_angles, n_boot, seed):
    """95% CI of (leaked - clean) for each stat, resampling lesions (clusters) within each subset."""
    rng = np.random.default_rng(seed)
    groups = {}
    for name, m in (("leaked", leaked_mask), ("clean", ~leaked_mask)):
        idx = np.where(m)[0]
        les = lesions[idx]
        uniq = np.unique(les)
        groups[name] = [idx[les == u] for u in uniq]
    draws = {k: [] for k in ("acc_0", "std_acc_0", "balanced_acc_0", "std_acc_mean", "rrd_max")}
    for _ in range(n_boot):
        st = {}
        for name, g in groups.items():
            pick = rng.integers(0, len(g), len(g))
            st[name] = summary_stats(preds, labels, np.concatenate([g[i] for i in pick]), class_weights, n_angles)
        for k in draws:
            draws[k].append(st["leaked"][k] - st["clean"][k])
    return {k: {"lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5))} for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--old-train", required=True)
    ap.add_argument("--old-val", required=True)
    ap.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--rotation-step", type=int, default=15)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-stn", action="store_true", help="Checkpoints were trained without the STN")
    args = ap.parse_args()

    lesion_of = {}
    with open(args.metadata, newline="") as fh:
        for r in csv.DictReader(fh):
            lesion_of[r["image_id"]] = r["lesion_id"]
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]  # noqa: E731

    tr_classes, tr_paths, _ = list_imagefolder(args.old_train)
    classes, va_paths, va_labels = list_imagefolder(args.old_val)
    if classes != tr_classes:
        sys.exit(f"class mismatch train {tr_classes} vs val {classes}")
    train_lesions = {lesion_of[stem(p)] for p in tr_paths}
    va_lesions = np.array([lesion_of[stem(p)] for p in va_paths])
    leaked = np.array([l in train_lesions for l in va_lesions])
    labels = np.array(va_labels)
    class_weights = np.bincount(labels, minlength=len(classes)) / len(labels)
    print(f"old val: {len(va_paths)} images | leaked {leaked.sum()} | clean {(~leaked).sum()}")

    tf_e = get_efficientnet_transforms(image_size=224, train=False)
    tf_v = get_vit_transforms(image_size=224, train=False)
    loader = DataLoader(ListDataset(va_paths, va_labels, classes, tf_e, tf_v),
                        batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    angles = list(range(0, 360, args.rotation_step))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(args.out))

    report = {"classes": classes, "angles": angles, "n_val": len(va_paths),
              "n_leaked": int(leaked.sum()), "n_clean": int((~leaked).sum()), "models": {}}
    for spec in args.checkpoint:
        label, path = spec.split("=", 1)
        print(f"\n===== {label}: {path} =====")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        info = {k: ck.get(k) for k in ("epoch", "val_acc", "seed", "run_name") if isinstance(ck, dict)}
        print(f"checkpoint info: {info}")
        model = SkinLesionModel(num_classes=len(classes), fusion_dim=512, stn_enabled=not args.no_stn)
        model.load_state_dict(ck.get("model_state", ck))
        model.to(device).eval()
        del ck

        clean_metrics = T.compute_metrics(model, loader, device)
        prefix = os.path.join(out_dir, f"leakage_{label}")
        T.evaluate_rotation_curve(model, loader, device, angles, out_prefix=prefix)
        z = np.load(f"{prefix}_predictions.npz")
        preds = z["preds"]
        assert (z["labels"] == labels).all(), "loader order changed"

        res = {"checkpoint_info": info, "full_val_clean_metrics": clean_metrics, "subsets": {}}
        for name, mask in (("all", np.ones_like(leaked)), ("leaked", leaked), ("clean", ~leaked)):
            res["subsets"][name] = subset_metrics(preds, labels, angles, mask, class_weights)
        res["gap_leaked_minus_clean_ci95"] = bootstrap_gap(
            preds, labels, va_lesions, leaked, class_weights, len(angles), args.bootstrap, seed=0)
        report["models"][label] = res

        print(f"\n{'subset':7s} {'n':>5s} {'acc@0':>7s} {'bal@0':>7s} {'std@0':>7s} {'std_mean':>8s} {'RRDmax':>7s} {'agree':>6s}")
        for name in ("all", "leaked", "clean"):
            s = res["subsets"][name]
            print(f"{name:7s} {s['n']:5d} {s['acc_0']:7.2f} {s['balanced_acc_0']:7.2f} {s['std_acc_0']:7.2f} "
                  f"{s['std_acc_mean_over_angles']:8.2f} {s['rrd_max']:7.2f} {s['mean_agreement']:6.3f}")
        mel = classes.index("mel") if "mel" in classes else None
        if mel is not None:
            for name in ("leaked", "clean"):
                print(f"  melanoma recall @0 ({name}): {res['subsets'][name]['per_angle']['0']['per_class_recall'][mel]}")
        for k, ci in res["gap_leaked_minus_clean_ci95"].items():
            print(f"  gap leaked-clean {k:15s} 95% CI [{ci['lo']:+.2f}, {ci['hi']:+.2f}]")
        del model
        torch.cuda.empty_cache()

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
