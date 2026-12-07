"""Corner-fill protocol study on publicly released third-party HAM10000 classifiers.

Asks whether the dependence of measured rotation sensitivity on the corner fill is specific to the models
trained here, or also present in independently trained, publicly released 7-class HAM10000 checkpoints.
Each model is evaluated with its own published preprocessing (input size, resize kernel, optional centre
crop, normalisation), on the lesion-grouped test partition, at 24 angles under the same protocols as
eval_rotation_protocols.py. Rotation is always applied to the model's final input image (after resize and
crop), so no crop removes the exposed corners:

  mean_nearest    rotate the NORMALISED tensor, nearest; corners = the model's own normalisation mean
  black_nearest   rotate the [0,1] image, nearest, black corners (torchvision RandomRotation default)
  black_bilinear, black_bicubic, disk_bilinear, white_nearest, reflect_nearest   as in eval_rotation_protocols.py

The public models were trained on HAM10000 / ISIC 2018 with their own splits, so most of the test images
here were very probably in their training data: absolute accuracy is inflated and is not compared with the
models of this study. Only within-model comparisons between protocols are interpreted.

Test images are re-read from the original JPEGs (/data/ham_raw) by file stem, so models whose input is
not 224 x 224 are not fed an upsampled 224 image.

Usage (cloud job):
  python scripts/eval_third_party.py --test-dir /data/ham_lesion/test --raw-dir /data/ham_raw --out out/metrics.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rotation_protocols import disk_mask, norm, rotate, summarise  # noqa: E402

IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
PROTOCOLS = ["mean_nearest", "black_nearest", "black_bilinear", "black_bicubic", "disk_bilinear",
             "white_nearest", "reflect_nearest"]
SYN = {"akiec": "akiec", "actinic_keratoses": "akiec", "bcc": "bcc", "basal_cell_carcinoma": "bcc",
       "bkl": "bkl", "benign_keratosis-like_lesions": "bkl", "df": "df", "dermatofibroma": "df",
       "mel": "mel", "melanoma": "mel", "nv": "nv", "melanocytic_nevi": "nv", "vasc": "vasc",
       "vascular_lesions": "vasc"}

# name: (hf repo, loader, input size, PIL resample, centre-crop pct or None, (mean, std), revision note)
MODELS = {
    "ext_effb0": ("adeIaide/skin-lesion-7class-efficientnet", "effb0_custom", 320, Image.BILINEAR, None, IMNET),
    "ext_vitb": ("Anwarkh1/Skin_Cancer-Image_Classification", "hf", 224, Image.BILINEAR, None, HALF),
    "ext_vitl": ("Kuldeepmishra3/vit-large-skin-cancer-ham10000", "hf", 224, Image.BILINEAR, None, HALF),
    "ext_convnextv2l": ("ALM-AHME/convnextv2-large-1k-224-finetuned-Lesion-Classification-HAM10000-AH-60-20-20",
                        "hf", 224, Image.BICUBIC, 0.875, IMNET),
}


def load_model(repo, loader):
    """Return (model taking a normalised NCHW batch -> logits, list of label names in output order)."""
    from huggingface_hub import hf_hub_download, model_info
    sha = model_info(repo).sha
    if loader == "effb0_custom":   # architecture copied from the repo's inference_example.py
        from safetensors.torch import load_file
        from torch import nn
        from torchvision import models

        class EfficientNetB0(nn.Module):
            def __init__(self, num_classes=7, dropout=0.3):
                super().__init__()
                net = models.efficientnet_b0(weights=None)
                self.encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(net.classifier[1].in_features, num_classes)

            def forward(self, x):
                return self.classifier(self.dropout(self.encoder(x)))

        cfg = json.load(open(hf_hub_download(repo, "config.json", revision=sha)))
        m = EfficientNetB0(int(cfg["num_classes"]), float(cfg["dropout"]))
        m.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors", revision=sha)))
        return m, cfg["class_names"], sha
    from transformers import AutoModelForImageClassification
    hf = AutoModelForImageClassification.from_pretrained(repo, revision=sha)
    names = [hf.config.id2label[i] for i in range(hf.config.num_labels)]

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(pixel_values=x).logits

    return Wrap(hf), names, sha


def label_perm(names, classes):
    """Index array p such that logits[:, p] are in the order of `classes` (sorted HAM codes)."""
    codes = [SYN[n.strip().lower()] for n in names]
    assert sorted(codes) == sorted(classes), (names, classes)
    return [codes.index(c) for c in classes]


def prep(raw_path, size, resample, crop_pct):
    im = Image.open(raw_path).convert("RGB")
    if crop_pct is None:                         # plain resize to size x size (as each model's processor)
        im = im.resize((size, size), resample)
    else:                                        # HF ConvNext: shortest edge -> size/crop_pct, centre crop
        short = int(size / crop_pct)
        w, h = im.size
        s = short / min(w, h)
        im = im.resize((max(short, round(w * s)), max(short, round(h * s))), resample)
        w, h = im.size
        l, t = (w - size) // 2, (h - size) // 2
        im = im.crop((l, t, l + size, t + size))
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def make_input(x01, angle, protocol, mask, mean, std):
    if protocol == "mean_nearest":
        return rotate(norm(x01, mean, std), angle, "nearest")
    if protocol == "white_nearest":
        r = 1.0 - rotate(1.0 - x01, angle, "nearest")
    elif protocol == "reflect_nearest":
        r = rotate(x01, angle, "nearest", padding="reflection")
    else:
        mode = {"black_nearest": "nearest", "black_bilinear": "bilinear",
                "black_bicubic": "bicubic", "disk_bilinear": "bilinear"}[protocol]
        r = rotate(x01, angle, mode)
        if protocol == "black_bicubic":
            r = r.clamp(0, 1)
        if protocol == "disk_bilinear":
            r = r * mask
    return norm(r, mean, std)


@torch.no_grad()
def predict(model, imgs_u8, angle, protocol, mask, mean, std, perm, device, bs=32):
    preds = []
    for i in range(0, imgs_u8.size(0), bs):
        x01 = imgs_u8[i:i + bs].to(device, non_blocking=True).float() / 255.0
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(make_input(x01, angle, protocol, mask, mean, std))
        preds.append(logits.float()[:, perm].argmax(1).cpu())
    return torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--rotation-step", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = {}
    for root, _, files in os.walk(a.raw_dir):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                raw.setdefault(os.path.splitext(fn)[0], os.path.join(root, fn))
    classes = sorted(d for d in os.listdir(a.test_dir) if os.path.isdir(os.path.join(a.test_dir, d)))
    items = [(os.path.splitext(fn)[0], ci) for ci, c in enumerate(classes)
             for fn in sorted(os.listdir(os.path.join(a.test_dir, c)))]
    missing = [s for s, _ in items if s not in raw]
    assert not missing, f"{len(missing)} test images not found in raw dir, e.g. {missing[:3]}"
    labels = np.array([ci for _, ci in items])
    mel = classes.index("mel")
    angles = [float(x) for x in range(0, 360, a.rotation_step)]
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    print(f"test: {len(labels)} images, {len(angles)} angles, models {a.models}")

    report = {"classes": classes, "angles": angles, "n": int(len(labels)), "protocols": PROTOCOLS, "runs": {}}
    for name in a.models:
        repo, loader, size, resample, crop_pct, (mean, std) = MODELS[name]
        t0 = time.time()
        try:
            model, names, sha = load_model(repo, loader)
            perm = label_perm(names, classes)
        except Exception as e:   # one unloadable checkpoint must not cost the others
            print(f"\n== {name} {repo}: FAILED to load: {e!r}")
            report["runs"][name] = {"mode": "third_party", "repo": repo, "error": repr(e)}
            continue
        model.to(device).eval()
        imgs = torch.stack([prep(raw[s], size, resample, crop_pct) for s, _ in items]).to(device)
        mask = disk_mask(device, size)
        res, all_preds = {}, {}
        for p in PROTOCOLS:
            preds = np.stack([predict(model, imgs, ang, p, mask, mean, std, perm, device) for ang in angles])
            all_preds[p] = preds.astype(np.int8)
            res[p] = summarise(preds, labels, angles, mel)
        report["runs"][name] = {"mode": "third_party", "repo": repo, "revision": sha, "input_size": size,
                                "centre_crop_pct": crop_pct, "mean": mean, "std": std,
                                "label_names": names, "protocols": res}
        np.savez_compressed(os.path.join(out_dir, f"protocol_preds_{name}.npz"), labels=labels, angles=angles, **all_preds)
        print(f"\n== {name} {repo}@{sha[:8]} [{time.time() - t0:.0f}s]")
        print(f"   {'protocol':15s} {'acc0':>6s} {'RRDmax':>7s} {'worst':>6s} {'obl-card':>8s} {'agree':>6s}")
        for p in res:
            s = res[p]
            print(f"   {p:15s} {s['acc_0']:6.2f} {s['rrd_max']:7.2f} {s['worst_acc']:6.2f} "
                  f"{s['oblique_minus_cardinal']:+8.2f} {s['mean_agreement']:6.3f}")
        del model, imgs
        torch.cuda.empty_cache()
        with open(a.out + ".partial", "w") as fh:
            json.dump(report, fh, indent=1)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)
    os.remove(a.out + ".partial")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
