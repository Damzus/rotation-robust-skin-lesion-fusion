"""
Paper 2 revision — STN canonicalization and Grad-CAM visualizations (Reviewer #1 point 3,
Reviewer #2 point 10). Produces two figures from the reported seed=1 checkpoint:

  1. stn_canonicalization.png : for two sample lesions, the input rotated to eight orientations
     (top row) and the corresponding STN output (bottom row), showing the extent to which the
     shared localizer normalizes pose across orientations.
  2. gradcam_cases.png : Grad-CAM saliency (EfficientNet branch, w.r.t. the predicted class)
     over the STN-canonicalized input for several correctly classified (success) and
     misclassified (failure) validation cases.

Usage (typically as an Azure job with the HAM val data + seed1 checkpoint mounted):
  python scripts/visualize_stn_gradcam.py --checkpoint <ckpt>/best_model.pth \
      --data-dir <ham10000-data> --out-dir <out> [--n-success 4 --n-failure 4]
"""
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoImageProcessor

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.skin_lesion_model import SkinLesionModel  # noqa: E402
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

EFF_MEAN = np.array([0.485, 0.456, 0.406])
EFF_STD = np.array([0.229, 0.224, 0.225])


def _denorm_eff(t):
    """(3,H,W) normalized tensor -> (H,W,3) displayable array."""
    a = t.detach().cpu().numpy().transpose(1, 2, 0)
    a = a * EFF_STD + EFF_MEAN
    return np.clip(a, 0, 1)


def _apply_stn(model, x_e, x_v):
    """Replicate the model's shared-STN transform; return canonicalized (x_e, x_v)."""
    if not getattr(model, "stn_enabled", False):
        return x_e, x_v
    theta = model.stn_loc(x_e).view(-1, 2, 3)
    grid_e = F.affine_grid(theta, x_e.size(), align_corners=False)
    xe = F.grid_sample(x_e, grid_e, align_corners=False)
    grid_v = F.affine_grid(theta, x_v.size(), align_corners=False)
    xv = F.grid_sample(x_v, grid_v, align_corners=False)
    return xe, xv


def _forward_logits(model, x_e, x_v, fmap_hook=None):
    """Full forward, optionally capturing the EfficientNet feature map for Grad-CAM."""
    xe, xv = _apply_stn(model, x_e, x_v)
    fmap = model.efficientnet.extract_features(xe)
    if fmap_hook is not None:
        fmap.retain_grad()
        fmap_hook["fmap"] = fmap
    ef = fmap.mean([2, 3])
    vf = model.vit(pixel_values=xv).last_hidden_state.mean(dim=1)
    ef_p = model.ef_proj(ef)
    vf_p = model.vf_proj(vf)
    g = model.gate(torch.cat([ef_p, vf_p], dim=1))
    fused = torch.cat([g * ef_p, (1.0 - g) * vf_p], dim=1)
    return model.classifier(fused)


def _gradcam(model, x_e, x_v):
    """Grad-CAM over the EfficientNet feature map w.r.t. the predicted class."""
    x_e = x_e.clone().requires_grad_(True)
    hook = {}
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = _forward_logits(model, x_e, x_v, fmap_hook=hook)
        prob = logits.softmax(1)
        pred = int(logits.argmax(1).item())
        logits[0, pred].backward()
    fmap = hook["fmap"]                       # (1,C,h,w)
    grads = fmap.grad                          # (1,C,h,w)
    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((weights * fmap).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, pred, float(prob[0, pred].item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True, help="HAM root with a val/ subfolder")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-success", type=int, default=4)
    ap.add_argument("--n-failure", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_dir = os.path.join(args.data_dir, "val")
    classes = sorted(d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d)))

    proc = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    vsize = proc.size.get("shortest_edge", 224) if isinstance(proc.size, dict) else 224
    tf_e = get_efficientnet_transforms(image_size=224, train=False)
    tf_v = get_vit_transforms(image_size=vsize, mean=proc.image_mean, std=proc.image_std, train=False)

    model = SkinLesionModel(num_classes=len(classes), stn_enabled=True).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state", ckpt))
    model.eval()

    # ---- Figure 1: STN canonicalization across orientations ----
    sample_paths = []
    for c in classes:
        folder = os.path.join(val_dir, c)
        files = sorted(os.listdir(folder))
        if files:
            sample_paths.append(os.path.join(folder, files[0]))
        if len(sample_paths) >= 2:
            break
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    fig, axes = plt.subplots(2 * len(sample_paths), len(angles),
                             figsize=(1.6 * len(angles), 3.2 * len(sample_paths)))
    for si, p in enumerate(sample_paths):
        raw = Image.open(p).convert("RGB")
        for ai, ang in enumerate(angles):
            rot = raw.rotate(ang, resample=Image.BILINEAR)
            xe = tf_e(rot).unsqueeze(0).to(device)
            xv = tf_v(rot).unsqueeze(0).to(device)
            with torch.no_grad():
                xe_c, _ = _apply_stn(model, xe, xv)
            ax_in = axes[2 * si, ai]
            ax_out = axes[2 * si + 1, ai]
            ax_in.imshow(_denorm_eff(xe[0])); ax_in.axis("off")
            ax_out.imshow(_denorm_eff(xe_c[0])); ax_out.axis("off")
            if si == 0:
                ax_in.set_title(f"{ang}°", fontsize=9)
            if ai == 0:
                ax_in.set_ylabel("input", fontsize=9)
                ax_out.set_ylabel("STN out", fontsize=9)
    fig.suptitle("STN canonicalization across input orientations (top: rotated input, bottom: STN output)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(args.out_dir, "stn_canonicalization.png"), dpi=150)
    plt.close(fig)
    print("Saved stn_canonicalization.png")

    # ---- Figure 2: Grad-CAM success and failure cases ----
    # Spread cases across classes: take at most one success and one failure per class so the
    # figure is diverse rather than dominated by a single lesion type.
    succ, fail = [], []
    for ci, c in enumerate(classes):
        if len(succ) >= args.n_success and len(fail) >= args.n_failure:
            break
        folder = os.path.join(val_dir, c)
        got_s = got_f = False
        for fn in sorted(os.listdir(folder)):
            if got_s and got_f:
                break
            path = os.path.join(folder, fn)
            try:
                raw = Image.open(path).convert("RGB")
            except Exception:
                continue
            xe = tf_e(raw).unsqueeze(0).to(device)
            xv = tf_v(raw).unsqueeze(0).to(device)
            cam, pred, conf = _gradcam(model, xe, xv)
            rec = (path, ci, pred, conf, cam, xe[0].detach().cpu())
            if pred == ci and not got_s and len(succ) < args.n_success:
                succ.append(rec); got_s = True
            elif pred != ci and not got_f and len(fail) < args.n_failure:
                fail.append(rec); got_f = True

    rows = succ + fail
    if rows:
        fig, axes = plt.subplots(2, len(rows), figsize=(2.2 * len(rows), 4.6))
        if len(rows) == 1:
            axes = axes.reshape(2, 1)
        for j, (path, true_c, pred_c, conf, cam, xe) in enumerate(rows):
            base = _denorm_eff(xe)
            axes[0, j].imshow(base); axes[0, j].axis("off")
            axes[1, j].imshow(base); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
            axes[1, j].axis("off")
            ok = "correct" if pred_c == true_c else "MISCLASS"
            axes[0, j].set_title(f"t:{classes[true_c]}\np:{classes[pred_c]} ({conf:.2f})\n{ok}", fontsize=8)
        fig.suptitle("Grad-CAM on STN-canonicalized input: success (left) and failure (right) cases", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(args.out_dir, "gradcam_cases.png"), dpi=150)
        plt.close(fig)
        print(f"Saved gradcam_cases.png ({len(succ)} success, {len(fail)} failure)")
    else:
        print("No Grad-CAM cases collected.")


if __name__ == "__main__":
    main()
