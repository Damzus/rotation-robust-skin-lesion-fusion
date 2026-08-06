"""TTA inference script
Loads a model checkpoint and runs Test-Time Augmentation (rotations and optional flips).
Saves averaged predictions, computes metrics and saves results JSON + confusion matrix.
"""
import os
import sys
import pathlib
script_dir = str(pathlib.Path(__file__).resolve().parent)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import argparse
import json
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from train import build_model, DualTransformDataset, compute_metrics_from_arrays
from transformers import AutoImageProcessor
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--mode', type=str, default='fusion', choices=['effnet','vit','fusion','fusion-stn','fusion-no-gate'])
    p.add_argument('--out-dir', type=str, default='runs/tta')
    p.add_argument('--val-path', type=str, default='../data/val')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--angles', type=str, default='0,45,90,135,180,270')
    p.add_argument('--hflip', action='store_true')
    p.add_argument('--vflip', action='store_true')
    p.add_argument('--stn', action='store_true', help='Set when the trained model used STN')
    return p.parse_args()


def build_transforms():
    vit_processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224', use_fast=True)
    if isinstance(vit_processor.size, dict):
        vit_resize_size = vit_processor.size.get('shortest_side', 224)
    else:
        vit_resize_size = vit_processor.size
    vit_mean, vit_std = vit_processor.image_mean, vit_processor.image_std

    val_tf_e = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf_v = transforms.Compose([
        transforms.Resize((vit_resize_size, vit_resize_size)),
        transforms.ToTensor(),
        transforms.Normalize(vit_mean, vit_std),
    ])
    return val_tf_e, val_tf_v


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    angles = [int(a) for a in args.angles.split(',') if a.strip()!='']
    flips = [(False, False)]
    if args.hflip:
        flips.append((True, False))
    if args.vflip:
        flips.append((False, True))
    if args.hflip and args.vflip:
        flips.append((True, True))

    val_tf_e, val_tf_v = build_transforms()
    val_ds = DualTransformDataset(args.val_path, transform_e=val_tf_e, transform_v=val_tf_v)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    num_classes = len(val_ds.classes)

    # load checkpoint first to detect whether STN was used
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = None
    if isinstance(ckpt, dict):
        if 'model_state' in ckpt:
            state_dict = ckpt['model_state']
        elif 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            # might be a plain state_dict saved directly
            # check if values are tensors
            if all(hasattr(v, 'shape') for v in ckpt.values()):
                state_dict = ckpt
    else:
        state_dict = ckpt

    if state_dict is None:
        raise RuntimeError('Could not find a valid state_dict in checkpoint')

    # detect if checkpoint contains STN parameters
    stn_present = any(k.startswith('stn_loc.') or 'stn_loc' in k for k in state_dict.keys())
    if stn_present:
        print('Checkpoint contains STN parameters; building model with STN enabled')

    # build model with detected stn flag OR command-line override
    stn_flag = args.stn or stn_present
    model = build_model(args.mode, num_classes=num_classes, fusion_dim=512, stn_enabled=stn_flag)
    model = model.to(device)

    # load state dict into model
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        # try non-strict load to allow some mismatch (e.g., older/newer keys)
        print('Warning loading state_dict strictly failed:', e)
        print('Attempting non-strict load...')
        model.load_state_dict(state_dict, strict=False)

    model.eval()

    all_labels = []
    all_avg_probs = []

    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_ld:
            imgs_e = imgs_e.to(device)
            imgs_v = imgs_v.to(device)
            labels = labels.cpu().numpy()

            # accumulate probs across augmentations
            sum_probs = None
            n_augs = 0
            for angle in angles:
                # rotate per-image
                imgs_e_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_e])
                imgs_v_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_v])

                for hflip, vflip in flips:
                    imgs_e_tf = imgs_e_rot
                    imgs_v_tf = imgs_v_rot
                    if hflip:
                        imgs_e_tf = torch.stack([transforms.functional.hflip(img) for img in imgs_e_tf])
                        imgs_v_tf = torch.stack([transforms.functional.hflip(img) for img in imgs_v_tf])
                    if vflip:
                        imgs_e_tf = torch.stack([transforms.functional.vflip(img) for img in imgs_e_tf])
                        imgs_v_tf = torch.stack([transforms.functional.vflip(img) for img in imgs_v_tf])

                    # forward
                    logits = model(imgs_e_tf, imgs_v_tf)
                    probs = torch.softmax(logits, dim=1)
                    probs = probs.cpu().numpy()
                    if sum_probs is None:
                        sum_probs = probs
                    else:
                        sum_probs += probs
                    n_augs += 1

            avg_probs = sum_probs / max(1, n_augs)
            all_avg_probs.append(avg_probs)
            all_labels.extend(labels.tolist())

    all_avg_probs = np.vstack(all_avg_probs)
    all_labels = np.array(all_labels)
    all_preds = np.argmax(all_avg_probs, axis=1)

    # compute metrics
    results = compute_metrics_from_arrays(all_labels, all_preds, all_avg_probs)
    out = {
        'args': vars(args),
        'results': results,
        'n_samples': int(all_labels.size)
    }

    # confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    classes = val_ds.classes
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.xlabel('Pred')
    plt.ylabel('True')
    plt.title('Confusion matrix (TTA)')
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'confusion_tta.png'))
    plt.close()

    # save results
    with open(os.path.join(args.out_dir, 'tta_results.json'), 'w') as fh:
        json.dump(out, fh, indent=2)

    print('TTA inference complete. Results saved to', args.out_dir)


if __name__ == '__main__':
    main()
