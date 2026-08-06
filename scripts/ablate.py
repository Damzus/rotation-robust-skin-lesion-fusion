import argparse
import json
import os
import sys
import pathlib
import torch
from torch.utils.data import DataLoader
# ensure script directory is on sys.path so `from train import ...` works
script_dir = str(pathlib.Path(__file__).resolve().parent)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
from train import build_model, train_model, TrainConfig, DualTransformDataset, compute_metrics, evaluate_rotation_curve
from torchvision import transforms
from transformers import AutoImageProcessor
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--modes', nargs='+', default=['effnet', 'vit', 'fusion'], help='Which model variants to run')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--out-dir', type=str, default='runs/ablation')
    p.add_argument('--train-path', type=str, default='../data/train')
    p.add_argument('--val-path', type=str, default='../data/val')
    return p.parse_args()


def build_transforms():
    vit_processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224', use_fast=True)
    if isinstance(vit_processor.size, dict):
        vit_resize_size = vit_processor.size.get('shortest_side', 224)
    else:
        vit_resize_size = vit_processor.size
    vit_mean, vit_std = vit_processor.image_mean, vit_processor.image_std

    train_tf_e = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomRotation(degrees=(0, 360)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf_e = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_tf_v = transforms.Compose([
        transforms.Resize((vit_resize_size, vit_resize_size)),
        transforms.RandomRotation(degrees=(0, 360)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize(vit_mean, vit_std),
    ])
    val_tf_v = transforms.Compose([
        transforms.Resize((vit_resize_size, vit_resize_size)),
        transforms.ToTensor(),
        transforms.Normalize(vit_mean, vit_std),
    ])
    return train_tf_e, train_tf_v, val_tf_e, val_tf_v


def run_variant(mode, args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_tf_e, train_tf_v, val_tf_e, val_tf_v = build_transforms()
    train_ds = DualTransformDataset(args.train_path, transform_e=train_tf_e, transform_v=train_tf_v)
    val_ds = DualTransformDataset(args.val_path, transform_e=val_tf_e, transform_v=val_tf_v)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    num_classes = len(train_ds.classes)
    model = build_model(mode, num_classes, fusion_dim=512, stn_enabled=(mode=='fusion-stn'))
    model = model.to(device)

    class_weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=train_ds.labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    # gather parameters for optimizer
    # if model has attribute 'classifier' and ef_proj/vf_proj/gate use those; else use model.parameters()
    try:
        head_params = []
        if hasattr(model, 'classifier'):
            head_params += list(model.classifier.parameters())
        if hasattr(model, 'ef_proj'):
            head_params += list(model.ef_proj.parameters())
        if hasattr(model, 'vf_proj'):
            head_params += list(model.vf_proj.parameters())
        if hasattr(model, 'gate'):
            head_params += list(model.gate.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.Adam([{'params': backbone_params, 'lr': 1e-4}, {'params': head_params, 'lr': 1e-3}], lr=1e-4, weight_decay=1e-5)
    except Exception:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_path = os.path.join(args.out_dir, f"best_{mode}.pth")

    # run training
    train_config = TrainConfig(
        num_epochs=args.epochs,
        warmup_epochs=2,
        patience=5,
        best_model_path=best_path,
        scheduler_type='plateau',
        run_name=f"ablation_{mode}",
    )
    train_model(model, train_ld, val_ld, criterion, optimizer, scheduler, device, train_config)

    # evaluate and save metrics
    metrics = compute_metrics(model, val_ld, device)
    angles = [0,45,90,135,180,270]
    rotation_scores, _ = evaluate_rotation_curve(model, val_ld, device, angles, out_prefix=os.path.join(args.out_dir, f"{mode}"))

    res = {'mode': mode, 'metrics': metrics, 'rotation_scores': rotation_scores}
    with open(os.path.join(args.out_dir, f"results_{mode}.json"), 'w') as fh:
        json.dump(res, fh, indent=2)

    return res


if __name__ == '__main__':
    args = parse_args()
    summary = {}
    for mode in args.modes:
        print(f"Running mode: {mode}")
        res = run_variant(mode, args)
        summary[mode] = res
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print('Ablation runs complete. Results saved to', args.out_dir)
