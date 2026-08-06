"""
Print classification_report and confusion matrix for a single checkpoint.
Usage:
  python scripts/eval_report.py --checkpoint ../azure-ml-backup/best_model_seed1.pth --val-dir data/val
"""

import os, sys, argparse
import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.skin_lesion_model import SkinLesionModel
from utils.transforms import get_efficientnet_transforms, get_vit_transforms


class DualTransformDataset(Dataset):
    def __init__(self, root_dir, transform_e=None, transform_v=None):
        self.transform_e = transform_e
        self.transform_v = transform_v
        self.classes = sorted(os.listdir(root_dir))
        self.image_paths, self.labels = [], []
        for idx, cls in enumerate(self.classes):
            folder = os.path.join(root_dir, cls)
            for img_name in os.listdir(folder):
                self.image_paths.append(os.path.join(folder, img_name))
                self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img_e = self.transform_e(img) if self.transform_e else img
        img_v = self.transform_v(img) if self.transform_v else img
        return img_e, img_v, self.labels[idx]


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    stn = any('stn_loc' in k for k in state_dict.keys())
    print(f"  STN detected: {stn}")
    model = SkinLesionModel(num_classes=7, fusion_dim=512, stn_enabled=stn)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--val-dir', default='data/val')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device  : {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model = load_model(args.checkpoint, device)

    transform_e = get_efficientnet_transforms(image_size=224, train=False)
    transform_v = get_vit_transforms(image_size=224, train=False)
    val_ds = DualTransformDataset(args.val_dir, transform_e=transform_e, transform_v=transform_v)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    classes = val_ds.classes
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            logits = model(imgs_e.to(device), imgs_v.to(device))
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = 100.0 * (all_preds == all_labels).mean()
    print(f"\nVal Accuracy: {acc:.2f}%\n")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion matrix (rows=true, cols=pred):")
    print("Classes:", classes)
    print(cm)


if __name__ == '__main__':
    main()
