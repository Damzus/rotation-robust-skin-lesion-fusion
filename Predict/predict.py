"""
Single-image inference with rotation-averaged predictions.
Usage: python Predict/predict.py --image path/to/image.jpg --checkpoint checkpoints/best_model.pth
"""

import os
import sys
import argparse
import torch
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.skin_lesion_model import SkinLesionModel
from utils.transforms import get_efficientnet_transforms, get_vit_transforms

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']


def load_model(checkpoint_path, num_classes=7, device='cpu'):
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    stn_enabled = any('stn_loc' in k for k in state_dict.keys())
    model = SkinLesionModel(num_classes=num_classes, stn_enabled=stn_enabled)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict(image_path, checkpoint_path, angles=(0, 90, 180, 270), device='cpu'):
    """Average softmax probabilities across rotation angles and return top prediction."""
    model = load_model(checkpoint_path, device=device)

    tf_e = get_efficientnet_transforms(image_size=224, train=False)
    tf_v = get_vit_transforms(image_size=224, train=False)

    img = Image.open(image_path).convert('RGB')

    sum_probs = None
    with torch.no_grad():
        for angle in angles:
            rotated = img.rotate(angle)
            x_e = tf_e(rotated).unsqueeze(0).to(device)
            x_v = tf_v(rotated).unsqueeze(0).to(device)
            logits = model(x_e, x_v)
            probs = torch.softmax(logits, dim=1).cpu()
            sum_probs = probs if sum_probs is None else sum_probs + probs

    avg_probs = sum_probs / len(angles)
    pred_idx = int(avg_probs.argmax(dim=1).item())
    confidence = float(avg_probs[0, pred_idx].item())
    return CLASS_NAMES[pred_idx], pred_idx, confidence, avg_probs[0].numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Single-image skin lesion prediction')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--angles', type=str, default='0,90,180,270', help='Rotation angles for TTA')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    angles = [int(a) for a in args.angles.split(',')]
    class_name, pred_idx, confidence, probs = predict(args.image, args.checkpoint, angles, args.device)

    print(f"Prediction : {class_name} (class {pred_idx})")
    print(f"Confidence : {confidence:.1%}")
    print("All class probabilities:")
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  {name}: {p:.4f}")
