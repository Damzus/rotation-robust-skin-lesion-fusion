import os
import sys
import argparse
import random
from dataclasses import dataclass, field
from collections.abc import Mapping

# Add parent directory to path to allow imports from utils, models, etc.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import mlflow
except ModuleNotFoundError:  # local/dev runs without the Azure mlflow dependency
    class _NoOpMlflow:
        def log_params(self, *a, **k):
            pass

        def log_metrics(self, *a, **k):
            pass

    mlflow = _NoOpMlflow()
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from transformers import ViTModel, AutoImageProcessor
from models.skin_lesion_model import SkinLesionModel
from transformers.utils import logging as hf_logging
from tqdm import tqdm
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


NP_RNG = np.random.default_rng(42)


def set_seed(seed: int):
    """Fix all random sources for full reproducibility."""
    global NP_RNG
    random.seed(seed)
    np.random.seed(seed)
    NP_RNG = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _normalize_size_info(size_info):
    if hasattr(size_info, "to_dict"):
        return size_info.to_dict()
    if hasattr(size_info, "items") and not isinstance(size_info, Mapping):
        return dict(size_info.items())
    if hasattr(size_info, "keys") and hasattr(size_info, "__getitem__"):
        try:
            return {key: size_info[key] for key in size_info.keys()}
        except Exception:
            return size_info
    return size_info


def _extract_mapping_resize_size(size_info):
    for key in ('shortest_edge', 'shortest_side', 'size'):
        if key in size_info:
            return int(size_info[key])
    if 'height' in size_info and 'width' in size_info:
        return int(size_info['height']), int(size_info['width'])
    return 224


def _extract_vit_resize_size(size_info):
    """Convert Hugging Face image processor size metadata to int or (h, w)."""
    size_info = _normalize_size_info(size_info)

    if isinstance(size_info, Mapping):
        return _extract_mapping_resize_size(size_info)

    if isinstance(size_info, tuple):
        return int(size_info[0]), int(size_info[1])

    if hasattr(size_info, "height") and hasattr(size_info, "width"):
        return int(size_info.height), int(size_info.width)

    return int(size_info)


class FocalLoss(nn.Module):
    """Focal loss for classification (Lin et al., ICCV 2017)."""
    def __init__(self, gamma=2.0, weight=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, input, target):
        ce = nn.functional.cross_entropy(input, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        if self.reduction == 'mean':
            return focal.mean()
        elif self.reduction == 'sum':
            return focal.sum()
        else:
            return focal


from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings

# SequentialLR internally passes epoch to sub-schedulers in some PyTorch versions,
# triggering a spurious deprecation warning. Our code calls scheduler.step() correctly.
warnings.filterwarnings(
    "ignore",
    message="The epoch parameter in `scheduler.step\\(\\)`",
    category=UserWarning,
)

# ---------------- Dataset ----------------

class SkinLesionDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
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
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


class DualTransformDataset(torch.utils.data.Dataset):
    """Dataset that returns two differently-transformed versions of the same image.
    This avoids zipping two DataLoaders which can misalign samples when shuffling.
    Returns: (img_e, img_v, label)
    """
    def __init__(self, root_dir, transform_e=None, transform_v=None):
        self.root_dir = root_dir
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
        img_e, img_v = img, img
        if self.transform_e:
            img_e = self.transform_e(img_e)
        if self.transform_v:
            img_v = self.transform_v(img_v)
        return img_e, img_v, self.labels[idx]

# ---------------- Model ----------------
# SkinLesionModel imported from models.skin_lesion_model


def build_model(mode: str, num_classes: int, fusion_dim: int = 512, stn_enabled: bool = False,
                vit_pool: str = 'mean', no_gate: bool = False):
    """Factory to build model variants: 'effnet', 'vit', 'fusion', 'fusion-stn',
    'fusion-no-gate', 'fusion-xattn'. Used for the SOTA dual-branch baseline comparison:
    single-branch (effnet/vit), naive equal-weight fusion (fusion-no-gate), cross-attention
    fusion (fusion-xattn), gated fusion without STN (fusion), and the full model (fusion-stn).

    vit_pool ('mean'|'cls') and no_gate are one-factor-at-a-time ablation knobs (AE-R1 point 4):
    they compose with any fusion mode so exactly one factor changes from the reported config."""
    if mode not in ('effnet', 'vit', 'fusion', 'fusion-stn', 'fusion-no-gate', 'fusion-xattn'):
        raise ValueError(f"Unknown mode: {mode}")

    if mode == 'effnet':
        # small wrapper that uses EfficientNet branch only (attr named 'efficientnet' so the
        # shared _unfreeze_layers / param-group code finds it unchanged)
        class EffNetOnly(nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.efficientnet = base_model.efficientnet
                self.ef_proj = nn.Linear(self.efficientnet._fc.in_features, fusion_dim)
                self.classifier = nn.Sequential(
                    nn.Linear(fusion_dim, fusion_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(fusion_dim // 2, num_classes)
                )

            def forward(self, x_efficient, x_vit=None):
                ef = self.efficientnet.extract_features(x_efficient).mean([2,3])
                ef_p = self.ef_proj(ef)
                return self.classifier(ef_p)

        base = SkinLesionModel(num_classes=num_classes, fusion_dim=fusion_dim, stn_enabled=False)
        return EffNetOnly(base)

    if mode == 'fusion-xattn':
        # Bidirectional cross-attention fusion (representative SOTA attention-based dual-branch
        # design): each branch's projected feature attends to the other before concatenation.
        # No STN and no scalar gate, isolating attention fusion as the combination mechanism.
        base = SkinLesionModel(num_classes=num_classes, fusion_dim=fusion_dim, stn_enabled=False)

        class XAttnFusion(nn.Module):
            def __init__(self, b):
                super().__init__()
                self.efficientnet = b.efficientnet
                self.vit = b.vit
                self.ef_proj = b.ef_proj
                self.vf_proj = b.vf_proj
                self.xattn_e2v = nn.MultiheadAttention(fusion_dim, num_heads=4, batch_first=True)
                self.xattn_v2e = nn.MultiheadAttention(fusion_dim, num_heads=4, batch_first=True)
                self.classifier = nn.Sequential(
                    nn.Linear(fusion_dim * 2, fusion_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(fusion_dim, num_classes)
                )

            def forward(self, x_efficient, x_vit):
                ef = self.efficientnet.extract_features(x_efficient).mean([2, 3])
                vf = self.vit(pixel_values=x_vit).last_hidden_state.mean(dim=1)
                ef_p = self.ef_proj(ef).unsqueeze(1)   # (B,1,D)
                vf_p = self.vf_proj(vf).unsqueeze(1)   # (B,1,D)
                a_e, _ = self.xattn_e2v(ef_p, vf_p, vf_p)  # EfficientNet queries ViT
                a_v, _ = self.xattn_v2e(vf_p, ef_p, ef_p)  # ViT queries EfficientNet
                fused = torch.cat([a_e.squeeze(1), a_v.squeeze(1)], dim=1)  # (B,2D)
                return self.classifier(fused)

        return XAttnFusion(base)

    if mode == 'vit':
        class ViTOnly(nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.vit = base_model.vit
                self.vf_proj = nn.Linear(self.vit.config.hidden_size, fusion_dim)
                self.classifier = nn.Sequential(
                    nn.Linear(fusion_dim, fusion_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(fusion_dim // 2, num_classes)
                )

            def forward(self, x_efficient, x_vit):
                vit_outputs = self.vit(pixel_values=x_vit)
                vf = vit_outputs.last_hidden_state[:, 0, :]  # CLS token
                vf_p = self.vf_proj(vf)
                return self.classifier(vf_p)

        base = SkinLesionModel(num_classes=num_classes, fusion_dim=fusion_dim, stn_enabled=False)
        return ViTOnly(base)

    # fusion variants use the full SkinLesionModel. The mode is authoritative for STN: only
    # 'fusion-stn' enables it; 'fusion' and 'fusion-no-gate' are STN-free by definition. (Do NOT
    # OR in stn_enabled here — the default stn_enabled=True would otherwise silently switch STN on
    # for the no-STN baselines, collapsing the STN ablation.)
    if mode in ('fusion', 'fusion-stn', 'fusion-no-gate'):
        stn = (mode == 'fusion-stn')
        model = SkinLesionModel(num_classes=num_classes, fusion_dim=fusion_dim, stn_enabled=stn,
                                vit_pool=vit_pool)
        if mode == 'fusion-no-gate' or no_gate:
            # replace gate with equal-weight constant
            class ConstantGate(nn.Module):
                def forward(self, x):
                    return torch.full((x.size(0), 1), 0.5, device=x.device)
            model.gate = ConstantGate()
        return model

def mixup_data(x1, x2, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    lam = float(NP_RNG.beta(alpha, alpha)) if alpha > 0 else 1.0

    batch_size = x1.size()[0]
    index = torch.randperm(batch_size).to(x1.device)

    mixed_x1 = lam * x1 + (1 - lam) * x1[index, :]
    mixed_x2 = lam * x2 + (1 - lam) * x2[index, :]
    y_a, y_b = y, y[index]
    return mixed_x1, mixed_x2, y_a, y_b, lam


def cutmix_data(x1, x2, y, alpha=1.0):
    '''Returns cutmix inputs, pairs of targets, and lambda'''
    lam = float(NP_RNG.beta(alpha, alpha)) if alpha > 0 else 1.0

    batch_size, _, H, W = x1.size()
    index = torch.randperm(batch_size).to(x1.device)

    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = int(NP_RNG.integers(W))
    cy = int(NP_RNG.integers(H))

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    x1_cut = x1.clone()
    x2_cut = x2.clone()
    x1_cut[:, :, bby1:bby2, bbx1:bbx2] = x1[index, :, bby1:bby2, bbx1:bbx2]
    x2_cut[:, :, bby1:bby2, bbx1:bbx2] = x2[index, :, bby1:bby2, bbx1:bbx2]

    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / float(W * H))
    y_a, y_b = y, y[index]
    return x1_cut, x2_cut, y_a, y_b, lam


@dataclass
class TrainConfig:
    num_epochs: int = 20
    warmup_epochs: int = 2
    patience: int = 5
    best_model_path: str = "checkpoints/best_model.pth"
    use_amp: bool = True
    scheduler_type: str = 'plateau'
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    seed: int | None = None
    run_name: str = "skin_lesion_exp"
    freeze_backbone: bool = False
    # Paper 3: rotation-consistency training. lambda=0.0 reproduces the Paper 2 recipe exactly.
    rotation_consistency_lambda: float = 0.0
    consistency_loss_type: str = 'kl'      # 'kl' (symmetric, on softmax) | 'mse' (on logits) | 'cosine'
    consistency_mode: str = 'continuous'   # 'continuous' (delta ~ U[0,360)) | 'cardinal' (delta in {90,180,270})


def _unfreeze_layers(model, epoch, warmup_epochs, full_unfreeze=False):
    if epoch != warmup_epochs:
        return

    # Unfreeze last 3 EfficientNet blocks and last 3 ViT encoder layers for fine-tuning
    eff_unfreeze = {'blocks.5', 'blocks.6', 'blocks.7'}
    vit_unfreeze = {'encoder.layer.9', 'encoder.layer.10', 'encoder.layer.11'}
    # getattr guards let single-branch baseline variants (effnet-only / vit-only) reuse this path.
    eff = getattr(model, 'efficientnet', None)
    if eff is not None:
        for name, parameter in eff.named_parameters():
            if full_unfreeze or any(l in name for l in eff_unfreeze):
                parameter.requires_grad = True
    vit = getattr(model, 'vit', None)
    if vit is not None:
        for name, parameter in vit.named_parameters():
            if full_unfreeze or any(l in name for l in vit_unfreeze):
                parameter.requires_grad = True
    if hasattr(model, 'stn_loc'):
        for p in model.stn_loc.parameters():
            p.requires_grad = True


def _consistency_loss(model, imgs_e, imgs_v, logits_orig, loss_type, mode, device, use_amp):
    """Rotation-consistency penalty: divergence between f(x) and f(R_delta x).

    `logits_orig` are the already-computed clean logits f(x), reused so only ONE extra
    forward (the rotated branch) is needed per step. A single rotation angle is sampled
    per step — cheap and, in expectation over training, covers the whole angle range.
    Both branches keep gradients (symmetric consistency). Divergence is computed in fp32
    for numerical stability under AMP.
    """
    if mode == 'cardinal':
        angle = float(random.choice([90.0, 180.0, 270.0]))
    else:  # 'continuous'
        angle = float(random.uniform(0.0, 360.0))

    # torchvision functional.rotate handles batched (B,C,H,W) tensors directly.
    rot_e = transforms.functional.rotate(imgs_e, angle)
    rot_v = transforms.functional.rotate(imgs_v, angle)
    with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
        logits_rot = model(rot_e, rot_v)

    lo = logits_orig.float()
    lr = logits_rot.float()
    if loss_type == 'mse':
        return nn.functional.mse_loss(lr, lo)
    if loss_type == 'cosine':
        return (1.0 - nn.functional.cosine_similarity(lr, lo, dim=1)).mean()
    # default 'kl': symmetric KL on softmax (probability-space invariance)
    log_p = nn.functional.log_softmax(lo, dim=1)
    log_q = nn.functional.log_softmax(lr, dim=1)
    kl_pq = nn.functional.kl_div(log_q, log_p, reduction='batchmean', log_target=True)
    kl_qp = nn.functional.kl_div(log_p, log_q, reduction='batchmean', log_target=True)
    return 0.5 * (kl_pq + kl_qp)


def _forward_loss(model, criterion, imgs_e, imgs_v, labels, device, use_amp, mixup_alpha, cutmix_alpha,
                  consistency_lambda=0.0, consistency_loss_type='kl', consistency_mode='continuous'):
    # Preserve clean (un-mixed) inputs for the consistency anchor.
    clean_e, clean_v = imgs_e, imgs_v
    with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
        if cutmix_alpha > 0:
            imgs_e, imgs_v, y_a, y_b, lam = cutmix_data(imgs_e, imgs_v, labels, cutmix_alpha)
            logits = model(imgs_e, imgs_v)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            dominant = y_a if lam >= 0.5 else y_b
        elif mixup_alpha > 0:
            imgs_e, imgs_v, y_a, y_b, lam = mixup_data(imgs_e, imgs_v, labels, mixup_alpha)
            logits = model(imgs_e, imgs_v)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            dominant = y_a if lam >= 0.5 else y_b
        else:
            logits = model(imgs_e, imgs_v)
            loss = criterion(logits, labels)
            dominant = labels

    if consistency_lambda > 0:
        # Anchor on clean logits. With no mixup/cutmix (Paper 2 recipe) `logits` already are
        # the clean logits, so no extra clean forward is needed.
        if cutmix_alpha > 0 or mixup_alpha > 0:
            with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
                logits_clean = model(clean_e, clean_v)
        else:
            logits_clean = logits
        cons = _consistency_loss(
            model, clean_e, clean_v, logits_clean,
            consistency_loss_type, consistency_mode, device, use_amp,
        )
        loss = loss + consistency_lambda * cons

    return logits, loss, dominant


def _run_train_epoch(model, train_loader, criterion, optimizer, scaler, device, config, epoch):
    model.train()
    if not config.freeze_backbone:
        _unfreeze_layers(model, epoch, config.warmup_epochs, full_unfreeze=(epoch >= config.warmup_epochs))

    running_loss, running_correct, running_total = 0.0, 0, 0
    train_batches = 0
    for imgs_e, imgs_v, labels in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{config.num_epochs}", leave=False, disable=True):
        imgs_e, imgs_v, labels = imgs_e.to(device), imgs_v.to(device), labels.to(device)
        optimizer.zero_grad()
        logits, loss, dominant = _forward_loss(
            model,
            criterion,
            imgs_e,
            imgs_v,
            labels,
            device,
            config.use_amp,
            config.mixup_alpha,
            config.cutmix_alpha,
            config.rotation_consistency_lambda,
            config.consistency_loss_type,
            config.consistency_mode,
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        preds = logits.argmax(dim=1)
        running_correct += (preds == dominant).sum().item()
        running_total += labels.size(0)
        train_batches += 1

    train_loss = running_loss / train_batches if train_batches > 0 else 0.0
    train_acc = 100 * running_correct / running_total
    return train_loss, train_acc


def _run_validation_epoch(model, val_loader, criterion, device, use_amp):
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    val_batches = 0
    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            imgs_e, imgs_v, labels = imgs_e.to(device), imgs_v.to(device), labels.to(device)
            with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
                logits = model(imgs_e, imgs_v)
                loss = criterion(logits, labels)

            val_loss += loss.item()
            preds = logits.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            val_batches += 1

    avg_val_loss = val_loss / val_batches if val_batches > 0 else 0.0
    val_acc = 100 * val_correct / val_total
    return avg_val_loss, val_acc


def _step_scheduler(scheduler, scheduler_type, val_loss):
    if scheduler_type == 'plateau':
        scheduler.step(val_loss)
        return
    scheduler.step()


def _save_checkpoint(model, optimizer, scheduler, scaler, best_model_path, epoch, val_acc, val_loss, seed, run_name):
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    ckpt = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': getattr(scheduler, 'state_dict', lambda: None)(),
        'scaler_state': scaler.state_dict() if scaler is not None else None,
        'val_acc': val_acc,
        'val_loss': val_loss,
        'seed': seed,
        'run_name': run_name,
    }
    torch.save(ckpt, best_model_path)


def _load_checkpoint_for_eval(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_state = checkpoint.get('model_state', checkpoint)
    model.load_state_dict(model_state)
    model.to(device)
    model.eval()

    epoch = checkpoint.get('epoch', 'unknown')
    val_acc = checkpoint.get('val_acc', 'unknown')
    seed = checkpoint.get('seed', 'unknown')
    print(f"Loaded checkpoint for evaluation: {checkpoint_path}")
    print(f"  ↳ checkpoint epoch: {epoch}, val_acc: {val_acc}, seed: {seed}")


def train_model(model,
                train_loader, val_loader,
                criterion, optimizer, scheduler,
                device,
                config: TrainConfig):
    writer = SummaryWriter(log_dir=os.path.join("runs", config.run_name))
    best_val_acc = 0.0
    no_improve   = 0
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_amp and device.type == 'cuda')

    for epoch in range(config.num_epochs):
        train_loss, train_acc = _run_train_epoch(model, train_loader, criterion, optimizer, scaler, device, config, epoch)
        val_loss, val_acc = _run_validation_epoch(model, val_loader, criterion, device, config.use_amp)
        _step_scheduler(scheduler, config.scheduler_type, val_loss)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("Acc/train",  train_acc,  epoch)
        writer.add_scalar("Acc/val",    val_acc,    epoch)

        current_lr = optimizer.param_groups[-1]['lr']  # head LR
        writer.add_scalar("LR/head", current_lr, epoch)
        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "lr": current_lr,
        }, step=epoch)
        print(f"[{epoch+1}/{config.num_epochs}] Train: {train_loss:.4f}, {train_acc:.2f}% | Val: {val_loss:.4f}, {val_acc:.2f}% | LR: {current_lr:.2e}")
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            no_improve = 0
        else:
            no_improve += 1

        if is_best:
            _save_checkpoint(
                model,
                optimizer,
                scheduler,
                scaler,
                config.best_model_path,
                epoch,
                val_acc,
                val_loss,
                config.seed,
                config.run_name,
            )
            print("  ↳ Saved improved checkpoint.")
        if no_improve >= config.patience:
            print(f"No improvement for {config.patience} epochs — early stopping.")
            break

    writer.close()
    print(f"Training complete. Best Val Acc: {best_val_acc:.2f}%")

# ---------------- Metrics ----------------

def _find_temperature_from_logits(logits_np, labels_np):
    """Post-hoc temperature scaling: find T that minimises NLL on the given logits."""
    logits_t = torch.tensor(logits_np, dtype=torch.float32)
    labels_t = torch.tensor(labels_np, dtype=torch.long)
    temperature = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits_t / temperature.clamp(min=1e-3), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.item())


def _calibrated_probs(logits_np, temperature):
    x = logits_np / temperature
    x -= x.max(axis=1, keepdims=True)
    e_x = np.exp(x)
    return e_x / e_x.sum(axis=1, keepdims=True)


def compute_metrics(model, val_loader, device):
    model.eval()
    all_labels, all_preds, all_probs, all_logits = [], [], [], []
    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            imgs_e, imgs_v, labels = imgs_e.to(device), imgs_v.to(device), labels.to(device)
            logits = model(imgs_e, imgs_v)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_logits = np.array(all_logits)

    results = {}
    # Macro/weighted metrics
    results['f1_weighted'] = f1_score(all_labels, all_preds, average='weighted')
    results['precision_weighted'] = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    results['recall_weighted'] = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

    # Per-class metrics
    per_class = {}
    n_classes = all_probs.shape[1]
    for cls in range(n_classes):
        cls_true = (all_labels == cls).astype(int)
        cls_prob = all_probs[:, cls]
        try:
            auc = roc_auc_score(cls_true, cls_prob)
        except Exception:
            auc = float('nan')
        # compute precision/recall/f1 treating class vs rest as binary
        p, r, f, _ = precision_recall_fscore_support(cls_true, (all_preds == cls).astype(int), average='binary', zero_division=0)
        per_class[cls] = {'roc_auc': auc, 'precision': float(p), 'recall': float(r), 'f1': float(f)}
    results['per_class'] = per_class

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    results['confusion_matrix'] = cm.tolist()

    # ECE before and after temperature scaling calibration
    results['ece'] = compute_ece(all_labels, all_probs)
    T = _find_temperature_from_logits(all_logits, all_labels)
    cal_probs = _calibrated_probs(all_logits, T)
    results['temperature'] = T
    results['ece_calibrated'] = compute_ece(all_labels, cal_probs)

    print(
        f"Weighted F1: {results['f1_weighted']:.4f}, Precision: {results['precision_weighted']:.4f}, "
        f"Recall: {results['recall_weighted']:.4f}"
    )
    print(f"ECE: {results['ece']:.4f} → {results['ece_calibrated']:.4f} after calibration (T={T:.3f})")
    return results


def plot_confusion_matrix(cm, classes, out_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(np.array(cm), annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def compute_ece(all_labels, all_probs, n_bins=15):
    """Expected Calibration Error: measures confidence-accuracy alignment."""
    confidences = all_probs.max(axis=1)
    predictions = all_probs.argmax(axis=1)
    accuracies = (predictions == all_labels).astype(float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() > 0:
            ece += np.abs(confidences[mask].mean() - accuracies[mask].mean()) * mask.mean()
    return float(ece)


def plot_calibration(all_labels, all_probs, n_bins=10, out_path=None):
    plt.figure(figsize=(6, 6))
    n_classes = all_probs.shape[1]
    for cls in range(n_classes):
        prob = all_probs[:, cls]
        true = (all_labels == cls).astype(int)
        frac_pos, mean_pred = calibration_curve(true, prob, n_bins=n_bins)
        plt.plot(mean_pred, frac_pos, marker='o', label=f'class_{cls}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('Mean predicted probability')
    plt.ylabel('Fraction of positives')
    plt.legend(fontsize=7)
    if out_path:
        plt.savefig(out_path)
        plt.close()


def evaluate_rotation_curve(model, val_loader, device, angles, out_prefix='results'):
    """Evaluate accuracy at each rotation angle independently (no TTA) for true RRD measurement."""
    rotation_scores = {}
    all_results = {}
    for angle in angles:
        print(f"Evaluating angle {angle}")
        model.eval()
        all_labels, all_preds, all_probs = [], [], []
        with torch.no_grad():
            for imgs_e, imgs_v, labels in val_loader:
                imgs_e_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_e])
                imgs_v_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_v])
                imgs_e_rot, imgs_v_rot = imgs_e_rot.to(device), imgs_v_rot.to(device)
                logits = model(imgs_e_rot, imgs_v_rot)
                probs = torch.softmax(logits, dim=1)
                preds = probs.argmax(dim=1)
                labels = labels.to(device)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)

        acc = 100.0 * (all_preds == all_labels).mean() if all_labels.size > 0 else 0.0
        rotation_scores[angle] = acc
        r_metrics = {}
        r_metrics['acc'] = float(acc)
        # compute per-class metrics and AUC
        try:
            r_metrics.update({'metrics': compute_metrics_from_arrays(all_labels, all_preds, all_probs)})
        except Exception as e:
            warnings.warn(f"Metrics computation failed for angle {angle}: {e}")
        all_results[angle] = r_metrics

    # save rotation accuracy plot
    plt.figure()
    xs = sorted(rotation_scores.keys())
    ys = [rotation_scores[x] for x in xs]
    plt.plot(xs, ys, marker='o')
    plt.xlabel('Rotation angle (deg)')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy vs Rotation')
    plt.grid(True)
    plt.savefig(f"{out_prefix}_accuracy_vs_rotation.png")
    plt.close()

    # save results json
    with open(f"{out_prefix}_rotation_results.json", 'w') as fh:
        json.dump({'rotation_scores': rotation_scores, 'details': all_results}, fh, indent=2)

    return rotation_scores, all_results


def compute_metrics_from_arrays(all_labels, all_preds, all_probs):
    res = {}
    res['f1_weighted'] = float(f1_score(all_labels, all_preds, average='weighted'))
    res['precision_weighted'] = float(precision_score(all_labels, all_preds, average='weighted', zero_division=0))
    res['recall_weighted'] = float(recall_score(all_labels, all_preds, average='weighted', zero_division=0))
    n_classes = all_probs.shape[1]
    per_class = {}
    for cls in range(n_classes):
        cls_true = (all_labels == cls).astype(int)
        cls_prob = all_probs[:, cls]
        try:
            auc = float(roc_auc_score(cls_true, cls_prob))
        except Exception:
            auc = float('nan')
        per_class[cls] = {'roc_auc': auc}
    res['per_class'] = per_class
    res['ece'] = compute_ece(all_labels, all_probs)
    return res

def evaluate_on_rotated(model, val_loader, device, angle):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            imgs_e_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_e])
            imgs_v_rot = torch.stack([transforms.functional.rotate(img, angle) for img in imgs_v])
            imgs_e_rot, imgs_v_rot, labels = imgs_e_rot.to(device), imgs_v_rot.to(device), labels.to(device)
            logits = model(imgs_e_rot, imgs_v_rot)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total if total > 0 else 0


# ---------------- TTA / Ensemble ----------------

def _tta_views(imgs_e, imgs_v):
    """Return 6 deterministic (e, v) view pairs for test-time augmentation.
    Views: original, 90°, 180°, 270° rotations, horizontal flip, vertical flip.
    """
    import torchvision.transforms.functional as TF
    r90_e  = torch.stack([TF.rotate(img,  90) for img in imgs_e])
    r90_v  = torch.stack([TF.rotate(img,  90) for img in imgs_v])
    r180_e = torch.stack([TF.rotate(img, 180) for img in imgs_e])
    r180_v = torch.stack([TF.rotate(img, 180) for img in imgs_v])
    r270_e = torch.stack([TF.rotate(img, 270) for img in imgs_e])
    r270_v = torch.stack([TF.rotate(img, 270) for img in imgs_v])
    hf_e   = torch.stack([TF.hflip(img) for img in imgs_e])
    hf_v   = torch.stack([TF.hflip(img) for img in imgs_v])
    vf_e   = torch.stack([TF.vflip(img) for img in imgs_e])
    vf_v   = torch.stack([TF.vflip(img) for img in imgs_v])
    return [
        (imgs_e,  imgs_v),
        (r90_e,   r90_v),
        (r180_e,  r180_v),
        (r270_e,  r270_v),
        (hf_e,    hf_v),
        (vf_e,    vf_v),
    ]


def compute_metrics_tta(model, val_loader, device, n_views=6):
    """Validation metrics averaged over N deterministic TTA views."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            views = _tta_views(imgs_e, imgs_v)[:n_views]
            avg_probs = None
            for e_aug, v_aug in views:
                logits = model(e_aug.to(device), v_aug.to(device))
                p = torch.softmax(logits, dim=1)
                avg_probs = p if avg_probs is None else avg_probs + p
            avg_probs = avg_probs / len(views)
            preds = avg_probs.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(avg_probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc = 100.0 * (all_preds == all_labels).mean()
    f1  = f1_score(all_labels, all_preds, average='weighted')
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    print(f"[TTA ×{n_views}] Acc: {acc:.2f}%  F1: {f1:.4f}  Prec: {prec:.4f}  Rec: {rec:.4f}")
    return {'accuracy': acc, 'f1_weighted': f1, 'precision_weighted': prec, 'recall_weighted': rec}


def compute_metrics_ensemble(models, val_loader, device, use_tta=False):
    """Average softmax probs across N checkpoints (+ optional 6-view TTA)."""
    for m in models:
        m.eval()
    n_models = len(models)

    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs_e, imgs_v, labels in val_loader:
            views = _tta_views(imgs_e, imgs_v) if use_tta else [(imgs_e, imgs_v)]
            avg_probs = None
            for e_aug, v_aug in views:
                e_aug, v_aug = e_aug.to(device), v_aug.to(device)
                for m in models:
                    p = torch.softmax(m(e_aug, v_aug), dim=1)
                    avg_probs = p if avg_probs is None else avg_probs + p
            avg_probs = avg_probs / (len(views) * n_models)
            preds = avg_probs.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(avg_probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc  = 100.0 * (all_preds == all_labels).mean()
    f1   = f1_score(all_labels, all_preds, average='weighted')
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    tag  = f"ensemble×{n_models}" + ("+TTA×6" if use_tta else "")
    print(f"[{tag}] Acc: {acc:.2f}%  F1: {f1:.4f}  Prec: {prec:.4f}  Rec: {rec:.4f}")
    return {'accuracy': acc, 'f1_weighted': f1, 'precision_weighted': prec, 'recall_weighted': rec}


# ---------------- Main ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train skin lesion fusion model")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.025,
        help="Label smoothing factor for CrossEntropyLoss (recommended: 0.0 to 0.1, 0.0 disables)",
    )
    parser.add_argument(
        "--random-erasing-p",
        type=float,
        default=0.0,
        help="RandomErasing probability for train transforms (0.0 disables)",
    )
    parser.add_argument(
        "--use-balanced-sampler",
        action="store_true",
        default=True,
        help="Use WeightedRandomSampler to oversample minority classes (default: True)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="MixUp alpha for data augmentation (0.0 disables)",
    )
    parser.add_argument(
        "--cutmix-alpha",
        type=float,
        default=0.0,
        help="CutMix alpha for data augmentation (0.0 disables)",
    )
    parser.add_argument(
        "--loss-type",
        choices=["cross_entropy", "focal"],
        default="cross_entropy",
        help="Loss function type (cross_entropy or focal)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--best-model-path",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to save the best checkpoint.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training, load --best-model-path, and run only final validation/rotation evaluation.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory containing train/ and val/ subfolders.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Initialise model weights from this checkpoint before training (domain-adaptation fine-tuning).",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        default=False,
        help="Keep backbone fully frozen for entire training (disables _unfreeze_layers at warmup end).",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        default=False,
        help="Apply 10-view test-time augmentation (0/45/90/135/180/225/270/315°, hflip, vflip) at final evaluation.",
    )
    parser.add_argument(
        "--ensemble-paths",
        nargs="+",
        default=[],
        metavar="PATH",
        help="Paths to additional checkpoints to ensemble with --best-model-path (average softmax probs).",
    )
    parser.add_argument(
        "--rotation-consistency-lambda",
        type=float,
        default=0.0,
        help="Paper 3: weight for the rotation-consistency loss (0.0 disables; reproduces Paper 2).",
    )
    parser.add_argument(
        "--consistency-loss-type",
        choices=["kl", "mse", "cosine"],
        default="kl",
        help="Divergence used by the rotation-consistency loss (kl=symmetric KL on softmax).",
    )
    parser.add_argument(
        "--consistency-mode",
        choices=["continuous", "cardinal"],
        default="continuous",
        help="Rotation sampling for consistency: continuous U[0,360) or cardinal {90,180,270}.",
    )
    parser.add_argument(
        "--no-stn",
        action="store_true",
        default=False,
        help="Disable the Spatial Transformer Network (STN ablation: invariance-by-objective only).",
    )
    parser.add_argument(
        "--model-mode",
        choices=["effnet", "vit", "fusion", "fusion-stn", "fusion-no-gate", "fusion-xattn"],
        default=None,
        help="Baseline model variant for the dual-branch comparison. Default (None) reproduces the "
             "reported model: fusion-stn, or fusion when --no-stn is set.",
    )
    parser.add_argument(
        "--no-geo-aug",
        action="store_true",
        default=False,
        help="Disable geometric/photometric train augmentation (360-degree rotation, flips, colour "
             "jitter) for the augmentation-isolation ablation. Default keeps them on.",
    )
    parser.add_argument(
        "--vit-pool",
        choices=["mean", "cls"],
        default="mean",
        help="ViT token pooling for fusion models: 'mean' (reported) or 'cls'. One-factor ablation "
             "of the pooling strategy (AE-R1 point 4); changes only this factor from the full model.",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        default=False,
        help="Replace the scalar attention gate with a fixed equal-weight (0.5) combination while "
             "keeping every other factor. One-factor ablation of the gating mechanism (R2 point 7).",
    )
    parser.add_argument(
        "--rotation-step",
        type=int,
        default=15,
        help="Angular step (degrees) for the final rotation-robustness sweep (15 -> 24 angles; "
             "5 -> 72 angles for a denser, near-continuous profile).",
    )
    parser.add_argument(
        "--rotation-random",
        type=int,
        default=0,
        help="Number of additional random continuous angles in [0,360) to include in the rotation "
             "sweep, approximating continuous-rotation robustness rather than a fixed grid.",
    )
    args = parser.parse_args()

    TRAIN_PATH   = os.path.join(args.data_dir, 'train')
    VAL_PATH     = os.path.join(args.data_dir, 'val')
    BATCH_SIZE   = 16  # Reverted - smaller batch size works better with your data
    NUM_WORKERS  = 0 if args.eval_only else 4
    LR           = 1e-3  # Reverted - original LR was more stable
    WEIGHT_DECAY = 1e-5
    LABEL_SMOOTHING = args.label_smoothing
    RANDOM_ERASING_P = args.random_erasing_p
    USE_BALANCED_SAMPLER = args.use_balanced_sampler
    SEED          = args.seed
    MIXUP_ALPHA   = args.mixup_alpha
    CUTMIX_ALPHA  = args.cutmix_alpha
    LOSS_TYPE     = args.loss_type
    NUM_EPOCHS    = args.epochs
    PATIENCE      = 15
    BEST_PATH     = args.best_model_path
    STN_ENABLED   = not args.no_stn
    FREEZE_BACKBONE = args.freeze_backbone
    CONSISTENCY_LAMBDA = args.rotation_consistency_lambda
    CONSISTENCY_LOSS_TYPE = args.consistency_loss_type
    CONSISTENCY_MODE = args.consistency_mode

    if not (0.0 <= LABEL_SMOOTHING <= 0.2):
        raise ValueError(f"--label-smoothing must be between 0.0 and 0.2, got {LABEL_SMOOTHING}")
    if not (0.0 <= RANDOM_ERASING_P <= 1.0):
        raise ValueError(f"--random-erasing-p must be between 0.0 and 1.0, got {RANDOM_ERASING_P}")
    if CONSISTENCY_LAMBDA < 0.0:
        raise ValueError(f"--rotation-consistency-lambda must be >= 0.0, got {CONSISTENCY_LAMBDA}")

    if SEED is not None:
        set_seed(SEED)

    mlflow.log_params({
        "seed": SEED,
        "label_smoothing": LABEL_SMOOTHING,
        "mixup_alpha": MIXUP_ALPHA,
        "cutmix_alpha": CUTMIX_ALPHA,
        "random_erasing_p": RANDOM_ERASING_P,
        "loss_type": LOSS_TYPE,
        "num_epochs": NUM_EPOCHS,
        "patience": PATIENCE,
        "stn_enabled": STN_ENABLED,
        "batch_size": 16,
        "freeze_backbone": FREEZE_BACKBONE,
        "rotation_consistency_lambda": CONSISTENCY_LAMBDA,
        "consistency_loss_type": CONSISTENCY_LOSS_TYPE,
        "consistency_mode": CONSISTENCY_MODE,
    })

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Label smoothing: {LABEL_SMOOTHING}")
    print(f"Random erasing p: {RANDOM_ERASING_P}")
    print(f"Balanced sampler: {USE_BALANCED_SAMPLER}")
    print(f"MixUp alpha: {MIXUP_ALPHA}")
    print(f"CutMix alpha: {CUTMIX_ALPHA}")
    print(f"Loss type: {LOSS_TYPE}")
    print(f"Seed: {SEED}")

    # Use centralized transform factories so preprocessing for each backbone is explicit
    vit_processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224')
    vit_resize_size = _extract_vit_resize_size(vit_processor.size)

    vit_mean, vit_std = vit_processor.image_mean, vit_processor.image_std

    # Import helper factories from utils
    from utils.transforms import get_efficientnet_transforms, get_vit_transforms

    GEO_AUG = not args.no_geo_aug
    print(f"Geometric train augmentation (rotation/flip/jitter): {GEO_AUG}")
    train_tf_e = get_efficientnet_transforms(image_size=224, train=True, random_erasing_p=RANDOM_ERASING_P, geo_aug=GEO_AUG)
    val_tf_e = get_efficientnet_transforms(image_size=224, train=False)

    train_tf_v = get_vit_transforms(image_size=vit_resize_size, mean=vit_mean, std=vit_std, train=True, random_erasing_p=RANDOM_ERASING_P, geo_aug=GEO_AUG)
    val_tf_v = get_vit_transforms(image_size=vit_resize_size, mean=vit_mean, std=vit_std, train=False)

    train_ds = DualTransformDataset(TRAIN_PATH, transform_e=train_tf_e, transform_v=train_tf_v)
    val_ds = DualTransformDataset(VAL_PATH, transform_e=val_tf_e, transform_v=val_tf_v)

    if USE_BALANCED_SAMPLER:
        from torch.utils.data import WeightedRandomSampler
        label_counts = np.bincount(train_ds.labels)
        class_sample_weights = 1.0 / label_counts
        sample_weights = torch.tensor([class_sample_weights[l] for l in train_ds.labels], dtype=torch.float)
        generator = torch.Generator()
        generator.manual_seed(SEED)
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator)
        train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    else:
        train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    val_ld = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)

    MODEL_MODE = args.model_mode if args.model_mode is not None else ('fusion' if args.no_stn else 'fusion-stn')
    print(f"Model mode: {MODEL_MODE} (vit_pool={args.vit_pool}, no_gate={args.no_gate})")
    model     = build_model(MODEL_MODE, num_classes=len(train_ds.classes), fusion_dim=512,
                            stn_enabled=STN_ENABLED, vit_pool=args.vit_pool, no_gate=args.no_gate).to(device)

    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        init_state = init_ckpt.get('model_state', init_ckpt)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        print(f"Initialised weights from {args.init_checkpoint} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    class_weights = compute_class_weight('balanced', classes=np.arange(len(train_ds.classes)), y=train_ds.labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    if LOSS_TYPE == 'focal':
        criterion = FocalLoss(gamma=2.0, weight=class_weights, reduction='mean')
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    # STN stays in backbone_params (LR=1e-4) — slow stable learning matches original successful run.
    # Build the head group by name with getattr guards so single-branch and cross-attention
    # baseline variants (which lack some of these submodules) reuse this path unchanged; anything
    # not named here (encoders, STN) falls into backbone_params at the reduced learning rate.
    head_list = []
    for _name in ('classifier', 'ef_proj', 'vf_proj', 'gate', 'xattn_e2v', 'xattn_v2e'):
        _m = getattr(model, _name, None)
        if _m is not None and hasattr(_m, 'parameters'):
            head_list += list(_m.parameters())
    head_ids = {id(p) for p in head_list}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': LR * 0.1},
        {'params': head_list,       'lr': LR}
    ], lr=LR, weight_decay=WEIGHT_DECAY)

    # Conservative scheduler: linear warmup + cosine annealing
    warmup_epochs_count = 3
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs_count
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS - warmup_epochs_count,
        eta_min=1e-6
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs_count]
    )

    run_name = f"skin_lesion_exp_seed{SEED}"
    train_config = TrainConfig(
        num_epochs=NUM_EPOCHS,
        warmup_epochs=warmup_epochs_count,
        patience=PATIENCE,
        best_model_path=BEST_PATH,
        use_amp=True,
        scheduler_type='cosine',
        mixup_alpha=MIXUP_ALPHA,
        cutmix_alpha=CUTMIX_ALPHA,
        seed=SEED,
        run_name=run_name,
        freeze_backbone=FREEZE_BACKBONE,
        rotation_consistency_lambda=CONSISTENCY_LAMBDA,
        consistency_loss_type=CONSISTENCY_LOSS_TYPE,
        consistency_mode=CONSISTENCY_MODE,
    )

    if args.eval_only:
        _load_checkpoint_for_eval(model, BEST_PATH, device)
    else:
        train_model(model, train_ld, val_ld, criterion, optimizer, scheduler, device, train_config)
        _load_checkpoint_for_eval(model, BEST_PATH, device)

    print("\nValidation metrics:")
    metrics = compute_metrics(model, val_ld, device)
    # Print a short summary
    print(f"Weighted F1: {metrics.get('f1_weighted'):.4f}, Precision: {metrics.get('precision_weighted'):.4f}, Recall: {metrics.get('recall_weighted'):.4f}")
    mlflow.log_metrics({
        "final_f1_weighted": metrics.get("f1_weighted", 0.0),
        "final_precision_weighted": metrics.get("precision_weighted", 0.0),
        "final_recall_weighted": metrics.get("recall_weighted", 0.0),
        "final_ece": metrics.get("ece", 0.0),
        "final_ece_calibrated": metrics.get("ece_calibrated", 0.0),
    })

    if args.tta:
        print("\nTTA validation metrics (6 views: 0°, 90°, 180°, 270°, hflip, vflip):")
        tta_metrics = compute_metrics_tta(model, val_ld, device, n_views=6)
        mlflow.log_metrics({
            "tta_accuracy": tta_metrics.get("accuracy", 0.0),
            "tta_f1_weighted": tta_metrics.get("f1_weighted", 0.0),
        })

    if args.ensemble_paths:
        num_classes = len(val_ds.classes)
        ensemble_models = [model]
        for epath in args.ensemble_paths:
            em = SkinLesionModel(num_classes=num_classes, stn_enabled=STN_ENABLED).to(device)
            _load_checkpoint_for_eval(em, epath, device)
            ensemble_models.append(em)
        print(f"\nEnsemble metrics ({len(ensemble_models)} checkpoints):")
        ens_metrics = compute_metrics_ensemble(ensemble_models, val_ld, device, use_tta=False)
        mlflow.log_metrics({
            "ensemble_accuracy": ens_metrics.get("accuracy", 0.0),
            "ensemble_f1_weighted": ens_metrics.get("f1_weighted", 0.0),
        })
        if args.tta:
            print(f"\nEnsemble + TTA metrics ({len(ensemble_models)} checkpoints × 6 views):")
            ens_tta_metrics = compute_metrics_ensemble(ensemble_models, val_ld, device, use_tta=True)
            mlflow.log_metrics({
                "ensemble_tta_accuracy": ens_tta_metrics.get("accuracy", 0.0),
                "ensemble_tta_f1_weighted": ens_tta_metrics.get("f1_weighted", 0.0),
            })

    print("\nRotation robustness (multiple angles):")
    angles = list(range(0, 360, max(1, args.rotation_step)))  # e.g. 15deg -> 24 angles, 5deg -> 72
    if args.rotation_random and args.rotation_random > 0:
        _rng = random.Random(SEED)
        angles += [round(_rng.uniform(0.0, 360.0), 2) for _ in range(args.rotation_random)]
        angles = sorted(set(angles))
        print(f"Dense/continuous sweep: {len(angles)} angles "
              f"(step={args.rotation_step}deg + {args.rotation_random} random continuous)")
    out_prefix = os.path.join("runs", f"skin_lesion_exp_rotation_seed{train_config.seed}")
    os.makedirs("runs", exist_ok=True)
    rotation_scores, rotation_details = evaluate_rotation_curve(model, val_ld, device, angles, out_prefix=out_prefix)
    writer = SummaryWriter(log_dir=out_prefix)
    rrd_metrics = {}
    acc_0 = rotation_scores.get(0, None)
    for angle, acc in rotation_scores.items():
        print(f"Accuracy at {angle}° rotation: {acc:.2f}%")
        writer.add_scalar(f"Rotation/{angle}deg", acc, global_step=angle)
        rrd_metrics[f"rot_acc_{angle}deg"] = acc
        if acc_0 and acc_0 > 0 and angle != 0:
            rrd_metrics[f"rrd_{angle}deg"] = (acc_0 - acc) / acc_0 * 100
    if acc_0:
        non_zero = [v for a, v in rotation_scores.items() if a != 0]
        if non_zero:
            rrd_metrics["rrd_max"] = max((acc_0 - v) / acc_0 * 100 for v in non_zero)
    mlflow.log_metrics(rrd_metrics)
    writer.close()