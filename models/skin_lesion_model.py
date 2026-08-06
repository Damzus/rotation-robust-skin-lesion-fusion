import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from transformers import ViTModel
from transformers.utils import logging as hf_logging


class SkinLesionModel(nn.Module):
    """EfficientNet-B0 + ViT-B/16 with scalar attention gate fusion."""
    def __init__(self, num_classes=7, fusion_dim=512, stn_enabled=False, vit_pool='mean'):
        super().__init__()
        # ViT token pooling: 'mean' (reported config) averages all token embeddings; 'cls' uses
        # only the classification token. Exposed as a one-factor ablation knob (AE-R1 point 4).
        if vit_pool not in ('mean', 'cls'):
            raise ValueError(f"Unknown vit_pool: {vit_pool}")
        self.vit_pool = vit_pool
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b0')
        previous_verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.vit = ViTModel.from_pretrained(
                'google/vit-base-patch16-224-in21k',
                add_pooling_layer=False,
            )
        finally:
            hf_logging.set_verbosity(previous_verbosity)
        self.stn_enabled = stn_enabled

        # By default, freeze backbone parameters; training script controls unfreezing
        for p in self.efficientnet.parameters():
            p.requires_grad = False
        for p in self.vit.parameters():
            p.requires_grad = False

        # Projection heads to common dimension
        self.ef_proj = nn.Linear(self.efficientnet._fc.in_features, fusion_dim)
        self.vf_proj = nn.Linear(self.vit.config.hidden_size, fusion_dim)

        # Scalar attention gate: g = σ(Wg[ze||zv] + bg) → single weight per sample in [0,1]
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim // 2),
            nn.ReLU(),
            nn.Linear(fusion_dim // 2, 1),
            nn.Sigmoid()
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, num_classes)
        )

        # Optional Spatial Transformer Network (applied to both branches)
        if self.stn_enabled:
            self.stn_loc = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=7, stride=2, padding=3),
                nn.ReLU(True),
                nn.MaxPool2d(2, stride=2),
                nn.Conv2d(8, 10, kernel_size=5, stride=1, padding=2),
                nn.ReLU(True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(10, 32),
                nn.ReLU(True),
                nn.Linear(32, 6)
            )
            # Initialize to identity transform
            self.stn_loc[-1].weight.data.fill_(0)
            self.stn_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x_efficient, x_vit):
        # STN applied to both branches — shared affine grid from EfficientNet input
        if self.stn_enabled:
            theta = self.stn_loc(x_efficient)
            theta = theta.view(-1, 2, 3)
            grid_e = nn.functional.affine_grid(theta, x_efficient.size(), align_corners=False)
            x_efficient = nn.functional.grid_sample(x_efficient, grid_e, align_corners=False)
            grid_v = nn.functional.affine_grid(theta, x_vit.size(), align_corners=False)
            x_vit = nn.functional.grid_sample(x_vit, grid_v, align_corners=False)

        # EfficientNet features via global average pooling
        ef = self.efficientnet.extract_features(x_efficient).mean([2, 3])  # (B, 1280)

        vit_outputs = self.vit(pixel_values=x_vit)
        if self.vit_pool == 'cls':
            vf = vit_outputs.last_hidden_state[:, 0, :]   # CLS token only, (B, 768)
        else:
            vf = vit_outputs.last_hidden_state.mean(dim=1)  # mean of all token embeddings, (B, 768)

        ef_p = self.ef_proj(ef)   # (B, fusion_dim)
        vf_p = self.vf_proj(vf)   # (B, fusion_dim)

        # Scalar gate: single modality weight per sample
        gate_in = torch.cat([ef_p, vf_p], dim=1)  # (B, fusion_dim*2)
        g = self.gate(gate_in)                      # (B, 1)
        fused_a = g * ef_p                          # (B, fusion_dim)
        fused_b = (1.0 - g) * vf_p                 # (B, fusion_dim)
        fused = torch.cat([fused_a, fused_b], dim=1)  # (B, fusion_dim*2)

        return self.classifier(fused)
