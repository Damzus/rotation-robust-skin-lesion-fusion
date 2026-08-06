import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.skin_lesion_model import SkinLesionModel


def run_test():
    # instantiate model
    model = SkinLesionModel(num_classes=7, fusion_dim=512, stn_enabled=False)
    model.eval()

    # create dummy inputs (batch_size=2, 3x224x224)
    x_eff = torch.randn(2, 3, 224, 224)
    x_vit = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        out = model(x_eff, x_vit)

    print("Output shape:", out.shape)


if __name__ == '__main__':
    run_test()
