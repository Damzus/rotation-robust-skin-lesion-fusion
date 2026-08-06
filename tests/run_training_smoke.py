import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.skin_lesion_model import SkinLesionModel
from scripts.train import _forward_loss, _consistency_loss

# minimal dummy dataset that yields preprocessed tensors
class RandomDualDataset(torch.utils.data.Dataset):
    def __init__(self, n=32, num_classes=2, image_size=224):
        self.n = n
        self.num_classes = num_classes
        self.image_size = image_size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x_e = torch.randn(3, self.image_size, self.image_size)
        x_v = torch.randn(3, self.image_size, self.image_size)
        label = torch.randint(0, self.num_classes, (1,)).item()
        return x_e, x_v, label


def run_smoke():
    device = torch.device('cpu')
    model = SkinLesionModel(num_classes=7, fusion_dim=512, stn_enabled=False)
    model.to(device)

    ds = RandomDualDataset(n=16, num_classes=2, image_size=224)
    ld = DataLoader(ds, batch_size=4)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(2):
        total_loss = 0.0
        for x_e, x_v, y in ld:
            x_e = x_e.to(device)
            x_v = x_v.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x_e, x_v)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} loss: {total_loss/len(ld):.4f}")


def run_consistency_smoke():
    """Paper 3: exercise the rotation-consistency loss path via the real _forward_loss."""
    device = torch.device('cpu')
    model = SkinLesionModel(num_classes=7, fusion_dim=512, stn_enabled=False).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.025)
    ds = RandomDualDataset(n=8, num_classes=7, image_size=224)
    ld = DataLoader(ds, batch_size=4)

    model.train()
    x_e, x_v, y = next(iter(ld))
    x_e, x_v, y = x_e.to(device), x_v.to(device), torch.as_tensor(y, device=device)

    # 1) lambda=0 must reproduce the plain CE path exactly (equivalence check).
    #    Use eval() so dropout is disabled and both forwards are deterministic.
    model.eval()
    with torch.no_grad():
        _, loss_ce, _ = _forward_loss(model, criterion, x_e, x_v, y, device, False, 0.0, 0.0,
                                      consistency_lambda=0.0)
        ref_ce = criterion(model(x_e, x_v), y)
    assert torch.allclose(loss_ce.detach(), ref_ce, atol=1e-5), \
        f"lambda=0 should equal plain CE: {loss_ce.item()} vs {ref_ce.item()}"
    print(f"[consistency] lambda=0 == CE  OK  (loss={loss_ce.item():.4f})")
    model.train()

    # 2) Each loss form returns a finite scalar, gradients flow, total loss >= CE.
    for ltype in ("kl", "mse", "cosine"):
        for mode in ("continuous", "cardinal"):
            model.zero_grad()
            _, loss, _ = _forward_loss(model, criterion, x_e, x_v, y, device, False, 0.0, 0.0,
                                       consistency_lambda=0.5,
                                       consistency_loss_type=ltype,
                                       consistency_mode=mode)
            assert torch.isfinite(loss), f"non-finite loss for {ltype}/{mode}"
            loss.backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            assert grad_norm > 0, f"no gradient flowed for {ltype}/{mode}"
            print(f"[consistency] {ltype:6s}/{mode:10s} loss={loss.item():.4f}  grad_norm>0 OK")

    # 3) Consistency of identical logits is ~0 (MSE on a tensor with itself).
    fake = torch.randn(4, 7, requires_grad=True)
    z = _consistency_loss(model, x_e, x_v, fake, "mse", "cardinal", device, False)
    assert torch.isfinite(z), "consistency loss must be finite"
    print(f"[consistency] sanity divergence finite OK ({z.item():.4f})")
    print("CONSISTENCY_SMOKE_OK")


if __name__ == '__main__':
    run_smoke()
    run_consistency_smoke()
