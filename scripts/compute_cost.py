"""Computational cost of the compared models (R3 #4): parameters, FLOPs and inference latency.

Weights do not affect cost, so no checkpoint is needed (models are built exactly as in
train.build_model). Latency is measured on the job's GPU (Tesla T4 on g4dn.xlarge) after
warm-up, with CUDA synchronisation, for batch 1 (per-case latency) and batch 32 (throughput),
in fp32 and fp16 autocast. FLOPs come from torch.utils.flop_counter (counts 2 x multiply-adds
for matmul/conv) for one 224x224 image; 'gflops' therefore equals 2 x GMACs.

Usage:  python scripts/compute_cost.py --out out/compute_cost.json
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402

MODES = [("fusion-stn", "full model (gated fusion + STN)"), ("fusion", "gated fusion, no STN"),
         ("vit", "ViT-B/16 only"), ("effnet", "EfficientNet-B0 only")]


@torch.no_grad()
def latency_ms(model, bs, amp, device, warmup=10, iters=50):
    xe = torch.randn(bs, 3, 224, 224, device=device)
    xv = torch.randn(bs, 3, 224, 224, device=device)
    for _ in range(warmup):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(xe, xv)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(xe, xv)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    res = {"gpu": gpu, "torch": torch.__version__, "models": {}}
    print(f"GPU: {gpu}")
    print(f"{'mode':12s} {'params(M)':>9s} {'GFLOPs':>7s} {'b1 fp32 ms':>10s} {'b1 fp16 ms':>10s} {'b32 fp16 img/s':>14s}")
    for mode, desc in MODES:
        model = T.build_model(mode, num_classes=7, fusion_dim=512, stn_enabled=(mode == "fusion-stn")).to(device).eval()
        params = sum(p.numel() for p in model.parameters())
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            model(torch.randn(1, 3, 224, 224, device=device), torch.randn(1, 3, 224, 224, device=device))
        gflops = fc.get_total_flops() / 1e9
        r = {"description": desc, "params_M": params / 1e6, "gflops_per_image": gflops,
             "latency_ms_b1_fp32": latency_ms(model, 1, False, device),
             "latency_ms_b1_fp16": latency_ms(model, 1, True, device),
             "latency_ms_b32_fp16": latency_ms(model, 32, True, device)}
        r["throughput_img_s_b32_fp16"] = 32000.0 / r["latency_ms_b32_fp16"]
        res["models"][mode] = r
        print(f"{mode:12s} {r['params_M']:9.2f} {gflops:7.2f} {r['latency_ms_b1_fp32']:10.2f} "
              f"{r['latency_ms_b1_fp16']:10.2f} {r['throughput_img_s_b32_fp16']:14.1f}")
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
