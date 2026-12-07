"""Pre-resize HAM10000 images once so training stops decoding 600x450 JPEGs every epoch.

Both training pipelines (utils/transforms.py) start with transforms.Resize((224, 224)).
This script applies that exact transform once and saves the result as lossless PNG.
When the pipeline later runs Resize((224, 224)) on a 224x224 image, PIL returns an
unchanged copy, so the model sees bit-identical pixels and the experimental protocol is
unchanged. --verify N re-runs the deterministic (eval) pipelines on N images from both
sources and aborts unless the tensors match exactly.

Usage (on the training instance):
  python scripts/preresize_images.py --src /data/ham_raw --dst /data/ham_224 --size 224 --verify 64
"""
import argparse
import os
import random
import sys
from multiprocessing import Pool

from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXTS = (".jpg", ".jpeg", ".png")


def _work(job):
    src, dst, size = job
    if os.path.exists(dst):
        return
    img = Image.open(src).convert("RGB")
    out = transforms.Resize((size, size))(img)   # identical op to the first step of both pipelines
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out.save(dst, format="PNG")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--verify", type=int, default=64, help="Images to check for exact equality (0 = skip)")
    args = ap.parse_args()

    jobs = []
    for root, _, files in os.walk(args.src):
        for fn in files:
            if fn.lower().endswith(EXTS):
                src = os.path.join(root, fn)
                rel = os.path.relpath(src, args.src)
                jobs.append((src, os.path.join(args.dst, os.path.splitext(rel)[0] + ".png"), args.size))
    with Pool(args.workers) as pool:
        pool.map(_work, jobs, chunksize=64)
    print(f"pre-resized {len(jobs)} images -> {args.dst} ({args.size}x{args.size} PNG)")

    if args.verify:
        from utils.transforms import get_efficientnet_transforms, get_vit_transforms
        pipes = {"efficientnet": get_efficientnet_transforms(image_size=args.size, train=False),
                 "vit": get_vit_transforms(image_size=args.size, train=False)}
        sample = random.Random(0).sample(jobs, min(args.verify, len(jobs)))
        worst = 0.0
        for src, dst, _ in sample:
            a, b = Image.open(src).convert("RGB"), Image.open(dst).convert("RGB")
            for name, tf in pipes.items():
                worst = max(worst, float((tf(a) - tf(b)).abs().max()))
        if worst != 0.0:
            sys.exit(f"VERIFY FAILED: pre-resized inputs differ from originals (max abs diff {worst:.3g})")
        print(f"verify OK: {len(sample)} images x 2 pipelines bit-identical to the original JPEG path")


if __name__ == "__main__":
    main()
