"""
Train multiple models with different random seeds for ensemble.
Usage: python scripts/train_ensemble.py --num-models 3 --epochs 50
This creates checkpoints: checkpoints/ensemble_seed0.pth, ensemble_seed1.pth, ensemble_seed2.pth
"""

import subprocess
import argparse
import os
import sys


def train_model_with_seed(seed, num_epochs=50, output_dir="checkpoints"):
    """Train a single model with specified seed."""
    os.makedirs(output_dir, exist_ok=True)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_path = os.path.join(output_dir, f"ensemble_seed{seed}.pth")

    cmd = [
        sys.executable, "scripts/train.py",
        "--seed", str(seed),
        "--epochs", str(num_epochs),
        "--best-model-path", checkpoint_path,
        "--random-erasing-p", "0.2",
        "--label-smoothing", "0.05",
        "--loss-type", "cross_entropy"
    ]

    print(f"\n{'='*60}")
    print(f"Training model {seed+1} with seed={seed}")
    print(f"{'='*60}")

    # Run training - output will be captured by train.py
    result = subprocess.run(cmd, cwd=repo_root)

    if result.returncode == 0:
        print(f"✓ Model {seed} training completed successfully")
        print(f"  Checkpoint saved at: {checkpoint_path}")
        return True
    else:
        print(f"✗ Model {seed} training failed with return code {result.returncode}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multiple models for ensemble")
    parser.add_argument(
        "--num-models",
        type=int,
        default=3,
        help="Number of models to train (default: 3)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs per model (overrides train.py defaults)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Directory to save ensemble checkpoints"
    )
    
    args = parser.parse_args()
    
    print(f"Training {args.num_models} models for ensemble...")
    print(f"Output directory: {args.output_dir}")
    
    successful = 0
    for seed in range(args.num_models):
        if train_model_with_seed(seed, num_epochs=args.epochs, output_dir=args.output_dir):
            successful += 1
    
    print(f"\n{'='*60}")
    print(f"Ensemble training complete: {successful}/{args.num_models} models trained")
    print(f"{'='*60}")
    
    # Next step: ensemble inference
    if successful == args.num_models:
        checkpoints = [
            os.path.join(args.output_dir, f"ensemble_seed{i}.pth")
            for i in range(args.num_models)
        ]
        print("\nNext step - evaluate ensemble:")
        print(f"  python scripts/ensemble_inference.py --checkpoints {' '.join(checkpoints)} --val-dir data/val")
