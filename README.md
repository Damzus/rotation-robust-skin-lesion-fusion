# Rotation-Robust Skin Lesion Classification Using Gated EfficientNet–Vision Transformer Fusion

Reference implementation and experiment configurations for the manuscript of the same
name (S. Nand, D. Kumar, R. Nand — The University of the South Pacific).

Dermoscopic classifiers are almost always evaluated at a single fixed orientation, yet
clinical images arrive rotated arbitrarily. This repository contains a rotation-robust
classification pipeline **and the controlled experiments that test where its robustness
actually comes from**.

## The headline finding is a negative one

The pipeline pairs a shared spatial transformer network (STN) with a learned per-sample
scalar gate fusing EfficientNet-B0 and ViT-B/16 features. It is rotation-robust. But a
2×2 factorial, one-factor-at-a-time ablations and multi-seed confidence intervals show
that **the robustness comes from training-time rotation augmentation, not from the
architecture**:

- Removing rotation augmentation inflates RRD<sub>max</sub> from under 1.3% to **11–18%**, with or without the STN.
- Across 3 seeds the full model is **statistically indistinguishable** from a simpler no-STN gated fusion; the STN, gate and pooling choices all lie within run-to-run variation.
- The STN applies a mild affine adjustment — it does **not** de-rotate inputs to a canonical pose.
- MixUp leaves clean accuracy unchanged yet inflates RRD<sub>max</sub> **above 50%**, by making the model brittle to test-time interpolation. This is a transferable design constraint for any pipeline combining geometric preprocessing with interpolated-label augmentation.

The contribution is therefore the *controlled attribution*, the external validation and
the calibration analysis — not a claim of architectural novelty. Please do not cite this
work as evidence that gated CNN–ViT fusion improves accuracy; our own multi-seed data
does not support that.

## Reported results

RRD(θ) = [Acc(0°) − Acc(θ)] / Acc(0°) × 100; RRD<sub>max</sub> is the maximum over the
rotation protocol. HAM10000, 10,015 images, 7 classes.

| Setting | Accuracy | RRD<sub>max</sub> |
|---|---|---|
| Reported model, seed 1 (80/20 val, 24 angles) | 91.16% | 0.89% |
| Held-out test partition (70/10/20, excluded from all tuning) | 87.87% | 1.14% |
| Near-continuous sweep, 171 orientations | — | 1.91% (worst at 60°) |
| ISIC 2019, zero-shot | — | 0.53% |
| ISIC 2020, zero-shot | 88.73% | 0.19% |
| PH2 (out-of-archive), zero-shot | 90.0% | 1.67% |
| ISIC 2019, target-domain fine-tuned | 85.55% | 0.91% |

Calibration (seed 1): expected calibration error 0.2301 → **0.1880** after temperature
scaling (T = 0.850).

Caveats worth reading before reusing these numbers: ISIC 2020 accuracy is inflated by
nevus-class dominance (balanced accuracy 53%, melanoma AUC 0.52), and PH2 is only 200
images. All HAM10000 overlap was removed from the ISIC evaluations.

## Layout

```
models/skin_lesion_model.py   Architecture: STN, dual encoder, 512-d projection, scalar gate, MLP head
utils/transforms.py           Preprocessing and the rotation/augmentation pipeline
scripts/                      Training, ablation, evaluation, calibration, external-data prep
azure-ml/                     42 job specs — the exact hyperparameters behind every reported number
tests/                        Model construction and training smoke tests
results/                      Small JSON artifacts backing the paper's tables
docs/REPRODUCE.md             Step-by-step reproduction
```

`azure-ml/` is the authoritative record of what was run. If a command in the docs ever
disagrees with a job YAML, the YAML is correct.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/run_model_test.py                     # verify the architecture builds
```

Training the reported configuration, once HAM10000 is arranged as described in
[docs/REPRODUCE.md](docs/REPRODUCE.md):

```bash
python scripts/train.py \
  --seed 1 --epochs 100 \
  --label-smoothing 0.025 --mixup-alpha 0.0 --random-erasing-p 0.0 \
  --data-dir data --best-model-path checkpoints/best_model.pth
```

## Data

No image data is redistributed here. HAM10000, ISIC 2019, ISIC 2020 and PH2 must be
obtained from their original providers under their own licences —
[docs/REPRODUCE.md](docs/REPRODUCE.md) gives the sources, the expected directory layout
and the preparation scripts.

## Model weights

Trained checkpoints are not committed (they exceed GitHub's file limits). See
[docs/REPRODUCE.md](docs/REPRODUCE.md) for how to obtain them or retrain from scratch.

## Citation

See [CITATION.cff](CITATION.cff). Please cite the manuscript alongside the software.

## Licence

MIT — see [LICENSE](LICENSE).
