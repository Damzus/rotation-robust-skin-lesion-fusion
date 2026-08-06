# Rotation-Robust Skin Lesion Classification Using Gated EfficientNet–Vision Transformer Fusion

Reference implementation and experiment configurations for the manuscript of the same
name (S. Nand, D. Kumar, R. Nand — The University of the South Pacific).

Dermoscopic classifiers are almost always evaluated at a single fixed orientation, yet
clinical images arrive rotated arbitrarily. This repository provides a classification
pipeline that stays accurate across the full 360° range, validated on four datasets, and
the controlled experiments that identify *which* component delivers that stability.

## What the pipeline achieves

A shared spatial transformer network (STN) preprocesses both encoder inputs, and a
learned per-sample scalar gate fuses local EfficientNet-B0 features with global
ViT-B/16 features. On HAM10000 it reaches **91.16% accuracy with RRD<sub>max</sub> of
0.89%** across a complete 24-angle protocol — accuracy essentially flat under rotation.

That stability is not an artifact of the evaluation grid or of a single lucky split:

- A near-continuous sweep over **171 orientations** stays within a 1.91% band, so the 24-angle grid hides no intermediate failure.
- On a **held-out partition excluded from all tuning**, 87.87% with RRD<sub>max</sub> 1.14%.
- It transfers **zero-shot** to three external datasets — ISIC 2019, ISIC 2020 and out-of-archive PH2 — at RRD<sub>max</sub> ≤ 1.67%, without any adaptation.
- Temperature scaling reduces expected calibration error from 0.2301 to 0.1880.

For context, the equivariant baselines from the authors' earlier benchmark study report
RRD<sub>max</sub> of 4.7% (G-CNN) and 3.5% (Spherical CNN); conventional backbones are far
worse (EfficientNet-B0 17.3%, ViT-B/16 12.1%). This pipeline is more orientation-stable
than all of them, using standard pretrained backbones and no custom equivariant layers.

## Where that robustness comes from

Rather than asserting the architecture is responsible, the study tests it. A 2×2
factorial, one-factor-at-a-time ablations and multi-seed confidence intervals locate the
source in the **training regime**:

- **Rotation augmentation is the driver.** Removing it inflates RRD<sub>max</sub> from under 1.3% to 11–18%, with or without the STN.
- **The architectural choices are not separable from run-to-run noise.** Across 3 seeds the full model is statistically indistinguishable from a simpler no-STN gated fusion; the STN, gate and pooling choices all fall within seed-level variation.
- **The STN does not canonicalize.** It applies a mild affine adjustment rather than de-rotating inputs to a common pose — shown directly in the transform visualizations.
- **MixUp silently destroys rotation robustness.** It leaves clean accuracy unchanged yet pushes RRD<sub>max</sub> above 50%, by making the model brittle to test-time interpolation. This is a transferable design constraint for any pipeline that combines geometric preprocessing with interpolated-label augmentation.

This attribution *is* the contribution, alongside the external validation and the
calibration analysis. Measuring where orientation stability originates is more useful,
and more reusable, than another architecture that is robust for unexamined reasons.

## Scope of the claims

Stated precisely, so the repository and the manuscript agree:

- **Supported:** the pipeline is rotation-robust, that robustness survives distribution shift, and rotation augmentation is what produces it.
- **Not claimed:** that the STN or the scalar gate is the source of the robustness, or that gated CNN–ViT fusion outperforms simpler fusion on accuracy. The multi-seed results do not separate them.
- **Deliberate wording:** "rotation-**robust**", not "rotation-invariant". The evidence demonstrates empirical stability across orientations, not formal equivariance.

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

`--mixup-alpha 0.0` is deliberate, not an oversight — see the MixUp finding above.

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
