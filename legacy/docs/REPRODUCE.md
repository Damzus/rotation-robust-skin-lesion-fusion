# Reproduction guide

Every number in the manuscript traces to a job specification in [`../azure-ml/`](../azure-ml).
Those YAML files are the authoritative record — where this guide and a YAML disagree, the
YAML is correct.

## 1. Environment

Training used Python 3.10 with pinned CUDA builds:

```
torch==2.5.1  torchvision==0.20.1   (CUDA 12.4 wheels)
```

Local setup:

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

`azure-ml/conda.yml` and `azure-ml/environment.yml` define the cloud environment
(base image `mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.8-cudnn8-ubuntu22.04`).
`azure-ml/compute.yml` defines the GPU target; reported runs used `Standard_NC6s_v3`
(1× V100 16 GB).

Verify the architecture builds before anything else:

```bash
python tests/run_model_test.py
python tests/run_training_smoke.py
```

## 2. Data

No image data is redistributed in this repository. Obtain each dataset from its provider
under that provider's licence.

| Dataset | Source | Used for |
|---|---|---|
| HAM10000 (10,015 images, 7 classes) | Harvard Dataverse / ISIC archive | Training and primary evaluation |
| ISIC 2019 | ISIC archive | Zero-shot and fine-tuned external validation |
| ISIC 2020 (SIIM-ISIC) | ISIC archive | Zero-shot external validation |
| PH2 (200 images, out-of-archive) | ADDI project / Kaggle mirror | Zero-shot external validation |

### Expected layout

Training expects an ImageFolder tree, one subdirectory per class:

```
data/
├── train/{akiec,bcc,bkl,df,mel,nv,vasc}/*.jpg
└── val/{akiec,bcc,bkl,df,mel,nv,vasc}/*.jpg
```

Build the stratified splits from a flat image directory plus the HAM10000 metadata CSV:

```bash
python scripts/split_imagefolder.py          # 80:20 stratified, random state 42
python scripts/train_7010020_split.py --data-dir data   # 70/10/20 protocol
```

### External datasets

```bash
python scripts/prep_isic2019_external.py     # removes all HAM10000 overlap
python scripts/prep_isic2020_external.py
python scripts/prep_ph2_external.py --ph2-root <dir> --metadata <csv> --out data/ph2_external
```

Leakage control matters here: HAM10000 is a subset of the ISIC archive, so the ISIC 2019
and 2020 preparation scripts remove overlapping images. Reported figures are computed
after that removal (15,316 external ISIC 2019 images; 5,956 disjoint ISIC 2020 images;
zero overlaps for 2020). PH2 sits outside the ISIC archive entirely.

## 3. Training

### Reported model (`azure-ml/job.yml`)

```bash
python scripts/train.py \
  --seed 1 --epochs 100 \
  --label-smoothing 0.025 --mixup-alpha 0.0 --random-erasing-p 0.0 \
  --data-dir data --best-model-path checkpoints/best_model.pth
```

AdamW, backbone LR 1e-4 / head LR 1e-3, weight decay 1e-5, linear warmup (3 epochs) then
cosine annealing, gradient clipping at max-norm 1.0, batch size 16, early-stopping
patience 15. The backbone is frozen for the 3 warmup epochs and fully unfrozen at epoch 3.

Note that `--mixup-alpha 0.0` and `--random-erasing-p 0.0` are deliberate: both harm the
model here (see §4).

### Useful `scripts/train.py` flags

`--model-mode` (e.g. `fusion-stn`), `--no-stn`, `--no-gate`, `--vit-pool`, `--no-geo-aug`
(disables rotation augmentation), `--mixup-alpha`, `--cutmix-alpha`, `--label-smoothing`,
`--random-erasing-p`, `--seed`, `--epochs`, `--rotation-step`, `--rotation-random`,
`--tta`, `--ensemble-paths`, `--eval-only`, `--init-checkpoint`, `--freeze-backbone`.

## 4. The controlled experiments

### 2×2 factorial — STN × rotation augmentation

Four cells, `azure-ml/augabl_{stn,nostn}_{aug,noaug}.yml`. The `noaug` cells add
`--no-geo-aug`:

```bash
python scripts/train.py --seed 1 --epochs 100 --label-smoothing 0.025 \
  --mixup-alpha 0.0 --random-erasing-p 0.0 --model-mode fusion-stn --no-geo-aug \
  --best-model-path checkpoints/stn_noaug.pth
```

Expected: removing rotation augmentation inflates RRD<sub>max</sub> to 11–18% regardless
of the STN. This is the paper's central result.

### One-factor-at-a-time, 3 seeds each

`azure-ml/abl_nogate_seed{1,2,3}.yml` (scalar gate), `abl_cls_seed{1,2,3}.yml`
(classifier/pooling), `abl_mixup_seed{1,2,3}.yml` (MixUp, `--mixup-alpha 0.2`).
Each changes exactly one factor from the reported configuration.

### Multi-seed confidence intervals

`azure-ml/ci_ours_seed{2,3}.yml`, `ci_fusion_seed{2,3}.yml`, `ci_vit_seed{2,3}.yml`
(seed 1 is the reported run). Expect the three configurations to overlap within one
standard deviation on every metric.

### Same-split baselines

`azure-ml/baseline_{effnet,vit,fusion_nogate,fusion_xattn}.yml` — identical recipe and
split, so the comparison is strictly matched.

Batch submission of the ablation and CI jobs:

```bash
export AZURE_RESOURCE_GROUP=<your-resource-group>
export AZURE_ML_WORKSPACE=<your-workspace>
cd azure-ml && ./submit_ablation_ci_jobs.ps1
```

## 5. Evaluation

```bash
# Validation report + 24-angle rotation profile
python scripts/eval_report.py --checkpoint checkpoints/best_model.pth --val-dir data/val

# Held-out 70/10/20 test partition
python scripts/eval_7010020_split.py

# External / out-of-distribution
python scripts/eval_external.py --checkpoint checkpoints/best_model.pth \
  --data-dir data/isic2019_external --dataset isic2019 --out-dir results/

# Ensemble and test-time augmentation
python scripts/ensemble_inference.py --checkpoints ckpt1.pth ckpt2.pth \
  --val-dir data/val --eval-rotation --out-dir results/
python scripts/tta_infer.py --checkpoint checkpoints/best_model.pth \
  --val-path data/val --angles 0 90 180 270 --hflip --vflip --stn

# Calibration (ECE before/after temperature scaling)
python scripts/extract_calibration.py

# STN transform and Grad-CAM figures
python scripts/visualize_stn_gradcam.py --checkpoint checkpoints/best_model.pth \
  --data-dir data/val --out-dir figures/
```

## 6. Checking results without a GPU

[`../results/`](../results) holds the JSON artifacts behind the paper's tables, so the
reported numbers can be verified without retraining:

| File | Backs |
|---|---|
| `skin_lesion_exp_rotation_seed{1,42,0}_rotation_results.json` | Angle-wise accuracy and RRD per seed |
| `skin_lesion_exp_rotation_rotation_results.json` | Ensemble angle-wise profile |
| `split_7010020_results.json` | Held-out test partition result |
| `calibration_results.json` | ECE before/after temperature scaling |
| `isic2019_ext_external_results.json` | ISIC 2019 external evaluation |

## 7. Model weights

Trained checkpoints (~370 MB each) are not committed — they exceed GitHub's file size
limit. Reproduce them with the commands in §3, or contact the corresponding author.

> **Maintainer note:** if the weights are published to a Zenodo DOI or a GitHub Release,
> replace this section with the download link and the SHA-256 of each checkpoint.

## 8. Known deviations

- Reported runs used Azure ML on a V100; exact numbers may shift slightly on different hardware or CUDA builds even at a fixed seed, because some cuDNN kernels are non-deterministic.
- The 80/20 split uses random state 42. Changing it changes the split and therefore the accuracies.
- `scripts/submit_*.py` require `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP` and `AZURE_ML_WORKSPACE` in the environment; they intentionally hold no account identifiers.
