# How Evaluation Choices Distort Rotation-Robustness Claims in Dermoscopic Classification

Code, splits, coding tables and stored predictions for the manuscript
*How Evaluation Choices Distort Rotation-Robustness Claims in Dermoscopic Classification: Lesion Leakage, Corner Fill and Shortcut Cues*
(S. S. Nand, D. Kumar, R. Nand — The University of the South Pacific). The manuscript is
under review.

Every number in the manuscript and its supplementary material is computed by
[`paper/make_results.py`](paper/make_results.py) from the files in this repository, so the
paper's results can be checked without retraining any model.

> **Earlier version.** Before December 2026 this repository accompanied an earlier version of
> the work that used an image-level HAM10000 split. That split placed images of the same lesion
> in training and evaluation, and the earlier README attributed a MixUp-induced rotation
> collapse to the model; the manuscript shows that the collapse comes from a mismatch between
> test-time and training corner fill. Those results are superseded. The earlier files are kept
> in [`legacy/`](legacy/) and in the tag `v1-image-level-split`.

## Contents

| Path | What it holds |
|---|---|
| [`splits/`](splits/) | Lesion-grouped HAM10000 splits (`image_id, lesion_id, dx, split`); seed 0 is the main split, seed 1 the second split; `ham_image_split_s0.csv` is the image-level split of the leakage audit (same partition sizes, built by `scripts/make_image_split.py`) |
| [`scripts/make_lesion_split.py`](scripts/make_lesion_split.py) | Builds the lesion-grouped split and the ImageFolder layout used for training |
| [`models/`](models/), [`utils/`](utils/), [`scripts/train.py`](scripts/train.py) | Gated EfficientNet-B0 + ViT-B/16 fusion model, baselines and training (including randomised corner fill, `utils/transforms.py`) |
| [`scripts/eval_rotation_protocols.py`](scripts/eval_rotation_protocols.py) | Rotation test under the five protocols (grey/mean fill with nearest-neighbour sampling, black with nearest, bilinear and bicubic, disk mask) and the two held-out fills (white, reflection) |
| [`scripts/eval_leakage.py`](scripts/eval_leakage.py) | Lesion-leakage audit of the image-level split |
| [`scripts/eval_third_party.py`](scripts/eval_third_party.py), [`scripts/bootstrap_third_party.py`](scripts/bootstrap_third_party.py) | Corner-fill test of four public Hugging Face HAM10000 checkpoints and the lesion-clustered paired bootstrap |
| [`aws_results/`](aws_results/) | Stored outputs of every run: `metrics.json`, job logs, and per-image predictions (`*.npz`) under each protocol |
| [`literature_audit/`](literature_audit/) | Coding tables of the literature audit (`lit_rotation.csv`, `lit_ham_splits.csv`), the released-code audit (`code_audit.csv`, with commit-pinned links to the evidence), the counting script and an independent spot check |
| [`paper/`](paper/) | `make_results.py` and its outputs: all result macros, the tables, and `provenance.csv`, which lists the runs and protocol behind each value |
| [`aws/`](aws/) | Scripts that launched the training and evaluation jobs on AWS EC2 (account and bucket names replaced by placeholders) |

## Reproducing the reported numbers

```bash
pip install -r requirements.txt
cd paper
python make_results.py
```

This reads only the stored files in `aws_results/`, `splits/` and `literature_audit/`; no images
or GPU are needed (PyTorch is imported for the shared metric definitions). It rewrites
`results_macros.tex`, the `tab_*.tex` tables and `provenance.csv` in `paper/`; the committed
versions are the ones used in the manuscript.

## Re-running the experiments

HAM10000 is not redistributed here. Download it from the source given by Tschandl *et al.*
(Harvard Dataverse, <https://doi.org/10.7910/DVN/DBW86T>), then build the lesion-grouped split:

```bash
python scripts/make_lesion_split.py --metadata HAM10000_metadata.csv \
    --image-dirs <folders with the HAM10000 images> \
    --csv splits/ham_lesion_split_s0.csv --materialize data_lesion --copy --split-seed 0
```

Training (seeds 1–5 for each arm; the stored `metrics.json` of each run records its full
configuration):

```bash
COMMON="--data-dir data_lesion --final-eval-split test --seed 1"
python scripts/train.py $COMMON                                   # fusion + STN (full model)
python scripts/train.py $COMMON --model-mode vit                  # ViT-B/16 only
python scripts/train.py $COMMON --model-mode effnet               # EfficientNet-B0 only
python scripts/train.py $COMMON --model-mode resnet50             # ResNet-50
python scripts/train.py $COMMON --no-stn                          # gated fusion without STN
python scripts/train.py $COMMON --shared-aug                      # one augmentation draw for both branches
python scripts/train.py $COMMON --rotation-consistency-lambda 0.05  # rotation-consistency loss
python scripts/train.py $COMMON --no-geo-aug                      # no augmentation
python scripts/train.py $COMMON --rot-fill random                 # randomised corner fill
python scripts/train.py $COMMON --mixup-alpha 0.2                 # STN + MixUp
python scripts/train.py $COMMON --mixup-alpha 0.2 --no-stn        # MixUp without STN
python scripts/train.py $COMMON --mixup-alpha 0.2 --no-stn --rot-fill random  # MixUp + randomised fill
```

Rotation protocols for one or more trained checkpoints (`--run` takes `NAME=MODE=CHECKPOINT`
and can be repeated; [`aws/jobs/protocols.sh`](aws/jobs/protocols.sh) shows the calls used):

```bash
python scripts/eval_rotation_protocols.py --test-dir data_lesion/test     --run full_s1=fusion-stn=ckpt/full_s1.pth --out out/metrics.json
```

Public checkpoints and their bootstrap:

```bash
python scripts/eval_third_party.py --test-dir data_lesion/test --raw-dir <HAM10000 images> --out out/metrics.json
python scripts/bootstrap_third_party.py --n-boot 5000
```

The experiments in the manuscript were run on single NVIDIA T4 GPUs (AWS g4dn instances).
Because of non-deterministic GPU kernels, retrained models will differ slightly from the stored
ones; the stored predictions are what the manuscript reports.

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the manuscript once it is published.

## Licence

MIT (see [`LICENSE`](LICENSE)). HAM10000 and the ISIC archives are subject to their own licences.
