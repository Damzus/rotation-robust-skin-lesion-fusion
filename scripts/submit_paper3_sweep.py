"""
Paper 3 — submit the rotation-consistency experiment matrix to Azure ML.

Mirrors the Paper 2 job pattern (azure-ml/job.yml): same compute (skin-lesion-gpu),
data asset (ham10000-data), and environment (skin-lesion-env); each job runs
scripts/train.py with the new consistency flags and writes its checkpoint + 24-angle
rotation_results.json to a per-tag blob path.

Workflow (comprehensive matrix + STN ablation):
  1. Run the lambda sweep first (groups: sweep_stn_on, sweep_stn_off).
  2. Inspect results, pick the best lambda, pass it via --best-lambda.
  3. Run the dependent groups (loss_form, cont_vs_card, multiseed).

Usage:
  pip install azure-ai-ml azure-identity
  python scripts/submit_paper3_sweep.py --dry-run                 # print the matrix, submit nothing
  python scripts/submit_paper3_sweep.py --only cons_l0.1_kl_continuous_stnon_s1   # single job (Azure dry-run)
  python scripts/submit_paper3_sweep.py --groups sweep_stn_on sweep_stn_off
  python scripts/submit_paper3_sweep.py --groups loss_form cont_vs_card multiseed --best-lambda 0.1
"""
import os
import argparse

# Repo root (skin-lesion-classifier) — where .amlignore lives. Uploaded as the job's `code`
# snapshot so `python scripts/train.py` resolves and .venv311/data/runs are excluded.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── workspace config (from azure-ml/job.yml + submit_retrain_7010020_azureml.py) ──────────────
SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
RESOURCE_GROUP = os.environ.get("AZURE_RESOURCE_GROUP")
WORKSPACE_NAME = os.environ.get("AZURE_ML_WORKSPACE")
if not (SUBSCRIPTION_ID and RESOURCE_GROUP and WORKSPACE_NAME):
    raise SystemExit(
        "Set AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP and AZURE_ML_WORKSPACE "
        "in your environment before submitting. See docs/REPRODUCE.md."
    )
COMPUTE_NAME = "skin-lesion-a100"   # V100 (NC6s_v3) dropped out of australiaeast; A100 low-priority
ENVIRONMENT = "skin-lesion-env:1"   # only v1 exists; @latest label is not set in this workspace
DATA_ASSET = "ham10000-data:1"
EXPERIMENT_NAME = "paper3-rotation-consistency"

# Pinned torch wheels, identical to azure-ml/job.yml.
PIP_PREFIX = ('pip install --force-reinstall "torch==2.5.1" "torchvision==0.20.1" '
              '--index-url https://download.pytorch.org/whl/cu124 && pip install azureml-mlflow && ')

EPOCHS = 100
LAMBDAS = [0.0, 0.05, 0.1, 0.5, 1.0]
SEEDS_MULTI = [1, 2, 42]


def make_tag(lam, loss, mode, stn_on, seed):
    return f"cons_l{lam}_{loss}_{mode}_stn{'on' if stn_on else 'off'}_s{seed}"


def build_matrix(best_lambda, seeds=None):
    """Return a list of (group, dict-of-config) covering the comprehensive matrix."""
    seeds = seeds or SEEDS_MULTI
    jobs = []

    # Groups 1+2: lambda sweep at STN on/off (seed 1, KL, continuous). lambda=0 = Paper 2 control.
    for stn_on in (True, False):
        group = "sweep_stn_on" if stn_on else "sweep_stn_off"
        for lam in LAMBDAS:
            jobs.append((group, dict(lam=lam, loss="kl", mode="continuous", stn_on=stn_on, seed=1)))

    # Group 3: loss-form ablation at best lambda × {mse, cosine} × STN{on,off} (KL already in sweep).
    for stn_on in (True, False):
        for loss in ("mse", "cosine"):
            jobs.append(("loss_form", dict(lam=best_lambda, loss=loss, mode="continuous",
                                           stn_on=stn_on, seed=1)))

    # Group 4: continuous-vs-cardinal at best lambda × STN{on,off} (continuous already in sweep).
    for stn_on in (True, False):
        jobs.append(("cont_vs_card", dict(lam=best_lambda, loss="kl", mode="cardinal",
                                          stn_on=stn_on, seed=1)))

    # Group 5: multi-seed for significance — winner (best lambda, KL, continuous, STN on) and the
    # lambda=0 baseline, at the requested seeds (seed 1 already produced by the sweep).
    for seed in [s for s in seeds if s != 1]:
        jobs.append(("multiseed", dict(lam=best_lambda, loss="kl", mode="continuous",
                                       stn_on=True, seed=seed)))
        jobs.append(("multiseed", dict(lam=0.0, loss="kl", mode="continuous",
                                       stn_on=True, seed=seed)))
    return jobs


def build_command(cfg):
    """Compose the train.py command string for one config (mirrors job.yml)."""
    parts = [
        "python scripts/train.py",
        f"--seed {cfg['seed']}",
        f"--epochs {EPOCHS}",
        "--label-smoothing 0.025",
        "--mixup-alpha 0.0",
        "--random-erasing-p 0.0",
        f"--rotation-consistency-lambda {cfg['lam']}",
        f"--consistency-loss-type {cfg['loss']}",
        f"--consistency-mode {cfg['mode']}",
        "--best-model-path ${{outputs.outputs}}/best_model.pth",
        "--data-dir ${{inputs.data}}",
    ]
    if not cfg["stn_on"]:
        parts.append("--no-stn")
    return PIP_PREFIX + " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Submit Paper 3 consistency sweep to Azure ML")
    ap.add_argument("--groups", nargs="+",
                    default=["sweep_stn_on", "sweep_stn_off"],
                    help="Which matrix groups to submit.")
    ap.add_argument("--best-lambda", type=float, default=0.1,
                    help="Best lambda from the sweep; used by dependent groups (default 0.1).")
    ap.add_argument("--only", type=str, default=None, help="Submit only the job with this exact tag.")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Override seeds for the multiseed group (default 1,2,42). Seed 1 is skipped.")
    ap.add_argument("--dry-run", action="store_true", help="Print the matrix; submit nothing.")
    args = ap.parse_args()

    matrix = build_matrix(args.best_lambda, seeds=args.seeds)
    selected = []
    for group, cfg in matrix:
        tag = make_tag(cfg["lam"], cfg["loss"], cfg["mode"], cfg["stn_on"], cfg["seed"])
        if args.only is not None:
            if tag == args.only:
                selected.append((group, cfg, tag))
        elif group in args.groups:
            selected.append((group, cfg, tag))

    # De-duplicate tags (e.g. lambda=0 appears in both the sweep and as a multiseed control).
    seen, deduped = set(), []
    for group, cfg, tag in selected:
        if tag in seen:
            continue
        seen.add(tag)
        deduped.append((group, cfg, tag))

    print(f"Selected {len(deduped)} job(s):")
    for group, cfg, tag in deduped:
        print(f"  [{group:13s}] {tag}")

    if args.dry_run:
        print("\n--dry-run: nothing submitted.")
        return

    # Lazy import so --dry-run works without the Azure SDK installed.
    from azure.ai.ml import MLClient, command, Input, Output
    from azure.identity import DefaultAzureCredential

    ml_client = MLClient(DefaultAzureCredential(), SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

    for group, cfg, tag in deduped:
        job = command(
            code=PROJECT_ROOT,  # skin-lesion-classifier root (has .amlignore); like job.yml's `code: ..`
            command=build_command(cfg),
            environment=f"azureml:{ENVIRONMENT}",
            compute=COMPUTE_NAME,
            experiment_name=EXPERIMENT_NAME,
            display_name=tag,
            description=f"Paper 3 {group}: {cfg}",
            environment_variables={"PYTHONPATH": "."},
            inputs={"data": Input(type="uri_folder", path=f"azureml:{DATA_ASSET}")},
            outputs={"outputs": Output(
                type="uri_folder", mode="rw_mount",
                path=f"azureml://datastores/workspaceblobstore/paths/checkpoints/paper3/{tag}/",
            )},
        )
        returned = ml_client.jobs.create_or_update(job)
        print(f"  submitted {tag}: {returned.name}  {returned.studio_url}")


if __name__ == "__main__":
    main()
