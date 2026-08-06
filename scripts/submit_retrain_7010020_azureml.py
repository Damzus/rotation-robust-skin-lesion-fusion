"""
Azure ML job: retrain model on 70/10/20 HAM10000 split + evaluate.

Submits a two-step pipeline to the NC6s_v3 cluster:
  Step 1 — train_7010020_split.py   (writes split dirs)
  Step 2 — train.py                 (full 100-epoch retrain on 70% split)
  Step 3 — eval_7010020_split.py    (evaluate trained model on 20% test)

Fill in SUBSCRIPTION_ID before running.

Usage:
  pip install azure-ai-ml azure-identity
  python scripts/submit_retrain_7010020_azureml.py
"""
from azure.ai.ml import MLClient, command
from azure.ai.ml.entities import Environment
from azure.identity import DefaultAzureCredential
import os

# ── configure ─────────────────────────────────────────────────────────────────
SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
RESOURCE_GROUP = os.environ.get("AZURE_RESOURCE_GROUP")
WORKSPACE_NAME = os.environ.get("AZURE_ML_WORKSPACE")
if not (SUBSCRIPTION_ID and RESOURCE_GROUP and WORKSPACE_NAME):
    raise SystemExit(
        "Set AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP and AZURE_ML_WORKSPACE "
        "in your environment before submitting. See docs/REPRODUCE.md."
    )
COMPUTE_NAME    = "gpu-cluster-nc6"          # Standard_NC6s_v3, from terraform output
EXPERIMENT_NAME = "retrain-7010020-split"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_SPEC     = os.path.join(PROJECT_ROOT, "azure-ml", "skin-lesion-env-spec.yml")

# ── connect ───────────────────────────────────────────────────────────────────
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id=SUBSCRIPTION_ID,
    resource_group_name=RESOURCE_GROUP,
    workspace_name=WORKSPACE_NAME,
)

env = Environment(
    image="mcr.microsoft.com/azureml/openmini4.1.0-cuda11.8-cudnn8-ubuntu22.04",
    conda_file=ENV_SPEC,
    name="skin-lesion-env",
)

# ── full pipeline command ─────────────────────────────────────────────────────
# Runs all three steps sequentially on the same GPU node.
pipeline_cmd = " && ".join([
    # Step 1: write the 70/10/20 split directories
    "python scripts/train_7010020_split.py",
    # Step 2: retrain under 70/10/20; output checkpoint to runs/split_7010020/best_model.pth
    (
        "python scripts/train.py"
        " --data-dir scripts/runs/split_7010020/data"
        " --epochs 100"
        " --label-smoothing 0.025"
        " --stn"
        " --batch-size 16"
        " --backbone-lr 1e-4"
        " --head-lr 1e-3"
        " --weight-decay 1e-5"
        " --patience 15"
        " --seed 1"
        " --out-dir scripts/runs/split_7010020"
    ),
    # Step 3: evaluate on 20% test set with rotation
    (
        "python scripts/eval_7010020_split.py"
        # eval script now reads checkpoint from runs/split_7010020/best_model.pth
        # (update CHECKPOINT path in that script if needed)
    ),
])

job = command(
    code=PROJECT_ROOT,
    command=pipeline_cmd,
    environment=env,
    compute=COMPUTE_NAME,
    experiment_name=EXPERIMENT_NAME,
    display_name="Retrain 70/10/20 + evaluate",
    description=(
        "Retrains EfficientNet+ViT+STN on fresh 70/10/20 HAM10000 split (seed=1, LS=0.025). "
        "Outputs: best_model.pth under runs/split_7010020/ and split_7010020_results.json."
    ),
)

returned_job = ml_client.jobs.create_or_update(job)
print(f"Job name   : {returned_job.name}")
print(f"Studio URL : {returned_job.studio_url}")
print("\nMonitor with: az ml job show --name", returned_job.name,
      "--resource-group", RESOURCE_GROUP, "--workspace-name", WORKSPACE_NAME)
