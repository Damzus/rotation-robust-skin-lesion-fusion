"""
Azure ML submission script for 70/10/20 split evaluation.
Submits eval_7010020_split.py to the GPU cluster (Standard_NC6s_v3).

Usage:
  python scripts/submit_7010020_azureml.py

Prerequisites:
  pip install azure-ai-ml azure-identity
  az login  (or set AZURE_CLIENT_ID / AZURE_TENANT_ID / AZURE_CLIENT_SECRET)
"""
from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.entities import Environment, AmlCompute
from azure.identity import DefaultAzureCredential
import os

SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
RESOURCE_GROUP = os.environ.get("AZURE_RESOURCE_GROUP")
WORKSPACE_NAME = os.environ.get("AZURE_ML_WORKSPACE")
if not (SUBSCRIPTION_ID and RESOURCE_GROUP and WORKSPACE_NAME):
    raise SystemExit(
        "Set AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP and AZURE_ML_WORKSPACE "
        "in your environment before submitting. See docs/REPRODUCE.md."
    )
COMPUTE_NAME     = "gpu-cluster-nc6"           # from terraform compute_cluster_name output
EXPERIMENT_NAME  = "eval-7010020-split"

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id=SUBSCRIPTION_ID,
    resource_group_name=RESOURCE_GROUP,
    workspace_name=WORKSPACE_NAME,
)

# Use the registered environment from training (or build a new one)
env = Environment(
    image="mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.8-cudnn8-ubuntu22.04",
    conda_file=os.path.join(os.path.dirname(__file__), "..", "azure-ml", "skin-lesion-env-spec.yml"),
    name="skin-lesion-env",
)

job = command(
    code=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # project root
    command=(
        "python scripts/eval_7010020_split.py"
    ),
    environment=env,
    compute=COMPUTE_NAME,
    experiment_name=EXPERIMENT_NAME,
    display_name="70-10-20 split evaluation with rotation",
    description="Evaluates seed=1 model on 70/10/20 HAM10000 split; reports test accuracy, F1, and RRD_max.",
)

returned_job = ml_client.jobs.create_or_update(job)
print(f"Submitted job: {returned_job.name}")
print(f"Studio URL   : {returned_job.studio_url}")
