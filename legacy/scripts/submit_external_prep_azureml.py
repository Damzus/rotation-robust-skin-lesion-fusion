"""
Paper 3 — download + de-contaminate an external dataset ENTIRELY IN AZURE (no local download).

Submits a CPU Azure ML job that, on the compute cluster:
  1. curl-downloads the dataset archive(s) from the URLs you pass,
  2. unzips them,
  3. runs prep_isic2019_external.py (HAM-subtraction) — the HAM metadata travels with the
     uploaded repo code (OrganizeImage/HAM10000_metadata.csv),
  4. writes the resulting ImageFolder to a blob datastore path.

The 9 GB ISIC 2019 download happens on Azure's network, not your laptop. After the job finishes,
register the output folder as a data asset (printed command) so eval_external.py / a future job
can mount it as `azureml:isic2019-ext-data`.

Where to get the URLs (paste the current direct links — they are public, no login):
  * ISIC 2019 images : the "ISIC_2019_Training_Input" zip from the ISIC 2019 Challenge data page
  * ISIC 2019 GT     : the "ISIC_2019_Training_GroundTruth.csv" from the same page

Usage:
  pip install azure-ai-ml azure-identity
  python scripts/submit_external_prep_azureml.py \
      --images-url "<ISIC_2019_Training_Input.zip URL>" \
      --gt-url     "<ISIC_2019_Training_GroundTruth.csv URL>" \
      [--merge-scc]
"""
import os
import argparse

SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
RESOURCE_GROUP = os.environ.get("AZURE_RESOURCE_GROUP")
WORKSPACE_NAME = os.environ.get("AZURE_ML_WORKSPACE")
if not (SUBSCRIPTION_ID and RESOURCE_GROUP and WORKSPACE_NAME):
    raise SystemExit(
        "Set AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP and AZURE_ML_WORKSPACE "
        "in your environment before submitting. See docs/REPRODUCE.md."
    )
COMPUTE_NAME = "skin-lesion-a100"          # NC6s_v3/V100 deprovisioned from region; A100 cluster is the working one
ENVIRONMENT = "skin-lesion-env:1"   # only v1 exists; @latest label is not set in this workspace
EXPERIMENT_NAME = "paper2-external-prep"
# Repo root (skin-lesion-classifier) — uploaded as the job's `code` snapshot; .amlignore applies.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASTORE_OUT = {
    "isic2019": "azureml://datastores/workspaceblobstore/paths/external/isic2019_ext/",
    "ph2": "azureml://datastores/workspaceblobstore/paths/external/ph2/",
}

# HAM metadata path inside the uploaded repo code (code=".." => repo root).
HAM_METADATA = "OrganizeImage/HAM10000_metadata.csv"


def build_isic_command(images_url, gt_url, merge_scc):
    scc = " --merge-scc" if merge_scc else ""
    # Heredoc-free single command chain; ${{outputs.out}} is the mounted blob output.
    return (
        "set -e && "
        "CODE_DIR=$(pwd) && "                       # repo code root (where scripts/ lives)
        "mkdir -p /tmp/isic/images && cd /tmp/isic && "
        f"curl -L -o input.zip '{images_url}' && "
        f"curl -L -o gt.csv '{gt_url}' && "
        "python -c \"import zipfile; zipfile.ZipFile('input.zip').extractall('images')\" && "
        # ISIC zips extract into a nested folder; point prep at the (absolute) dir holding the .jpg
        "IMG_DIR=$(dirname $(find /tmp/isic/images -name '*.jpg' | head -n1)) && "
        "echo \"Using image dir: $IMG_DIR\" && "
        "cd $CODE_DIR && "                          # back to code root to run the prep script
        "python scripts/prep_isic2019_external.py "
        "--isic-images \"$IMG_DIR\" "
        "--isic-gt /tmp/isic/gt.csv "
        f"--ham-metadata {HAM_METADATA} "
        "--out ${{outputs.out}}"
        f"{scc}"
    )


def build_ph2_command(kaggle_dataset):
    """PH2 via Kaggle's REST API with curl.

    The AzureML env is Python 3.10; kaggle>=2.2.4 (the version that accepts the KGAT_
    bearer token) requires Python>=3.11, so the CLI is unusable here. Instead we hit the
    public download endpoint directly with the bearer token — version-independent, no CLI.
    KAGGLE_API_TOKEN is injected as a job env var (never hardcoded, never printed).
    """
    url = f"https://www.kaggle.com/api/v1/datasets/download/{kaggle_dataset}"
    return (
        "set -e && "
        "CODE_DIR=$(pwd) && "
        "pip install -q openpyxl && "
        "mkdir -p /tmp/ph2 && "
        f"curl -L -H \"Authorization: Bearer $KAGGLE_API_TOKEN\" -o /tmp/ph2/ph2.zip '{url}' && "
        "python -c \"import zipfile; zipfile.ZipFile('/tmp/ph2/ph2.zip').extractall('/tmp/ph2')\" && "
        # auto-locate the metadata table (xlsx preferred, else csv) within the unpacked dataset
        "META=$(find /tmp/ph2 -iname '*.xlsx' | head -n1); "
        "if [ -z \"$META\" ]; then META=$(find /tmp/ph2 -iname '*.csv' | head -n1); fi && "
        "echo \"Using PH2 metadata: $META\" && "
        "cd $CODE_DIR && "
        "python scripts/prep_ph2_external.py "
        "--ph2-root /tmp/ph2 "
        "--metadata \"$META\" "
        "--out ${{outputs.out}}"
    )


def main():
    ap = argparse.ArgumentParser(description="Cloud-side download + prep of an external dataset")
    ap.add_argument("--source", choices=["isic2019", "ph2"], default="isic2019")
    # ISIC 2019 args
    ap.add_argument("--images-url", help="[isic2019] Direct URL to ISIC_2019_Training_Input.zip")
    ap.add_argument("--gt-url", help="[isic2019] Direct URL to ISIC_2019_Training_GroundTruth.csv")
    ap.add_argument("--merge-scc", action="store_true", help="[isic2019] Fold SCC into akiec (default: drop)")
    # PH2 args
    ap.add_argument("--kaggle-dataset", help="[ph2] Kaggle dataset slug, e.g. owner/ph2-dataset")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env_vars = {"PYTHONPATH": "."}
    if args.source == "isic2019":
        if not (args.images_url and args.gt_url):
            ap.error("--source isic2019 requires --images-url and --gt-url")
        cmd = build_isic_command(args.images_url, args.gt_url, args.merge_scc)
        display, asset_name = "isic2019-ext-prep", "isic2019-ext-data"
    else:  # ph2
        if not args.kaggle_dataset:
            ap.error("--source ph2 requires --kaggle-dataset (owner/slug)")
        token = os.environ.get("KAGGLE_API_TOKEN")
        if not token and not args.dry_run:
            ap.error("Set KAGGLE_API_TOKEN in your environment before submitting the PH2 job "
                     "(it is passed to the job as a secret-style env var, never written to disk).")
        # Pass the token through to the job environment; never printed, never committed.
        if token:
            env_vars["KAGGLE_API_TOKEN"] = token
        cmd = build_ph2_command(args.kaggle_dataset)
        display, asset_name = "ph2-ext-prep", "ph2-data"

    out_path = DATASTORE_OUT[args.source]
    # Print the command WITHOUT leaking the token (env_vars are not interpolated into `cmd`).
    print("Command to run on the cluster:\n", cmd, "\n")
    if args.dry_run:
        print("--dry-run: nothing submitted.")
        return

    from azure.ai.ml import MLClient, command, Output
    from azure.identity import DefaultAzureCredential

    ml_client = MLClient(DefaultAzureCredential(), SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
    job = command(
        code=PROJECT_ROOT,
        command=cmd,
        environment=f"azureml:{ENVIRONMENT}",
        compute=COMPUTE_NAME,
        experiment_name=EXPERIMENT_NAME,
        display_name=display,
        description=f"Cloud download + prep of {args.source} into an external ImageFolder.",
        environment_variables=env_vars,
        outputs={"out": Output(type="uri_folder", mode="rw_mount", path=out_path)},
    )
    returned = ml_client.jobs.create_or_update(job)
    print(f"Submitted: {returned.name}\n  {returned.studio_url}")
    print("\nWhen it completes, register the output as a data asset:")
    print(f'  az ml data create --name {asset_name} --type uri_folder '
          f'--path "{out_path}" -g {RESOURCE_GROUP} -w {WORKSPACE_NAME}')


if __name__ == "__main__":
    main()
