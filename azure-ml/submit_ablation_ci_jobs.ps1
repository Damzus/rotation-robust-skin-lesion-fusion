# Submit the reviewer-requested one-factor ablations + multi-seed CI re-runs to Azure ML.
# Run from the azure-ml directory.  Each job trains 100 epochs on an A100 compute target and
# its built-in final eval logs validation accuracy + the 24-angle RRD curve (parsed afterwards).
#
#   $env:AZURE_RESOURCE_GROUP = "<your-resource-group>"
#   $env:AZURE_ML_WORKSPACE   = "<your-workspace>"
#   cd azure-ml
#   .\submit_ablation_ci_jobs.ps1
#
# Names of every submitted job are appended to submitted_jobs.txt for later log retrieval.

$ResourceGroup = $env:AZURE_RESOURCE_GROUP
$Workspace     = $env:AZURE_ML_WORKSPACE
if (-not $ResourceGroup -or -not $Workspace) {
    throw "Set AZURE_RESOURCE_GROUP and AZURE_ML_WORKSPACE before running. See docs/REPRODUCE.md."
}

$yamls = @(
    # One-factor-at-a-time ablations (base = reported fusion-stn, one factor changed), 3 seeds each
    "abl_cls_seed1.yml",    "abl_cls_seed2.yml",    "abl_cls_seed3.yml",
    "abl_nogate_seed1.yml", "abl_nogate_seed2.yml", "abl_nogate_seed3.yml",
    "abl_mixup_seed1.yml",  "abl_mixup_seed2.yml",  "abl_mixup_seed3.yml",
    # Multi-seed CI rows (seed 1 already reported), seeds 2 and 3
    "ci_ours_seed2.yml",   "ci_ours_seed3.yml",
    "ci_vit_seed2.yml",    "ci_vit_seed3.yml",
    "ci_fusion_seed2.yml", "ci_fusion_seed3.yml"
)

"# submitted $(($yamls).Count) jobs" | Out-File submitted_jobs.txt -Encoding utf8
foreach ($y in $yamls) {
    Write-Host "Submitting $y ..."
    $name = az ml job create -f $y -g $ResourceGroup -w $Workspace --query name -o tsv
    if ($LASTEXITCODE -eq 0) {
        "$y`t$name" | Add-Content submitted_jobs.txt -Encoding utf8
        Write-Host "  -> $name"
    } else {
        Write-Host "  FAILED to submit $y" -ForegroundColor Red
    }
}
Write-Host "Done. Job names written to submitted_jobs.txt"
