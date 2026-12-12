"""Launch / monitor / fetch training runs on the AWS sandbox (g4dn.xlarge, 1x T4).

Uses the AWS CLI (profile `sandbox`, region us-east-1) and the resources created on
2026-11-26: bucket <YOUR_BUCKET>, launch template skinlesion-g4dn
(terminates itself on shutdown), instance profile skinlesion-train-ec2.

Examples (run from skin-lesion-classifier/):
  python aws/launch_job.py launch full_s1 --spot -- --seed 1
  python aws/launch_job.py launch vit_s1  --spot -- --seed 1 --model-mode vit
  python aws/launch_job.py status
  python aws/launch_job.py fetch full_s1            # metrics.json, runs/, job.log
  python aws/launch_job.py fetch full_s1 --checkpoint
  python aws/launch_job.py terminate-all

An interrupted spot run is continued by launching the SAME run id again: the instance
pulls last.pth from S3 and resumes. A run whose metrics.json exists is complete and will
not be relaunched.
"""
import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

PROFILE = "sandbox"
REGION = "us-east-1"
BUCKET = "<YOUR_BUCKET>"
LAUNCH_TEMPLATE = "skinlesion-g4dn"
ROOT = Path(__file__).resolve().parent.parent          # skin-lesion-classifier/
USERDATA_TEMPLATE = ROOT / "aws" / "job_userdata.sh"
RESULTS_DIR = ROOT / "aws_results"


def aws(*args, check=True, capture=True):
    cmd = ["aws", *args, "--profile", PROFILE, "--region", REGION]
    res = subprocess.run(cmd, capture_output=capture, text=True)
    if check and res.returncode != 0:
        sys.exit(f"aws {' '.join(args[:3])} failed:\n{res.stderr.strip()}")
    return res


def s3_exists(key):
    return aws("s3", "ls", f"s3://{BUCKET}/{key}", check=False).returncode == 0


def project_instances(states=("pending", "running", "stopping", "shutting-down")):
    out = aws("ec2", "describe-instances",
              "--filters", "Name=tag:project,Values=skinlesion",
              f"Name=instance-state-name,Values={','.join(states)}",
              "--query", "Reservations[].Instances[].{id:InstanceId,state:State.Name,"
                         "market:InstanceLifecycle,launched:LaunchTime,az:Placement.AvailabilityZone,"
                         "run:Tags[?Key=='RunId']|[0].Value}",
              "--output", "json").stdout
    return json.loads(out or "[]")


def candidate_subnets(spot, itype="g4dn.xlarge"):
    """Default-VPC subnets as (subnet_id, az) offering `itype`, ordered by current spot price."""
    subnets = json.loads(aws("ec2", "describe-subnets", "--filters", "Name=default-for-az,Values=true",
                             "--query", "Subnets[].[SubnetId,AvailabilityZone]", "--output", "json").stdout)
    offered = set(json.loads(aws("ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                                 "--filters", f"Name=instance-type,Values={itype}",
                                 "--query", "InstanceTypeOfferings[].Location", "--output", "json").stdout))
    subnets = [(s, az) for s, az in subnets if az in offered]
    if spot:
        prices = json.loads(aws("ec2", "describe-spot-price-history", "--instance-types", itype,
                                "--product-descriptions", "Linux/UNIX",
                                "--start-time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "--query", "SpotPriceHistory[].[AvailabilityZone,SpotPrice]", "--output", "json").stdout)
        price = {az: float(p) for az, p in prices}
        subnets.sort(key=lambda x: price.get(x[1], 99.0))
    return subnets


def package_code():
    """Upload only the source the instance needs (no checkpoints, data or run outputs)."""
    files = []
    for sub, pattern in (("scripts", "*.py"), ("models", "**/*.py"), ("utils", "**/*.py"), ("splits", "*.csv")):
        files += [p for p in (ROOT / sub).glob(pattern) if "__pycache__" not in p.parts]
    if not (ROOT / "splits" / "ham_lesion_split_s0.csv").exists():
        sys.exit("splits/ham_lesion_split_s0.csv missing - run scripts/make_lesion_split.py first")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    key = f"code/code-{stamp}.tar.gz"
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "code.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            for f in files:
                tar.add(f, arcname=f.relative_to(ROOT).as_posix())
        aws("s3", "cp", str(tar_path), f"s3://{BUCKET}/{key}", "--only-show-errors")
    print(f"code: {len(files)} files -> s3://{BUCKET}/{key}")
    return key


def cmd_launch(a):
    run_id = a.run_id
    if not run_id.replace("_", "").replace("-", "").isalnum():
        sys.exit("run id: letters, digits, '-' and '_' only")
    if s3_exists(f"runs/{run_id}/metrics.json"):
        sys.exit(f"{run_id} is already complete (metrics.json in S3). Use a new run id.")
    active = [i for i in project_instances() if i.get("run") == run_id]
    if active:
        sys.exit(f"{run_id} already has a live instance: {active[0]['id']} ({active[0]['state']})")

    train_args = " ".join(shlex.quote(x) for x in a.train_args)
    if a.cmd and train_args:
        sys.exit("pass either --cmd or train.py args after '--', not both")
    for forbidden in ("--data-dir", "--best-model-path", "--resume-path", "--metrics-json", "--final-eval-split"):
        if forbidden in train_args:
            sys.exit(f"{forbidden} is set by the job script; don't pass it")
    cmd_b64 = base64.b64encode(a.cmd.encode()).decode() if a.cmd else ""
    split_csv = a.split_csv or f"splits/ham_lesion_split_s{a.split}.csv"
    if not (ROOT / split_csv).exists():
        sys.exit(f"{split_csv} missing - run scripts/make_lesion_split.py --split-seed {a.split} first")

    code_key = package_code()
    userdata = (USERDATA_TEMPLATE.read_text(encoding="utf-8")
                .replace("__BUCKET__", BUCKET)
                .replace("__RUN_ID__", run_id)
                .replace("__CODE_KEY__", code_key)
                .replace("__MAX_MINUTES__", str(int(a.max_hours * 60)))
                .replace("__TRAIN_ARGS__", train_args.replace('"', '\\"'))
                .replace("__JOB_CMD_B64__", cmd_b64)
                .replace("__SPLIT_CSV__", split_csv))
    resumed = s3_exists(f"runs/{run_id}/last.pth")

    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, newline="\n", encoding="utf-8") as fh:
        fh.write(userdata)
        ud_path = fh.name
    tags = (f"ResourceType=instance,Tags=[{{Key=project,Value=skinlesion}},{{Key=Name,Value=skinlesion-{run_id}}},"
            f"{{Key=RunId,Value={run_id}}}]")
    args = ["ec2", "run-instances", "--launch-template", f"LaunchTemplateName={LAUNCH_TEMPLATE}",
            "--user-data", f"file://{ud_path}", "--tag-specifications", tags,
            "--query", "Instances[0].[InstanceId,Placement.AvailabilityZone]", "--output", "text"]
    if a.instance_type:
        args += ["--instance-type", a.instance_type]
    if a.volume_gb:
        args += ["--block-device-mappings",
                 f"DeviceName=/dev/xvda,Ebs={{VolumeSize={a.volume_gb},VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}}"]
    if a.spot:
        args += ["--instance-market-options",
                 "MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}"]
    # Capacity for g4dn varies by Availability Zone: try each default-VPC subnet in turn
    # (cheapest current spot price first) until one has capacity.
    out = None
    try:
        for subnet, az in candidate_subnets(a.spot, a.instance_type or "g4dn.xlarge"):
            res = aws(*args, "--subnet-id", subnet, check=False)
            if res.returncode == 0:
                out = res.stdout.strip()
                break
            if "InsufficientInstanceCapacity" in res.stderr:
                print(f"  no capacity in {az}, trying next zone")
                continue
            sys.exit(f"run-instances failed in {az}:\n{res.stderr.strip()}")
    finally:
        os.unlink(ud_path)
    if out is None:
        sys.exit("no g4dn capacity in any us-east-1 zone right now; retry later or use on-demand")
    print(f"launched {run_id}: {out}  ({'spot' if a.spot else 'on-demand'}, "
          f"{'RESUMING from S3 state' if resumed else 'fresh'}, hard cap {a.max_hours} h)")
    print(f"custom command: {a.cmd}" if a.cmd else f"train args: {train_args or '(defaults)'}")
    print(f"split: {split_csv}")
    print(f"log (synced every 10 min): s3://{BUCKET}/runs/{run_id}/job.log")


def cmd_status(_a):
    inst = project_instances(("pending", "running", "stopping", "shutting-down", "stopped"))
    print("instances:" if inst else "instances: none running (nothing billing for compute)")
    for i in inst:
        print(f"  {i['id']}  {i['state']:13s} {i.get('market') or 'on-demand':9s} {i['az']}  "
              f"run={i.get('run')}  since {i['launched']}")
    out = aws("s3", "ls", f"s3://{BUCKET}/runs/", check=False).stdout
    runs = [ln.split()[-1].rstrip("/") for ln in out.splitlines() if ln.strip().startswith("PRE")]
    print("runs in S3:" if runs else "runs in S3: none")
    for r in runs:
        done = s3_exists(f"runs/{r}/metrics.json")
        partial = s3_exists(f"runs/{r}/last.pth")
        print(f"  {r:24s} {'COMPLETE' if done else ('resumable' if partial else 'started/failed - see job.log')}")


def cmd_fetch(a):
    dest = RESULTS_DIR / a.run_id
    dest.mkdir(parents=True, exist_ok=True)
    excl = [] if a.checkpoint else ["--exclude", "*.pth"]
    aws("s3", "sync", f"s3://{BUCKET}/runs/{a.run_id}", str(dest), "--only-show-errors", *excl, capture=False)
    print(f"fetched to {dest}" + ("" if a.checkpoint else "  (checkpoints skipped; add --checkpoint, ~$0.10 egress each)"))
    m = dest / "metrics.json"
    if m.exists():
        d = json.loads(m.read_text())
        rot = d.get("rotation_scores", {})
        acc0 = rot.get("0") or rot.get("0.0")
        print(f"  {d.get('final_eval_split')} n={d.get('n_eval_images')}  acc@0={acc0}  "
              f"rrd_max={d.get('rrd', {}).get('rrd_max')}  f1w={d.get('clean', {}).get('f1_weighted')}")


def cmd_terminate_all(_a):
    ids = [i["id"] for i in project_instances(("pending", "running", "stopping", "stopped"))]
    if not ids:
        print("nothing to terminate")
        return
    aws("ec2", "terminate-instances", "--instance-ids", *ids)
    print(f"terminating {', '.join(ids)} (resume state in S3 is kept)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("launch")
    p.add_argument("run_id")
    p.add_argument("--spot", action="store_true", help="Spot (~60%% cheaper; needs spot G quota)")
    p.add_argument("--max-hours", type=float, default=10.0, help="Hard runtime cap; instance powers off after this")
    p.add_argument("--instance-type", default=None, help="Override the template's g4dn.xlarge (e.g. c5.2xlarge for CPU-only jobs)")
    p.add_argument("--volume-gb", type=int, default=None, help="Override the 60 GB root volume")
    p.add_argument("--split", type=int, default=0,
                   help="Lesion-grouped split seed: uses splits/ham_lesion_split_s<N>.csv (default 0, the paper's split)")
    p.add_argument("--split-csv", default=None,
                   help="Explicit split CSV under splits/ (overrides --split), e.g. splits/ham_image_split_s0.csv "
                        "for the image-level leakage control")
    p.add_argument("--cmd", default=None,
                   help="Custom bash command run instead of training (cwd = code dir, $PY = python). "
                        "Must write out/metrics.json.")
    sub.add_parser("status")
    p = sub.add_parser("fetch")
    p.add_argument("run_id")
    p.add_argument("--checkpoint", action="store_true")
    sub.add_parser("terminate-all")
    # Split at '--' ourselves: argparse.REMAINDER would also swallow launcher options
    # such as --max-hours that appear after the run id.
    argv = sys.argv[1:]
    own, train_args = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    a = ap.parse_args(own)
    a.train_args = train_args
    {"launch": cmd_launch, "status": cmd_status, "fetch": cmd_fetch, "terminate-all": cmd_terminate_all}[a.action](a)


if __name__ == "__main__":
    main()
