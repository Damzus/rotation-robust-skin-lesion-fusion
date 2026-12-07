"""Launch the test-probability job (one on-demand g4dn): unrotated softmax for all split-0 checkpoints."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
F = "fusion-stn"
RUNS = ([f"full_s1_tf4:{F}"] + [f"full_s{i}:{F}" for i in range(2, 6)]
        + [f"{p}_s{i}:{m}" for p, m in (("vit", "vit"), ("effnet", "effnet"), ("resnet", "resnet50"),
                                       ("cons", F), ("noaug", F)) for i in range(1, 6)]
        + [f"{p}_s{i}:{m}" for p, m in (("rfill", F), ("stnmix", F), ("nostnmix", "fusion"), ("rfillmix", "fusion"))
           for i in range(1, 4)])
body = f"""# Job body: unrotated test softmax for {len(RUNS)} checkpoints
RUN_ARGS=""
for rm in {" ".join(RUNS)}; do
  r=${{rm%%:*}}; m=${{rm##*:}}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/eval_probs.py --test-dir /data/ham_lesion/test $RUN_ARGS --out out/metrics.json
"""
subprocess.run([sys.executable, str(ROOT / "aws" / "launch_job.py"), "launch", "probs_a", "--max-hours", "2", "--cmd", body],
               cwd=ROOT, check=True)
