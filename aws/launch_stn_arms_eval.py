"""Evaluate the two STN control arms (nostn_s*: gated fusion without STN; sharedaug_s*: full model with
one augmentation draw shared by both branches) and run the STN affine analysis.

One on-demand g4dn job: seven rotation protocols and unrotated softmax for the control checkpoints, and
stn_affine_analysis.py for the STN checkpoints. Writes out/metrics.json (merged).

  python aws/launch_stn_arms_eval.py                       # job stn_eval: seeds 1-3, affine on all 24 STN runs
  python aws/launch_stn_arms_eval.py --job stn_eval2 --seeds 4 5   # added seeds; affine on sharedaug_s4/5 only
  python aws/launch_stn_arms_eval.py --job mix_eval2 --runs stnmix_s4:fusion-stn nostnmix_s4:fusion ... --affine stnmix_s4 stnmix_s5
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
F = "fusion-stn"
ap = argparse.ArgumentParser()
ap.add_argument("--job", default="stn_eval")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--runs", nargs="+", help="explicit run:model pairs (overrides the STN-control set)")
ap.add_argument("--affine", nargs="*", help="explicit STN runs for the affine analysis")
a = ap.parse_args()

NEW = a.runs or ([f"nostn_s{i}:fusion" for i in a.seeds] + [f"sharedaug_s{i}:{F}" for i in a.seeds])
if a.affine is not None:
    STN = a.affine
elif a.job == "stn_eval":
    STN = (["full_s1_tf4"] + [f"full_s{i}" for i in range(2, 6)] + [f"stnmix_s{i}" for i in (1, 2, 3)]
           + [f"rfill_s{i}" for i in (1, 2, 3)] + [f"cons_s{i}" for i in range(1, 6)] + [f"noaug_s{i}" for i in range(1, 6)]
           + [f"sharedaug_s{i}" for i in a.seeds])
else:
    STN = [f"sharedaug_s{i}" for i in a.seeds]
KEYS = ("protocols", "probs", "stn_affine") if STN else ("protocols", "probs")
AFFINE_BLOCK = """AFF_ARGS=""
for r in __STN__; do
  [ -f "ckpt/$r.pth" ] || aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  AFF_ARGS="$AFF_ARGS --run $r=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/stn_affine_analysis.py --test-dir /data/ham_lesion/test $AFF_ARGS --out out/stn_affine.json
"""
body = f"""# Job body: STN control arms evaluation
RUN_ARGS=""
for rm in {" ".join(NEW)}; do
  r=${{rm%%:*}}; m=${{rm##*:}}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/eval_rotation_protocols.py --test-dir /data/ham_lesion/test \\
  --protocols mean_nearest black_nearest black_bilinear black_bicubic disk_bilinear white_nearest reflect_nearest \\
  $RUN_ARGS --out out/protocols.json
# shellcheck disable=SC2086
"$PY" scripts/eval_probs.py --test-dir /data/ham_lesion/test $RUN_ARGS --out out/probs.json
{{AFFINE}}"$PY" -c "import json; json.dump({{k: json.load(open(f'out/{{k}}.json')) for k in {KEYS!r}}}, open('out/metrics.json','w'), indent=1); print('merged')"
"""
body = body.replace("{AFFINE}", AFFINE_BLOCK.replace("__STN__", " ".join(STN)) if STN else "")
subprocess.run([sys.executable, str(ROOT / "aws" / "launch_job.py"), "launch", a.job, "--max-hours", "4", "--cmd", body],
               cwd=ROOT, check=True)
