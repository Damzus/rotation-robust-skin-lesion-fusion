"""Launch the held-out-fill rotation study as three parallel on-demand jobs (heldout_a/b/c)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BODY = (ROOT / "aws" / "jobs" / "heldout_fill.sh").read_text()
F = "fusion-stn"
JOBS = {
    "heldout_a": [f"full_s1_tf4:{F}"] + [f"full_s{i}:{F}" for i in range(2, 6)]
                 + [f"rfill_s{i}:{F}" for i in range(1, 4)] + [f"noaug_s{i}:{F}" for i in (1, 2)],
    "heldout_b": [f"rfillmix_s{i}:fusion" for i in range(1, 4)] + [f"nostnmix_s{i}:fusion" for i in range(1, 4)]
                 + [f"stnmix_s{i}:{F}" for i in range(1, 4)],
    "heldout_c": [f"noaug_s{i}:{F}" for i in (3, 4, 5)] + [f"vit_s{i}:vit" for i in range(1, 6)]
                 + [f"effnet_s{i}:effnet" for i in range(1, 6)] + [f"resnet_s{i}:resnet50" for i in range(1, 6)],
}
only = sys.argv[1:] or list(JOBS)
for job in only:
    cmd = BODY.replace("__RUNS__", " ".join(JOBS[job]))
    subprocess.run([sys.executable, str(ROOT / "aws" / "launch_job.py"), "launch", job, "--max-hours", "3", "--cmd", cmd],
                   cwd=ROOT, check=True)
