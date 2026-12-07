# Job body: held-out-fill rotation study (white, reflect; mean_nearest as reproduction check) for arbitrary checkpoints. Replace __RUNS__ with "name:mode ...".
#   python aws/launch_job.py launch heldout_a --max-hours 3 --cmd "$(sed "s/__RUNS__/rfill_s1:fusion-stn/" aws/jobs/heldout_fill.sh)"
RUN_ARGS=""
for rm in __RUNS__; do
  r=${rm%%:*}; m=${rm##*:}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/eval_rotation_protocols.py --test-dir /data/ham_lesion/test --protocols mean_nearest white_nearest reflect_nearest $RUN_ARGS --out out/metrics.json
rm -f ckpt/*.pth
