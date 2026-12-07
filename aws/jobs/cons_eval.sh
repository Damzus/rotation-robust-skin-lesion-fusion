# Job body: evaluate the leak-free consistency arm and score six-view TTA for both arms.
#   python aws/launch_job.py launch cons_eval_a --max-hours 4 --cmd "$(sed 's/__RUNS__/.../;s/__MODE__/full/' aws/jobs/cons_eval.sh)"
# __RUNS__: space-separated run ids; __MODE__: "full" (all 5 protocols + TTA) or "tta" (TTA only).
RUN_ARGS=""
for r in __RUNS__; do
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=fusion-stn=ckpt/$r.pth"
done
if [ "__MODE__" = "tta" ]; then PROTO="--protocols"; else PROTO=""; fi
# shellcheck disable=SC2086
"$PY" scripts/eval_rotation_protocols.py --test-dir /data/ham_lesion/test $RUN_ARGS $PROTO \
  --tta-protocols black_nearest --out out/metrics.json
rm -f ckpt/*.pth
