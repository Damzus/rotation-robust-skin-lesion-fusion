# Job body: corner-attention Grad-CAM for arbitrary fusion-family checkpoints. Replace __RUNS__ with "name:mode ...".
#   python aws/launch_job.py launch corner_b --max-hours 2 --cmd "$(sed 's/__RUNS__/nostnmix_s3:fusion/' aws/jobs/corner_gen.sh)"
RUN_ARGS=""
for rm in __RUNS__; do
  r=${rm%%:*}; m=${rm##*:}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/corner_attention.py --test-dir /data/ham_lesion/test $RUN_ARGS --angles 15 30 45 --out out/metrics.json
rm -f ckpt/*.pth
