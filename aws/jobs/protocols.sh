# Job body: five-protocol rotation study for arbitrary checkpoints. Replace __RUNS__ with "name:mode ...".
#   python aws/launch_job.py launch proto_gen --max-hours 4 --cmd "$(sed 's/__RUNS__/resnet_s1:resnet50/' aws/jobs/protocols.sh)"
RUN_ARGS=""
for rm in __RUNS__; do
  r=${rm%%:*}; m=${rm##*:}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/eval_rotation_protocols.py --test-dir /data/ham_lesion/test $RUN_ARGS --out out/metrics.json
rm -f ckpt/*.pth
