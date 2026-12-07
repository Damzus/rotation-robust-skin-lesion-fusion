# Job body for zero-shot external evaluation. Replace __RUNS__ with "name:mode ..." before launching, e.g.
#   python aws/launch_job.py launch external_a --max-hours 3 \
#     --cmd "$(sed 's/__RUNS__/full_s1_tf4:fusion-stn vit_s1:vit/' aws/jobs/external_eval.sh)"
aws s3 sync "s3://$BUCKET/data/external/isic2019_ext_224" /data/ext/isic2019 --only-show-errors
aws s3 sync "s3://$BUCKET/data/external/isic2020_ext_224" /data/ext/isic2020 --only-show-errors
RUN_ARGS=""
for rm in __RUNS__; do
  r=${rm%%:*}; m=${rm##*:}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/eval_external_gpu.py --data isic2019=/data/ext/isic2019 --data isic2020=/data/ext/isic2020 \
  $RUN_ARGS --angles 0 15 30 45 60 75 90 --out out/metrics.json
rm -f ckpt/*.pth
