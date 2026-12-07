# Job body: Grad-CAM attention on the filled corners (grey vs black fill) for the fusion-family checkpoints.
#   python aws/launch_job.py launch corner_attn --max-hours 2 --cmd "$(cat aws/jobs/corner_attention.sh)"
RUN_ARGS=""
for rm in full_s1_tf4:fusion-stn full_s2:fusion-stn full_s3:fusion-stn full_s4:fusion-stn full_s5:fusion-stn \
          stnmix_s1:fusion-stn stnmix_s2:fusion-stn nostnmix_s1:fusion nostnmix_s2:fusion; do
  r=${rm%%:*}; m=${rm##*:}
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  RUN_ARGS="$RUN_ARGS --run $r=$m=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/corner_attention.py --test-dir /data/ham_lesion/test $RUN_ARGS --angles 15 30 45 --out out/metrics.json
rm -f ckpt/*.pth
