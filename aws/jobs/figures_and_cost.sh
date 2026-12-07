# Job body for:  python aws/launch_job.py launch figures_cost --max-hours 2 --cmd "$(cat aws/jobs/figures_and_cost.sh)"
# Runs in the job's code dir with $PY and $BUCKET set; must write out/metrics.json.
# 1) compute cost (R3 #4)  2) STN affine analysis on all STN checkpoints (R3 #3, R1 #1/#6)
# 3) STN canonicalisation + Grad-CAM figures for full_s1 on the TEST split (R1 #6)
"$PY" scripts/compute_cost.py --out out/compute_cost.json

AFF_ARGS=""
for r in full_s1_tf4 full_s2 full_s3 full_s4 full_s5 stnmix_s1 stnmix_s2; do
  aws s3 cp "s3://$BUCKET/runs/$r/best.pth" "ckpt/$r.pth" --only-show-errors
  AFF_ARGS="$AFF_ARGS --run $r=ckpt/$r.pth"
done
# shellcheck disable=SC2086
"$PY" scripts/stn_affine_analysis.py --test-dir /data/ham_lesion/test $AFF_ARGS --out out/stn_affine.json
"$PY" scripts/stn_affine_analysis.py --test-dir /data/ham_lesion/test $AFF_ARGS --protocol black_bilinear --out out/stn_affine_black.json

# visualize_stn_gradcam.py reads <data-dir>/val; point it at the held-out TEST split.
mkdir -p /data/ham_testview && ln -sfn /data/ham_lesion/test /data/ham_testview/val
"$PY" scripts/visualize_stn_gradcam.py --checkpoint ckpt/full_s1_tf4.pth --data-dir /data/ham_testview \
  --out-dir out/figures --n-success 4 --n-failure 4
rm -f ckpt/*.pth

"$PY" -c "import json; json.dump({k: json.load(open(f'out/{k}.json')) for k in ('compute_cost','stn_affine','stn_affine_black')}, open('out/metrics.json','w'), indent=1); print('merged')"
