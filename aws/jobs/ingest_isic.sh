# Job body for:
#   python aws/launch_job.py launch ingest_isic --instance-type c5.2xlarge --volume-gb 150 --max-hours 2 \
#       --cmd "$(cat aws/jobs/ingest_isic.sh)"
# Downloads ISIC 2019 + 2020 straight from the official ISIC challenge bucket, builds the
# leakage-controlled external sets with the existing prep scripts, pre-resizes them to 224x224
# PNG (bit-identical to the eval pipeline, verified) and uploads ONLY the 224 sets to S3.
# One dataset at a time, deleting zips/extracts as it goes, to bound disk use.
# The old isic-challenge-data.s3.amazonaws.com paths now return a 200 "This file has moved"
# HTML page, so download from the current location and validate every file before using it.
U=https://isic-archive.s3.amazonaws.com/challenges
D=/data/ext
fetch() {  # fetch <url> <dest> <min_bytes>: fail on HTML or truncated downloads
  curl -sSfL --retry 3 -o "$2" "$1"
  local n; n=$(stat -c %s "$2")
  if head -c 64 "$2" | grep -qi '<!doctype\|<html'; then echo "ERROR: $1 returned HTML"; exit 1; fi
  if [ "$n" -lt "$3" ]; then echo "ERROR: $1 is only $n bytes (expected >= $3)"; exit 1; fi
  echo "fetched $(basename "$2"): $n bytes"
}
S3X="s3://$BUCKET/data/external"
mkdir -p "$D"
command -v unzip >/dev/null || dnf install -y -q unzip
aws s3 cp "s3://$BUCKET/data/HAM10000_metadata.csv" "$D/ham_meta.csv" --only-show-errors

# ---------------- ISIC 2019 (BCN20000 + HAM10000 + MSK; HAM subtracted) ----------------
fetch "$U/2019/ISIC_2019_Training_GroundTruth.csv" "$D/i19_gt.csv"   500000
fetch "$U/2019/ISIC_2019_Training_Metadata.csv"    "$D/i19_meta.csv" 500000
fetch "$U/2019/ISIC_2019_Training_Input.zip"       "$D/i19.zip"      9000000000
unzip -q "$D/i19.zip" -d "$D/i19" && rm -f "$D/i19.zip"
IMG19=$(dirname "$(find "$D/i19" -name 'ISIC_*.jpg' -print -quit)")
# --merge-scc reproduces the earlier external set (n=15,316 = 25,331 - 10,015 HAM; SCC folded into akiec)
"$PY" scripts/prep_isic2019_external.py --isic-images "$IMG19" --isic-gt "$D/i19_gt.csv" \
  --ham-metadata "$D/ham_meta.csv" --out "$D/isic2019_ext" --merge-scc | tee out/prep_isic2019.log
rm -rf "$D/i19"
"$PY" scripts/preresize_images.py --src "$D/isic2019_ext" --dst "$D/isic2019_ext_224" --size 224 --verify 64 \
  | tee -a out/prep_isic2019.log
aws s3 sync "$D/isic2019_ext_224" "$S3X/isic2019_ext_224" --only-show-errors
rm -rf "$D/isic2019_ext"

# ---------------- ISIC 2020 (SIIM-ISIC; nv / mel / bkl mapped, unknown dropped) ----------------
fetch "$U/2020/ISIC_2020_Training_GroundTruth_v2.csv" "$D/i20_gt.csv" 1000000
fetch "$U/2020/ISIC_2020_Training_JPEG.zip"           "$D/i20.zip"    24000000000
unzip -q "$D/i20.zip" -d "$D/i20" && rm -f "$D/i20.zip"
IMG20=$(dirname "$(find "$D/i20" -name 'ISIC_*.jpg' -print -quit)")
"$PY" scripts/prep_isic2020_external.py --isic-images "$IMG20" --isic-gt "$D/i20_gt.csv" \
  --ham-metadata "$D/ham_meta.csv" --out "$D/isic2020_ext" | tee out/prep_isic2020.log
rm -rf "$D/i20"
"$PY" scripts/preresize_images.py --src "$D/isic2020_ext" --dst "$D/isic2020_ext_224" --size 224 --verify 64 \
  | tee -a out/prep_isic2020.log
aws s3 sync "$D/isic2020_ext_224" "$S3X/isic2020_ext_224" --only-show-errors
rm -rf "$D/isic2020_ext"

# Ground-truth / metadata CSVs (small) for provenance
aws s3 cp "$D/i19_gt.csv"   "$S3X/raw_csv/ISIC_2019_Training_GroundTruth.csv" --only-show-errors
aws s3 cp "$D/i19_meta.csv" "$S3X/raw_csv/ISIC_2019_Training_Metadata.csv" --only-show-errors
aws s3 cp "$D/i20_gt.csv"   "$S3X/raw_csv/ISIC_2020_Training_GroundTruth_v2.csv" --only-show-errors

"$PY" - <<'PY'
import json, os
res = {}
for ds in ("isic2019_ext_224", "isic2020_ext_224"):
    root = f"/data/ext/{ds}"
    res[ds] = {c: len(os.listdir(os.path.join(root, c))) for c in sorted(os.listdir(root))}
    res[ds]["_total"] = sum(res[ds].values())
json.dump(res, open("out/metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
PY
