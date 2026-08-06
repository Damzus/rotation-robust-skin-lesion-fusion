"""Repack Azure ML training checkpoints as weights-only files for archival.

Reads every ``*.pth`` under one or more read-only input roots, drops the
optimizer/scheduler/scaler state that is only needed to resume training, and
writes a weights-only copy plus a manifest to the output root. Inputs are never
modified.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import traceback

import torch

DROP_KEYS = ("optimizer_state", "scheduler_state", "scaler_state")
PASSTHROUGH_MAX_BYTES = 64 * 1024 * 1024


def _sha256(data):
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _slim_one(src, dst):
    """Return a manifest record for one checkpoint, writing the slim copy."""
    with open(src, "rb") as fh:
        raw = fh.read()

    record = {
        "orig_bytes": len(raw),
        "orig_sha256": _sha256(raw),
    }

    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    del raw

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        slim = {k: v for k, v in ckpt.items() if k not in DROP_KEYS}
        record["dropped"] = sorted(k for k in ckpt if k in DROP_KEYS)
        record["kept"] = sorted(slim.keys())
        record["n_tensors"] = len(ckpt["model_state"])
        for meta in ("epoch", "val_acc", "val_loss", "seed", "run_name"):
            if meta in ckpt:
                record[meta] = ckpt[meta]
    else:
        # Raw state_dict or unexpected layout: archive unchanged.
        slim = ckpt
        record["dropped"] = []
        record["kept"] = ["<raw_state_dict>"]
        record["n_tensors"] = len(ckpt) if hasattr(ckpt, "__len__") else -1

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(slim, dst)
    del ckpt, slim

    record["slim_bytes"] = os.path.getsize(dst)
    record["slim_sha256"] = _sha256_file(dst)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LABEL=PATH[:pthonly]",
        help="Read-only source root, repeatable, e.g. blobstore=/mnt/x. "
        "Append ':pthonly' to ignore non-checkpoint files under that root.",
    )
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = {"checkpoints": [], "passthrough": [], "errors": []}
    totals = {"orig": 0, "slim": 0, "n": 0}

    for spec in args.input:
        if "=" not in spec:
            raise SystemExit(f"--input must be LABEL=PATH, got: {spec}")
        label, root = spec.split("=", 1)
        pth_only = root.endswith(":pthonly")
        if pth_only:
            root = root[: -len(":pthonly")]
        if not os.path.isdir(root):
            print(f"[warn] input root missing, skipping: {label}={root}", flush=True)
            continue
        print(f"[scan] {label} -> {root}", flush=True)

        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in sorted(filenames):
                src = os.path.join(dirpath, fname)
                rel = os.path.relpath(src, root).replace("\\", "/")
                dst = os.path.join(args.output, label, rel)

                if fname.endswith(".pth"):
                    try:
                        rec = _slim_one(src, dst)
                    except Exception as exc:  # keep going; record the failure
                        print(f"[FAIL] {label}/{rel}: {exc}", flush=True)
                        traceback.print_exc()
                        manifest["errors"].append(
                            {"source": f"{label}/{rel}", "error": repr(exc)}
                        )
                        continue
                    rec["source"] = f"{label}/{rel}"
                    manifest["checkpoints"].append(rec)
                    totals["orig"] += rec["orig_bytes"]
                    totals["slim"] += rec["slim_bytes"]
                    totals["n"] += 1
                    print(
                        "[ok] {0}  {1:.0f} MB -> {2:.0f} MB  (dropped: {3})".format(
                            rel,
                            rec["orig_bytes"] / 1e6,
                            rec["slim_bytes"] / 1e6,
                            ",".join(rec["dropped"]) or "none",
                        ),
                        flush=True,
                    )
                else:
                    if pth_only:
                        continue
                    size = os.path.getsize(src)
                    if size > PASSTHROUGH_MAX_BYTES:
                        print(f"[skip] oversize non-pth {rel} ({size/1e6:.0f} MB)", flush=True)
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
                    manifest["passthrough"].append(
                        {
                            "source": f"{label}/{rel}",
                            "bytes": size,
                            "sha256": _sha256_file(dst),
                        }
                    )
                    print(f"[copy] {rel}", flush=True)

    manifest["totals"] = {
        "n_checkpoints": totals["n"],
        "orig_bytes": totals["orig"],
        "slim_bytes": totals["slim"],
        "orig_gb": round(totals["orig"] / 2**30, 3),
        "slim_gb": round(totals["slim"] / 2**30, 3),
        "n_passthrough": len(manifest["passthrough"]),
        "n_errors": len(manifest["errors"]),
    }

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "MANIFEST.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    print(json.dumps(manifest["totals"], indent=2), flush=True)
    if manifest["errors"]:
        print(f"[warn] {len(manifest['errors'])} checkpoint(s) failed", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
