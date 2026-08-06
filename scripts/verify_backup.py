"""Verify a local Azure ML checkpoint archive against its slimming manifests.

Re-hashes every downloaded ``*.pth`` and compares it with the ``slim_sha256``
recorded when the checkpoint was repacked server-side, so a truncated or
corrupted transfer is caught. Also confirms each file still loads and exposes
``model_state``.
"""

import argparse
import hashlib
import json
import os
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifests(root):
    """Map basename-of-source -> manifest record, across all MANIFEST files."""
    records = {}
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            if fname != "MANIFEST.json" and not fname.startswith("MANIFEST"):
                continue
            with open(os.path.join(dirpath, fname)) as fh:
                try:
                    data = json.load(fh)
                except json.JSONDecodeError:
                    continue
            for rec in data.get("checkpoints", []):
                records[rec["source"]] = rec
    return records


def find_checkpoints(root):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            if fname.endswith(".pth"):
                found.append(os.path.join(dirpath, fname))
    return sorted(found)


def load_test_one(path, rel):
    """Return True if the checkpoint loads and exposes model_state."""
    import torch

    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"    !! load failed: {exc!r}")
        return False
    try:
        if not (isinstance(ck, dict) and "model_state" in ck):
            print(f"    !! no model_state in {rel}")
            return False
        print(
            f"    load ok: {len(ck['model_state'])} tensors, val_acc={ck.get('val_acc')}"
        )
        return True
    finally:
        del ck


def shortfall_sources(by_hash, local_counts):
    """Manifest entries with fewer local copies than the manifest recorded."""
    missing = []
    for h, srcs in by_hash.items():
        got = local_counts.get(h, 0)
        if got < len(srcs):
            missing.extend(srcs[got:])
    return missing


def print_summary(
    *, n_manifest, n_unique, n_local, ok, unmatched, shortfalls, dupes, load_failures
):
    print("\n=== summary ===")
    print(f"manifest records               : {n_manifest}")
    print(f"unique checkpoint contents     : {n_unique}")
    print(f"local checkpoints              : {n_local}")
    print(f"hash-verified against manifest : {ok}")
    print(f"no manifest match              : {unmatched}")
    print(f"in manifest but not in archive : {len(shortfalls)}")
    for src in shortfalls:
        print(f"    MISSING {src}")
    if dupes:
        print(f"byte-identical copies          : {len(dupes)} group(s)")
        for srcs in dupes.values():
            print(f"    {' == '.join(srcs)}")
    if load_failures is not None:
        print(f"load failures                  : {load_failures}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\ml-backup\skin-lesion-ws\checkpoints")
    ap.add_argument(
        "--load-test",
        action="store_true",
        help="also torch.load each checkpoint and assert model_state is present",
    )
    args = ap.parse_args()

    manifests = load_manifests(args.root)
    print(f"manifest records: {len(manifests)}")

    pths = find_checkpoints(args.root)
    print(f"local checkpoints: {len(pths)}")

    # A single checkpoint can legitimately be stored at more than one blob path,
    # so hash -> source is one-to-many. Compare multisets of hashes, not a 1:1 map.
    by_hash = {}
    for src, rec in manifests.items():
        by_hash.setdefault(rec["slim_sha256"], []).append(src)

    local_counts = {}
    ok = bad = unmatched = 0
    for i, path in enumerate(pths, 1):
        digest = sha256_file(path)
        rel = os.path.relpath(path, args.root).replace("\\", "/")
        srcs = by_hash.get(digest)
        if srcs:
            ok += 1
            local_counts[digest] = local_counts.get(digest, 0) + 1
            label = srcs[0] if len(srcs) == 1 else f"{srcs[0]} (+{len(srcs) - 1} copy)"
            status = f"OK   {label}"
        else:
            unmatched += 1
            status = "NO MANIFEST MATCH"
        print(f"[{i}/{len(pths)}] {rel}  {status}", flush=True)

        if args.load_test and not load_test_one(path, rel):
            bad += 1

    shortfalls = shortfall_sources(by_hash, local_counts)
    print_summary(
        n_manifest=len(manifests),
        n_unique=len(by_hash),
        n_local=len(pths),
        ok=ok,
        unmatched=unmatched,
        shortfalls=shortfalls,
        dupes={h: srcs for h, srcs in by_hash.items() if len(srcs) > 1},
        load_failures=bad if args.load_test else None,
    )
    return 0 if (unmatched == 0 and bad == 0 and not shortfalls) else 1


if __name__ == "__main__":
    sys.exit(main())
