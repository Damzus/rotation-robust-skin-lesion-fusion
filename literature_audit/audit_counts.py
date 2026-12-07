"""Count the literature-audit codes with explicit, reproducible rules.

Inputs: lit_rotation.csv (rotation-robustness studies in dermoscopy) and lit_ham_splits.csv (HAM10000
classification studies). Each cell holds a short code followed by optional notes/quotes; only the code
prefix is used. Counts are over full-text rows only (abstract-only rows cannot show what was not reported).
Returns a dict of counts; make_results.py turns it into \\R{lit.*} values.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows, [r for r in rows if r["access"].lower().startswith("full text")]


def _starts(v, *prefixes):
    return v.strip().lower().startswith(tuple(p.lower() for p in prefixes))


def _has(v, *words):
    v = v.lower()
    return any(w.lower() in v for w in words)


def counts():
    c = {}
    rows, ft = _rows("lit_rotation.csv")
    c["rot.n"], c["rot.nft"] = len(rows), len(ft)
    c["rot.split.lesion"] = sum(_starts(r["split_level"], "lesion") for r in ft)
    c["rot.split.image"] = sum(_starts(r["split_level"], "image") for r in ft)
    c["rot.split.official"] = sum(_starts(r["split_level"], "official", "external") for r in ft)
    c["rot.split.nr"] = sum(_starts(r["split_level"], "not reported") for r in ft)
    c["rot.split.unstated"] = c["rot.split.image"] + c["rot.split.nr"]
    c["rot.fill"] = sum(not _starts(r["fill_reported"], "not reported", "not applicable") for r in ft)
    c["rot.interp"] = sum(not _starts(r["interpolation_reported"], "not reported", "not applicable") for r in ft)
    # balanced accuracy, per-class sensitivity or melanoma sensitivity for the lesion diagnosis itself
    # (TPR reported only for dermoscopic-feature or other sub-tasks is not counted)
    c["rot.classmetric"] = sum(_has(r["metrics"].lower().replace("no balanced", ""), "balanced", "per-class sensitivity", "per-class precision, sensitivity",
                                    "recall (melanoma)", "missed melanoma") for r in ft)
    c["rot.seeds"] = sum(_starts(r["multiple_seeds"], "yes") for r in ft)

    rows, ft = _rows("lit_ham_splits.csv")
    c["ham.n"], c["ham.nft"] = len(rows), len(ft)
    c["ham.split.lesion"] = sum(_starts(r["split_level"], "lesion") for r in ft)
    c["ham.split.patient"] = sum(_starts(r["split_level"], "patient") for r in ft)
    c["ham.split.image"] = sum(_starts(r["split_level"], "image") for r in ft)
    c["ham.split.nr"] = sum(_starts(r["split_level"], "not reported") for r in ft)
    c["ham.split.notgrouped"] = c["ham.split.image"] + c["ham.split.nr"]
    c["ham.oversample"] = sum(_starts(r["oversampling_before_split"], "yes") for r in ft)
    c["ham.classmetric"] = sum("no recall" not in r["balanced_metrics"].lower() and _has(r["balanced_metrics"], "balanced", "recall", "sensitivity", "per-class",
                                    "class-wise", "macro-f1", "macro-averaged p/r", "macro-average p/r")
                               for r in ft)
    c["ham.melsens"] = sum(_has(r["balanced_metrics"], "melanoma sensitivity", "melanoma recall", "mel recall") for r in ft)
    c["ham.seeds"] = sum(_starts(r["multiple_seeds_or_cv"], "yes") for r in ft)

    # released-code audit (code_audit.csv, written by make_code_audit_csv.py)
    with open(os.path.join(HERE, "code_audit.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    pub = [r for r in rows if r["frame"] == "published"]
    det = [r for r in pub if r["test_corners"] != "unclear"]
    c["code.n"], c["code.nderm"], c["code.ndet"] = len(pub), sum(r["dermoscopy"] == "yes" for r in pub), len(det)
    c["code.normmean"] = sum(r["test_corners"] == "norm_mean" for r in det)
    c["code.black"] = sum(r["test_corners"] == "black" for r in det)
    c["code.other"] = c["code.ndet"] - c["code.normmean"] - c["code.black"]
    c["code.trainrot"] = sum(r["relation"] in ("matched", "mismatch") for r in det)
    c["code.mismatch"] = sum(r["relation"] == "mismatch" for r in det)
    c["code.matched"] = sum(r["relation"] == "matched" for r in det)
    c["code.notrain"] = sum(r["relation"] == "no_train_rotation" for r in det)
    gh = [r for r in rows if r["frame"] == "github"]
    c["code.gh.n"] = len(gh)
    c["code.gh.black"] = sum(r["test_corners"] == "black" for r in gh)
    c["code.gh.normmean"] = sum(r["test_corners"] == "norm_mean" for r in gh)
    return c


if __name__ == "__main__":
    for k, v in counts().items():
        print(f"{k:22s} {v}")
