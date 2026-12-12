"""Generate every quantitative result of manuscript.tex from the stored AWS result files.

Single source of truth:
  * in-domain and rotation metrics  -> per-image predictions  aws_results/*/out/protocol_preds_<run>.npz
    (GPU five-protocol evaluation, scripts/eval_rotation_protocols.py; metric definitions are imported
    from that script so they cannot drift)
  * calibration                      -> aws_results/<run>/metrics.json   ("clean" block, training-time test eval)
  * external zero-shot               -> aws_results/external_*/metrics.json
  * lesion-leakage audit             -> aws_results/imgleak_eval_*/metrics.json (image-level split)
  * corner attention                 -> aws_results/corner_*/metrics.json
  * inference cost                   -> aws_results/figures_cost2/metrics.json

Outputs (next to this script):
  results_macros.tex   \\R{key} values used in the prose
  tab_*.tex            generated tables (\\input by manuscript.tex)
  provenance.csv       every key -> value, source files, runs, protocol, n
Run:  python make_results.py   (pure analysis of saved predictions; no model is run)
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
AWS = os.path.normpath(os.path.join(HERE, "..", "aws_results"))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "scripts")))
from eval_rotation_protocols import summarise  # noqa: E402  (identical metric definitions)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL = CLASSES.index("mel")
MALIGNANT = [CLASSES.index(c) for c in ("akiec", "bcc", "mel")]   # actinic keratosis/intraepithelial carcinoma, BCC, melanoma
PROTOS = {"grey": "mean_nearest", "black": "black_nearest", "bilin": "black_bilinear",
          "bicub": "black_bicubic", "disk": "disk_bilinear", "tta": "tta6_black_nearest",
          "white": "white_nearest", "reflect": "reflect_nearest"}   # last two: held-out fills
SEEDS = range(1, 6)


def run_name(prefix, s):
    return "full_s1_tf4" if (prefix == "full" and s == 1) else f"{prefix}_s{s}"


# arm key -> (label, run-name prefix, model mode, split)
ARMS = {
    "full": ("Fusion + STN", "full", 0),
    "vit": ("ViT-only", "vit", 0),
    "effnet": ("EfficientNet-B0", "effnet", 0),
    "resnet": ("ResNet-50", "resnet", 0),
    "cons": ("Fusion + consistency", "cons", 0),
    "noaug": ("Fusion, no augmentation", "noaug", 0),
    "rfill": ("Fusion, random fill", "rfill", 0),
    "stnmix": ("STN + MixUp", "stnmix", 0),
    "nostnmix": ("No STN + MixUp", "nostnmix", 0),
    "rfillmix": ("No STN + MixUp, random fill", "rfillmix", 0),
    "vitmix": ("ViT-only + MixUp", "vitmix", 0),
    "effnetmix": ("EfficientNet-B0 + MixUp", "effnetmix", 0),
    "resnetmix": ("ResNet-50 + MixUp", "resnetmix", 0),
    "nostn": ("Fusion, no STN", "nostn", 0),
    "shared": ("Fusion + STN, shared augmentation", "sharedaug", 0),
    "spfull": ("Fusion + STN", "sp1_full", 1),
    "spvit": ("ViT-only", "sp1_vit", 1),
}

# ---------------------------------------------------------------- loading
PRED = defaultdict(dict)        # run -> protocol -> preds [24, N]
LABELS, ANGLES, SRC = {}, {}, defaultdict(set)
for f in sorted(glob.glob(os.path.join(AWS, "*", "out", "protocol_preds_*.npz"))):
    run = os.path.basename(f)[len("protocol_preds_"):-4]
    z = np.load(f)
    if run in LABELS:
        assert np.array_equal(LABELS[run], z["labels"]), f"label mismatch for {run} in {f}"
    LABELS[run], ANGLES[run] = z["labels"], z["angles"]
    for k in z.files:
        if k in ("labels", "angles"):
            continue
        if k in PRED[run]:   # the same protocol evaluated twice must agree exactly
            assert np.array_equal(PRED[run][k], z[k]), f"{run}/{k} differs between evaluations ({f})"
        PRED[run][k] = z[k]
        SRC[run].add(os.path.relpath(f, AWS).split(os.sep)[0])


def runs_of(arm):
    _, prefix, _ = ARMS[arm]
    return [run_name(prefix, s) for s in SEEDS if run_name(prefix, s) in PRED]


def run_metrics(run, proto):
    p, y, ang = PRED[run][PROTOS[proto]], LABELS[run], [float(a) for a in ANGLES[run]]
    s = summarise(p, y, ang, MEL)
    obl = np.array([a % 90 != 0 for a in ang])
    share = np.bincount(p[obl].ravel(), minlength=7) / p[obl].size * 100
    rec0 = [float((p[0][y == k] == k).mean()) * 100 for k in range(7)]
    # malignant-to-benign flips: malignant lesions called malignant at 0 deg that a rotation turns benign
    mal = np.isin(y, MALIGNANT)
    hit0 = mal & np.isin(p[0], MALIGNANT)
    m2b = float(np.mean([(~np.isin(p[i][hit0], MALIGNANT)).mean() for i in range(1, len(ang))])) * 100
    return {"acc": s["acc_0"], "bal": s["per_angle"][str(ang[0])]["balanced_acc"],
            "f1": 100 * f1_score(y, p[0], average="weighted"),
            "mel": 100 * s["per_angle"][str(ang[0])]["mel_recall"], "melmin": 100 * s["mel_recall_min"],
            "rrd": s["rrd_max"], "worst": s["worst_acc"], "agree": 100 * s["mean_agreement"],
            "oc": s["oblique_minus_cardinal"], "nvrec": rec0[CLASSES.index("nv")],
            "balmin": min(v["balanced_acc"] for v in s["per_angle"].values()), "m2b": m2b,
            **{f"rec_{c}": rec0[i] for i, c in enumerate(CLASSES)},
            **{f"share_{c}": float(share[i]) for i, c in enumerate(CLASSES)}}


M = {}   # (arm, proto) -> {metric: np.array over seeds}
for arm in ARMS:
    rs = runs_of(arm)
    for proto, key in PROTOS.items():
        rr = [r for r in rs if key in PRED[r]]
        if rr:
            vals = [run_metrics(r, proto) for r in rr]
            M[(arm, proto)] = {k: np.array([v[k] for v in vals]) for k in vals[0]}
            M[(arm, proto)]["_runs"] = rr

# ---------------------------------------------------------------- formatting
VAL, PROV = {}, []


def put(key, text, source, runs="", proto="", n=""):
    VAL[key] = text
    PROV.append({"key": key, "value": text, "source": source, "runs": " ".join(runs), "protocol": proto, "n": n})


def fnum(x, d):
    return f"{x:.{d}f}"


def fp(p):
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


DEC = {"acc": 2, "bal": 2, "f1": 2, "mel": 1, "melmin": 1, "rrd": 2, "worst": 2, "agree": 1, "oc": 2, "nvrec": 1, "balmin": 2, "m2b": 1}
for (arm, proto), d in M.items():
    rr = d["_runs"]
    for k, arr in d.items():
        if k == "_runs":
            continue
        dec = DEC.get(k, 1)
        m, s = arr.mean(), (arr.std(ddof=1) if len(arr) > 1 else 0.0)
        src = "protocol_preds (" + ",".join(sorted(set().union(*[SRC[r] for r in rr]))) + ")"
        put(f"{arm}.{proto}.{k}", fnum(m, dec), src, rr, PROTOS[proto], len(arr))
        put(f"{arm}.{proto}.{k}.sd", fnum(s, dec), src, rr, PROTOS[proto], len(arr))
        put(f"{arm}.{proto}.{k}.ms", f"{fnum(m, dec)} $\\pm$ {fnum(s, dec)}", src, rr, PROTOS[proto], len(arr))
        put(f"{arm}.{proto}.{k}.r1", fnum(m, 1), src, rr, PROTOS[proto], len(arr))   # rounded, for the abstract
        put(f"{arm}.{proto}.{k}.r0", fnum(m, 0), src, rr, PROTOS[proto], len(arr))
    put(f"{arm}.n", str(len(runs_of(arm))), "protocol_preds", runs_of(arm), "", len(runs_of(arm)))

# ---------------------------------------------------------------- derived values used in the prose
AUG_ARMS = [a for a in ("full", "vit", "effnet", "resnet", "cons", "rfill", "stnmix", "nostnmix", "rfillmix", "nostn", "shared",
                         "vitmix", "effnetmix", "resnetmix")
            if (a, "grey") in M]
mels = [float(M[(a, "grey")]["mel"].mean()) for a in AUG_ARMS]
put("range.mel.aug.lo", f"{min(mels):.0f}", "derived: min mean melanoma recall over augmented arms")
put("range.mel.aug.hi", f"{max(mels):.0f}", "derived: max mean melanoma recall over augmented arms")
put("range.melmiss.aug.lo", f"{100 - max(mels):.0f}", "derived")
put("range.melmiss.aug.hi", f"{100 - min(mels):.0f}", "derived")
for arm in ("full", "noaug", "cons", "effnet", "resnet", "vit", "rfill"):
    if (arm, "grey") in M:
        put(f"{arm}.grey.changed", f"{100 - M[(arm, 'grey')]['agree'].mean():.1f}", "derived: 100 - agreement")
        put(f"{arm}.grey.acc0minusworst", f"{(M[(arm, 'grey')]['acc'] - M[(arm, 'grey')]['worst']).mean():.1f}", "derived")
if ("full", "grey") in M and ("noaug", "grey") in M:
    put("ratio.noaug.full.rrd", f"{M[('noaug', 'grey')]['rrd'].mean() / M[('full', 'grey')]['rrd'].mean():.1f}", "derived")
for arm in ("full", "vit", "effnet", "resnet", "rfill"):
    if (arm, "grey") in M and (arm, "black") in M:
        g, b = M[(arm, "grey")]["rrd"].mean(), M[(arm, "black")]["rrd"].mean()
        put(f"ratio.{arm}.grey-black.rrd", f"{g / b:.1f}", "derived: mean grey RRDmax / mean black RRDmax")
        put(f"cut.{arm}.grey-black.rrd", f"{100 * (1 - b / g):.0f}", "derived: % reduction of RRDmax grey -> black")
# MixUp collapse: checkpoints whose standard-protocol RRDmax exceeds 20 %
COLL = []
for arm in ("stnmix", "nostnmix"):
    if (arm, "grey") in M:
        for i, r in enumerate(M[(arm, "grey")]["_runs"]):
            if M[(arm, "grey")]["rrd"][i] > 20:
                COLL.append((arm, i, r))
put("mix.ncollapsed", str(len(COLL)), "derived: MixUp checkpoints with grey RRDmax > 20", [c[2] for c in COLL])
put("mix.ntotal", str(sum(len(M[(a, 'grey')]["_runs"]) for a in ("stnmix", "nostnmix") if (a, "grey") in M)), "derived")
if COLL:
    def rng(arr, d=0):
        return f"{min(arr):.{d}f}--{max(arr):.{d}f}"
    g = lambda k, pr: [float(M[(a, pr)][k][i]) for a, i, _ in COLL]
    sh0 = []
    for a, i, r in COLL:
        p0 = PRED[r]["mean_nearest"][0]
        sh0.append(float((p0 == CLASSES.index("nv")).mean() * 100))
    put("mix.coll.nv0", rng(sh0), "derived", [c[2] for c in COLL])
    for c in ("nv", "df", "vasc", "mel"):
        put(f"mix.coll.{c}obl", rng(g(f"share_{c}", "grey")), "derived", [c2[2] for c2 in COLL])
    put("mix.coll.grey.rrd", rng(g("rrd", "grey")), "derived")
    put("mix.coll.black.rrd", rng(g("rrd", "black"), 2), "derived")
for a in ("stnmix", "nostnmix"):
    if (a, "grey") in M:
        put(f"{a}.grey.rrd.r0", f"{M[(a, 'grey')]['rrd'].mean():.0f}", "derived")
        accs = []
        for r in M[(a, "grey")]["_runs"]:
            p, y, ang = PRED[r]["mean_nearest"], LABELS[r], ANGLES[r]
            accs += [float((p[j] == y).mean() * 100) for j, an in enumerate(ang) if an % 90 != 0]
        put(f"{a}.grey.oblacc.lo", f"{min(accs):.0f}", "derived")
        put(f"{a}.grey.oblacc.hi", f"{max(accs):.0f}", "derived")

# ---------------------------------------------------------------- statistics
TESTS = {}   # name -> dict(diff, p, kind)


def welch(name, a1, p1, a2, p2, k):
    x, y = M[(a1, p1)][k], M[(a2, p2)][k]
    t = stats.ttest_ind(x, y, equal_var=False)
    TESTS[name] = {"diff": x.mean() - y.mean(), "p": t.pvalue, "kind": f"Welch {a1}/{p1} vs {a2}/{p2} [{k}]",
                   "n": f"{len(x)} vs {len(y)}"}


def paired(name, a1, p1, a2, p2, k, pair_by_seed=True):
    r1, r2 = M[(a1, p1)]["_runs"], M[(a2, p2)]["_runs"]
    seed = lambda r: r.split("_s")[-1].split("_")[0]
    common = sorted(set(map(seed, r1)) & set(map(seed, r2))) if pair_by_seed else None
    x = np.array([M[(a1, p1)][k][[seed(r) for r in r1].index(s)] for s in common])
    y = np.array([M[(a2, p2)][k][[seed(r) for r in r2].index(s)] for s in common])
    t = stats.ttest_rel(x, y)
    TESTS[name] = {"diff": (x - y).mean(), "p": t.pvalue, "kind": f"paired {a1}/{p1} vs {a2}/{p2} [{k}]",
                   "n": f"{len(x)} pairs", "x": x.mean(), "y": y.mean()}


def tost(name, a1, a2, proto, k, margin):
    x, y = M[(a1, proto)][k], M[(a2, proto)][k]
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    d = x.mean() - y.mean()
    p_low = 1 - stats.t.cdf((d + margin) / se, df)
    p_up = stats.t.cdf((d - margin) / se, df)
    TESTS[name] = {"diff": d, "p": max(p_low, p_up), "kind": f"TOST +-{margin} {a1} vs {a2}/{proto} [{k}]",
                   "n": f"{len(x)} vs {len(y)}"}


def have(*arms_protos):
    return all(ap in M for ap in arms_protos)


# fusion vs single backbones (standard protocol)
for other in ("vit", "effnet", "resnet", "noaug", "rfill", "nostn", "shared"):
    if have(("full", "grey"), (other, "grey")):
        for k in ("acc", "bal", "f1", "mel", "rrd", "worst", "agree", "nvrec"):
            welch(f"{other}-full.{k}", other, "grey", "full", "grey", k)
for other in ("nostn", "shared"):
    if have(("full", "black"), (other, "black")):
        for k in ("acc", "rrd", "worst", "agree"):
            welch(f"{other}-full.black.{k}", other, "black", "full", "black", k)
tost("tost.full-vit.agree", "full", "vit", "grey", "agree", 2.0)
tost("tost.full-vit.acc", "full", "vit", "grey", "acc", 2.0)
# protocol effects (paired within arm)
for arm in ("full", "vit", "effnet", "resnet", "noaug", "cons", "rfill", "nostn", "shared"):
    if have((arm, "grey"), (arm, "black")):
        paired(f"{arm}.grey-black.rrd", arm, "grey", arm, "black", "rrd")
        paired(f"{arm}.grey-black.oc", arm, "grey", arm, "black", "oc")
# consistency (paired by seed with the full model) and TTA
for proto in ("grey", "black", "tta"):
    if have(("cons", proto), ("full", proto)):
        for k in ("acc", "bal", "mel", "rrd", "agree", "worst"):
            paired(f"cons-full.{proto}.{k}", "cons", proto, "full", proto, k)
for arm in ("full", "cons"):
    if have((arm, "tta"), (arm, "black")):
        for k in ("acc", "rrd", "agree", "worst"):
            paired(f"{arm}.tta-single.{k}", arm, "tta", arm, "black", k)
if have(("cons", "black"), ("full", "tta")):
    paired("consSingle-fullTTA.acc", "cons", "black", "full", "tta", "acc")
# remedy: random fill
for a, b in (("rfill", "full"), ("rfillmix", "nostnmix")):
    for proto in ("grey", "black", "bilin", "bicub", "disk", "white", "reflect"):
        if have((a, proto), (b, proto)):
            for k in ("rrd", "acc", "agree"):
                welch(f"{a}-{b}.{proto}.{k}", a, proto, b, proto, k)
# MixUp on single backbones (exploratory): transformer against convolutional backbones, and the fill effect within arm
for other in ("effnetmix", "resnetmix"):
    if have(("vitmix", "grey"), (other, "grey")):
        welch(f"vitmix-{other}.grey.rrd", "vitmix", "grey", other, "grey", "rrd")
for arm in ("vitmix", "effnetmix", "resnetmix"):
    if have((arm, "grey"), (arm, "black")):
        paired(f"{arm}.grey-black.rrd", arm, "grey", arm, "black", "rrd")
_trm = [a for a in ("stnmix", "nostnmix", "vitmix") if (a, "grey") in M]
if _trm:
    _g = [float(M[(a, "grey")]["rrd"].mean()) for a in _trm]
    put("mix.tr.lo", f"{min(_g):.0f}", "derived: min mean grey RRDmax over MixUp arms with a transformer", _trm)
    put("mix.tr.hi", f"{max(_g):.0f}", "derived: max mean grey RRDmax over MixUp arms with a transformer", _trm)
_cnm = [a for a in ("effnetmix", "resnetmix") if (a, "grey") in M]
if _cnm:
    put("mix.cnn.max", f"{max(float(M[(a, 'grey')]['rrd'].mean()) for a in _cnm):.1f}",
        "derived: max mean grey RRDmax over convolutional MixUp arms", _cnm)
# held-out fills (exploratory): each held-out fill against the training-matched black fill, within arm
for arm in ("full", "vit", "effnet", "resnet", "noaug", "rfill", "stnmix", "nostnmix", "rfillmix", "nostn", "shared"):
    for proto in ("white", "reflect"):
        if have((arm, proto), (arm, "black")):
            paired(f"{arm}.{proto}-black.rrd", arm, proto, arm, "black", "rrd")
            paired(f"{arm}.{proto}-black.agree", arm, proto, arm, "black", "agree")
# second split
if have(("spfull", "grey"), ("spvit", "grey")):
    for k in ("acc", "bal", "f1", "mel", "rrd", "agree"):
        welch(f"spfull-spvit.{k}", "spfull", "grey", "spvit", "grey", k)
    paired("spfull.grey-black.rrd", "spfull", "grey", "spfull", "black", "rrd") if have(("spfull", "black")) else None
    paired("spvit.grey-black.rrd", "spvit", "grey", "spvit", "black", "rrd") if have(("spvit", "black")) else None

# Fill effect pooled over both lesion-grouped splits (paired grey vs black, one pair per seed and split)
for a1, a2 in (("full", "spfull"), ("vit", "spvit")):
    if have((a1, "grey"), (a1, "black"), (a2, "grey"), (a2, "black")):
        x = np.concatenate([M[(a1, "grey")]["rrd"], M[(a2, "grey")]["rrd"]])
        y = np.concatenate([M[(a1, "black")]["rrd"], M[(a2, "black")]["rrd"]])
        tt = stats.ttest_rel(x, y)
        TESTS[f"pool.{a1}.grey-black.rrd"] = {"diff": (x - y).mean(), "p": tt.pvalue, "n": f"{len(x)} pairs",
                                              "kind": f"paired grey vs black RRDmax, {a1} pooled over two splits",
                                              "x": x.mean(), "y": y.mean()}

# Pre-specified primary family (Holm correction across it).
PRIMARY = ["full.grey-black.rrd", "vit.grey-black.rrd", "vit-full.acc", "vit-full.bal", "effnet-full.bal",
           "resnet-full.bal", "effnet-full.mel", "resnet-full.mel", "noaug-full.agree", "noaug-full.rrd",
           "cons-full.grey.acc", "cons-full.black.rrd", "full.tta-single.acc", "rfill-full.grey.rrd",
           "rfillmix-nostnmix.grey.rrd", "spfull-spvit.acc"]
prim = [t for t in PRIMARY if t in TESTS]
order = sorted(prim, key=lambda t: TESTS[t]["p"])
running = 0.0
for i, t in enumerate(order):
    running = max(running, min(1.0, (len(order) - i) * TESTS[t]["p"]))
    TESTS[t]["p_holm"] = running

for name, t in TESTS.items():
    dec = 2 if abs(t["diff"]) < 100 else 1
    put(f"p.{name}", fp(t["p"]), t["kind"], n=t["n"])
    put(f"d.{name}", f"{t['diff']:+.{dec}f}", t["kind"], n=t["n"])
    put(f"ad.{name}", f"{abs(t['diff']):.{dec}f}", t["kind"], n=t["n"])
    if "p_holm" in t:
        put(f"ph.{name}", fp(t["p_holm"]), t["kind"] + " (Holm)", n=t["n"])
    if "x" in t:
        put(f"x.{name}", f"{t['x']:.2f}", t["kind"], n=t["n"])
        put(f"y.{name}", f"{t['y']:.2f}", t["kind"], n=t["n"])

# ---------------------------------------------------------------- calibration (training-time test eval)
CAL = {}
for arm in ("full", "vit", "effnet", "resnet", "cons", "noaug", "rfill", "nostn", "shared"):
    _, prefix, _ = ARMS[arm]
    rows = []
    for s in SEEDS:
        # a "<run>_recal" job re-scored a checkpoint with the full calibration suite; prefer it
        f = os.path.join(AWS, run_name(prefix, s) + "_recal", "metrics.json")
        if not os.path.exists(f):
            f = os.path.join(AWS, run_name(prefix, s), "metrics.json")
        if os.path.exists(f):
            c = json.load(open(f))["clean"]
            if "ece_vector_scaled" in c:
                rows.append((c["ece"], c["ece_calibrated"], c["ece_vector_scaled"], c["nll"], c["nll_vector_scaled"]))
    if rows:
        a = np.array(rows)
        CAL[arm] = a
        for j, k in enumerate(("ece", "ecet", "ecev", "nll", "nllv")):
            put(f"cal.{arm}.{k}.ms", f"{a[:, j].mean():.2f} $\\pm$ {a[:, j].std(ddof=1):.2f}", "metrics.json clean", n=len(a))
            put(f"cal.{arm}.{k}", f"{a[:, j].mean():.3f}", "metrics.json clean", n=len(a))
put("cal.tdrop.max", f"{max(float(a[:, 0].mean() - a[:, 1].mean()) for a in CAL.values()):.2f}",
    "derived: largest mean ECE reduction by temperature scaling over arms")
s1 = json.load(open(os.path.join(AWS, "full_s1_tf4_recal", "metrics.json")))["clean"]
put("cal.full.s1.T", f"{s1['temperature']:.3f}", "full_s1_tf4_recal/metrics.json")
put("cal.full.s1.nll", f"{s1['nll']:.3f}", "full_s1_tf4_recal/metrics.json")
put("cal.full.s1.nllt", f"{s1['nll_calibrated']:.3f}", "full_s1_tf4_recal/metrics.json")
put("cal.full.s1.nllv", f"{s1['nll_vector_scaled']:.3f}", "full_s1_tf4_recal/metrics.json")
for c in ("nv", "df", "vasc"):
    put(f"cal.full.s1.b.{c}", f"{s1['vector_b'][CLASSES.index(c)]:+.2f}", "full_s1_tf4_recal/metrics.json")
    put(f"cal.full.s1.absb.{c}", f"{abs(s1['vector_b'][CLASSES.index(c)]):.2f}", "full_s1_tf4_recal/metrics.json")
    for kind in ("raw", "vector"):
        put(f"cal.full.s1.cwece.{kind}.{c}", f"{s1['classwise_ece'][kind][CLASSES.index(c)]:.3f}",
            "full_s1_tf4_recal/metrics.json classwise_ece")

# ---------------------------------------------------------------- external
EXT = defaultdict(lambda: defaultdict(list))   # arm -> ds/proto/metric -> list
for f in sorted(glob.glob(os.path.join(AWS, "external_*", "metrics.json"))):
    m = json.load(open(f))
    for run, r in m["runs"].items():
        arm = next((a for a, (_, pre, sp) in ARMS.items() if sp == 0 and run in [run_name(pre, s) for s in SEEDS]), None)
        if arm is None:
            continue
        for ds, byp in r["results"].items():
            for proto, d in byp.items():
                EXT[arm][(ds, proto, "acc")].append(d["acc_0"])
                EXT[arm][(ds, proto, "bal")].append(d["balanced_acc_0"])
                EXT[arm][(ds, proto, "auc")].append(d["mel_auc_0"])
                EXT[arm][(ds, proto, "rrd")].append(d["rrd_max"])
                EXT[arm][(ds, proto, "agree")].append(100 * d["mean_agreement"])
                EXT[arm][(ds, proto, "melrec")].append(100 * d["per_angle"][next(iter(d["per_angle"]))].get("mel_recall", np.nan))
for arm, dd in EXT.items():
    for (ds, proto, k), v in dd.items():
        v = np.array(v, dtype=float)
        dec = 3 if k == "auc" else (1 if k in ("acc", "bal", "agree", "melrec") else 2)
        pn = {"mean_nearest": "grey", "black_nearest": "black"}[proto]
        put(f"ext.{arm}.{ds}.{pn}.{k}.ms", f"{v.mean():.{dec}f} $\\pm$ {v.std(ddof=1):.{dec}f}", "external_*/metrics.json", n=len(v))
        put(f"ext.{arm}.{ds}.{pn}.{k}", f"{v.mean():.{dec}f}", "external_*/metrics.json", n=len(v))
        put(f"ext.{arm}.{ds}.n", str(len(v)), "external_*/metrics.json")
        if k == "agree":
            put(f"ext.{arm}.{ds}.{pn}.changed", f"{100 - v.mean():.0f}", "external_*/metrics.json (100 - agreement)")
for ds in ("isic2019", "isic2020"):
    for k in ("acc", "bal", "auc", "rrd"):
        for pn in ("grey", "black"):
            pr = {"grey": "mean_nearest", "black": "black_nearest"}[pn]
            if "full" in EXT and "vit" in EXT:
                x, y = np.array(EXT["full"][(ds, pr, k)]), np.array(EXT["vit"][(ds, pr, k)])
                put(f"p.ext.{ds}.{pn}.{k}", fp(stats.ttest_ind(x, y, equal_var=False).pvalue), "external Welch full vs vit")

# ---------------------------------------------------------------- leakage audit
# The full model retrained (seeds 1-5, current code) on an image-level, class-stratified split with the
# partition sizes of the lesion-grouped split (splits/ham_image_split_s0.csv), evaluated by
# scripts/eval_leakage.py on its test set, which is divided into leaked and clean images.
import pandas as pd  # noqa: E402

LK = {}
for f in sorted(glob.glob(os.path.join(AWS, "imgleak_eval_*", "metrics.json"))):
    d = json.load(open(f))
    assert d["n_val"] == 2004, f"unexpected test size in {f}"
    LK.update(d["models"])
LK = {k: LK[k] for k in sorted(LK)}
LK_FIRST = json.load(open(sorted(glob.glob(os.path.join(AWS, "imgleak_eval_*", "metrics.json")))[0]))
put("leak.nmodels", str(len(LK)), "imgleak_eval_*")
put("leak.ntest", f"{LK_FIRST['n_val']:,}", "imgleak_eval_*")
put("leak.nleaked", f"{LK_FIRST['n_leaked']}", "imgleak_eval_*")
put("leak.nclean", f"{LK_FIRST['n_clean']:,}", "imgleak_eval_*")
put("leak.pct", f"{100 * LK_FIRST['n_leaked'] / LK_FIRST['n_val']:.1f}", "imgleak_eval_*")

_IM = pd.read_csv(os.path.normpath(os.path.join(AWS, "..", "splits", "ham_image_split_s0.csv")))
_LE = pd.read_csv(os.path.normpath(os.path.join(AWS, "..", "splits", "ham_lesion_split_s0.csv")))
_nimg = _IM.groupby("lesion_id").image_id.count()
_it = _IM[_IM.split == "test"].copy()
_it["leak"] = _it.lesion_id.isin(set(_IM[_IM.split == "train"].lesion_id))
assert int(_it.leak.sum()) == LK_FIRST["n_leaked"], "leaked count differs between split CSV and evaluation"
for c in ("mel", "bcc", "df", "nv"):
    put(f"leak.cls.{c}", f"{int(_it[_it.dx == c].leak.sum()):,} of {int((_it.dx == c).sum()):,}", "image split CSV")
_cl = _it[~_it.leak]
put("leak.clean.nvpct", f"{100 * (_cl.dx == 'nv').mean():.0f}", "image split CSV")
put("leak.clean.singlepct", f"{100 * (_cl.lesion_id.map(_nimg) == 1).mean():.0f}", "image split CSV")
put("leak.lf.singlepct", f"{100 * (_LE[_LE.split == 'test'].lesion_id.map(_nimg) == 1).mean():.0f}", "lesion split CSV")
put("leak.trainles.img", f"{_IM[_IM.split == 'train'].lesion_id.nunique():,}", "image split CSV")
put("leak.trainles.les", f"{_LE[_LE.split == 'train'].lesion_id.nunique():,}", "lesion split CSV")


def _lk(sub, k):
    if k == "mel":
        return np.array([100 * m["subsets"][sub]["per_angle"]["0"]["per_class_recall"][MEL] for m in LK.values()])
    key = {"acc": "acc_0", "bal": "balanced_acc_0", "std": "std_acc_0", "rrd": "rrd_max"}[k]
    return np.array([m["subsets"][sub][key] for m in LK.values()])


def _sgn(v, d):
    return ("+" if v >= 0 else "$-$") + f"{abs(v):.{d}f}"


DEC = {"acc": 2, "bal": 2, "std": 2, "mel": 1, "rrd": 2}
for sub in ("all", "leaked", "clean"):
    for k in DEC:
        v = _lk(sub, k)
        put(f"leak.{sub}.{k}.ms", f"{v.mean():.{DEC[k]}f} $\\pm$ {v.std(ddof=1):.{DEC[k]}f}", "imgleak_eval_*", list(LK), "train.py rotation curve", len(v))
for k in DEC:
    g = _lk("leaked", k) - _lk("clean", k)
    put(f"leak.gap.{k}", f"{abs(g.mean()):.1f}", "imgleak_eval_* (leaked minus clean)", list(LK), n=len(g))
    put(f"leak.gap.{k}.ms", f"{_sgn(g.mean(), 1)} $\\pm$ {g.std(ddof=1):.1f}", "imgleak_eval_* (leaked minus clean)", list(LK), n=len(g))
    put(f"p.leak.gap.{k}", fp(stats.ttest_1samp(g, 0).pvalue), "one-sample t-test over models", list(LK), n=len(g))
    put(f"leak.gap.{k}.min", _sgn(g.min(), 1), "imgleak_eval_*", list(LK), n=len(g))
    if k != "mel":
        key = {"acc": "acc_0", "bal": "balanced_acc_0", "std": "std_acc_0", "rrd": "rrd_max"}[k]
        ci = [m["gap_leaked_minus_clean_ci95"][key] for m in LK.values()]
        put(f"leak.gap.{k}.nexcl", str(sum(c["lo"] > 0 or c["hi"] < 0 for c in ci)), "lesion bootstrap 95% CI", list(LK), n=len(ci))
        put(f"leak.gap.{k}.cilo", f"{min(c['lo'] for c in ci):.1f}", "lesion bootstrap 95% CI (smallest lower bound)", list(LK))
# image-level split against the lesion-grouped split (same model, code and partition sizes; unrotated test images)
for k in ("acc", "bal", "mel"):
    x, y = _lk("all", k), M[("full", "grey")][k]
    put(f"leak.split.{k}", f"{x.mean() - y.mean():.1f}", "image-level all minus full/grey", list(LK) + M[("full", "grey")]["_runs"])
    put(f"leak.split.{k}.r0", f"{x.mean() - y.mean():.0f}", "image-level all minus full/grey")
    put(f"p.leak.split.{k}", fp(stats.ttest_ind(x, y, equal_var=False).pvalue), "Welch image-level vs lesion-grouped", n=f"{len(x)}+{len(y)}")
    if ("spfull", "grey") in M:   # split-to-split variation of the lesion-grouped split, for scale
        put(f"leak.sp.{k}", f"{abs(M[('full', 'grey')][k].mean() - M[('spfull', 'grey')][k].mean()):.1f}", "full split 0 vs split 1")

# Negative control for the leakage audit: on the leak-free test set no image is leaked, so any
# gap between images of multi-image and single-image lesions reflects the lesions themselves.
# The test-set order of the stored predictions is ImageFolder order (class dirs sorted, then
# <image_id>.jpg sorted), reconstructed here from the split CSV.
import pandas as pd  # noqa: E402

SPLIT0 = os.path.normpath(os.path.join(AWS, "..", "splits", "ham_lesion_split_s0.csv"))
_df = pd.read_csv(SPLIT0)
_df["multi"] = _df.lesion_id.map(_df.groupby("lesion_id").image_id.count()) > 1
_t = _df[_df.split == "test"].copy()
_t["ci"] = _t.dx.map({c: i for i, c in enumerate(CLASSES)})
_t = _t.sort_values(["ci", "image_id"]).reset_index(drop=True)
CTL_Y, CTL_MULTI, CTL_LES = _t.ci.values, _t.multi.values, _t.lesion_id.values
CTL_W = (np.bincount(CTL_Y, minlength=7) / len(CTL_Y))
put("ctl.nmulti", f"{int(CTL_MULTI.sum()):,}", "split CSV")
put("ctl.ntest", f"{len(CTL_Y):,}", "split CSV")
put("ctl.pctmulti", f"{100 * CTL_MULTI.mean():.0f}", "split CSV")
put("ctl.mel.multi", f"{int(CTL_MULTI[CTL_Y == MEL].sum())}", "split CSV")
put("ctl.mel.n", f"{int((CTL_Y == MEL).sum())}", "split CSV")


def _sub_metrics(p, y, m):
    rec = np.array([np.mean(p[m & (y == k)] == k) for k in range(7)])
    return 100 * rec.mean(), 100 * float((rec * CTL_W).sum()), 100 * np.mean(p[m] == y[m])


CTL = defaultdict(lambda: defaultdict(list))   # arm -> metric -> per-run gaps (multi minus single)
_same, _ctrl = [], []
_rng = np.random.default_rng(0)
for arm, (_, _pre, sp) in ARMS.items():
    if sp != 0:
        continue
    for r in runs_of(arm):
        if "mean_nearest" not in PRED[r]:
            continue
        assert np.array_equal(LABELS[r], CTL_Y), f"test order mismatch for {r}"
        p0 = PRED[r]["mean_nearest"][0]
        bm, sm, am = _sub_metrics(p0, CTL_Y, CTL_MULTI)
        bs, ss, as_ = _sub_metrics(p0, CTL_Y, ~CTL_MULTI)
        for k, v in (("bal", bm - bs), ("std", sm - ss), ("acc", am - as_), ("balm", bm), ("bals", bs)):
            CTL[arm][k].append(v)
        if arm == "full":   # order check: images of one lesion should agree more than class-matched pairs
            for lid in np.unique(CTL_LES[CTL_MULTI]):
                idx = np.where(CTL_LES == lid)[0]
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        a = idx[i]
                        _same.append(p0[a] == p0[idx[j]])
                        cand = np.where((CTL_Y == CTL_Y[a]) & (CTL_LES != lid))[0]
                        _ctrl.extend(p0[a] == p0[_rng.choice(cand, 20)])
_allg = {k: np.concatenate([np.array(CTL[a][k]) for a in CTL]) for k in ("bal", "std", "acc")}
put("ctl.nruns", str(len(_allg["bal"])), "protocol_preds mean_nearest 0 deg")
put("ctl.nneg.bal", str(int((_allg["bal"] < 0).sum())), "protocol_preds")
put("ctl.nneg.std", str(int((_allg["std"] < 0).sum())), "protocol_preds")
for k in ("bal", "std", "acc"):
    put(f"ctl.all.{k}", f"{-_allg[k].mean():.1f}", "protocol_preds (single minus multi, mean over all split-0 runs)")
    put(f"ctl.all.{k}.lo", f"{-_allg[k].max():.0f}", "protocol_preds")
    put(f"ctl.all.{k}.hi", f"{-_allg[k].min():.0f}", "protocol_preds")
for arm in CTL:
    for k in ("bal", "std", "acc"):
        v = -np.array(CTL[arm][k])
        put(f"ctl.{arm}.{k}", f"{v.mean():.1f}", "protocol_preds (single minus multi)", runs_of(arm), "mean_nearest", len(v))
        put(f"ctl.{arm}.{k}.ms", f"{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}", "protocol_preds", runs_of(arm), "mean_nearest", len(v))
    put(f"ctl.{arm}.balm", f"{np.mean(CTL[arm]['balm']):.1f}", "protocol_preds")
    put(f"ctl.{arm}.bals", f"{np.mean(CTL[arm]['bals']):.1f}", "protocol_preds")
put("ctl.order.same", f"{100 * np.mean(_same):.0f}", "order check, full model")
put("ctl.order.ctrl", f"{100 * np.mean(_ctrl):.0f}", "order check, full model")
# ---------------------------------------------------------------- threshold-free melanoma metrics (unrotated softmax)
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

PROB = defaultdict(dict)   # arm -> metric -> list over seeds
for f in sorted(glob.glob(os.path.join(AWS, "*", "out", "probs_*.npz"))):
    run = os.path.basename(f)[len("probs_"):-4]
    arm = next((a for a, (_, pre, sp) in ARMS.items() if sp == 0 and run in [run_name(pre, s) for s in SEEDS]), None)
    if arm is None:
        continue
    z = np.load(f)
    yv, pr = z["labels"], z["probs"]
    assert np.array_equal(yv, CTL_Y), f"probability order mismatch for {run}"
    if run in PRED and "mean_nearest" in PRED[run]:   # argmax must reproduce the stored 0-degree predictions
        # probabilities are fp32, the protocol study ran under fp16 autocast: a few borderline images flip
        # (median agreement 99.9 %, minimum 98.3 %); a wrong image order would give about 60 %.
        agree0 = float((pr.argmax(1) == PRED[run]["mean_nearest"][0]).mean())
        assert agree0 > 0.98, f"{run}: softmax argmax agrees with stored predictions on only {agree0:.3f}"
    ismel = (yv == MEL).astype(int)
    fpr, tpr, _ = roc_curve(ismel, pr[:, MEL])
    vals = {"auc": roc_auc_score(ismel, pr[:, MEL]), "sens90": 100 * float(tpr[fpr <= 0.10].max()),
            "conf": 100 * float(pr.max(1).mean()), "acc": 100 * float((pr.argmax(1) == yv).mean())}
    for k, v in vals.items():
        PROB[arm].setdefault(k, []).append(v)
for arm, d in PROB.items():
    for k, v in d.items():
        v = np.array(v)
        dec = 3 if k == "auc" else 1
        put(f"prob.{arm}.{k}", f"{v.mean():.{dec}f}", "probs_*/out (unrotated softmax)", n=len(v))
        put(f"prob.{arm}.{k}.ms", f"{v.mean():.{dec}f} $\\pm$ {v.std(ddof=1):.{dec}f}" if len(v) > 1 else f"{v.mean():.{dec}f}",
            "probs_*/out", n=len(v))
    put(f"prob.{arm}.n", str(len(d["auc"])), "probs_*/out")
    put(f"prob.{arm}.underconf", f"{np.mean(d['acc']) - np.mean(d['conf']):.1f}", "derived: accuracy minus mean confidence")
if all(a in PROB for a in ("full", "effnet", "resnet")):
    put("prob.full.auc.r2", f"{np.mean(PROB['full']['auc']):.2f}", "probs_*/out")
    put("prob.cnn.auc.r2", f"{np.mean([np.mean(PROB[a]['auc']) for a in ('effnet', 'resnet')]):.2f}",
        "derived: mean of the EfficientNet-B0 and ResNet-50 arm means")
for other in ("vit", "effnet", "resnet", "nostn", "shared"):
    if "full" in PROB and other in PROB:
        for k in ("auc", "sens90"):
            x, y = np.array(PROB[other][k]), np.array(PROB["full"][k])
            tt = stats.ttest_ind(x, y, equal_var=False)
            d, dec = x.mean() - y.mean(), (3 if k == "auc" else 2)
            for pref, txt in (("p", fp(tt.pvalue)), ("pe", ("<0.001" if tt.pvalue < 0.001 else "=" + fp(tt.pvalue))),
                              ("d", f"{d:+.{dec}f}"), ("ad", f"{abs(d):.{dec}f}")):
                put(f"{pref}.prob.{other}-full.{k}", txt, f"Welch {other} vs full [{k}], unrotated softmax")

# ---------------------------------------------------------------- STN affine analysis
STNA = {}   # run -> per-run summary; later analyses (stn_eval) supersede earlier ones (figures_cost2)
for f in [os.path.join(AWS, "figures_cost2", "out", "stn_affine.json")] + sorted(glob.glob(os.path.join(AWS, "stn_eval*", "out", "stn_affine.json")) + glob.glob(os.path.join(AWS, "mix_eval*", "out", "stn_affine.json"))):
    if os.path.exists(f):
        J = json.load(open(f))
        J = J.get("stn_affine", J)
        for run, v in J["runs"].items():
            pa = v["per_angle"]
            rots = [s["stn_rotation_circmean_deg"] for s in pa.values()]
            STNA[run] = {"rho": v["circular_corr_input_vs_stn_rotation"], "rot_lo": min(rots), "rot_hi": max(rots),
                         "rot_span": max(rots) - min(rots), "scale": float(np.mean([s["stn_scale_mean"] for s in pa.values()])),
                         "src": os.path.relpath(f, AWS)}
if STNA:
    groups = {"fixed": [r for r in STNA if not r.startswith("sharedaug")], "shared": [r for r in STNA if r.startswith("sharedaug")]}
    for g, rs in groups.items():
        if not rs:
            continue
        rho = [STNA[r]["rho"] for r in rs]
        put(f"stn.{g}.n", str(len(rs)), "stn_affine", rs)
        put(f"stn.{g}.rho.lo", f"{min(rho):+.3f}".replace("-", "\\ensuremath{-}"), "stn_affine", rs)
        put(f"stn.{g}.rho.hi", f"{max(rho):+.3f}".replace("-", "\\ensuremath{-}"), "stn_affine", rs)
        put(f"stn.{g}.rho.absmax", f"{max(abs(x) for x in rho):.3f}", "stn_affine", rs)
        put(f"stn.{g}.rot.lo", f"{min(STNA[r]['rot_lo'] for r in rs):+.1f}".replace("-", "\\ensuremath{-}"), "stn_affine", rs)
        put(f"stn.{g}.rot.hi", f"{max(STNA[r]['rot_hi'] for r in rs):+.1f}".replace("-", "\\ensuremath{-}"), "stn_affine", rs)
        put(f"stn.{g}.span.max", f"{max(STNA[r]['rot_span'] for r in rs):.1f}", "stn_affine: largest change of STN rotation across input angles", rs)
        put(f"stn.{g}.scale.lo", f"{min(STNA[r]['scale'] for r in rs):.2f}", "stn_affine", rs)
        put(f"stn.{g}.scale.hi", f"{max(STNA[r]['scale'] for r in rs):.2f}", "stn_affine", rs)

# ---------------------------------------------------------------- corner attention
CORNER = defaultdict(lambda: defaultdict(list))   # arm -> proto -> enrichments
for f in sorted(glob.glob(os.path.join(AWS, "corner_*", "metrics.json"))):
    for run, r in json.load(open(f))["runs"].items():
        arm = next((a for a, (_, pre, sp) in ARMS.items() if sp == 0 and run in [run_name(pre, s) for s in SEEDS]), None)
        if arm is None:
            continue
        for proto, byang in r["results"].items():
            CORNER[arm][proto] += [v["enrichment"] for v in byang.values()]

# ---------------------------------------------------------------- literature audit
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "literature_audit")))
from audit_counts import counts as audit_counts  # noqa: E402
for k, v in audit_counts().items():
    put(f"lit.{k}", str(v), "literature_audit/*.csv via audit_counts.py")

# ---------------------------------------------------------------- cost
C = json.load(open(os.path.join(AWS, "figures_cost2", "metrics.json")))["compute_cost"]["models"]
# efficientnet_pytorch keeps its ImageNet classifier (_fc: 1280*1000 + 1000 parameters) as a module although
# the model only calls extract_features, so it is never executed; the benchmark counted it. Report the
# parameters that take part in the forward pass.
EFF_UNUSED_FC_M = (1280 * 1000 + 1000) / 1e6
for mk in C:
    if mk in ("fusion-stn", "fusion", "effnet"):
        C[mk]["params_M"] -= EFF_UNUSED_FC_M
for mk in C:
    c = C[mk]
    put(f"cost.{mk}.params", f"{c['params_M']:.2f}", "figures_cost2 (minus EfficientNet's unused ImageNet fc where present)")
    put(f"cost.{mk}.params.r1", f"{c['params_M']:.1f}", "figures_cost2 (minus unused fc)")
    put(f"cost.{mk}.gflops", f"{c['gflops_per_image']:.2f}", "figures_cost2")
    put(f"cost.{mk}.lat32", f"{c['latency_ms_b1_fp32']:.2f}", "figures_cost2")
    put(f"cost.{mk}.lat16", f"{c['latency_ms_b1_fp16']:.2f}", "figures_cost2")
    put(f"cost.{mk}.thr", f"{c['throughput_img_s_b32_fp16']:,.0f}", "figures_cost2")
put("cost.ratio", f"{C['vit']['throughput_img_s_b32_fp16'] / C['fusion-stn']['throughput_img_s_b32_fp16']:.1f}", "figures_cost2")
put("cost.paramratio.effnet", f"{C['fusion-stn']['params_M'] / C['effnet']['params_M']:.0f}", "figures_cost2")
put("cost.pctmore.vit", f"{100 * (C['fusion-stn']['params_M'] / C['vit']['params_M'] - 1):.1f}", "figures_cost2")

# ---------------------------------------------------------------- tables


def bold_best(cells, vals, lower_better):
    finite = [v for v in vals if v is not None]
    if not finite:
        return cells
    best = min(finite) if lower_better else max(finite)
    return [f"\\textbf{{{c}}}" if (v is not None and abs(v - best) < 1e-12) else c for c, v in zip(cells, vals)]


def table_rows(arms, cols, proto="grey", bold=True):
    """cols: list of (metric, lower_better). Returns LaTeX rows with per-column best in bold."""
    present = [a for a in arms if (a, proto) in M]
    grid = []
    for a in present:
        grid.append([VAL[f"{a}.{proto}.{k}.ms"] for k, _ in cols])
    for j, (k, low) in enumerate(cols if bold else []):
        col = bold_best([g[j] for g in grid], [round(float(M[(a, proto)][k].mean()), DEC.get(k, 1)) for a in present], low)
        for i in range(len(grid)):
            grid[i][j] = col[i]
    return [f"{ARMS[a][0]} ({VAL[a + '.n']}) & " + " & ".join(g) + " \\\\" for a, g in zip(present, grid)]


def write(name, text):
    with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("% Generated by make_results.py -- do not edit by hand.\n" + text)


IND_COLS = [("acc", False), ("bal", False), ("f1", False), ("mel", False), ("rrd", True), ("worst", False), ("agree", False)]
rows = table_rows(["full", "vit", "effnet", "resnet", "cons", "noaug", "rfill"], IND_COLS)
rows += [r"\midrule"] + table_rows(["nostn", "shared"], IND_COLS, bold=False)
rows += [r"\midrule"] + table_rows(["stnmix", "nostnmix", "rfillmix", "vitmix", "effnetmix", "resnetmix"], IND_COLS, bold=False)
write("tab_indomain.tex", "\n".join([
    r"\begin{tabular}{lrrrrrrr}", r"\toprule",
    r"Arm ($n$) & Acc. & Bal.\ acc. & F1$_w$ & Mel.\ recall & RRD$_{\max}$ & Worst acc. & Agreement \\",
    r" & (\%) & (\%) & (\%) & (\%) & (\%) & (\%) & (\%) \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

CLIN_ARMS = ["full", "vit", "effnet", "resnet", "noaug", "stnmix", "nostnmix", "rfillmix", "vitmix", "effnetmix", "resnetmix"]
clin_rows = []
for a in CLIN_ARMS:
    if not all((a, p) in M for p in ("black", "grey")):
        continue
    cells = [VAL[f"{a}.black.bal.ms"], VAL[f"{a}.black.balmin.ms"], VAL[f"{a}.black.mel.ms"],
             VAL[f"{a}.black.melmin.ms"], VAL[f"{a}.grey.melmin.ms"], VAL[f"{a}.black.m2b.ms"], VAL[f"{a}.grey.m2b.ms"]]
    if a == "stnmix":
        clin_rows.append(r"\midrule")
    clin_rows.append(f"{ARMS[a][0]} ({VAL[a + '.n']}) & " + " & ".join(cells) + " \\\\")
write("tab_clinical.tex", "\n".join([
    r"\begin{tabular}{lrrrrrrr}", r"\toprule",
    r" & \multicolumn{2}{c}{Bal.\ acc.\ (\%), black} & \multicolumn{3}{c}{Mel.\ recall (\%)} & \multicolumn{2}{c}{Malignant$\to$benign (\%)} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
    r"Arm ($n$) & $0^\circ$ & Worst angle & $0^\circ$ & Worst, black & Worst, grey & Black & Grey \\", r"\midrule",
    *clin_rows, r"\bottomrule", r"\end{tabular}", ""]))
for a in CLIN_ARMS:
    for pr in ("black", "grey"):
        if (a, pr) in M:
            put(f"{a}.{pr}.m2b.max", fnum(float(M[(a, pr)]["m2b"].max()), 1), "derived: max over seeds")

PC = ["grey", "black", "bilin", "bicub", "disk", "white", "reflect"]


def proto_rows(arms, bold=True):
    present = [a for a in arms if all((a, p) in M for p in PC[:5])]
    grid = [[VAL.get(f"{a}.{p}.rrd.ms", "--") for p in PC] for a in present]
    for j, p in enumerate(PC if bold else []):
        col = bold_best([g[j] for g in grid],
                        [round(float(M[(a, p)]["rrd"].mean()), 2) if (a, p) in M else None for a in present], True)
        for i in range(len(grid)):
            grid[i][j] = col[i]
    return [f"{ARMS[a][0]} ({VAL[a + '.n']}) & " + " & ".join(g) + " \\\\" for a, g in zip(present, grid)]


write("tab_protocols.tex", "\n".join([
    r"\begin{tabular}{lrrrrrrr}", r"\toprule",
    r" & & & & & & \multicolumn{2}{c}{Held-out fills} \\", r"\cmidrule(lr){7-8}",
    r"Arm ($n$) & Grey, & Black, & Black, & Black, & Disk, & White, & Reflect, \\",
    r" & nearest & nearest & bilinear & bicubic & bilinear & nearest & nearest \\", r"\midrule",
    *proto_rows(["full", "vit", "effnet", "resnet", "cons", "noaug", "rfill"]), r"\midrule",
    *proto_rows(["nostn", "shared"], bold=False), r"\midrule",
    *proto_rows(["stnmix", "nostnmix", "rfillmix", "vitmix", "effnetmix", "resnetmix"], bold=False), r"\bottomrule", r"\end{tabular}", ""]))

cons_rows = []
for arm in ("full", "cons"):
    if (arm, "tta") not in M:
        continue
    cells = []
    for proto, lab in (("black", "Single pass"), ("tta", "TTA$\\times$6")):
        cells.append((lab, [VAL[f"{arm}.{proto}.{k}.ms"] for k in ("acc", "rrd", "worst", "agree")],
                      [float(M[(arm, proto)][k].mean()) for k in ("acc", "rrd", "worst", "agree")]))
    cons_rows.append((arm, cells))
flat = [c for _, cs in cons_rows for c in cs]
for j, low in enumerate((False, True, False, False)):
    col = bold_best([c[1][j] for c in flat], [round(c[2][j], 2) for c in flat], low)
    for i, c in enumerate(flat):
        c[1][j] = col[i]
lines = []
for arm, cs in cons_rows:
    lines.append(f"\\multirow{{2}}{{*}}{{{ARMS[arm][0]} ({len(M[(arm, 'tta')]['_runs'])})}} & {cs[0][0]} & " + " & ".join(cs[0][1]) + " \\\\")
    lines.append(f" & {cs[1][0]} & " + " & ".join(cs[1][1]) + " \\\\")
    lines.append(r"\midrule")
write("tab_consistency.tex", "\n".join([
    r"\begin{tabular}{llrrrr}", r"\toprule",
    r"Arm ($n$) & Inference & Acc.\ at $0^\circ$ (\%) & RRD$_{\max}$ (\%) & Worst acc.\ (\%) & Agreement (\%) \\",
    r"\midrule", *lines[:-1], r"\bottomrule", r"\end{tabular}", ""]))

crow = []
for arm in ("full", "stnmix", "nostnmix", "rfillmix"):
    if (arm, "grey") not in M:
        continue
    first = True
    for pn, lab in (("grey", "Grey"), ("black", "Black")):
        en = CORNER[arm].get(PROTOS[pn], [])
        ecell = f"{np.mean(en):.2f} & {min(en):.2f}--{max(en):.2f}" if en else "-- & --"
        shares = " & ".join(VAL[f"{arm}.{pn}.share_{c}"] for c in ("nv", "df", "vasc"))
        head = f"\\multirow{{2}}{{*}}{{{ARMS[arm][0]} ({VAL[arm + '.n']})}}" if first else ""
        crow.append(f"{head} & {lab} & {shares} & {ecell} \\\\")
        first = False
    crow.append(r"\midrule")
    if CORNER[arm]:
        for pn in ("grey", "black"):
            en = CORNER[arm].get(PROTOS[pn], [])
            if en:
                put(f"corner.{arm}.{pn}", f"{np.mean(en):.2f}", "corner_*/metrics.json", n=len(en))
y0 = LABELS["full_s2"]
prev = np.bincount(y0, minlength=7) / len(y0) * 100
crow.append(f"Test set prevalence & & {prev[5]:.1f} & {prev[3]:.1f} & {prev[6]:.1f} & & \\\\")
write("tab_corner.tex", "\n".join([
    r"\begin{tabular}{llrrrrr}", r"\toprule",
    r" & & \multicolumn{3}{c}{Predictions (\%)} & \multicolumn{2}{c}{Enrichment} \\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}", r"Arm ($n$) & Fill & nv & df & vasc & Mean & Range \\", r"\midrule",
    *crow, r"\bottomrule", r"\end{tabular}", ""]))

if ("spfull", "grey") in M and ("spvit", "grey") in M:
    sp_rows = []
    for split, (fa, va) in ((1, ("full", "vit")), (2, ("spfull", "spvit"))):
        for a in (fa, va):
            ks = ("acc", "bal", "mel", "rrd", "agree")
            sp_rows.append(f"{split} & {ARMS[a][0]} ({VAL[a + '.n']}) & " + " & ".join(VAL[f"{a}.grey.{k}.ms"] for k in ks)
                           + (f" & {VAL[a + '.black.rrd.ms']}" if (a, 'black') in M else " & --") + " \\\\")
        sp_rows.append(r"\midrule")
    write("tab_split2.tex", "\n".join([
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r"Split & Arm ($n$) & Acc. & Bal.\ acc. & Mel.\ recall & RRD$_{\max}$ & Agreement & RRD$_{\max}$ \\",
        r" & & (\%) & (\%) & (\%) & grey (\%) & (\%) & black (\%) \\", r"\midrule", *sp_rows[:-1],
        r"\bottomrule", r"\end{tabular}", ""]))

stat_lines = []
for t in order:
    T = TESTS[t]
    stat_lines.append(f"\\texttt{{{t.replace('_', '-')}}} & {T['kind'].split(' [')[0].split(' ')[0]} & {T['n']} & "
                      f"${T['diff']:+.2f}$ & ${fp(T['p'])}$ & ${fp(T['p_holm'])}$ \\\\")
write("tab_stats.tex", "\n".join([
    r"\begin{tabular}{lllrrr}", r"\toprule", r"Comparison & Test & $n$ & Difference & $p$ & Holm $p$ \\", r"\midrule",
    *stat_lines, r"\bottomrule", r"\end{tabular}", ""]))

# released-code audit table (Supplementary)
with open(os.path.join(HERE, "..", "literature_audit", "code_audit.csv"), encoding="utf-8") as fh:
    CODE = list(csv.DictReader(fh))
CORN = {"black": "black", "norm_mean": "normalisation mean", "replicate": "edge replicate", "cropped": "none (cropped)",
        "unclear": "unclear"}
STAGE = {"pixel": "pixels", "normalised": "normalised tensor", "none": "--", "unclear": "unclear"}
TRN = {"none": "no rotation", "black": "black", "unclear": "unclear"}
REL = {"matched": "same", "mismatch": "different", "no_train_rotation": "unseen", "no_corners": "--", "unclear": "unclear"}


def tex_esc(s):
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


code_lines = []
for frame, title in (("published", "Published studies"), ("github", "Unpublished repositories (GitHub code search)")):
    code_lines += [rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\"]
    for r in (x for x in CODE if x["frame"] == frame):
        code_lines.append(" & ".join(tex_esc(v) for v in (
            r["short"] + ("" if frame == "github" else f", {r['venue_year']}"), r["data"],
            STAGE[r["test_stage"]], CORN[r["test_corners"]] + (f", {r['test_kernel']}" if r["test_kernel"] not in ("", "unclear") else ""),
            TRN[r["train_rot"]], REL[r["relation"]])) + r" \\")
    code_lines.append(r"\midrule")
write("tab_codeaudit.tex", "\n".join([
    r"\begin{tabular}{p{3.9cm}p{3.1cm}p{1.9cm}p{2.6cm}p{1.4cm}p{1.2cm}}", r"\toprule",
    r"Study & Data & Test rotation on & Test corners, kernel & Training corners & Relation \\", r"\midrule",
    *code_lines[:-1], r"\bottomrule", r"\end{tabular}", ""]))

# ---------------------------------------------------------------- third-party public checkpoints
# Within-model protocol comparison only (these models were very probably trained on images of this test set).
# Pre-specified comparison: grey (normalised-tensor) vs black nearest corners, lesion-clustered paired bootstrap,
# Holm across the models.
from bootstrap_third_party import lesion_draws, paired_rrd_diff  # noqa: E402

EXT = [("ext_effb0", "EfficientNet-B0", "320, ImageNet"), ("ext_vitb", "ViT-B/16", "224, 0.5"),
       ("ext_vitl", "ViT-L/16", "224, 0.5"), ("ext_convnextv2l", "ConvNeXt-V2-L", "224, ImageNet")]
EXT = [e for e in EXT if e[0] in PRED]
if EXT:
    ext_labels, ext_draws, ext_nles = lesion_draws(SPLIT0, 5000, seed=0)
    put("tp.n", str(len(EXT)), "ext_eval", [e[0] for e in EXT])
    put("tp.nboot", "5000", "bootstrap_third_party.py")
    put("tp.nlesions", str(ext_nles), "ham_lesion_split_s0.csv")
    ext_tests, ext_rows = {}, []
    for run, lab, _ in EXT:
        assert np.array_equal(LABELS[run], ext_labels), f"image order mismatch for {run}"
        y, ang = LABELS[run], [float(a) for a in ANGLES[run]]
        r = run.replace("ext_", "")
        cells = []
        for pk in PC:
            s = summarise(PRED[run][PROTOS[pk]], y, ang, MEL)
            put(f"tp.{r}.{pk}.rrd", fnum(s["rrd_max"], 2), "ext_eval", [run], PROTOS[pk], len(y))
            cells.append(fnum(s["rrd_max"], 2))
            put(f"tp.{r}.{pk}.acc0", fnum(s["acc_0"], 1), "ext_eval", [run], PROTOS[pk], len(y))
            if pk == "grey":
                put(f"tp.{r}.acc0", fnum(s["acc_0"], 1), "ext_eval", [run], PROTOS[pk], len(y))
        b = paired_rrd_diff(PRED[run][PROTOS["grey"]], PRED[run][PROTOS["black"]], y, ext_draws)
        ext_tests[r] = b
        put(f"d.tp.{r}.grey-black", f"{b['diff']:+.2f}", "lesion bootstrap", [run], n=len(y))
        put(f"ad.tp.{r}.grey-black", f"{abs(b['diff']):.2f}", "lesion bootstrap", [run], n=len(y))
        put(f"ci.tp.{r}.grey-black", f"{b['ci95'][0]:.2f} to {b['ci95'][1]:.2f}", "lesion bootstrap", [run])
        put(f"p.tp.{r}.grey-black", fp(b["p"]), "lesion bootstrap", [run], n=len(y))
        ext_rows.append((r, lab, cells))
    # Holm across the models (one pre-specified comparison per model)
    order_e = sorted(ext_tests, key=lambda k: ext_tests[k]["p"])
    run_max = 0.0
    for i, k in enumerate(order_e):
        run_max = max(run_max, min(1.0, (len(order_e) - i) * ext_tests[k]["p"]))
        put(f"ph.tp.{k}.grey-black", fp(run_max), "lesion bootstrap (Holm over models)")
    nsig = sum(1 for k in ext_tests if ext_tests[k]["diff"] > 0 and ext_tests[k]["ci95"][0] > 0)
    put("tp.nsig", str(nsig), "derived: models whose grey-black CI excludes 0 (grey higher)")
    def sgn(v):
        return f"{v:+.2f}".replace("-", r"\ensuremath{-}")

    lines_e = []
    for (r, lab, cells), (_, _, prep_) in zip(ext_rows, EXT):
        b = ext_tests[r]
        lines_e.append(f"{lab} & {prep_} & {VAL[f'tp.{r}.acc0']} & " + " & ".join(cells)
                       + f" & {sgn(b['diff'])} [{sgn(b['ci95'][0])}, {sgn(b['ci95'][1])}] \\\\")
    write("tab_thirdparty.tex", "\n".join([
        r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
        r" & & & \multicolumn{7}{c}{RRD$_{\max}$ (\%)} & Grey $-$ black \\", r"\cmidrule(lr){4-10}",
        r"Model & Input, norm. & Acc.\ 0\textdegree & Grey, & Black, & Black, & Black, & Disk, & White, & Reflect, & (95\% CI) \\",
        r" & & (\%) & nearest & nearest & bilinear & bicubic & bilinear & nearest & nearest & \\", r"\midrule",
        *lines_e,
        r"\bottomrule", r"\end{tabular}", ""]))

# ---------------------------------------------------------------- macros + provenance
# p-values with their relation, for "$p\R{pe.x}$" -> "p = 0.027" or "p < 0.001"
for k in list(VAL):
    if k.startswith(("p.", "ph.")):
        rel = VAL[k] if VAL[k].startswith("<") else "=" + VAL[k]
        VAL["pe." + k[2:] if k.startswith("p.") else "phe." + k[3:]] = rel
# typographic minus for negative numbers (valid in text and math mode)
for k, v in VAL.items():
    if v.startswith("-") and not v.startswith("--"):
        VAL[k] = r"\ensuremath{-}" + v[1:]

lines = [r"\makeatletter",
         r"\newcommand{\R}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else"
         r"\textcolor{red}{\textbf{??#1??}}\PackageWarning{results}{Undefined result #1}\fi}"]
for k, v in sorted(VAL.items()):
    lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}")
lines.append(r"\makeatother")
write("results_macros.tex", "\n".join(lines) + "\n")
with open(os.path.join(HERE, "provenance.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["key", "value", "source", "runs", "protocol", "n"])
    w.writeheader()
    w.writerows(PROV)
print(f"{len(VAL)} values, {len(TESTS)} tests ({len(order)} in the Holm family); arms with data: "
      + ", ".join(f"{a}={len(runs_of(a))}" for a in ARMS if runs_of(a)))
