"""
Paper 3 — aggregate the zero-shot external evaluation into the manuscript's table.

Reads runs/paper3_external/<dataset>/<tag>/<dataset>_external_results.json (as mirrored by
fetch_paper3_results.py --prefix external/paper3/), pairs the lambda=0 baseline against the
lambda=0.05 consistency model by seed, and reports mean +/- std with a two-sided paired t-test --
the same statistical treatment as the in-domain Table I, so the external claim is stated on the
same footing.

Usage:
  .venv311/Scripts/python.exe scripts/aggregate_paper3_external.py
  .venv311/Scripts/python.exe scripts/aggregate_paper3_external.py --latex
"""
import os
import re
import json
import argparse
import statistics as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from scipy import stats as scipy_stats
except ModuleNotFoundError:
    scipy_stats = None

TAG_RE = re.compile(r"cons_l(?P<lam>[\d.]+)_kl_continuous_stnon_s(?P<seed>\d+)$")

METRICS = [
    ("acc_0", "Accuracy (%)", True),
    ("balanced_acc_0", "Balanced acc. (%)", True),
    ("f1_0", "Weighted F1", True),
    ("rrd_24", "RRD_24 (%)", False),
]


def load(root):
    """dataset -> lambda -> seed -> results dict"""
    out = {}
    if not os.path.isdir(root):
        return out
    for dataset in sorted(os.listdir(root)):
        dpath = os.path.join(root, dataset)
        if not os.path.isdir(dpath):
            continue
        for tag in sorted(os.listdir(dpath)):
            m = TAG_RE.match(tag)
            if not m:
                continue
            jf = os.path.join(dpath, tag, f"{dataset}_external_results.json")
            if not os.path.exists(jf):
                continue
            with open(jf) as fh:
                out.setdefault(dataset, {}).setdefault(m.group("lam"), {})[int(m.group("seed"))] = \
                    json.load(fh)
    return out


def main():
    ap = argparse.ArgumentParser(description="Aggregate Paper 3 external evaluation")
    ap.add_argument("--runs-dir", default=os.path.join(PROJECT_ROOT, "runs", "paper3_external"))
    ap.add_argument("--latex", action="store_true", help="Also emit a LaTeX tabular body.")
    args = ap.parse_args()

    data = load(args.runs_dir)
    if not data:
        raise SystemExit(f"No external results under {args.runs_dir}")

    latex_rows = []
    for dataset, by_lam in sorted(data.items()):
        base, cons = by_lam.get("0.0", {}), by_lam.get("0.05", {})
        seeds = sorted(set(base) & set(cons))
        n_any = next(iter((cons or base).values()), {})
        print(f"\n=== {dataset}  (n={n_any.get('n_samples', '?')} images, "
              f"classes={n_any.get('external_classes', '?')}, paired seeds={seeds}) ===")
        if not seeds:
            print("  no paired seeds yet")
            continue
        for key, label, higher_better in METRICS:
            b = [base[s][key] for s in seeds if base[s].get(key) is not None]
            c = [cons[s][key] for s in seeds if cons[s].get(key) is not None]
            if len(b) != len(seeds) or len(c) != len(seeds):
                continue
            bm, cm = st.mean(b), st.mean(c)
            bs = st.stdev(b) if len(b) > 1 else 0.0
            cs = st.stdev(c) if len(c) > 1 else 0.0
            if scipy_stats and len(seeds) > 1:
                p = scipy_stats.ttest_rel(b, c).pvalue
                ptxt = f"{p:.3f}"
            else:
                ptxt = "n/a"
            wins = sum(1 for s in seeds
                       if (cons[s][key] > base[s][key]) == higher_better
                       and cons[s][key] != base[s][key])
            print(f"  {label:22} {bm:8.4f}+-{bs:.4f}  ->  {cm:8.4f}+-{cs:.4f}   "
                  f"p={ptxt}  wins={wins}/{len(seeds)}")
            latex_rows.append((dataset, label, bm, bs, cm, cs, ptxt, wins, len(seeds)))

    if args.latex:
        print("\n% --- LaTeX tabular body ---")
        last = None
        for dataset, label, bm, bs, cm, cs, ptxt, wins, n in latex_rows:
            if dataset != last:
                print(f"\\multicolumn{{5}}{{l}}{{\\emph{{{dataset}}}}}\\\\")
                last = dataset
            fmt = "%.4f" if "F1" in label else "%.2f"
            b_s = (fmt % bm) + r"$\pm$" + (fmt % bs)
            c_s = (fmt % cm) + r"$\pm$" + (fmt % cs)
            print(f"\\quad {label} & ${b_s}$ & $\\mathbf{{{c_s}}}$ & {ptxt} & {wins}/{n}\\\\")


if __name__ == "__main__":
    main()
