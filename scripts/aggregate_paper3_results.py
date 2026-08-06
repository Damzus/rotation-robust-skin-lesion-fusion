"""
Paper 3 — aggregate the consistency-sweep results into the paper's comparison artefacts.

Scans a directory of per-tag run folders (downloaded from the Azure blob paths
checkpoints/paper3/<tag>/), each containing a `*_rotation_results.json` (in-domain 24-angle
sweep) and optionally `*_external_results.json` (ISIC2019-ext / PH2). It:
  * recomputes RRD_cardinal and RRD_24 from the per-angle accuracies (same formula as
    train.py:1070-1086) so every row is computed identically;
  * groups runs by config across seeds -> mean ± std for accuracy and RRD_24;
  * runs significance tests (winner vs lambda=0 baseline): paired t-test across seeds and a
    paired Wilcoxon across the 24 per-angle accuracies;
  * writes a master CSV + a markdown table, and a cost-robustness Pareto plot
    (consistency = 1x inference vs the Paper 2 TTA/ensemble reference points).

Usage:
  python scripts/aggregate_paper3_results.py --runs-dir runs/paper3 --out-dir runs/paper3_summary
"""
import os
import re
import json
import glob
import argparse
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats as scipy_stats
except ModuleNotFoundError:
    scipy_stats = None

CARDINAL = [45, 90, 135, 180, 270]

# Paper 2 reference points (CLAUDE.md verified table) for the cost-robustness Pareto.
PAPER2_REFS = [
    {"name": "P2 single (STN)", "acc": 91.16, "rrd24": None, "cost": 1},
    {"name": "P2 ensemble x2", "acc": 91.36, "rrd24": 1.91, "cost": 2},
    {"name": "P2 ensemble x3 + TTA", "acc": 91.81, "rrd24": None, "cost": 18},
]

TAG_RE = re.compile(r"cons_l(?P<lam>[\d.]+)_(?P<loss>\w+)_(?P<mode>\w+)_stn(?P<stn>on|off)_s(?P<seed>\d+)")


def parse_tag(tag):
    m = TAG_RE.search(tag)
    if not m:
        return None
    d = m.groupdict()
    return {"lam": float(d["lam"]), "loss": d["loss"], "mode": d["mode"],
            "stn": d["stn"], "seed": int(d["seed"])}


def rrd_from_scores(scores):
    """scores: {angle_int: acc}. Returns (rrd_cardinal, rrd_24, worst_angle)."""
    acc0 = scores.get(0)
    if not acc0:
        return None, None, None
    rrd_card = max((acc0 - scores[a]) / acc0 * 100 for a in CARDINAL if a in scores)
    nonzero = [v for k, v in scores.items() if k != 0]
    rrd_24 = max((acc0 - v) / acc0 * 100 for v in nonzero) if nonzero else None
    worst = min(scores, key=scores.get)
    return rrd_card, rrd_24, worst


def load_indomain(path):
    with open(path) as fh:
        data = json.load(fh)
    raw = data.get("rotation_scores", {})
    scores = {int(k): float(v) for k, v in raw.items()}
    rrd_card, rrd_24, worst = rrd_from_scores(scores)
    return {"scores": scores, "acc0": scores.get(0), "rrd_cardinal": rrd_card,
            "rrd_24": rrd_24, "worst_angle": worst}


def collect(runs_dir):
    """Return list of run-records parsed from per-tag folders under runs_dir."""
    records = []
    for jpath in glob.glob(os.path.join(runs_dir, "**", "*rotation_results.json"), recursive=True):
        tag = os.path.basename(os.path.dirname(jpath))
        cfg = parse_tag(tag)
        if cfg is None:
            print(f"  (skip, untaggable) {jpath}")
            continue
        rec = {"tag": tag, **cfg, **load_indomain(jpath)}
        records.append(rec)
    return records


def config_key(rec):
    return (rec["lam"], rec["loss"], rec["mode"], rec["stn"])


def write_tables(records, out_dir):
    rows = sorted(records, key=lambda r: (r["stn"], r["loss"], r["mode"], r["lam"], r["seed"]))
    csv_path = os.path.join(out_dir, "paper3_master.csv")
    with open(csv_path, "w") as fh:
        fh.write("tag,lambda,loss,mode,stn,seed,acc0,rrd_cardinal,rrd_24,worst_angle\n")
        for r in rows:
            fh.write(f"{r['tag']},{r['lam']},{r['loss']},{r['mode']},{r['stn']},{r['seed']},"
                     f"{r['acc0']:.4f},{r['rrd_cardinal']:.4f},{r['rrd_24']:.4f},{r['worst_angle']}\n")

    # Grouped mean ± std across seeds.
    groups = {}
    for r in records:
        groups.setdefault(config_key(r), []).append(r)
    md = ["| lambda | loss | mode | stn | n | acc0 (mean±std) | RRD_24 (mean±std) |",
          "|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        g = groups[key]
        accs = [x["acc0"] for x in g]
        rrds = [x["rrd_24"] for x in g]
        def ms(v):
            return f"{statistics.mean(v):.2f}±{statistics.pstdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(g)} | {ms(accs)} | {ms(rrds)} |")
    md_path = os.path.join(out_dir, "paper3_grouped.md")
    with open(md_path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"  wrote {csv_path}\n  wrote {md_path}")
    return groups


def significance(groups, out_dir, best_lambda):
    """Winner (best lambda, kl, continuous, stn on) vs lambda=0 baseline (same loss/mode/stn)."""
    win_key = (best_lambda, "kl", "continuous", "on")
    base_key = (0.0, "kl", "continuous", "on")
    if win_key not in groups or base_key not in groups:
        print(f"  significance skipped: need {win_key} and {base_key} in results")
        return
    win, base = groups[win_key], groups[base_key]
    lines = [f"Winner {win_key} (n={len(win)}) vs baseline {base_key} (n={len(base)})", ""]

    # (a) Paired across seeds on acc0 and rrd_24, matched by seed.
    by_seed_w = {r["seed"]: r for r in win}
    by_seed_b = {r["seed"]: r for r in base}
    common = sorted(set(by_seed_w) & set(by_seed_b))
    if len(common) >= 2 and scipy_stats is not None:
        wa = [by_seed_w[s]["acc0"] for s in common]
        ba = [by_seed_b[s]["acc0"] for s in common]
        wr = [by_seed_w[s]["rrd_24"] for s in common]
        br = [by_seed_b[s]["rrd_24"] for s in common]
        t_acc = scipy_stats.ttest_rel(wa, ba)
        t_rrd = scipy_stats.ttest_rel(wr, br)
        lines += [f"Paired t-test across seeds {common}:",
                  f"  acc0:  winner {np.mean(wa):.2f} vs base {np.mean(ba):.2f}  p={t_acc.pvalue:.4f}",
                  f"  RRD24: winner {np.mean(wr):.2f} vs base {np.mean(br):.2f}  p={t_rrd.pvalue:.4f}", ""]
    else:
        lines += ["Paired across-seed t-test skipped (need >=2 shared seeds and scipy).", ""]

    # (b) Paired Wilcoxon across the 24 per-angle accuracies (seed-averaged).
    def avg_scores(group):
        angles = sorted(group[0]["scores"].keys())
        return angles, [statistics.mean(r["scores"][a] for r in group) for a in angles]
    if scipy_stats is not None:
        angles, w_curve = avg_scores(win)
        _, b_curve = avg_scores(base)
        try:
            wil = scipy_stats.wilcoxon(w_curve, b_curve)
            lines += [f"Paired Wilcoxon across {len(angles)} angles (seed-avg): "
                      f"p={wil.pvalue:.4f}  (winner higher at "
                      f"{sum(1 for a, b in zip(w_curve, b_curve) if a > b)}/{len(angles)} angles)"]
        except Exception as e:
            lines += [f"Wilcoxon failed: {e}"]
    sig_path = os.path.join(out_dir, "paper3_significance.txt")
    with open(sig_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join("  " + ln for ln in lines))
    print(f"  wrote {sig_path}")


def pareto_plot(groups, out_dir, best_lambda):
    """Cost (x, log) vs accuracy and vs RRD_24 — consistency (1x) against Paper 2 refs."""
    win_key = (best_lambda, "kl", "continuous", "on")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    # Paper 2 reference points.
    for ref in PAPER2_REFS:
        ax1.scatter(ref["cost"], ref["acc"], c="gray", marker="s")
        ax1.annotate(ref["name"], (ref["cost"], ref["acc"]), fontsize=7)
        if ref["rrd24"] is not None:
            ax2.scatter(ref["cost"], ref["rrd24"], c="gray", marker="s")
            ax2.annotate(ref["name"], (ref["cost"], ref["rrd24"]), fontsize=7)
    # Consistency winner (single forward pass => cost 1).
    if win_key in groups:
        g = groups[win_key]
        acc = statistics.mean(x["acc0"] for x in g)
        rrd = statistics.mean(x["rrd_24"] for x in g)
        ax1.scatter(1, acc, c="crimson", marker="*", s=160, label="consistency (ours)")
        ax2.scatter(1, rrd, c="crimson", marker="*", s=160, label="consistency (ours)")
        ax1.annotate("ours", (1, acc), fontsize=8, color="crimson")
        ax2.annotate("ours", (1, rrd), fontsize=8, color="crimson")
    for ax, ylab, title in ((ax1, "Val accuracy @0° (%)", "Accuracy vs inference cost"),
                            (ax2, "RRD_24 (%) — lower better", "Robustness vs inference cost")):
        ax.set_xscale("log")
        ax.set_xlabel("Inference cost (× forward passes)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, which="both", ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    png = os.path.join(out_dir, "paper3_cost_pareto.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"  wrote {png}")


def main():
    ap = argparse.ArgumentParser(description="Aggregate Paper 3 consistency results")
    ap.add_argument("--runs-dir", required=True, help="Dir of per-tag run folders")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--best-lambda", type=float, default=0.1,
                    help="Best lambda (winner config) for significance + Pareto.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    records = collect(args.runs_dir)
    if not records:
        print(f"No tagged rotation_results.json found under {args.runs_dir}")
        return
    print(f"Collected {len(records)} run(s).")
    groups = write_tables(records, args.out_dir)
    significance(groups, args.out_dir, args.best_lambda)
    pareto_plot(groups, args.out_dir, args.best_lambda)


if __name__ == "__main__":
    main()
