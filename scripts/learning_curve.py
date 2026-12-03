"""
Learning curve: how much training data does value iteration need?

The test window is fixed (the nominal one, 25 Jul - 31 Oct 2026). VI is trained on only the most recent N months
before it, from 0 days (no data: the Dirichlet prior alone, i.e. uniform transitions) to all of it, so the amount of data is the only thing that changes. (In the walk-forward
evaluation, training length and calendar period change together.) Rules do not use training data, so they are the
same in every row; VI is compared with the cheapest rule on the test window.

Run from the repo root:
  python scripts/learning_curve.py           # results/learning_curve.csv and fig_learning_curve.pdf/png
  python scripts/learning_curve.py --plot_only
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import frequency_mdp as fm
from walk_forward import run_month

TEST_START = "2026-07-25"
TRAIN_DAYS = [0, 1, 7, 30, 61, 91, 182, 365, 730, None]   # None = all data before the test window
# 0 days = no data: uniform transitions (prior only) and default bin deviations


def run(df, workers):
    t0 = pd.Timestamp(TEST_START, tz=df.index.tz)
    dev_te = df.dev[df.index >= t0].to_numpy()
    tasks = []
    for n in TRAIN_DAYS:
        start = df.index[0] if n is None else max(df.index[0], t0 - pd.Timedelta(days=n))
        dev_tr = df.dev[(df.index >= start) & (df.index < t0)].to_numpy()
        tasks.append(("all" if n is None else f"{n}", dev_tr, dev_te, 0))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for month_rows in ex.map(run_month, tasks) for r in month_rows]
    t = pd.DataFrame(rows).rename(columns={"month": "train_window"})
    t["total_cost"] = -t.total_reward
    t["shortfall_pct_energy"] = 100 * t.shortfall_MWh / t.required_MWh
    nm = t[t.policy == "No management"].set_index("train_window").throughput_MWh
    t["extra_throughput_MWh"] = t.throughput_MWh - nm.loc[t.train_window].values
    return t


def summary(t):
    out = []
    for n, g in t.groupby("train_window", sort=False):
        vi = g[g.policy == "Value iteration"].iloc[0]
        rules = g[~g.policy.isin(["Value iteration", "No management"])]
        best = rules.loc[rules.total_cost.idxmin()]
        out.append(dict(train_window=n, train_days=vi.train_days, vi_cost=vi.total_cost,
                        vi_shortfall_pct=vi.shortfall_pct_energy, vi_extra_thr_MWh=vi.extra_throughput_MWh,
                        best_rule=f"{best.policy} {best.param:g}", best_rule_cost=best.total_cost,
                        ratio_best=vi.total_cost / best.total_cost))
    return pd.DataFrame(out)


def plot(s, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    x = np.arange(len(s))
    labels = ["none" if d == 0 else f"{d:.0f}" for d in s.train_days]
    for ax, col, ylabel in [(axes[0], "ratio_best", "VI cost / best rule cost"),
                            (axes[1], "vi_shortfall_pct", "VI shortfall (% of required energy)"),
                            (axes[2], "vi_extra_thr_MWh", "VI extra throughput (MWh)")]:
        ax.plot(x, s[col], "o-", color="tab:blue", ms=6, lw=1.5)
        ax.set_xticks(x, labels, fontsize=10)
        ax.set_xlabel("Training data (days before the test window)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].axhline(1, color="0.4", lw=1, ls="--")
    axes[0].set_ylim(0.6, 1.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_learning_curve.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    path = os.path.join(args.out, "learning_curve.csv")
    if args.plot_only:
        t = pd.read_csv(path, dtype={"train_window": str})
    else:
        t = run(fm.load_processed(args.data, 50.0)[0], args.workers)
        t.to_csv(path, index=False)
    s = summary(t)
    s.to_csv(os.path.join(args.out, "learning_curve_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    plot(s, args.out)
    print(f"Saved learning_curve.csv, learning_curve_summary.csv and fig_learning_curve.pdf/png to {args.out}/")


if __name__ == "__main__":
    main()
