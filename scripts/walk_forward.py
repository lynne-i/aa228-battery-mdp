"""
Walk-forward evaluation (expanding window, by month).

For each test month from --first to the last month in the data: estimate the frequency model and solve value
iteration on ALL data before that month, then simulate VI and every rule on that month only. The model never sees
the future, so this is the honest version of "how would it have done if deployed then". It gives a spread of
results instead of one test window and includes the high-event months (Oct 2024 - Jan 2025).

Two rule comparisons per month:
  best rule (hindsight)  cheapest proportional/band setting on that month: strict, favours the rules
  best rule so far       setting with the lowest total cost over the earlier walk-forward months (causal);
                         the first month uses proportional 0.5

Run from the repo root:
  python scripts/walk_forward.py                 # results/walk_forward.csv, walk_forward_summary.csv, figures
  python scripts/walk_forward.py --plot_only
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
from sensitivity import simulate_rules

GAMMA = 0.9999
EVENT_HZ = 49.8


def run_month(args):
    """Train on dev_tr, test on dev_te (one month). Returns one row per policy setting."""
    month, dev_tr, dev_te, events = args
    T, _, rep = fm.estimate_transitions(dev_tr)
    R, lo, w_hi = fm.build_model(rep)
    _, _, policy, iters = fm.value_iteration(T, R, lo, w_hi, GAMMA, max_iter=5_000_000)
    sims = [("Value iteration", np.nan, fm.simulate(dev_te, fm.make_table_policy(policy)))] + simulate_rules(dev_te)
    req = np.abs(fm.droop_power(np.nan_to_num(dev_te))).sum() * fm.DT_H
    rows = [dict(month=month, policy=n, param=p, vi_iterations=iters, train_days=round(len(dev_tr) / 1440, 1),
                 test_days=round(len(dev_te) / 1440, 1), test_events=events, required_MWh=req,
                 **fm.metrics(s, dev_te)) for n, p, s in sims]
    print(f"  {month}: train {len(dev_tr) / 1440:.0f} days, {events} events, VI {iters:,} iterations", flush=True)
    return rows


def run(df, first, workers):
    below = (df.f_min < EVENT_HZ).to_numpy()
    event_start = pd.Series(below & ~np.r_[False, below[:-1]], index=df.index)
    months = pd.date_range(pd.Timestamp(first, tz=df.index.tz), df.index[-1], freq="MS")
    tasks = []
    for m in months:
        end = m + pd.offsets.MonthBegin(1)
        tr, te = df.index < m, (df.index >= m) & (df.index < end)
        tasks.append((m.strftime("%Y-%m"), df.dev.to_numpy()[tr], df.dev.to_numpy()[te], int(event_start[te].sum())))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for month_rows in ex.map(run_month, tasks) for r in month_rows]
    t = pd.DataFrame(rows)
    t["total_cost"] = -t.total_reward
    t["shortfall_pct_energy"] = 100 * t.shortfall_MWh / t.required_MWh
    nm = t[t.policy == "No management"].set_index("month").throughput_MWh
    t["extra_throughput_MWh"] = t.throughput_MWh - nm.loc[t.month].values
    t["extra_throughput_per_day"] = t.extra_throughput_MWh / t.test_days
    return t


def monthly_drift(df):
    """Largest one-day net change in stored energy (MWh) from the response alone, per month: the real SoC stress."""
    p = fm.droop_power(df.dev.to_numpy())
    b = fm.BATTERY
    stored = pd.Series(np.where(p > 0, b["eta_c"] * p, p / b["eta_d"]) * fm.DT_H, index=df.index)
    daily = stored.resample("D").sum().abs()
    return daily.groupby(daily.index.strftime("%Y-%m")).max().rename("max_daily_drift_MWh")


def summary(t):
    rules = t[t.policy.isin(["Proportional", "Band"])].copy()
    rules["setting"] = rules.policy + " " + rules.param.map("{:g}".format)
    cum = {}                                   # running total cost per rule setting over earlier months
    out = []
    for month, g in t.groupby("month", sort=True):
        vi = g[g.policy == "Value iteration"].iloc[0]
        r = rules[rules.month == month].set_index("setting")
        best = r.total_cost.idxmin()
        so_far = min(cum, key=cum.get) if cum else "Proportional 0.5"
        out.append(dict(month=month, test_events=vi.test_events, train_days=vi.train_days,
                        vi_cost=vi.total_cost, vi_shortfall_pct=vi.shortfall_pct_energy,
                        vi_extra_thr_per_day=vi.extra_throughput_per_day,
                        best_rule=best, best_rule_cost=r.total_cost[best],
                        best_rule_shortfall_pct=r.shortfall_pct_energy[best],
                        best_rule_extra_thr_per_day=r.extra_throughput_per_day[best],
                        so_far_rule=so_far, so_far_rule_cost=r.total_cost[so_far],
                        so_far_rule_shortfall_pct=r.shortfall_pct_energy[so_far],
                        ratio_best=vi.total_cost / r.total_cost[best],
                        ratio_so_far=vi.total_cost / r.total_cost[so_far]))
        for s, c in r.total_cost.items():
            cum[s] = cum.get(s, 0.0) + c
    return pd.DataFrame(out)


def plot_timeline(s, out):
    x = pd.to_datetime(s.month)
    w = 20                                                 # bar width in days
    fig, axes = plt.subplots(5, 1, figsize=(11, 11.5), sharex=True, height_ratios=[1.3, 1, 1, 0.8, 0.8],
                             layout="constrained")
    a, b, c, e, d = axes
    a.axhspan(1, 1.3, color="0.9", zorder=0)
    a.axhline(1, color="0.4", lw=1, ls="--")
    a.plot(x, s.ratio_best, "o-", color="tab:blue", ms=5, label="vs. best rule for that month (hindsight)")
    a.plot(x, s.ratio_so_far, "s--", color="tab:purple", ms=4.5, label="vs. best rule so far (causal)")
    a.set_ylabel("VI cost / rule cost")
    a.set_ylim(0.5, 1.2)
    a.legend(frameon=False, fontsize=10, loc="lower right", ncols=2)
    a.set_title("(a) Cost ratio (< 1: VI cheaper; grey: VI worse)", loc="left", fontsize=12)
    for ax, (vi, rule), ylabel, title in [
            (b, ("vi_shortfall_pct", "best_rule_shortfall_pct"), "Shortfall (%)",
             "(b) Shortfall, % of required response energy"),
            (c, ("vi_extra_thr_per_day", "best_rule_extra_thr_per_day"), "MWh/day",
             "(c) Extra throughput (wear)")]:
        ax.bar(x - pd.Timedelta(days=5), s[vi], width=10, color="tab:blue", label="value iteration")
        ax.bar(x + pd.Timedelta(days=5), s[rule], width=10, color="tab:gray", label="best rule (hindsight)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=12)
    b.legend(frameon=False, fontsize=10)
    e.bar(x, s.max_daily_drift_MWh, width=w, color="0.35")
    e.set_ylabel("MWh")
    e.set_title("(d) Largest one-day net change in stored energy from the response alone", loc="left",
                fontsize=12)
    d.bar(x, s.test_events, width=w, color="tab:red")
    d.set_ylabel("Events")
    d.set_title(f"(e) Events below {EVENT_HZ:g} Hz in the test month", loc="left", fontsize=12)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_walk_forward.{ext}"), dpi=300)
    plt.close(fig)


def plot_vs_events(s, out):
    """What makes a month hard for SoC: frequency dips (events) or sustained one-sided drift?"""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, col, xlabel in [(a, "test_events", f"Events below {EVENT_HZ:g} Hz in the test month"),
                            (b, "max_daily_drift_MWh", "Largest one-day net stored-energy change (MWh)")]:
        ax.axhline(1, color="0.4", lw=1, ls="--")
        ax.scatter(s[col], s.ratio_best, s=40, color="tab:blue", zorder=3)
        rho = np.corrcoef(s[col], s.ratio_best)[0, 1]
        ax.set_title(f"({'a' if ax is a else 'b'}) r = {rho:.2f}", loc="left", fontsize=12)
        ax.set_xlabel(xlabel)
    for _, r in s.nlargest(3, "test_events").iterrows():
        a.annotate(pd.Timestamp(r.month).strftime("%b %Y"), (r.test_events, r.ratio_best), xytext=(-8, 0),
                   textcoords="offset points", fontsize=9.5, ha="right", va="center")
    a.set_ylabel("VI cost / best rule cost (hindsight)")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_walk_forward_events.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--first", default="2024-10-01", help="first test month")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    path = os.path.join(args.out, "walk_forward.csv")
    df, _ = fm.load_processed(args.data, 50.0)
    if args.plot_only:
        t = pd.read_csv(path)
    else:
        t = run(df, args.first, args.workers)
        t.to_csv(path, index=False)
    s = summary(t)
    s = s.merge(monthly_drift(df), left_on="month", right_index=True)
    s.to_csv(os.path.join(args.out, "walk_forward_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    for col in ("ratio_best", "ratio_so_far"):
        print(f"{col}: mean {s[col].mean():.3f} +- {s[col].std():.3f} (min {s[col].min():.3f}, max {s[col].max():.3f}); "
              f"VI worse in {(s[col] > 1).sum()} of {len(s)} months")
    print(f"VI cost / best-rule cost, all months pooled: {s.vi_cost.sum() / s.best_rule_cost.sum():.3f}; "
          f"vs best-so-far: {s.vi_cost.sum() / s.so_far_rule_cost.sum():.3f}")
    for col in ("test_events", "max_daily_drift_MWh"):
        print(f"Correlation of ratio_best with {col}: {np.corrcoef(s[col], s.ratio_best)[0, 1]:.2f}")
    plot_timeline(s, args.out)
    plot_vs_events(s, args.out)
    print(f"Saved walk_forward.csv, walk_forward_summary.csv, fig_walk_forward(_events).pdf/png to {args.out}/")


if __name__ == "__main__":
    main()
