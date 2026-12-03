"""
Stress tests: does value iteration still beat the rules when the test data is rough, or when the model is
trained on a different frequency regime?

  High-event months   test on Jan 2025, Nov 2024 and Oct 2024 (most events below 49.8 Hz), train on all other months
  Regime shift        same test window as nominal, train on 2024 only (high-event regime) or only after the
                      Feb 2025 drop (calm regime)

Nominal model and weights throughout. At each scenario VI is compared with every proportional and band setting.

Run from the repo root:
  python scripts/stress.py              # results/stress.csv and fig_stress.pdf/png
  python scripts/stress.py --plot_only
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import frequency_mdp as fm
from sensitivity import simulate_rules

GAMMA = 0.9999
TEST_START = "2026-07-25"
SCENARIOS = [  # name, group, train periods [(start, end)], test period (start, end); end is exclusive
    ("Nominal", "Nominal", [(None, TEST_START)], (TEST_START, None)),
    ("Jan 2025", "High-event month", [(None, "2025-01-01"), ("2025-02-01", None)], ("2025-01-01", "2025-02-01")),
    ("Nov 2024", "High-event month", [(None, "2024-11-01"), ("2024-12-01", None)], ("2024-11-01", "2024-12-01")),
    ("Oct 2024", "High-event month", [(None, "2024-10-01"), ("2024-11-01", None)], ("2024-10-01", "2024-11-01")),
    ("Train 2024 only", "Regime shift", [("2024-01-01", "2025-01-01")], (TEST_START, None)),
    ("Train after Feb 2025", "Regime shift", [("2025-03-01", TEST_START)], (TEST_START, None)),
]


def window(df, start, end):
    tz = df.index.tz
    lo = df.index[0] if start is None else pd.Timestamp(start, tz=tz)
    hi = df.index[-1] + pd.Timedelta(minutes=1) if end is None else pd.Timestamp(end, tz=tz)
    return df.dev[(df.index >= lo) & (df.index < hi)].to_numpy()


def train_trace(df, periods):
    """Concatenate training periods with a NaN between them so no transition is counted across the gap."""
    parts = []
    for s, e in periods:
        parts += [window(df, s, e), [np.nan]]
    return np.concatenate(parts[:-1])


def run_scenario(df, name, group, train, test):
    dev_tr, dev_te = train_trace(df, train), window(df, *test)
    T, counts, rep = fm.estimate_transitions(dev_tr)
    R, lo, w_hi = fm.build_model(rep)
    _, _, policy, iters = fm.value_iteration(T, R, lo, w_hi, GAMMA, max_iter=5_000_000)
    sims = [("Value iteration", np.nan, fm.simulate(dev_te, fm.make_table_policy(policy)))] + simulate_rules(dev_te)
    req = np.abs(fm.droop_power(np.nan_to_num(dev_te)))
    f_min = df.f_min[(df.index >= pd.Timestamp(test[0], tz=df.index.tz))]
    if test[1] is not None:
        f_min = f_min[f_min.index < pd.Timestamp(test[1], tz=df.index.tz)]
    below = (f_min < 49.8).to_numpy()
    events = int((below & ~np.r_[False, below[:-1]]).sum())
    rows = []
    for policy_name, param, sim in sims:
        rows.append(dict(scenario=name, group=group, policy=policy_name, param=param, vi_iterations=iters,
                         train_days=round(np.isfinite(dev_tr).sum() / 1440, 1), test_days=round(len(dev_te) / 1440, 1),
                         test_events=events, required_MWh=req.sum() * fm.DT_H, **fm.metrics(sim, dev_te)))
    print(f"  {name}: train {rows[0]['train_days']:.0f} days, test {rows[0]['test_days']:.0f} days "
          f"({events} events), VI {iters:,} iterations")
    return rows


def run(df):
    rows = []
    for sc in SCENARIOS:
        rows += run_scenario(df, *sc)
    t = pd.DataFrame(rows)
    t["total_cost"] = -t.total_reward
    t["shortfall_pct_energy"] = 100 * t.shortfall_MWh / t.required_MWh
    nm = t[t.policy == "No management"].set_index("scenario").throughput_MWh
    t["extra_throughput_MWh"] = t.throughput_MWh - nm.loc[t.scenario].values
    t["extra_throughput_per_day"] = t.extra_throughput_MWh / t.test_days
    return t


def summary(t):
    """Per scenario: VI, the cheapest rule (picked with hindsight), and the nominal best rule (proportional 0.5)."""
    out = []
    for name, g in t.groupby("scenario", sort=False):
        vi = g[g.policy == "Value iteration"].iloc[0]
        rules = g[~g.policy.isin(["Value iteration", "No management"])]
        best = rules.loc[rules.total_cost.idxmin()]
        p05 = g[(g.policy == "Proportional") & (g.param == 0.5)].iloc[0]
        out.append(dict(scenario=name, group=vi.group, test_days=vi.test_days, test_events=vi.test_events,
                        vi_cost=vi.total_cost, vi_shortfall_pct=vi.shortfall_pct_energy,
                        vi_extra_thr_per_day=vi.extra_throughput_per_day,
                        best_rule=f"{best.policy} {best.param:g}", best_rule_cost=best.total_cost,
                        best_rule_shortfall_pct=best.shortfall_pct_energy,
                        best_rule_extra_thr_per_day=best.extra_throughput_per_day,
                        ratio_best=vi.total_cost / best.total_cost, ratio_prop05=vi.total_cost / p05.total_cost))
    return pd.DataFrame(out)


def plot(s, out):
    x = np.arange(len(s))
    names = [n.replace(" only", "\nonly").replace(" after", "\nafter") for n in s.scenario]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    a, b, c = axes
    a.axhspan(1, 1.2, color="0.9", zorder=0)
    a.axhline(1, color="0.4", lw=1, ls="--")
    a.bar(x - 0.2, s.ratio_best, 0.4, color="tab:blue", label="vs. best rule (hindsight)")
    a.bar(x + 0.2, s.ratio_prop05, 0.4, color="tab:blue", alpha=0.45, label="vs. proportional 0.5 (nominal best)")
    a.set_ylim(0.6, 1.1)
    a.set_ylabel("VI cost / rule cost")
    a.set_title("(a) Cost ratio (< 1: VI cheaper)", loc="left", fontsize=12)
    a.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, -0.32), ncols=1)
    for ax, (vi, rule), ylabel, title in [
            (b, ("vi_shortfall_pct", "best_rule_shortfall_pct"), "Shortfall (% of required energy)",
             "(b) Shortfall"),
            (c, ("vi_extra_thr_per_day", "best_rule_extra_thr_per_day"), "Extra throughput (MWh/day)",
             "(c) Extra throughput (wear)")]:
        ax.bar(x - 0.2, s[vi], 0.4, color="tab:blue", label="value iteration")
        ax.bar(x + 0.2, s[rule], 0.4, color="tab:gray", label="best rule (hindsight)")
        for xi, (v, r) in enumerate(zip(s[vi], s[rule])):      # mark zero bars so they are not read as missing
            for dx, val in ((-0.2, v), (0.2, r)):
                if val < 1e-9:
                    ax.text(xi + dx, 0, "0", ha="center", va="bottom", fontsize=9, color="0.3")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=12)
    b.legend(frameon=False, fontsize=10)
    for ax in axes:
        ax.set_xticks(x, names, rotation=35, ha="right", fontsize=10)
        for k in (0.5, 3.5):
            ax.axvline(k, color="0.8", lw=1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_stress.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    path = os.path.join(args.out, "stress.csv")
    if args.plot_only:
        t = pd.read_csv(path)
    else:
        df, _ = fm.load_processed(args.data, 50.0)
        t = run(df)
        t.to_csv(path, index=False)
    s = summary(t)
    s.to_csv(os.path.join(args.out, "stress_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    plot(s, args.out)
    print(f"Saved stress.csv, stress_summary.csv and fig_stress.pdf/png to {args.out}/")


if __name__ == "__main__":
    main()
