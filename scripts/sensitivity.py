"""
sensitivity.py
One-at-a-time sensitivity of the results to uncertain assumptions. For each parameter value, the transition
model is re-estimated (if needed), value iteration is re-solved, and every policy is simulated on the held-out
test trace. Value iteration is compared with the best proportional and the best band setting for that value,
chosen with hindsight on the test trace (this favours the rules).

  lam_deg   degradation cost per MWh of throughput (relative to lam_short = 100, lam_energy = 0.5)
  rte       round-trip efficiency (eta_c = eta_d = sqrt(rte))
  capacity  usable energy capacity [MWh] (commitment stays 1 MW)
  bins      number of frequency-deviation bins in the state
  gamma     discount factor per minute
  alpha     Dirichlet pseudo-count of the transition model

Total cost is comparable only between policies at the same parameter value, not across values.

Outputs (in --out):
  sensitivity.csv                  one row per (parameter, value, policy setting)
  fig_sens_<parameter>.pdf/png     cost, shortfall and throughput vs. the parameter
  fig_sensitivity_physical.pdf/png VI cost / best-rule cost vs. degradation cost, efficiency, capacity
  fig_sensitivity_modeling.pdf/png VI cost / best-rule cost for the modelling choices (bins, gamma, alpha)

Usage
  python scripts/sensitivity.py --test_start 2026-07-25
  python scripts/sensitivity.py --only rte,capacity   # rerun a subset (other rows in the CSV are kept)
  python scripts/sensitivity.py --plot_only           # redraw figures from sensitivity.csv
"""
import argparse
import os
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import frequency_mdp as fm
from sweep import FAIR, BAND2

GAINS = [0.1, 0.25, 0.5, 1, 2, 5]   # proportional controller, target 50% SoC
BAND_LO = [0.1, 0.2, 0.3, 0.4]      # band controller, band [lo, 1 - lo]
GAMMA = 0.9999                      # nominal discount

# interior bin edges [Hz]; 9 bins is the nominal model
EDGES = {1: [], 3: [-0.015, 0.015], 5: [-0.1, -0.015, 0.015, 0.1],
         9: list(fm.DEV_EDGES[1:-1]),
         13: [-0.3, -0.2, -0.15, -0.1, -0.05, -0.015, 0.015, 0.05, 0.1, 0.15, 0.2, 0.3]}

PARAMS = {  # name: (nominal, values, axis label)
    "lam_deg": (1.0, [0.07, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0], "Degradation cost $\\lambda_d$ (1 = £140/MWh)"),
    "rte": (0.9025, [0.65, 0.75, 0.85, 0.9025, 0.96], "Round-trip efficiency $\\eta_c \\eta_d$"),
    "capacity": (1.0, [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0], "Capacity (MWh)"),
    "bins": (9, [1, 3, 5, 9, 13], "Frequency bins"),
    "gamma": (GAMMA, [0.9, 0.99, 0.999, 0.9999, 0.99999], "Discount $\\gamma$ (per minute)"),
    "alpha": (1.0, [0.1, 1.0, 10.0], "Dirichlet pseudo-count $\\alpha$"),
}
PHYSICS = {"rte", "capacity"}       # parameters that change the battery, so the rules are re-simulated


@contextmanager
def setting(param, value):
    """Set one parameter in frequency_mdp, yield (reward weights, gamma), then restore the nominal model."""
    saved = dict(fm.BATTERY), fm.DEV_EDGES, fm.ALPHA
    lam, gamma = dict(fm.REWARD), GAMMA
    if param == "lam_deg":
        lam["lam_deg"] = value
    elif param == "rte":                            # split equally between charging and discharging
        fm.BATTERY.update(eta_c=value ** 0.5, eta_d=value ** 0.5)
    elif param == "capacity":
        fm.BATTERY["E_cap"] = value
    elif param == "bins":
        fm.DEV_EDGES = np.r_[-np.inf, EDGES[value], np.inf]
    elif param == "gamma":
        gamma = value
    elif param == "alpha":
        fm.ALPHA = value
    try:
        yield lam, gamma
    finally:
        fm.BATTERY.clear(); fm.BATTERY.update(saved[0])
        fm.DEV_EDGES, fm.ALPHA = saved[1], saved[2]


def simulate_rules(dev_te):
    sims = [("No management", np.nan, fm.simulate(dev_te, lambda e, f: 0.0))]
    sims += [("Proportional", g, fm.simulate(dev_te, fm.make_proportional_policy(0.5, gain=g))) for g in GAINS]
    sims += [("Band", b, fm.simulate(dev_te, fm.make_band_policy(b, 1 - b))) for b in BAND_LO]
    if FAIR:
        sims += [(BAND2, b, fm.simulate(dev_te, fm.make_band_policy(b, 1 - b, power=0.2))) for b in BAND_LO]
    return sims


def run_one(param, value, dev_tr, dev_te, nominal_rules):
    with setting(param, value) as (lam, gamma):
        T, _, rep = fm.estimate_transitions(dev_tr)
        R, lo, w_hi = fm.build_model(rep, lam)
        max_iter = 5_000_000   # high lam_deg and gamma need more than the default 200k
        _, _, policy, iters = fm.value_iteration(T, R, lo, w_hi, gamma, max_iter=max_iter)
        vi = fm.simulate(dev_te, fm.make_table_policy(policy))
        rules = simulate_rules(dev_te) if param in PHYSICS else nominal_rules
        rows = [dict(policy="Value iteration", param=np.nan, vi_iterations=iters,
                     vi_converged=iters < max_iter, **fm.metrics(vi, dev_te, lam))]
        rows += [dict(policy=n, param=p, **fm.metrics(s, dev_te, lam)) for n, p, s in rules]
    print(f"  {param} = {value:g}: VI {iters:,} iterations{'' if iters < max_iter else ' (NOT CONVERGED)'}")
    return [dict(parameter=param, value=value, **r) for r in rows]


def run(args, params):
    df, _ = fm.load_processed(args.data, args.nominal)
    split = int(np.searchsorted(df.index, pd.Timestamp(args.test_start, tz=df.index.tz)))
    dev_tr, dev_te = df["dev"].to_numpy()[:split], df["dev"].to_numpy()[split:]
    req = np.abs(fm.droop_power(np.nan_to_num(dev_te)))
    req_MWh, req_min = req.sum() * fm.DT_H, int((req > 0).sum())

    nominal_rules = simulate_rules(dev_te)
    nominal_rows = None
    rows = []
    for p in params:
        nom, values, _ = PARAMS[p]
        for v in values:
            if v == nom and nominal_rows is not None:       # the nominal model is shared by all parameters
                rows += [dict(r, parameter=p, value=v) for r in nominal_rows]
                continue
            new = run_one(p, v, dev_tr, dev_te, nominal_rules)
            if v == nom:
                nominal_rows = new
            rows += new

    table = pd.DataFrame(rows)
    table["total_cost"] = -table["total_reward"]
    table["shortfall_pct_energy"] = 100 * table["shortfall_MWh"] / req_MWh    # of response energy required
    table["shortfall_pct_minutes"] = 100 * table["response_minutes_with_shortfall"] / req_min
    nm = table[table.policy == "No management"].set_index(["parameter", "value"])["throughput_MWh"]
    table["extra_throughput_MWh"] = table["throughput_MWh"] - nm.loc[list(zip(table.parameter, table.value))].values
    print(f"Required response on the test trace: {req_MWh:.3f} MWh in {req_min:,} minutes")
    return table


def best_rows(table):
    """Per (parameter, value): the VI row and the cheapest proportional and band settings."""
    out = []
    for (p, v), g in table.groupby(["parameter", "value"], sort=False):
        for name in ("Value iteration", "Proportional", "Band") + ((BAND2,) if FAIR else ()):
            sub = g[g.policy == name]
            out.append(sub.loc[sub.total_cost.idxmin()])
    return pd.DataFrame(out)


def report(table):
    best = best_rows(table)
    print("\nVI vs. the cheapest rule at each setting (cost comparable within a row only)")
    for (p, v), g in best.groupby(["parameter", "value"], sort=False):
        vi = g[g.policy == "Value iteration"].iloc[0]
        rule = g[g.policy != "Value iteration"].sort_values("total_cost").iloc[0]
        print(f"  {p:>8} = {v:<8g} VI cost {vi.total_cost:8.1f}  shortfall {vi.shortfall_pct_energy:6.3f}% "
              f"extra thr {vi.extra_throughput_MWh:5.1f} | best rule {rule.policy} {rule.param:g}: "
              f"cost {rule.total_cost:8.1f} shortfall {rule.shortfall_pct_energy:6.3f}% "
              f"extra thr {rule.extra_throughput_MWh:5.1f} | VI/rule {vi.total_cost / rule.total_cost:.2f}")


STYLE = {"Value iteration": dict(color="tab:blue", marker="o", label="value iteration"),
         "Proportional": dict(color="tab:orange", marker="s", label="best proportional"),
         "Band": dict(color="tab:green", marker="D", label="best band")}
if FAIR:
    STYLE[BAND2] = dict(color="tab:purple", marker="v", label="best band at 0.2 MW")


def plot_param(best, p, out):
    nom, values, xlabel = PARAMS[p]
    sub = best[best.parameter == p]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    cols = [("total_cost", "Total cost"), ("shortfall_pct_energy", "Shortfall (% of required energy)"),
            ("extra_throughput_MWh", "Extra throughput (MWh)")]
    x = np.arange(len(values))
    for ax, (col, ylabel) in zip(axes, cols):
        for name, st in STYLE.items():
            s = sub[sub.policy == name].set_index("value").loc[values]
            ax.plot(x, s[col], ms=6, lw=1.5, **st)
        ax.set_xticks(x, [f"{v:g}" + ("\n(nominal)" if v == nom else "") for v in values])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_sens_{p}.{ext}"), dpi=300)
    plt.close(fig)


PHYSICAL = ["lam_deg", "rte", "capacity"]     # physical and economic assumptions
MODELING = ["bins", "gamma", "alpha"]          # modelling choices


def cost_ratio(best, p):
    """VI cost / cheapest-rule cost for each value of parameter p (< 1: VI cheaper)."""
    rows = []
    for v, g in best[best.parameter == p].groupby("value"):
        vi = g[g.policy == "Value iteration"].total_cost.iloc[0]
        rows.append((v, vi / g[g.policy != "Value iteration"].total_cost.min()))
    return pd.DataFrame(rows, columns=["value", "ratio"])


def plot_physical(best, out):
    """One panel per physical/economic assumption: cost ratio vs. its value, shaded where VI is worse."""
    params = [p for p in PHYSICAL if p in set(best.parameter)]
    top = max(1.1, 0.03 + max(cost_ratio(best, p).ratio.max() for p in params))   # keep every point visible
    fig, axes = plt.subplots(1, len(params), figsize=(4 * len(params), 3.8), sharey=True, layout="constrained")
    for ax, p in zip(np.atleast_1d(axes), params):
        nom, _, xlabel = PARAMS[p]
        r = cost_ratio(best, p)
        ax.axhspan(1, 2, color="0.9", zorder=0)
        ax.axhline(1, color="0.4", lw=1, ls="--")
        ax.plot(r.value, r.ratio, "o-", color="tab:blue", ms=6, lw=1.5)
        n = r[r.value == nom]
        ax.plot(n.value, n.ratio, "o", color="k", ms=7, zorder=3, label="nominal")
        if p == "lam_deg":
            ax.set_xscale("log")
            ax.set_xticks(r.value, ["" if v == 0.1 else f"{v:g}" for v in r.value])   # 0.07 and 0.1 overlap
            ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.6, top)
    axes[1].text(0.03, 0.97, "VI worse than best rule", transform=axes[1].transAxes, va="top", fontsize=10,
                 color="0.35")
    axes[0].set_ylabel("VI cost / best rule cost")
    axes[0].legend(frameon=False, loc="lower right", fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_sensitivity_physical.{ext}"), dpi=300)
    plt.close(fig)


def plot_modeling(best, out):
    """Dot plot of the cost ratio for every modelling-choice setting."""
    labels, ratios, nominal = [], [], []
    for p in MODELING:
        if p not in set(best.parameter):
            continue
        nom, values, xlabel = PARAMS[p]
        r = cost_ratio(best, p).set_index("value").ratio
        for v in values:
            labels.append(f"{xlabel.split(' $')[0].split(' (')[0]} = {v:g}")
            ratios.append(r.loc[v])
            nominal.append(v == nom)
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(labels) + 1), layout="constrained")
    ax.axvline(1, color="0.4", lw=1, ls="--")
    ratios = np.array(ratios)
    off = ratios > 1.1                                   # e.g. 1 bin: off the scale, marked at the edge
    ax.scatter(ratios[~off], y[~off], s=40, color=["k" if n else "tab:blue" for n, o in zip(nominal, off) if not o],
               zorder=3)
    for yi, ri in zip(y[off], ratios[off]):
        ax.plot(1.09, yi, ">", color="tab:red", ms=8, clip_on=False)
        ax.text(1.075, yi, f"{ri:.0f}", ha="right", va="center", fontsize=10, color="tab:red")
    ax.set_yticks(y, labels, fontsize=11)
    ax.set_xlabel("VI cost / best rule cost  (< 1: VI cheaper)")
    ax.set_xlim(0.6, 1.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_sensitivity_modeling.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--nominal", type=float, default=50.0)
    ap.add_argument("--test_start", default="2026-07-25")
    ap.add_argument("--only", default="", help="comma-separated subset of " + ",".join(PARAMS))
    ap.add_argument("--plot_only", action="store_true", help="redraw figures from sensitivity.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "sensitivity.csv")

    if args.plot_only:
        table = pd.read_csv(path)
    else:
        params = args.only.split(",") if args.only else list(PARAMS)
        table = run(args, params)
        if args.only and os.path.exists(path):          # keep rows of parameters not rerun
            old = pd.read_csv(path)
            table = pd.concat([old[~old.parameter.isin(params)], table], ignore_index=True)
        table.to_csv(path, index=False)
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    report(table)
    best = best_rows(table)
    for p in PARAMS:
        if p in set(table.parameter):
            plot_param(best, p, args.out)
    plot_physical(best, args.out)
    plot_modeling(best, args.out)
    print(f"\nSaved sensitivity.csv and figures to {args.out}/")


if __name__ == "__main__":
    main()
