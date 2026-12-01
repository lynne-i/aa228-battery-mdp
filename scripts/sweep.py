"""
sweep.py
Reliability-versus-wear trade-off: sweep the shortfall weight lam_short for value iteration, the
gain of the proportional baseline and the width of the band baseline, and evaluate every policy on
the held-out test trace.

Outputs (in --out):
  sweep_lambda.csv     one row per policy setting
  fig_tradeoff.pdf/png shortfall vs. extra throughput (wear above no management)

Usage
  python scripts/sweep.py --test_start 2026-07-25
  python scripts/sweep.py --plot_only              # redraw the figure from sweep_lambda.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") #draws figures straight to files instead of openeing. 
import matplotlib.pyplot as plt

import frequency_mdp as fm #pull in the frequencey mpd

LAM_SHORT = [0.3, 1, 3, 10, 30, 100, 300, 1000]   # lam_deg = 1 and lam_energy = 0.5 stay fixed
GAINS = [0.1, 0.25, 0.5, 1, 2, 5]                 # proportional controller, target 50% SoC
BAND_LO = [0.1, 0.2, 0.3, 0.4]                    # band controller, band [lo, 1 - lo]


def run_sweep(args):
    df, _ = fm.load_processed(args.data, args.nominal) # load and split the data 
    split = int(np.searchsorted(df.index, pd.Timestamp(args.test_start, tz=df.index.tz)))  #find row wheretest start begins
    dev_tr, dev_te = df["dev"].to_numpy()[:split], df["dev"].to_numpy()[split:] # plot into train and test sets
    T, _, rep = fm.estimate_transitions(dev_tr)    # independent of lambda: estimate once
    #the above line estimates the transition probabilities from the training data. . this just runs once 
    rows = [dict(policy="No management", param=np.nan, #baseline with no management. 
                 **fm.metrics(fm.simulate(dev_te, lambda e, f: 0.0), dev_te))] 
    for g in GAINS:
        sim = fm.simulate(dev_te, fm.make_proportional_policy(0.5, gain=g)) #controller for proportional gains
        rows.append(dict(policy="Proportional", param=g, **fm.metrics(sim, dev_te)))
    for lo_frac in BAND_LO:
        sim = fm.simulate(dev_te, fm.make_band_policy(lo_frac, 1 - lo_frac))
        rows.append(dict(policy="Band", param=lo_frac, **fm.metrics(sim, dev_te)))
    for ls in LAM_SHORT: #now value iteration!
        lam = dict(fm.REWARD, lam_short=ls)
        R, lo, w_hi = fm.build_model(rep, lam) #precomputes for each SOC combimation, action and next frequency bin, immediate reward, where SOC lands 
        _, _, policy, iters = fm.value_iteration(T, R, lo, w_hi, args.gamma) #solves mdp
        sim = fm.simulate(dev_te, fm.make_table_policy(policy)) #keeps po;icy table and iteration count
        rows.append(dict(policy="Value iteration", param=ls, **fm.metrics(sim, dev_te, lam)))
        print(f"lam_short = {ls:g}: VI converged in {iters:,} iterations")

    table = pd.DataFrame(rows)
    table["extra_throughput_MWh"] = (table["throughput_MWh"]
                                     - table.loc[table.policy == "No management", "throughput_MWh"].iloc[0])
    # total_reward uses each row's own lambda, so it is not comparable across rows
    table.to_csv(os.path.join(args.out, "sweep_lambda.csv"), index=False)
    return table

#for each value itteration row, find porprotional rows that it beats on shortfall and throughput. 
def report_dominance(table):
    """For each VI setting, list the rule-based settings it beats on both shortfall and throughput."""
    vi = table[table.policy == "Value iteration"]
    print("\nValue iteration vs. rules (dominates = no more shortfall AND less throughput):")
    for _, v in vi.iterrows():
        beaten = []
        for name, fmt in (("Proportional", lambda p: f"{p:g}"),
                          ("Band", lambda p: f"{100 * p:.0f}-{100 * (1 - p):.0f}%")):
            rule = table[table.policy == name]
            rule = rule[(v.shortfall_MWh <= rule.shortfall_MWh) & (v.throughput_MWh < rule.throughput_MWh)]
            beaten.append(f"{name.lower()} " + (", ".join(fmt(p) for p in rule.param) or "none"))
        print(f"  lam_short = {v.param:>6g}: shortfall {v.shortfall_MWh:8.4f} MWh, "
              f"throughput {v.throughput_MWh:7.1f} MWh; dominates {'; '.join(beaten)}")

#plots figure 
def plot_tradeoff(table, out):
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.spines.top": False,
                         "axes.spines.right": False})
    floor = 1e-2   # zero shortfall is drawn at this floor (tick labelled "0") so it fits on the log axis
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    styles = {"Value iteration": dict(color="tab:blue", marker="o", label="value iteration ($\\lambda_s$)",
                                      labels={1: "$\\lambda_s \\leq 1$", 3: "3", 1000: "1000"}),
              "Proportional": dict(color="tab:orange", marker="s", label="proportional (gain)",
                                   labels={g: f"{g:g}" for g in GAINS}),
              "Band": dict(color="tab:green", marker="D", label="band (SoC range, %)",
                           labels={0.1: "10-90", 0.4: "40-60"})}
    for name, st in styles.items():
        sub = table[table.policy == name]
        labels = st.pop("labels")
        ax.plot(sub.extra_throughput_MWh, sub.shortfall_MWh.clip(lower=floor), ms=6, lw=1.5, **st)
        for _, r in sub[sub.param.isin(labels)].iterrows():
            ax.annotate(labels[r.param], (r.extra_throughput_MWh, max(r.shortfall_MWh, floor)),
                        textcoords="offset points", xytext=(6, 4), fontsize=11, color=st["color"])
    nm = table[table.policy == "No management"].iloc[0]
    ax.plot(nm.extra_throughput_MWh, nm.shortfall_MWh, "k^", ms=7, label="no management")
    ax.set_yscale("log")
    ax.set_yticks([floor, 1e-1, 1, 10], ["0", "$10^{-1}$", "$10^{0}$", "$10^{1}$"])
    ax.set_xlabel("Extra throughput over no management (MWh)")
    ax.set_ylabel("Shortfall (MWh)")
    ax.legend(frameon=False, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_tradeoff.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--nominal", type=float, default=50.0)
    ap.add_argument("--test_start", default="2026-07-25")
    ap.add_argument("--gamma", type=float, default=0.9999)
    ap.add_argument("--plot_only", action="store_true", help="redraw the figure from the saved CSV")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.plot_only:
        table = pd.read_csv(os.path.join(args.out, "sweep_lambda.csv"))
    else:
        table = run_sweep(args)
    report_dominance(table)
    plot_tradeoff(table, args.out)
    print(f"\nSaved sweep_lambda.csv and fig_tradeoff.pdf/png to {args.out}/")


if __name__ == "__main__":
    main()
