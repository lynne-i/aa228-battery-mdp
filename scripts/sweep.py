"""
sweep.py
Reliability-versus-wear trade-off: sweep the shortfall weight lam_short for value iteration, the
gain of the proportional baseline and the width of the band baseline, and evaluate every policy on
the held-out test trace.

Outputs (in --out):
  sweep_lambda.csv     one row per policy setting
  fig_tradeoff.pdf/png shortfall vs. extra throughput (wear above no management)
  with --capacities: sweep_capacity.csv, fig_tradeoff_capacity.pdf/png (one panel per capacity) and
                     fig_tradeoff_by_method.pdf/png (one panel per method, one curve per capacity)

Usage
  python scripts/sweep.py --test_start 2026-07-25
  python scripts/sweep.py --plot_only              # redraw the figure from sweep_lambda.csv
  python scripts/sweep.py --capacities 0.5,1,2     # one panel per battery size -> fig_tradeoff_capacity
  python scripts/sweep.py --capacities 0.5,1,2 --scale_rates   # same, management power scaled with size (0.2C)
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
# FAIR_BASELINE=1 adds band rules that correct at 0.2 MW (VI's maximum management power) next to the 0.1 MW ones
FAIR = os.environ.get("FAIR_BASELINE") == "1"
BAND2 = "Band (0.2 MW)"


def load_split(args):
    df, _ = fm.load_processed(args.data, args.nominal) # load and split the data 
    split = int(np.searchsorted(df.index, pd.Timestamp(args.test_start, tz=df.index.tz)))  #find row wheretest start begins
    return df["dev"].to_numpy()[:split], df["dev"].to_numpy()[split:] # plot into train and test sets


def sweep_table(dev_te, T, rep, gamma, rate=1.0):
    """Every policy setting simulated on the test trace, for the battery currently set in fm.BATTERY.
    `rate` multiplies the rule-based management power (proportional gain, band power), matching fm.ACTIONS_MW."""
    rows = [dict(policy="No management", param=np.nan, #baseline with no management. 
                 **fm.metrics(fm.simulate(dev_te, lambda e, f: 0.0), dev_te))] 
    for g in GAINS:
        sim = fm.simulate(dev_te, fm.make_proportional_policy(0.5, gain=g * rate)) #controller for proportional gains
        rows.append(dict(policy="Proportional", param=g, **fm.metrics(sim, dev_te)))
    for lo_frac in BAND_LO:
        sim = fm.simulate(dev_te, fm.make_band_policy(lo_frac, 1 - lo_frac, power=0.1 * rate))
        rows.append(dict(policy="Band", param=lo_frac, **fm.metrics(sim, dev_te)))
        if FAIR:
            sim = fm.simulate(dev_te, fm.make_band_policy(lo_frac, 1 - lo_frac, power=0.2 * rate))
            rows.append(dict(policy=BAND2, param=lo_frac, **fm.metrics(sim, dev_te)))
    for ls in LAM_SHORT: #now value iteration!
        lam = dict(fm.REWARD, lam_short=ls)
        R, lo, w_hi = fm.build_model(rep, lam) #precomputes for each SOC combimation, action and next frequency bin, immediate reward, where SOC lands 
        _, _, policy, iters = fm.value_iteration(T, R, lo, w_hi, gamma) #solves mdp
        sim = fm.simulate(dev_te, fm.make_table_policy(policy)) #keeps po;icy table and iteration count
        rows.append(dict(policy="Value iteration", param=ls, **fm.metrics(sim, dev_te, lam)))
        print(f"lam_short = {ls:g}: VI converged in {iters:,} iterations")

    table = pd.DataFrame(rows)
    table["extra_throughput_MWh"] = (table["throughput_MWh"]
                                     - table.loc[table.policy == "No management", "throughput_MWh"].iloc[0])
    # total_reward uses each row's own lambda, so it is not comparable across rows
    return table


def run_sweep(args):
    dev_tr, dev_te = load_split(args)
    T, _, rep = fm.estimate_transitions(dev_tr)    # independent of lambda: estimate once
    #the above line estimates the transition probabilities from the training data. . this just runs once 
    table = sweep_table(dev_te, T, rep, args.gamma)
    table.to_csv(os.path.join(args.out, "sweep_lambda.csv"), index=False)
    return table


def run_capacity_sweep(args, capacities):
    """The same sweep for several battery capacities. The response commitment stays 1 MW. Management power
    stays in MW (max 0.2 MW) unless args.scale_rates, which scales it with capacity (max 0.2 MW per MWh = 0.2C)."""
    dev_tr, dev_te = load_split(args)
    T, _, rep = fm.estimate_transitions(dev_tr)    # frequency model does not depend on the battery
    nominal, actions = fm.BATTERY["E_cap"], fm.ACTIONS_MW
    tables = []
    try:
        for cap in capacities:
            print(f"\ncapacity = {cap:g} MWh")
            rate = cap if args.scale_rates else 1.0
            fm.BATTERY["E_cap"], fm.ACTIONS_MW = cap, actions * rate
            tables.append(sweep_table(dev_te, T, rep, args.gamma, rate).assign(capacity_MWh=cap))
    finally:
        fm.BATTERY["E_cap"], fm.ACTIONS_MW = nominal, actions
    table = pd.concat(tables, ignore_index=True)
    path = os.path.join(args.out, f"sweep_capacity{suffix(args)}.csv")
    if os.path.exists(path):                       # keep capacities from earlier runs that were not rerun
        old = pd.read_csv(path)
        table = pd.concat([old[~old.capacity_MWh.isin(capacities)], table], ignore_index=True)
    table = table.sort_values("capacity_MWh", kind="stable").reset_index(drop=True)
    table.to_csv(path, index=False)
    return table


def suffix(args):
    return "_scaled" if args.scale_rates else ""

#for each value itteration row, find porprotional rows that it beats on shortfall and throughput. 
def report_dominance(table):
    """For each VI setting, list the rule-based settings it beats on both shortfall and throughput."""
    vi = table[table.policy == "Value iteration"]
    print("\nValue iteration vs. rules (dominates = no more shortfall AND less throughput):")
    for _, v in vi.iterrows():
        beaten = []
        band_fmt = lambda p: f"{100 * p:.0f}-{100 * (1 - p):.0f}%"
        for name, fmt in (("Proportional", lambda p: f"{p:g}"), ("Band", band_fmt)) + (((BAND2, band_fmt),) if FAIR else ()):
            rule = table[table.policy == name]
            rule = rule[(v.shortfall_MWh <= rule.shortfall_MWh) & (v.throughput_MWh < rule.throughput_MWh)]
            beaten.append(f"{name.lower()} " + (", ".join(fmt(p) for p in rule.param) or "none"))
        print(f"  lam_short = {v.param:>6g}: shortfall {v.shortfall_MWh:8.4f} MWh, "
              f"throughput {v.throughput_MWh:7.1f} MWh; dominates {'; '.join(beaten)}")

#plots figure 
FLOOR = 1e-2   # shortfall below this floor (including zero) is drawn at it, tick labelled "<0.01", to fit the log axis


# end-of-curve labels for the multi-panel figures: (param, text, offset in points, horizontal alignment)
END_LABELS = {"Value iteration": [(1, "$\\lambda_s \\leq 1$", (6, 4), "left"), (3, "3", (-6, -12), "right"),
                                  (1000, "1000", (6, -12), "left")],
              "Proportional": [(GAINS[0], f"{GAINS[0]:g}", (6, 4), "left"), (GAINS[-1], f"{GAINS[-1]:g}", (6, 4), "left")],
              "Band": [(0.1, "10-90", (-6, 6), "right"), (0.4, "40-60", (6, -13), "left")],
              BAND2: [(0.1, "10-90", (-6, 6), "right"), (0.4, "40-60", (6, 4), "left")]}


def draw_tradeoff(ax, table, labels="all", fontsize=11):
    """Shortfall vs. extra throughput for every policy setting in `table`, on one axis.
    labels="all" labels the main settings of each curve; labels="ends" labels only the ends of each curve."""
    styles = {"Value iteration": dict(color="tab:blue", marker="o", label="value iteration ($\\lambda_s$)",
                                      labels={1: "$\\lambda_s \\leq 1$", 3: "3", 1000: "1000"}),
              "Proportional": dict(color="tab:orange", marker="s", label="proportional (gain)",
                                   labels={g: f"{g:g}" for g in GAINS}),
              "Band": dict(color="tab:green", marker="D", label="band (SoC range, %)",
                           labels={0.1: "10-90", 0.4: "40-60"})}
    if FAIR:
        styles[BAND2] = dict(color="tab:purple", marker="v", label="band at 0.2 MW (SoC range, %)",
                             labels={0.1: "10-90", 0.4: "40-60"})
    placed = {}                                    # labelled points per label side, to skip overlapping labels
    for name, st in styles.items():
        offset = (6, -13) if name == "Band" else (6, 4)   # band sits just below proportional: label it below
        sub = table[table.policy == name]
        point_labels = st.pop("labels")
        ax.plot(sub.extra_throughput_MWh, sub.shortfall_MWh.clip(lower=FLOOR), ms=6, lw=1.5, **st)
        if labels == "ends":
            for param, text, off, ha in END_LABELS[name]:
                r = sub[sub.param == param].iloc[0]
                if name == "Band" and r.shortfall_MWh <= FLOOR and off[1] < 0:   # on the floor: label above
                    off = (off[0], 4)
                ax.annotate(text, (r.extra_throughput_MWh, max(r.shortfall_MWh, FLOOR)), textcoords="offset points",
                            xytext=off, ha=ha, fontsize=fontsize, color=st["color"],
                            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))   # stays readable over lines
            continue
        for _, r in sub[sub.param.isin(point_labels)].iterrows():
            xy = (r.extra_throughput_MWh, max(r.shortfall_MWh, FLOOR))
            side = placed.setdefault(offset, [])
            if crowded(xy, side, table):
                continue
            side.append(xy)
            left = name == "Band" and r.param == min(point_labels)   # left end of the band curve: label on the left
            ax.annotate(point_labels[r.param], xy, textcoords="offset points",
                        xytext=(-offset[0], offset[1]) if left else offset, ha="right" if left else "left",
                        fontsize=fontsize, color=st["color"])
    nm = table[table.policy == "No management"].iloc[0]
    ax.plot(nm.extra_throughput_MWh, nm.shortfall_MWh, "k^", ms=7, label="no management / myopic ($\\gamma = 0$)")
    ax.set_yscale("log")
    ax.set_yticks([FLOOR, 1e-1, 1, 10, 100], ["<0.01", "$10^{-1}$", "$10^{0}$", "$10^{1}$", "$10^{2}$"])
    ax.set_ylim(FLOOR / 2, None)
    ax.set_xlabel("Extra throughput over no management (MWh)")


def crowded(xy, placed, table, dx=0.07, dy=0.12):
    """True if xy is within (dx, dy) of an already-labelled point, in axis fractions (log y)."""
    xr = max(table.extra_throughput_MWh.max(), 1.0)
    yr = np.log10(max(table.shortfall_MWh.max(), 10 * FLOOR) / FLOOR)
    return any(abs(xy[0] - x) / xr < dx and abs(np.log10(xy[1] / y)) / yr < dy for x, y in placed)


def set_style():
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.spines.top": False,
                         "axes.spines.right": False})


def plot_tradeoff(table, out):
    set_style()
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    draw_tradeoff(ax, table)
    ax.set_yticks([FLOOR, 1e-1, 1, 10], ["<0.01", "$10^{-1}$", "$10^{0}$", "$10^{1}$"])
    ax.set_ylabel("Shortfall (MWh)")
    ax.legend(frameon=False, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_tradeoff.{ext}"), dpi=300)
    plt.close(fig)


def plot_tradeoff_capacity(table, out, name, scaled):
    set_style()
    caps = sorted(table.capacity_MWh.unique())
    ncols = len(caps) if len(caps) <= 3 else 2
    nrows = -(-len(caps) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols + 1, 4 * nrows + 0.4), sharey=True,
                             squeeze=False, layout="constrained")
    for ax in axes.flat[len(caps):]:
        ax.set_visible(False)
    for ax, cap in zip(axes.flat, caps):
        draw_tradeoff(ax, table[table.capacity_MWh == cap], labels="ends", fontsize=10)
        mgmt = 0.2 * cap if scaled else 0.2
        ax.set_title(f"{cap:g} MWh: {cap:g} h of full 1 MW response\nmanagement up to {mgmt:g} MW "
                     f"({mgmt / cap:.2g}C)", fontsize=12)
        ax.set_xlabel("")
        ax.tick_params(labelleft=True)
    fig.supxlabel("Extra throughput over no management (MWh)", fontsize=13)
    fig.supylabel("Shortfall (MWh)", fontsize=13)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="outside upper center", ncol=2 if ncols == 2 else 4, fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def plot_tradeoff_by_method(table, out, name):
    """One panel per method; each capacity is one curve (colour = capacity), plus its no-management point."""
    set_style()
    caps = sorted(table.capacity_MWh.unique())
    colors = dict(zip(caps, plt.cm.viridis(np.linspace(0, 0.85, len(caps)))))
    methods = [("Value iteration", "o", "value iteration ($\\lambda_s$)"), ("Proportional", "s", "proportional (gain)"),
               ("Band", "D", "band (SoC range)")] + ([(BAND2, "v", "band at 0.2 MW (SoC range)")] if FAIR else [])
    ends = {"Value iteration": {3: "$\\lambda_s$=3", 1000: "1000"},          # label both ends of each curve
            "Proportional": {GAINS[0]: f"k={GAINS[0]:g}", GAINS[-1]: f"{GAINS[-1]:g}"},
            "Band": {0.1: "10-90%", 0.4: "40-60%"}, BAND2: {0.1: "10-90%", 0.4: "40-60%"}}
    xmax = table.loc[table.policy.isin([m for m, _, _ in methods]), "extra_throughput_MWh"].max()
    fig, axes = plt.subplots(1, len(methods), figsize=(13 * len(methods) / 3, 4.4), sharex=True, sharey=True,
                             layout="constrained")
    label_cap = caps[0]   # label only the smallest battery: its curve sits top-right, with the most free space
    for ax, (method, marker, title) in zip(axes, methods):
        for cap in caps:
            sub = table[table.capacity_MWh == cap]
            m, nm = sub[sub.policy == method], sub[sub.policy == "No management"].iloc[0]
            ax.plot(m.extra_throughput_MWh, m.shortfall_MWh.clip(lower=FLOOR), marker=marker, ms=6, lw=1.5,
                    color=colors[cap], label=f"{cap:g} MWh")
            ax.plot(0, nm.shortfall_MWh, "^", ms=7, color=colors[cap], mec="k", mew=0.6)
            lo_end, hi_end = (m[m.param == p].iloc[0] for p in ends[method])
            lo_xy = (lo_end.extra_throughput_MWh, max(lo_end.shortfall_MWh, FLOOR))
            hi_xy = (hi_end.extra_throughput_MWh, max(hi_end.shortfall_MWh, FLOOR))
            lo_text, hi_text = ends[method].values()
            kw = dict(textcoords="offset points", fontsize=10, color=colors[cap])
            if cap != label_cap:
                continue
            if method == "Value iteration":
                ax.annotate(lo_text, lo_xy, xytext=(8, 0), va="center", **kw)
            else:                                    # low-wear end on the left, high-wear end below right
                ax.annotate(lo_text, lo_xy, xytext=(-8, 6), ha="right", **kw)
            ax.annotate(hi_text, hi_xy, xytext=(6, -12), **kw)
        if method == "Value iteration":              # lambda_s <= 1 never recharges: same point as no management
            top = table[table.policy == "No management"].shortfall_MWh.max()
            ax.annotate("$\\lambda_s \\leq 1$ = no management", (0, top), textcoords="offset points",
                        xytext=(8, 4), fontsize=10, color="0.25")
        ax.set_title(title, fontsize=13)
        ax.set_yscale("log")
        ax.set_yticks([FLOOR, 1e-1, 1, 10, 100], ["<0.01", "$10^{-1}$", "$10^{0}$", "$10^{1}$", "$10^{2}$"])
        ax.set_ylim(FLOOR / 2, None)
        ax.tick_params(labelleft=True, labelbottom=True)
    axes[0].set_xlim(-0.03 * xmax, 1.03 * xmax)                # shared by all panels
    axes[1].set_xlabel("Extra throughput over no management (MWh)")
    axes[0].set_ylabel("Shortfall (MWh)")
    handles = [plt.Line2D([], [], color=colors[c], lw=2.5) for c in caps]
    names = [f"{c:g} MWh" for c in caps]
    handles.append(plt.Line2D([], [], ls="", marker="^", color="0.6", mec="k", mew=0.6, ms=7))
    names.append("no management")
    fig.legend(handles, names, frameon=False, loc="outside upper center", ncol=len(names), fontsize=11,
               title="battery capacity (1 MW commitment)", title_fontsize=12)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--nominal", type=float, default=50.0)
    ap.add_argument("--test_start", default="2026-07-25")
    ap.add_argument("--gamma", type=float, default=0.9999)
    ap.add_argument("--plot_only", action="store_true", help="redraw the figure from the saved CSV")
    ap.add_argument("--capacities", default="", help="e.g. 0.5,1,2: sweep each battery size instead "
                    "(writes sweep_capacity.csv and fig_tradeoff_capacity.pdf/png)")
    ap.add_argument("--scale_rates", action="store_true", help="with --capacities: scale management power "
                    "with capacity (same C-rate for every size); writes *_capacity_scaled outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.capacities:
        if args.plot_only:
            table = pd.read_csv(os.path.join(args.out, f"sweep_capacity{suffix(args)}.csv"))
        else:
            table = run_capacity_sweep(args, [float(c) for c in args.capacities.split(",")])
        for cap, g in table.groupby("capacity_MWh"):
            print(f"\n=== capacity {cap:g} MWh ===")
            report_dominance(g)
        plot_tradeoff_capacity(table, args.out, f"fig_tradeoff_capacity{suffix(args)}", args.scale_rates)
        plot_tradeoff_by_method(table, args.out, f"fig_tradeoff_by_method{suffix(args)}")
        print(f"\nSaved sweep_capacity{suffix(args)}.csv, fig_tradeoff_capacity{suffix(args)}.pdf/png and "
              f"fig_tradeoff_by_method{suffix(args)}.pdf/png to {args.out}/")
        return

    if args.plot_only:
        table = pd.read_csv(os.path.join(args.out, "sweep_lambda.csv"))
    else:
        table = run_sweep(args)
    report_dominance(table)
    plot_tradeoff(table, args.out)
    print(f"\nSaved sweep_lambda.csv and fig_tradeoff.pdf/png to {args.out}/")


if __name__ == "__main__":
    main()
