"""
Supplemental figures that describe the NESO frequency dataset.

  fig_data_deviation_all     time spent at each frequency deviation, all 35 months
                             (a) 0.01 Hz histogram, (b) the 9 model bins; log hours
  fig_data_deviation_split   the same, train vs. test (share of time, since the windows differ in length)
  fig_data_monthly           hours outside the deadband and events below 49.8 Hz, per month
  fig_data_excursions        how long the frequency stays outside the deadband on one side
  fig_data_energy_daily      response energy required per day from the 1 MW commitment
  fig_data_energy_one_day    one day at minute resolution: required power and cumulative energy
  fig_data_time_of_day       frequency and required power by hour of day and minute within the hour

Run from the repo root:  python scripts/fig_data_supplement.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import frequency_mdp as fm

EVENT_HZ = 49.8                       # event = run of minutes with f_min below this (as in preprocess.py)
SPLIT = {"Train": "tab:blue", "Test": "tab:orange"}


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def bin_names():
    """Short labels for the model bins, e.g. '<-0.2', '-0.2 to -0.1', ..., '>0.2'."""
    e = fm.DEV_EDGES
    names = []
    for lo, hi in zip(e[:-1], e[1:]):
        names.append(f"<{hi:g}" if np.isinf(lo) else f">{lo:g}" if np.isinf(hi) else f"{lo:g} to {hi:g}")
    return names


def fine_edges(dev):
    step = 0.01
    lim = np.ceil(np.abs(dev).max() / step) * step
    return np.arange(-lim, lim + step / 2, step)


def mark_model_bins(ax):
    db = fm.DROOP["deadband"]
    ax.axvspan(-db, db, color="0.88", lw=0, zorder=0, label=f"deadband $\\pm${db:g} Hz")
    for x in fm.DEV_EDGES[1:-1]:
        ax.axvline(x, color="0.5", lw=0.7, ls=":", zorder=1)


def plot_deviation_all(dev, out):
    hours = 1 / 60
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.3, 1], layout="constrained")
    mark_model_bins(a)
    a.hist(dev, bins=fine_edges(dev), weights=np.full(len(dev), hours), color="tab:blue", histtype="stepfilled",
           alpha=0.8)
    a.set_yscale("log")
    a.set_xlabel("Frequency deviation $f - 50$ (Hz)")
    a.set_ylabel("Total time (hours)")
    a.set_title("(a) 0.01 Hz bins (dotted lines: model bin edges)", loc="left", fontsize=12)
    a.legend(frameon=False, loc="upper right", fontsize=10)

    h = np.bincount(fm.bin_of(dev), minlength=len(fm.DEV_EDGES) - 1) * hours
    x = np.arange(len(h))
    b.bar(x, h, color="tab:blue", alpha=0.8)
    for xi, hi in zip(x, h):
        b.text(xi, hi * 1.15, f"{100 * hi / h.sum():.2g}%", ha="center", va="bottom", fontsize=9)
    b.set_yscale("log")
    b.set_ylim(top=h.max() * 6)
    b.set_xticks(x, bin_names(), rotation=45, ha="right", fontsize=10)
    b.set_xlabel("Model frequency bin (Hz)")
    b.set_ylabel("Total time (hours)")
    b.set_title("(b) The 9 MDP bins", loc="left", fontsize=12)
    save(fig, out, "fig_data_deviation_all")


def plot_deviation_split(dev_tr, dev_te, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.3, 1], layout="constrained")
    mark_model_bins(a)
    edges = fine_edges(np.r_[dev_tr, dev_te])
    F = len(fm.DEV_EDGES) - 1
    x = np.arange(F)
    for k, (name, d) in enumerate([("Train", dev_tr), ("Test", dev_te)]):
        days = len(d) / 1440
        label = f"{name} ({days:.0f} days)"
        a.hist(d, bins=edges, weights=np.full(len(d), 100 / len(d)), histtype="step", lw=1.6, color=SPLIT[name],
               label=label)
        share = 100 * np.bincount(fm.bin_of(d), minlength=F) / len(d)
        b.bar(x + (k - 0.5) * 0.4, share, width=0.4, color=SPLIT[name], alpha=0.85, label=label)
    a.set_yscale("log")
    a.set_xlabel("Frequency deviation $f - 50$ (Hz)")
    a.set_ylabel("Share of time (%)")
    a.set_title("(a) 0.01 Hz bins", loc="left", fontsize=12)
    a.legend(frameon=False, loc="upper right", fontsize=10)
    b.set_yscale("log")
    b.set_xticks(x, bin_names(), rotation=45, ha="right", fontsize=10)
    b.set_xlabel("Model frequency bin (Hz)")
    b.set_ylabel("Share of time (%)")
    b.set_title("(b) The 9 MDP bins", loc="left", fontsize=12)
    save(fig, out, "fig_data_deviation_split")


def plot_monthly(df, test_start, out):
    db = fm.DROOP["deadband"]
    outside = (df.dev.abs() > db).resample("MS").sum() / 60
    below = (df.f_min < EVENT_HZ).to_numpy()
    starts = pd.Series(below & ~np.r_[False, below[:-1]], index=df.index)
    events = starts.resample("MS").sum()
    months = outside.index.tz_localize(None)
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
    for ax in (a, b):
        ax.axvspan(pd.Timestamp(test_start), months[-1] + pd.offsets.MonthEnd(1), color=SPLIT["Test"], alpha=0.12,
                   lw=0)
    a.bar(months, outside.values, width=25, color="tab:blue", align="edge")
    a.set_ylabel("Hours outside\ndeadband")
    a.set_title(f"(a) Time outside the $\\pm${db:g} Hz deadband (response required)", loc="left", fontsize=12)
    b.bar(months, events.values, width=25, color="tab:red", align="edge")
    b.set_ylabel(f"Events below\n{EVENT_HZ:g} Hz")
    b.set_title(f"(b) Low-frequency events (runs of minutes with minimum below {EVENT_HZ:g} Hz)", loc="left",
                fontsize=12)
    b.text(pd.Timestamp(test_start), b.get_ylim()[1] * 0.92, " test", color=SPLIT["Test"], fontsize=11, va="top")
    save(fig, out, "fig_data_monthly")
    return outside, events


def excursions(dev):
    """Lengths (minutes) of runs outside the deadband on one side; a run ends in the deadband or on a sign flip."""
    side = np.where(dev > fm.DROOP["deadband"], 1, np.where(dev < -fm.DROOP["deadband"], -1, 0))
    change = np.r_[True, side[1:] != side[:-1]]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, len(side)])
    signs = side[starts]
    return lengths[signs < 0], lengths[signs > 0]


def plot_excursions(dev, out):
    under, over = excursions(dev)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    for d, name, color in [(under, "under-frequency (discharge)", "tab:red"),
                           (over, "over-frequency (charge)", "tab:green")]:
        x = np.sort(d)
        ccdf = 1 - np.arange(len(x)) / len(x)
        ax.step(x, ccdf, where="post", color=color, lw=1.6,
                label=f"{name}: median {np.median(d):.0f} min, 99th pct {np.percentile(d, 99):.0f} min")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Excursion length (minutes outside the deadband on one side)")
    ax.set_ylabel("Fraction of excursions this long or longer")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, out, "fig_data_excursions")
    return under, over


def plot_energy_daily(df, test_start, out):
    p = fm.droop_power(df.dev.to_numpy())                  # MW, + = charge
    e = pd.DataFrame({"charge": np.clip(p, 0, None) * fm.DT_H, "discharge": np.clip(-p, 0, None) * fm.DT_H},
                     index=df.index).resample("D").sum()
    e["net"] = e.charge - e.discharge
    days = e.index.tz_localize(None)
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.axvspan(pd.Timestamp(test_start), days[-1], color=SPLIT["Test"], alpha=0.12, lw=0)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(days, e.charge, color="tab:green", lw=0.8, label="charge required (over-frequency)")
    ax.plot(days, -e.discharge, color="tab:red", lw=0.8, label="discharge required (under-frequency)")
    ax.plot(days, e.net, color="k", lw=0.9, label="net (charge $-$ discharge)")
    ax.set_ylabel("Energy per day (MWh)")
    ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    ax.text(pd.Timestamp(test_start), ax.get_ylim()[1] * 0.92, " test", color=SPLIT["Test"], fontsize=11, va="top")
    save(fig, out, "fig_data_energy_daily")
    return e


def plot_energy_one_day(df, e, test_start, day, out):
    """Minute-level zoom on one day: required power, and cumulative energy with and without losses."""
    if day is None:                                       # test day with the largest net imbalance
        test = e[e.index.tz_localize(None) >= pd.Timestamp(test_start)]
        day = test.net.abs().idxmax().tz_localize(None).strftime("%Y-%m-%d")
    d = df.loc[day]
    p = fm.droop_power(d.dev.to_numpy())
    hours = (d.index - d.index[0]).total_seconds() / 3600
    charge = np.cumsum(np.clip(p, 0, None)) * fm.DT_H
    discharge = np.cumsum(np.clip(-p, 0, None)) * fm.DT_H
    b = fm.BATTERY
    stored = b["eta_c"] * charge - discharge / b["eta_d"]  # change in stored energy after losses

    fig, (a, c) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
    a.fill_between(hours, 0, p, where=p > 0, color="tab:green", lw=0, step="post", label="charge (over-frequency)")
    a.fill_between(hours, 0, p, where=p < 0, color="tab:red", lw=0, step="post", label="discharge (under-frequency)")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_ylabel("Required power (MW)")
    a.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    a.set_title(f"(a) Required response, {pd.Timestamp(day):%d %b %Y}", loc="left", fontsize=12, pad=24)

    c.plot(hours, charge, color="tab:green", lw=1.6, label=f"charge required ({charge[-1]:.2f} MWh)")
    c.plot(hours, -discharge, color="tab:red", lw=1.6, label=f"discharge required ({discharge[-1]:.2f} MWh)")
    c.plot(hours, charge - discharge, color="k", lw=1.6, label=f"net ({charge[-1] - discharge[-1]:+.2f} MWh)")
    c.plot(hours, stored, color="k", lw=1.4, ls="--",
           label=f"stored energy change after losses ({stored[-1]:+.2f} MWh)")
    c.axhline(0, color="0.6", lw=0.8)
    c.set_ylabel("Cumulative energy (MWh)")
    c.set_xlabel("Hour of day (UTC)")
    c.set_xticks(range(0, 25, 3))
    c.set_xlim(0, 24)
    c.legend(frameon=False, fontsize=10, loc="upper left")
    c.set_title("(b) Running total since midnight", loc="left", fontsize=12)
    save(fig, out, "fig_data_energy_one_day")
    return day, charge[-1], discharge[-1], stored[-1]


def plot_time_of_day(df, out, thresh=0.05):
    """Does the frequency depend on time of day? Share of time beyond +-thresh and mean required power,
    by hour of day and by minute within the hour (settlement periods are half-hourly)."""
    d = pd.DataFrame({"low": df.dev < -thresh, "high": df.dev > thresh, "p": fm.droop_power(df.dev.to_numpy())},
                     index=df.index)
    by_hour = d.groupby(d.index.hour).mean()
    by_min = d.groupby(d.index.minute).mean()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey="row", layout="constrained")
    for col, (g, xlabel, ticks) in enumerate([(by_hour, "Hour of day (UTC)", range(0, 24, 3)),
                                              (by_min, "Minute within the hour", range(0, 60, 10))]):
        a, b = axes[0, col], axes[1, col]
        a.plot(g.index, 100 * g.low, "o-", ms=3.5, color="tab:red", label=f"below $-${thresh:g} Hz")
        a.plot(g.index, 100 * g.high, "o-", ms=3.5, color="tab:green", label=f"above +{thresh:g} Hz")
        b.axhline(0, color="0.6", lw=0.8)
        b.bar(g.index, g.p, color=np.where(g.p > 0, "tab:green", "tab:red"), width=0.8)
        b.set_xlabel(xlabel)
        a.set_xticks(list(ticks))
        b.set_xticks(list(ticks))
        if col == 1:
            for m in (0, 30):
                for ax in (a, b):
                    ax.axvline(m, color="0.5", lw=0.8, ls=":")
    axes[0, 0].set_ylabel("Share of time (%)")
    axes[1, 0].set_ylabel("Mean required power (MW)\n(+ charge, $-$ discharge)")
    axes[0, 0].legend(frameon=False, fontsize=10)
    axes[0, 0].set_title("(a) By hour of day", loc="left", fontsize=12)
    axes[0, 1].set_title("(b) By minute within the hour (dotted: settlement periods)", loc="left",
                         fontsize=12)
    save(fig, out, "fig_data_time_of_day")
    return by_hour, by_min


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--nominal", type=float, default=50.0)
    ap.add_argument("--test_start", default="2026-07-25")
    ap.add_argument("--day", default=None, help="day for the one-day zoom, e.g. 2026-09-15 "
                                                 "(default: test day with the largest net imbalance)")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.spines.top": False,
                         "axes.spines.right": False})

    df, _ = fm.load_processed(args.data, args.nominal)
    split = int(np.searchsorted(df.index, pd.Timestamp(args.test_start, tz=df.index.tz)))
    dev = df.dev.to_numpy()
    dev = dev[~np.isnan(dev)]
    dev_tr, dev_te = df.dev.to_numpy()[:split], df.dev.to_numpy()[split:]

    plot_deviation_all(dev, args.out)
    plot_deviation_split(dev_tr[~np.isnan(dev_tr)], dev_te[~np.isnan(dev_te)], args.out)
    outside, events = plot_monthly(df, args.test_start, args.out)
    under, over = plot_excursions(dev, args.out)
    e = plot_energy_daily(df, args.test_start, args.out)
    day, ch, dis, st = plot_energy_one_day(df, e, args.test_start, args.day, args.out)
    by_hour, by_min = plot_time_of_day(df, args.out)

    db = fm.DROOP["deadband"]
    print(f"{len(df):,} minutes ({len(df) / 1440:.0f} days); outside deadband {np.mean(np.abs(dev) > db):.1%}")
    print(f"Monthly hours outside deadband: {outside.min():.0f}-{outside.max():.0f}; "
          f"events below {EVENT_HZ:g} Hz: {events.sum()} total, max {events.max()} in "
          f"{events.idxmax():%b %Y}")
    print(f"Excursions: under median {np.median(under):.0f} min (max {under.max()}), "
          f"over median {np.median(over):.0f} min (max {over.max()})")
    print(f"Daily energy required: discharge mean {e.discharge.mean():.2f} MWh, charge mean {e.charge.mean():.2f} "
          f"MWh, net mean {e.net.mean():+.2f} MWh (range {e.net.min():+.2f} to {e.net.max():+.2f})")
    print(f"One-day zoom {day}: charge {ch:.2f} MWh, discharge {dis:.2f} MWh, stored change {st:+.2f} MWh")
    for name, g in [("hour", by_hour), ("minute", by_min)]:
        print(f"By {name}: below -0.05 Hz {100 * g.low.min():.1f}-{100 * g.low.max():.1f}% "
              f"(max at {g.low.idxmax()}), above +0.05 Hz {100 * g.high.min():.1f}-{100 * g.high.max():.1f}% "
              f"(max at {g.high.idxmax()}); mean power {g.p.min():+.3f} to {g.p.max():+.3f} MW")
    print(f"Saved fig_data_* to {args.out}/")


if __name__ == "__main__":
    main()
