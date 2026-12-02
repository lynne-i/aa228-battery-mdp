"""
Fig 1: problem schematic. (a) Frequency response in pictures: low frequency -> the battery discharges to the
grid; high frequency -> it charges from the grid. (b) The control loop: grid frequency sets the required droop
response, the policy adds SoC-management power. (c) The droop curve used by the model.

Run from the repo root:  python scripts/fig_schematic.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

import frequency_mdp as fm

BOX = dict(boxstyle="round,pad=0.02,rounding_size=0.15", lw=1.2)


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc=fc, ec="0.25", **BOX))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11)


def arrow(ax, start, end, label="", style="arc3", label_xy=None, ha="center"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="0.2", connectionstyle=style, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, ha=ha, va="center", fontsize=10.5, color="0.15")


def draw_loop(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    box(ax, 0.1, 3.6, 2.6, 1.3, "Grid frequency $f_t$\n(1-min NESO data)", "#dbe9f6")
    box(ax, 3.7, 3.6, 2.6, 1.3, "Droop response\n$p_t = d(f_t - 50\\,\\mathrm{Hz})$", "#fde3c8")
    box(ax, 7.3, 3.6, 2.6, 1.3, "Battery\nSoC $e_t \\in [0, 1]$ MWh", "#d9f0d3")
    box(ax, 3.7, 0.7, 2.6, 1.3, "Policy $\\pi(e_t, b_t)$\n(value iteration)", "#e8e0f3")

    arrow(ax, (2.7, 4.25), (3.7, 4.25))
    arrow(ax, (6.3, 4.25), (7.3, 4.25), "required\npower", label_xy=(6.8, 4.85))
    # frequency bin observed by the policy
    arrow(ax, (1.4, 3.6), (3.7, 1.0), style="angle,angleA=-90,angleB=0,rad=0")
    ax.text(1.5, 2.3, "frequency\nbin $b_t$", ha="left", va="center", fontsize=10.5, color="0.15")
    # management power from the policy to the battery
    arrow(ax, (6.3, 1.6), (7.9, 3.6), style="angle,angleA=0,angleB=90,rad=0")
    ax.text(7.75, 2.15, "management $u_t$\n$\\in [-0.2, 0.2]$ MW", ha="right", va="bottom", fontsize=10.5,
            color="0.15")
    # SoC observed by the policy
    arrow(ax, (9.3, 3.6), (6.3, 0.95), style="angle,angleA=-90,angleB=0,rad=0")
    ax.text(9.4, 2.3, "SoC $e_t$", ha="left", va="center", fontsize=10.5, color="0.15")

    ax.text(5.0, 0.2, "reward $= -(\\lambda_s\\,$shortfall$ + \\lambda_d\\,$throughput$ + \\lambda_e\\,$charged$)$",
            ha="center", va="center", fontsize=10.5)
    ax.set_title("(b) Control loop", loc="left", fontsize=12)


def draw_droop(ax):
    dev = np.linspace(-0.6, 0.6, 1201)
    ax.axvspan(-fm.DROOP["deadband"], fm.DROOP["deadband"], color="0.85", lw=0)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(dev, fm.droop_power(dev), color="tab:blue", lw=2)
    ax.annotate(f"deadband $\\pm${fm.DROOP['deadband']:g} Hz", xy=(0.0, 0.0), xytext=(0.08, -0.8), fontsize=10,
                arrowprops=dict(arrowstyle="-", lw=0.8, color="0.4"))
    ax.text(-0.6, 0.12, "under-frequency:\ndischarge", fontsize=10, va="bottom")
    ax.text(0.6, -0.12, "over-frequency:\ncharge", fontsize=10, ha="right", va="top")
    ax.set_xlabel("Frequency deviation $f_t - 50$ (Hz)")
    ax.set_ylabel("Required power $p_t$ (MW)")
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_yticks([-1, 0, 1])
    ax.set_title("(c) Droop curve, 1 MW commitment", loc="left", fontsize=12)


def battery(ax, x, y, level, color):
    """Wireframe battery: outline, terminal nub, and a fill up to `level` (0-1)."""
    w, h = 1.6, 2.4
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec="0.2", lw=1.5))
    ax.add_patch(plt.Rectangle((x + w * 0.32, y + h), w * 0.36, 0.22, fc="none", ec="0.2", lw=1.5))
    ax.add_patch(plt.Rectangle((x + 0.12, y + 0.12), w - 0.24, (h - 0.24) * level, fc=color, ec="none",
                               alpha=0.35))


def vignette(ax, x0, direction):
    """Frequency trace leaving 50 Hz (direction -1 = drop, +1 = rise), then the battery's response."""
    t = np.linspace(0, 3.6, 200)
    f = 2.0 + direction * 0.9 * np.clip((t - 1.0) / 1.2, 0, 1)
    ax.plot([x0, x0 + 3.6], [2.0, 2.0], color="0.6", lw=0.9, ls="--")
    ax.text(x0 - 0.1, 2.0, "50 Hz", ha="right", va="center", fontsize=10, color="0.4")
    ax.plot(x0 + t, f, color="0.15", lw=1.8)
    ax.text(x0 + 1.8, 3.55, "frequency drops" if direction < 0 else "frequency rises", ha="center", fontsize=11)
    arrow(ax, (x0 + 4.0, 2.0), (x0 + 5.0, 2.0))
    color = "tab:red" if direction < 0 else "tab:green"
    battery(ax, x0 + 5.4, 0.8, 0.3 if direction < 0 else 0.75, color)
    # power flow between battery and grid
    a, b = (x0 + 7.2, x0 + 8.4) if direction < 0 else (x0 + 8.4, x0 + 7.2)
    ax.annotate("", xy=(b, 2.0), xytext=(a, 2.0),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=color, shrinkA=0, shrinkB=0, mutation_scale=16))
    ax.text(x0 + 7.8, 2.35, "to grid" if direction < 0 else "from grid", ha="center", fontsize=10, color=color)
    ax.text(x0 + 6.2, 0.35, "discharge" if direction < 0 else "charge", ha="center", fontsize=11, color=color)


def draw_response(ax):
    ax.set_xlim(-1, 19)
    ax.set_ylim(0, 4)
    ax.axis("off")
    vignette(ax, 0.2, -1)
    ax.plot([9.4, 9.4], [0.4, 3.6], color="0.8", lw=1)
    vignette(ax, 10.6, +1)
    ax.set_title("(a) Frequency response", loc="left", fontsize=12)


def main():
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplot_mosaic([["a", "a"], ["b", "c"]], figsize=(11, 6.2), width_ratios=[2.2, 1],
                                 height_ratios=[2.3, 3.9], layout="constrained")
    draw_response(ax["a"])
    draw_loop(ax["b"])
    draw_droop(ax["c"])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("results", f"fig_schematic.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved results/fig_schematic.pdf/png")


if __name__ == "__main__":
    main()
