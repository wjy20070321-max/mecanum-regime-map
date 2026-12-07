#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figures.py — paper figures from the frozen result CSVs."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2,
    "font.family": "serif",
})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
R = PROJECT_ROOT / "data" / "frozen"
FIG_DIR = PROJECT_ROOT / "reports" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def t_half_width(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    critical = stats.t.ppf(0.5 + confidence / 2.0, len(values) - 1)
    return critical * values.std(ddof=1) / math.sqrt(len(values))

# ---------------------------------------------------------------------------
# Fig: E10 sign-reversal boundary map (two panels: pos diff, sync diff)
# ---------------------------------------------------------------------------
def fig_boundary():
    e10 = pd.read_csv(R / "e10_sweep_trials.csv")
    e10["scale"] = e10["scale"].astype(float)
    peaks = {0.8: 88.0, 1.0: 110.0, 1.2: 132.0, 1.275: 140.3,
             1.35: 148.5, 1.4: 154.0, 1.5: 165.0,
             1.6: 176.0, 1.8: 198.0, 2.0: 220.0, 2.27: 249.7}
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.4), sharex=True)
    for ax, met, unit in [(axes[0], "pos_err", "m"), (axes[1], "sync_rmse", "")]:
        for scen, style in [("normal", "o-"), ("high_jitter", "s--")]:
            xs, ys, es = [], [], []
            for sc in sorted(e10.scale.unique()):
                a = e10[(e10.scale == sc) & (e10.scenario == scen) & (e10.method == "C3")].set_index("seed")
                b = e10[(e10.scale == sc) & (e10.scenario == scen) & (e10.method == "C2-S")].set_index("seed")
                common = sorted(set(a.index) & set(b.index))
                d = (a.loc[common, met] - b.loc[common, met]).values
                xs.append(peaks[sc] / 165.0 * 100)
                ys.append(d.mean())
                es.append(t_half_width(d))
            ax.errorbar(xs, ys, yerr=es, fmt=style, capsize=2,
                        label=f"{'normal' if scen=='normal' else 'high jitter'}")
        ax.axhline(0, color="k", lw=0.6)
        if met == "pos_err":
            ax.set_ylabel(r"$\Delta$ terminal position error (m)")
        else:
            ax.set_ylabel(r"$\Delta$ synchronization RMSE")
    axes[0].legend(loc="lower right")
    axes[1].set_xlabel("peak wheel demand / speed limit (%)")
    # saturation onset now measured at 90% (12% limiting); deep end at 151%
    axes[0].axvspan(90, 155, color="0.92", zorder=0)
    axes[0].annotate("saturation\nregime", xy=(122, axes[0].get_ylim()[0]*0.05),
                     ha="center", fontsize=7, color="0.35")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "boundary.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Fig: multi-objective trade-off (pos vs sync), all methods + B0
# ---------------------------------------------------------------------------
def fig_tradeoff():
    main = pd.read_csv(R / "main_trials.csv")
    e8 = pd.read_csv(R / "e8_pid_trials.csv")
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    markers = {"C0": "o", "C1": "v", "C2": "^", "C2-S": "<", "C2-A": ">",
               "C3": "D", "C3-N": "d", "B0": "P"}
    d = pd.concat([main[main.scenario == "normal"], e8[e8.scenario == "normal"]])
    for m in ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N", "B0"]:
        g = d[d.method == m]
        ax.errorbar(g.sync_rmse.mean(), g.pos_err.mean(),
                    xerr=t_half_width(g.sync_rmse),
                    yerr=t_half_width(g.pos_err),
                    fmt=markers[m], capsize=2, label=m, ms=5)
    ax.set_xlabel("synchronization RMSE")
    ax.set_ylabel("terminal position error (m)")
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tradeoff.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Fig: E14 open-loop slip-traction force-law audit
# ---------------------------------------------------------------------------
def fig_openloop():
    df = pd.read_csv(R / "e14_openloop.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    sub65 = df[df.mu == 0.65].sort_values("v_slip")
    # Broad declared sensitivity envelope; not an empirical literature bound.
    if "F_lo" in sub65.columns:
        ax.fill_between(sub65.v_slip, sub65.F_lo, sub65.F_hi,
                        color="0.80", zorder=0, label="declared sensitivity range")
        ax.plot(sub65.v_slip, sub65.F_nom, color="0.45", lw=1.0, ls="-.",
                label="envelope midpoint")
    for mu, sub in df.groupby("mu"):
        sub = sub.sort_values("v_slip")
        ax.plot(sub.v_slip, sub.F_wheel, label=rf"model, $\mu={mu}$")
        ax.axhline(sub.F_sat.iloc[0], color="0.6", lw=0.7, ls=":")
    ax.set_xlabel("slip speed (m/s)")
    ax.set_ylabel("traction force per wheel (N)")
    ax.set_xlim(0, 1.2); ax.set_ylim(0, 32)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "openloop.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Fig: LOMO waterfall (E9, normal)
# ---------------------------------------------------------------------------
def fig_lomo():
    e9 = pd.read_csv(R / "e9_lomo_trials.csv")
    base = e9[e9.scenario == "normal"]
    c3 = base[base.method == "C3"].set_index("seed")
    labels, vals = [], []
    for v, lab in [("C3-KF", "gain sched."), ("C3-NG", "gating"),
                   ("C3-NX", "extrapolation"), ("C3-R0", "residual")]:
        vv = base[base.method == v].set_index("seed")
        common = sorted(set(c3.index) & set(vv.index))
        vals.append(c3.loc[common, "pos_err"].mean() - vv.loc[common, "pos_err"].mean())
        labels.append(lab)
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    cum = 0.0
    xs = np.arange(len(labels))
    for i, (lab, v) in enumerate(zip(labels, vals)):
        ax.bar(i, v, bottom=cum, color=f"C{i}", width=0.6)
        cum += v
    c2 = base[base.method == "C2"].set_index("seed")
    common = sorted(set(c3.index) & set(c2.index))
    total = c3.loc[common, "pos_err"].mean() - c2.loc[common, "pos_err"].mean()
    ax.bar(len(labels), total, color="0.4", width=0.6)
    ax.set_xticks(list(xs) + [len(labels)])
    ax.set_xticklabels(labels + ["total\n(C3$-$C2)"])
    ax.set_ylabel("marginal pose contribution (m)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lomo.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Fig: framework-level flowchart (the four evaluation components)
# ---------------------------------------------------------------------------
def fig_framework():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    ax.set_xlim(0, 100); ax.set_ylim(0, 38)
    ax.axis("off")
    boxes = [
        (3, "Layered task\ndefinition", "3 error strata:\ntask / common-ref / sync", "#dce6f1"),
        (27, "Seed-paired\nstatistical protocol", "held-out seeds\n+ global BH-FDR", "#dce6f1"),
        (51, "Negative-result\nledger", "unactivated,\nsign reversals", "#eaeaea"),
        (75, "Demand-continuum\nboundary mapping", "sign-reversal\nboundary map", "#dce6f1"),
    ]
    bw, bh = 21, 16
    for x, title, sub, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 14), bw, bh,
                     boxstyle="round,pad=0.6,rounding_size=2",
                     fc=col, ec="0.3", lw=1.0))
        ax.text(x + bw / 2, 14 + bh - 4.5, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold")
        ax.text(x + bw / 2, 14 + 4.0, sub, ha="center", va="center",
                fontsize=6.6, color="0.25")
    # arrows between boxes
    for x in [3, 27, 51]:
        ax.add_patch(FancyArrowPatch((x + bw, 22), (x + 3 + bw, 22),
                     arrowstyle="-|>", mutation_scale=11, lw=1.1, color="0.3"))
    # input / output labels
    ax.text(13.5, 33.5, "input: architecture packages $\\times$ trajectory family",
            ha="center", fontsize=6.4, style="italic", color="0.4")
    ax.text(85.5, 6.2, "output: regime-dependent\nmulti-objective trade-offs",
            ha="center", fontsize=6.4, style="italic", color="0.4")
    ax.add_patch(FancyArrowPatch((85.5, 9.0), (85.5, 13.5),
                 arrowstyle="-|>", mutation_scale=10, lw=1.0, color="0.4"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "framework.pdf")
    plt.close(fig)

if __name__ == "__main__":
    for f in [fig_boundary, fig_tradeoff, fig_openloop, fig_lomo, fig_framework]:
        f(); print(f.__name__, "ok")
