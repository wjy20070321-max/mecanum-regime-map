#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_tables.py — generate LaTeX table fragments from the frozen result CSVs."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import campaign
from campaign import t_interval, VAL_SEEDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
R = PROJECT_ROOT / "data" / "frozen"
OUT = PROJECT_ROOT / "reports" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

SCEN_ORDER = ["normal", "low_fric", "high_mass", "high_jitter", "loss5", "blackout"]
SCEN_LABEL = {"normal": "normal", "low_fric": "low friction ($\\mu=0.08$)",
              "high_mass": "high mass", "high_jitter": "high jitter",
              "loss5": "packet loss 5\\%", "blackout": "300\\,ms blackout"}
# C3-N is excluded from the main results table: under zero command saturation
# it is observationally identical to C3 (Table~\ref{tab:crosscheck}); it remains
# in the factor matrix (Table~\ref{tab:methods}) and the negative-result ledger.
METH_ORDER = ["C0", "C1", "C2", "C2-S", "C2-A", "C3"]


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def write_frag(name, body):
    """Write a LaTeX table fragment.

    The last row must NOT end with \\\\ : a trailing \\\\ at end-of-\\input
    breaks the following \\bottomrule, because the token TeX inserts after
    end-of-file starts a new alignment row and \\noalign becomes misplaced.
    The main file supplies the final \\\\ after \\input{...}.
    """
    body = body.rstrip()
    if body.endswith("\\\\"):
        body = body[:-2].rstrip()
    (OUT / name).write_text(body + "\n", encoding="utf-8")


def table_main():
    main = pd.read_csv(f"{R}/main_trials.csv")
    e8 = pd.read_csv(f"{R}/e8_pid_trials.csv")
    d = pd.concat([main[main.scenario == "normal"], e8[e8.scenario == "normal"]])
    rows = []
    for m in METH_ORDER + ["B0"]:
        g = d[d.method == m]
        rows.append(
            f"{m} & {fmt(g.pos_err.mean())}$\\pm${fmt(t_interval(g.pos_err))} & "
            f"{fmt(g.head_err.mean())}$\\pm${fmt(t_interval(g.head_err))} & "
            f"{fmt(g.sync_rmse.mean())}$\\pm${fmt(t_interval(g.sync_rmse))} & "
            f"{fmt(g.track_rmse.mean())}$\\pm${fmt(t_interval(g.track_rmse))} & "
            f"{g.limit_rate.mean():.2f} \\\\")
    body = "\n".join(rows)
    write_frag("tab_main.tex", body)


def table_paired():
    main = pd.read_csv(f"{R}/main_trials.csv")
    rows = []
    for scen in SCEN_ORDER:
        a = main[(main.scenario == scen) & (main.method == "C3")].set_index("seed")
        b = main[(main.scenario == scen) & (main.method == "C2-S")].set_index("seed")
        c = main[(main.scenario == scen) & (main.method == "B0")] if len(
            main[(main.scenario == scen) & (main.method == "B0")]) else None
        common = sorted(set(a.index) & set(b.index))
        dp = (a.loc[common, "pos_err"] - b.loc[common, "pos_err"])
        dh = (a.loc[common, "head_err"] - b.loc[common, "head_err"])
        ds = (a.loc[common, "sync_rmse"] - b.loc[common, "sync_rmse"])
        dt = (a.loc[common, "track_rmse"] - b.loc[common, "track_rmse"])
        rows.append(
            f"{SCEN_LABEL[scen]} & {dp.mean():+.4f}$\\pm${t_interval(dp):.4f} & "
            f"{dh.mean():+.4f} & {ds.mean():+.4f} & {dt.mean():+.4f} \\\\")
    write_frag("tab_paired.tex", "\n".join(rows))


def table_fdr():
    main = pd.read_csv(f"{R}/main_trials.csv")
    metrics = ["pos_err", "head_err", "sync_rmse", "track_rmse", "effort", "slip",
               "sat_frac", "age_v", "age_p", "stale", "queue", "bus_busy",
               "max_pos", "max_speed", "max_wheel"]
    ps = campaign.paired_stats(main, "C3", "C2-S", metrics=metrics)
    prim = ps[ps.metric.isin(["pos_err", "head_err", "sync_rmse", "track_rmse"])]
    rows = []
    for scen in SCEN_ORDER:
        cells = []
        for met, lab in [("pos_err", "pos"), ("head_err", "head"),
                         ("sync_rmse", "sync"), ("track_rmse", "track")]:
            q = prim[(prim.scenario == scen) & (prim.metric == met)].q_bh.iloc[0]
            cells.append(f"$<10^{{{max(-99, math.floor(math.log10(q)))}}}$"
                         if q < 1e-4 else f"{q:.2e}")
        rows.append(f"{SCEN_LABEL[scen]} & " + " & ".join(cells) + " \\\\")
    n_sig = int((ps.q_bh < 0.05).sum())
    write_frag("tab_fdr.tex", "\n".join(rows))
    open(f"{OUT}/fdr_summary.json", "w").write(json.dumps(
        {"n": len(ps), "sig": n_sig}))


def table_pid():
    main = pd.read_csv(f"{R}/main_trials.csv")
    e8 = pd.read_csv(f"{R}/e8_pid_trials.csv")
    rows = []
    for scen in SCEN_ORDER:
        b0 = e8[(e8.scenario == scen)].set_index("seed")
        c2s = main[(main.scenario == scen) & (main.method == "C2-S")].set_index("seed")
        c3 = main[(main.scenario == scen) & (main.method == "C3")].set_index("seed")
        common = sorted(set(b0.index) & set(c2s.index))
        rows.append(
            f"{SCEN_LABEL[scen]} & {b0.pos_err.mean():.3f} & {b0.sync_rmse.mean():.3f} & "
            f"{(b0.loc[common,'pos_err']-c2s.loc[common,'pos_err']).mean():+.3f} & "
            f"{(b0.loc[common,'sync_rmse']-c2s.loc[common,'sync_rmse']).mean():+.3f} & "
            f"{(b0.loc[common,'pos_err']-c3.loc[common,'pos_err']).mean():+.3f} \\\\")
    write_frag("tab_pid.tex", "\n".join(rows))


def table_lomo():
    e9 = pd.read_csv(f"{R}/e9_lomo_trials.csv")
    rows = []
    for scen, lab in [("normal", "normal"), ("high_jitter", "high jitter")]:
        base = e9[(e9.scenario == scen)]
        c3 = base[base.method == "C3"].set_index("seed")
        c2 = base[base.method == "C2"].set_index("seed")
        cells = [lab]
        for v, mlab in [("C3-R0", "residual ($K_r{=}0$)"), ("C3-NG", "gating"),
                        ("C3-KF", "gain scheduling"), ("C3-NX", "extrapolation")]:
            vv = base[base.method == v].set_index("seed")
            common = sorted(set(c3.index) & set(vv.index))
            cells.append(f"{(c3.loc[common,'pos_err']-vv.loc[common,'pos_err']).mean():+.4f}")
        common = sorted(set(c3.index) & set(c2.index))
        cells.append(f"{(c3.loc[common,'pos_err']-c2.loc[common,'pos_err']).mean():+.4f}")
        rows.append(" & ".join(cells) + " \\\\")
    write_frag("tab_lomo.tex", "\n".join(rows))


def table_boundary():
    e10 = pd.read_csv(f"{R}/e10_sweep_trials.csv")
    e10["scale"] = e10["scale"].astype(float)
    peaks = {0.8: 88.0, 1.0: 110.0, 1.2: 132.0, 1.275: 140.3,
             1.35: 148.5, 1.4: 154.0, 1.5: 165.0,
             1.6: 176.0, 1.8: 198.0, 2.0: 220.0, 2.27: 249.7}
    rows = []
    for sc in sorted(e10.scale.unique()):
        a = e10[(e10.scale == sc) & (e10.scenario == "normal") & (e10.method == "C3")].set_index("seed")
        b = e10[(e10.scale == sc) & (e10.scenario == "normal") & (e10.method == "C2-S")].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        dp = (a.loc[common, "pos_err"] - b.loc[common, "pos_err"])
        ds = (a.loc[common, "sync_rmse"] - b.loc[common, "sync_rmse"])
        lim = a.loc[common, "limit_rate"].mean()
        rows.append(f"{peaks[sc]:.0f} & {peaks[sc]/165*100:.0f} & {lim*100:.0f} & "
                    f"{dp.mean():+.4f}$\\pm${t_interval(dp):.4f} & {ds.mean():+.4f} \\\\")
    write_frag("tab_boundary.tex", "\n".join(rows))


def table_sensitivity():
    main = pd.read_csv(f"{R}/main_trials.csv")
    e11 = pd.read_csv(f"{R}/e11_load_trials.csv")
    e12 = pd.read_csv(f"{R}/e12_friction_trials.csv")
    e13 = pd.read_csv(f"{R}/e13_drive_trials.csv")
    rows = []

    def diff(df, scen):
        a = df[(df.scenario == scen) & (df.method == "C3")].set_index("seed")
        b = df[(df.scenario == scen) & (df.method == "C2-S")].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        return (a.loc[common, "pos_err"] - b.loc[common, "pos_err"]).mean()

    for scen, lab in [("normal", "$\\mu=0.65$"), ("low_fric", "$\\mu=0.08$")]:
        base = diff(main, scen)
        rows.append(f"baseline (frozen model) & {lab} & {base:+.4f} & -- \\\\")
        rows.append(f"E11 load transfer & {lab} & {diff(e11, scen):+.4f} & "
                    f"{abs((diff(e11, scen)-base)/base)*100:.0f}\\% \\\\")
        for fv, fl in [("anisotropic", "E12-F\\,A anisotropic"),
                       ("stribeck", "E12-F\\,B Stribeck"),
                       ("smooth", "E12-F\\,C smooth")]:
            d = diff(e12[(e12.variant == fv)], scen)
            rows.append(f"{fl} & {lab} & {d:+.4f} & {abs((d-base)/base)*100:.0f}\\% \\\\")
        rows.append(f"E13 second-order drive & {lab} & {diff(e13, scen):+.4f} & "
                    f"{abs((diff(e13, scen)-base)/base)*100:.0f}\\% \\\\")
    write_frag("tab_sens.tex", "\n".join(rows))


def summary():
    main = pd.read_csv(f"{R}/main_trials.csv")
    e8 = pd.read_csv(f"{R}/e8_pid_trials.csv")
    out = {}
    # key numbers for the narrative
    a = main[(main.scenario == "normal") & (main.method == "C3")].set_index("seed")
    b = main[(main.scenario == "normal") & (main.method == "C2-S")].set_index("seed")
    common = sorted(set(a.index) & set(b.index))
    out["c3c2s_pos_normal"] = round((a.loc[common, "pos_err"] - b.loc[common, "pos_err"]).mean(), 4)
    out["c3c2s_pos_normal_pct"] = round(100 * (a.loc[common, "pos_err"] - b.loc[common, "pos_err"]).mean()
                                        / b.loc[common, "pos_err"].mean(), 1)
    diffs = []
    for scen in SCEN_ORDER:
        aa = main[(main.scenario == scen) & (main.method == "C3")].set_index("seed")
        bb = main[(main.scenario == scen) & (main.method == "C2-S")].set_index("seed")
        cc = sorted(set(aa.index) & set(bb.index))
        diffs.append((aa.loc[cc, "pos_err"] - bb.loc[cc, "pos_err"]).mean())
    out["c3c2s_pos_range"] = [round(min(diffs), 4), round(max(diffs), 4)]
    out["c3_pos_normal"] = round(a.pos_err.mean(), 4)
    out["c2s_pos_normal"] = round(b.pos_err.mean(), 4)
    b0 = e8[e8.scenario == "normal"]
    out["b0_pos_normal"] = round(b0.pos_err.mean(), 4)
    out["b0_sync_normal"] = round(b0.sync_rmse.mean(), 4)
    out["c2s_sync_normal"] = round(b.sync_rmse.mean(), 4)
    out["c3_sync_normal"] = round(a.sync_rmse.mean(), 4)
    e15 = json.load(open(f"{R}/e15_boundedness.json"))
    out["e15"] = e15
    out["n_main"] = len(main)
    with open(f"{OUT}/key_numbers.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    table_main(); table_paired(); table_fdr(); table_pid()
    table_lomo(); table_boundary(); table_sensitivity(); summary()
    print("tables written to", OUT)
