#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""campaign.py — parallel campaign runner + paired statistics for mecanum_v9.

Usage:
  python campaign.py calib          # calibration grid on the normal scenario
  python campaign.py main           # 7 methods x 6 scenarios x 20 seeds
  python campaign.py <exp>          # E8..E15 extension experiments
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mecanum_v9 import (Params, SCENARIOS, Scenario, simulate_trial,
                        reference_pose, ref_trajectory_segments, RPM)

# ----------------------------------------------------------------------------
# seed partitions (v9 freeze, documented in the revision)
# ----------------------------------------------------------------------------
VAL_SEEDS = list(range(20260901, 20260901 + 20))          # held-out validation
EXPL_SEEDS = list(range(20260101, 20260101 + 12))         # exploration set

BASE_METHODS = ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = PROJECT_ROOT / "data" / "generated"

# ----------------------------------------------------------------------------
# worker
# ----------------------------------------------------------------------------
def run_one(job):
    (method, scen_name, seed, kwargs) = job
    scen = SCENARIOS[scen_name] if scen_name in SCENARIOS else scen_name
    t0 = time.time()
    r = simulate_trial(method, scen, seed, **kwargs)
    d = {
        "method": method, "scenario": (scen_name if isinstance(scen_name, str)
                                       else scen_name),
        "seed": seed,
        "pos_err": r.pos_err, "head_err": r.head_err,
        "sync_rmse": r.sync_rmse, "track_rmse": r.track_rmse,
        "limit_rate": r.limit_rate, "effort": r.effort,
        "slip": r.slip_integral, "sat_frac": r.sat_frac,
        "age_v": r.age_v_mean, "age_p": r.age_p_mean,
        "stale": r.stale_ratio, "queue": r.queue_delay_mean,
        "bus_busy": r.bus_busy, "max_pos": r.max_pos_err,
        "max_speed": r.max_speed, "max_wheel": r.max_wheel_rpm,
        "feedback_valid_rate": r.feedback_valid_n_rec / max(1, r.ctrl_n_rec),
        "diverged": int(r.diverged),
        "wall_s": time.time() - t0,
    }
    if kwargs:
        d["kwargs"] = json.dumps(kwargs, default=str)
    return d

def run_jobs(jobs, nproc=None, chunk=1):
    if nproc is None:
        requested = int(os.environ.get("MECANUM_NPROC", "8"))
        nproc = max(1, min(requested, os.cpu_count() or 1, len(jobs)))
    with Pool(processes=nproc) as pool:
        return pool.map(run_one, jobs, chunksize=chunk)

# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def t_interval(x, conf=0.95):
    """Student-t half-width."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0
    hw = stats.t.ppf(0.5 + conf / 2.0, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(hw)

def paired_stats(rows: pd.DataFrame, a="C3", b="C2-S",
                 metrics=("pos_err", "head_err", "sync_rmse", "track_rmse")):
    """Seed-paired differences a - b per scenario + BH-FDR over all pairs."""
    from scipy import stats
    out = []
    scenarios = sorted(rows["scenario"].unique())
    for scen in scenarios:
        ra = rows[(rows.scenario == scen) & (rows.method == a)].set_index("seed")
        rb = rows[(rows.scenario == scen) & (rows.method == b)].set_index("seed")
        common = sorted(set(ra.index) & set(rb.index))
        for met in metrics:
            d = (ra.loc[common, met] - rb.loc[common, met]).values
            n = len(d)
            mean = float(d.mean())
            hw = t_interval(d)
            tstat, pval = stats.ttest_rel(ra.loc[common, met], rb.loc[common, met])
            # sign-flip Monte Carlo (50k)
            rng = np.random.default_rng(12345)
            signs = rng.choice([-1.0, 1.0], size=(50000, n))
            means = (signs * d).mean(axis=1)
            p_sf = float((np.abs(means) >= abs(mean)).mean() + 1e-17)
            win = float((d < 0).mean())
            out.append({"scenario": scen, "metric": met, "n": n,
                        "mean_diff": mean, "ci_hw": hw, "t": float(tstat),
                        "p": float(pval), "p_signflip": min(p_sf, 1.0),
                        "win_rate_neg": win})
    df = pd.DataFrame(out)
    # BH-FDR over all comparisons present
    m = len(df)
    order = df["p"].rank(method="first")
    df["q_bh"] = (df["p"] * m / order).clip(upper=1.0)
    # enforce monotonicity (step-up)
    qs = df.sort_values("p")["q_bh"].tolist()
    qs = [min(qs[i], *qs[i:]) for i in range(len(qs) - 1, -1, -1)][::-1]
    df_sorted = df.sort_values("p")
    df_sorted["q_bh"] = qs
    df = df_sorted.sort_index()
    return df

# ----------------------------------------------------------------------------
# campaigns
# ----------------------------------------------------------------------------
def campaign_main(out_csv=None):
    out_csv = Path(out_csv) if out_csv else GENERATED_DIR / "main_trials.csv"
    jobs = []
    for scen in ["normal", "low_fric", "high_mass", "high_jitter", "loss5", "blackout"]:
        for meth in BASE_METHODS:
            for s in VAL_SEEDS:
                jobs.append((meth, scen, s, {}))
    print(f"main campaign: {len(jobs)} trials")
    rows = run_jobs(jobs)
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df

def campaign_calib(sigma_v=0.20, sigma_p=1.0e-4, jitter=0.25e-3):
    """Calibration run on the normal scenario with overridable noise levels."""
    jobs = []
    p = Params(sigma_v=sigma_v, sigma_p=sigma_p, jitter_nom=jitter)
    for meth in BASE_METHODS:
        for s in VAL_SEEDS:
            jobs.append((meth, "normal", s, {"p": p}))
    rows = run_jobs(jobs)
    return pd.DataFrame(rows)

TARGET = {  # normal scenario, n=20 means
    "C0":   dict(pos_err=0.5731, head_err=0.4906, sync_rmse=0.4199, track_rmse=0.4017),
    "C1":   dict(pos_err=0.5263, head_err=0.4511, sync_rmse=0.3821, track_rmse=0.3822),
    "C2":   dict(pos_err=0.5031, head_err=0.4324, sync_rmse=0.3597, track_rmse=0.3715),
    "C2-S": dict(pos_err=0.5058, head_err=0.4356, sync_rmse=0.3582, track_rmse=0.3705),
    "C2-A": dict(pos_err=0.5051, head_err=0.4349, sync_rmse=0.3587, track_rmse=0.3708),
    "C3":   dict(pos_err=0.4338, head_err=0.3469, sync_rmse=0.3603, track_rmse=0.3744),
    "C3-N": dict(pos_err=0.4338, head_err=0.3469, sync_rmse=0.3603, track_rmse=0.3744),
}

def report_calib(df, label=""):
    print(f"\n=== calibration {label} ===")
    print(f"{'method':6s} {'pos':>8s} {'tgt':>8s} {'head':>8s} {'tgt':>8s} "
          f"{'sync':>8s} {'tgt':>8s} {'track':>8s} {'tgt':>8s}")
    agg = df.groupby("method")[["pos_err", "head_err", "sync_rmse", "track_rmse"]].mean()
    err = 0.0
    for m in BASE_METHODS:
        a = agg.loc[m]; t = TARGET[m]
        print(f"{m:6s} {a.pos_err:8.4f} {t['pos_err']:8.4f} {a.head_err:8.4f} {t['head_err']:8.4f} "
              f"{a.sync_rmse:8.4f} {t['sync_rmse']:8.4f} {a.track_rmse:8.4f} {t['track_rmse']:8.4f}")
        err += (abs(a.pos_err - t['pos_err']) / t['pos_err']
                + abs(a.head_err - t['head_err']) / t['head_err']
                + abs(a.sync_rmse - t['sync_rmse']) / t['sync_rmse']
                + abs(a.track_rmse - t['track_rmse']) / t['track_rmse'])
    print(f"total relative error: {err:.3f}")
    # key paired difference
    pa = paired_stats(df, "C3", "C2-S")
    row = pa[(pa.scenario == "normal") & (pa.metric == "pos_err")]
    if len(row):
        print(f"C3-C2-S pos diff: {row.mean_diff.iloc[0]:+.4f} (target -0.0719)")
    return err

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "calib"
    if mode == "calib":
        df = campaign_calib()
        report_calib(df, "default")
    elif mode == "main":
        t0 = time.time()
        df = campaign_main()
        print(f"done in {time.time()-t0:.0f}s -> {GENERATED_DIR / 'main_trials.csv'}")
        agg = df.groupby(["scenario", "method"])[
            ["pos_err", "head_err", "sync_rmse", "track_rmse", "limit_rate"]].mean()
        print(agg)
