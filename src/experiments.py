#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments.py — extension experiments E8-E15.

E8   B0-PID baseline (tuned on the exploration set only)
E9   leave-one-mechanism-out (LOMO) ablations of C3
E10  trajectory-family sweep: sign-reversal boundary map
E11  structural sensitivity: quasi-static load transfer
E12  structural sensitivity: anisotropic / Stribeck / smooth friction
E13  structural sensitivity: second-order drive (electrical constant)
E14  open-loop force-law and declared-envelope audit
E15  numerical boundedness audit (reuses main + E10-E13 outputs)
"""
from __future__ import annotations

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
import campaign
from campaign import run_jobs, paired_stats, VAL_SEEDS, EXPL_SEEDS, t_interval
from mecanum_v9 import (Params, SCENARIOS, Scenario, simulate_trial,
                        build_H, RPM, RADPS, ref_trajectory_segments,
                        reference_nu, reference_pose)

RESULTS_DIR = campaign.GENERATED_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# E8: B0-PID baseline — exploration-set tuning then held-out evaluation
# ----------------------------------------------------------------------------
def tune_pid():
    """Grid-search (kp, ki, kd) on EXPLORATION seeds only; frozen criterion:
    minimize mean pos_err on the normal scenario (C-series exploration uses
    the same seed block)."""
    grid = [(kp, ki, kd)
            for kp in (0.05, 0.1, 0.2, 0.4)
            for ki in (0.05, 0.2, 0.8)
            for kd in (0.0, 0.005, 0.02)]
    jobs = [("B0", "normal", s, {"pid_gains": g}) for g in grid for s in EXPL_SEEDS[:6]]
    print(f"E8 tuning grid: {len(grid)} gains x 6 exploration seeds = {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows["kp"] = [json.loads(k)["pid_gains"][0] if k else None for k in rows.get("kwargs", "")]
    rows["ki"] = [json.loads(k)["pid_gains"][1] if k else None for k in rows.get("kwargs", "")]
    rows["kd"] = [json.loads(k)["pid_gains"][2] if k else None for k in rows.get("kwargs", "")]
    agg = rows.groupby(["kp", "ki", "kd"])["pos_err"].mean().sort_values()
    print(agg.head(8))
    best = agg.index[0]
    return tuple(best), agg

def e8_pid():
    gains, tuning = tune_pid()
    print(f"E8 frozen PID gains: {gains}")
    jobs = [("B0", scen, s, {"pid_gains": gains})
            for scen in ["normal", "low_fric", "high_mass", "high_jitter", "loss5", "blackout"]
            for s in VAL_SEEDS]
    rows = pd.DataFrame(run_jobs(jobs))
    rows.to_csv(RESULTS_DIR / "e8_pid_trials.csv", index=False)
    return rows, gains, tuning

# ----------------------------------------------------------------------------
# E9: LOMO ablations (C3-R0 / C3-NG / C3-KF / C3-NX) vs C3 and C2
# ----------------------------------------------------------------------------
def e9_lomo():
    variants = ["C3-R0", "C3-NG", "C3-KF", "C3-NX", "C3", "C2"]
    jobs = [(m, scen, s, {})
            for scen in ["normal", "low_fric", "high_mass", "high_jitter", "loss5", "blackout"]
            for m in variants
            for s in VAL_SEEDS]
    print(f"E9 LOMO: {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows.to_csv(RESULTS_DIR / "e9_lomo_trials.csv", index=False)
    return rows

# ----------------------------------------------------------------------------
# E10: trajectory-family sweep — sign-reversal boundary map
# ----------------------------------------------------------------------------
SCALES = [0.8, 1.0, 1.2, 1.275, 1.35, 1.4, 1.5, 1.6, 1.8, 2.0, 2.27]
# 1.275 -> 140.3 rpm (85% of limit) and 1.35 -> 148.5 rpm (90%) fill the
# 80%->93% transition so the position-benefit collapse is shown to be gradual.

def peak_demand_rpm(scale):
    """Peak wheel demand of the scaled feasible trajectory (rpm)."""
    Hm = build_H(0.320)
    peak = 0.0
    for k in range(0, 15000):
        t = k * 1e-3
        w = 60.0 / (2.0 * math.pi * 0.050) * (Hm @ reference_nu(t, scale))
        peak = max(peak, float(np.max(np.abs(w))))
    return peak

def e10_sweep():
    info = [{"scale": s, "peak_rpm": peak_demand_rpm(s)} for s in SCALES]
    print("E10 peak demands:", [(d["scale"], round(d["peak_rpm"], 1)) for d in info])
    jobs = [(m, scen, s, {"traj_scale": sc})
            for sc in SCALES
            for scen in ["normal", "high_jitter"]
            for m in ["C3", "C2-S"]
            for s in VAL_SEEDS]
    print(f"E10 sweep: {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows["scale"] = [json.loads(k)["traj_scale"] for k in rows["kwargs"]]
    rows.to_csv(RESULTS_DIR / "e10_sweep_trials.csv", index=False)
    return rows, info

# ----------------------------------------------------------------------------
# E11-E13: structural sensitivity (paired C3 vs C2-S, normal + low_fric)
# ----------------------------------------------------------------------------
STRUCT_SCEN = ["normal", "low_fric"]

def e11_load_transfer():
    jobs = [(m, scen, s, {"load_transfer": True})
            for scen in STRUCT_SCEN for m in ["C3", "C2-S"] for s in VAL_SEEDS]
    print(f"E11 load transfer: {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows.to_csv(RESULTS_DIR / "e11_load_trials.csv", index=False)
    return rows

def e12_friction():
    jobs = [(m, "normal", s, {"friction_variant": fv})
            for fv in ["anisotropic", "stribeck", "smooth"]
            for m in ["C3", "C2-S"] for s in VAL_SEEDS]
    # low-friction (mu=0.08) side of the 2x3 structure x friction grid
    jobs += [(m, "low_fric", s, {"friction_variant": fv})
             for fv in ["anisotropic", "stribeck", "smooth"]
             for m in ["C3", "C2-S"] for s in VAL_SEEDS]
    print(f"E12 friction structures: {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows["variant"] = [json.loads(k)["friction_variant"] for k in rows["kwargs"]]
    rows.to_csv(RESULTS_DIR / "e12_friction_trials.csv", index=False)
    return rows

def e13_drive():
    jobs = [(m, scen, s, {"drive_variant": "second-order"})
            for scen in STRUCT_SCEN for m in ["C3", "C2-S"] for s in VAL_SEEDS]
    print(f"E13 second-order drive: {len(jobs)} trials")
    rows = pd.DataFrame(run_jobs(jobs))
    rows.to_csv(RESULTS_DIR / "e13_drive_trials.csv", index=False)
    return rows

# ----------------------------------------------------------------------------
# E14: open-loop force-law and declared-envelope audit
# ----------------------------------------------------------------------------
def e14_openloop():
    """Locked-velocity slip sweep: chassis velocity fixed, wheel speed swept.
    Produces the complete traction-vs-slip curve and locates the nominal
    parameters inside a broad, declared sensitivity envelope. The envelope is
    an analysis choice and is not an empirically identified literature bound.
    """
    p = Params()
    Hm = build_H(p.l)
    out = []
    for mu in (0.65, 0.35, 0.08):
        for nu_fix in ([0.30, 0.0, 0.0],):          # pure longitudinal push
            for dw in np.linspace(0.0, 1.2, 49):     # wheel slip speed [m/s]
                # per-wheel longitudinal: all four wheels slip equally
                nu = np.array(nu_fix, dtype=float)
                v_slip = np.full(4, dw)
                N = p.m * 9.81 / 4.0
                F = [min(p.ks * dw, mu * N) for _ in range(4)]
                out.append({"mu": mu, "v_slip": dw,
                            "F_lin": p.ks * dw, "F_sat": mu * N,
                            "F_wheel": min(p.ks * dw, mu * N)})
    df = pd.DataFrame(out)
    refs = {
        "ks_model": p.ks,                      # N s/m, linear region slope
        "Fsat_mu065": 0.65 * p.m * 9.81 / 4.0, # N, saturation level
        "Fsat_mu008": 0.08 * p.m * 9.81 / 4.0,
        "v_slip_at_sat_mu065": 0.65 * p.m * 9.81 / 4.0 / p.ks,
        "sensitivity_ks_range": "10-100 N s/m (declared analysis range)",
        "sensitivity_mu_range": "0.3-0.7 (declared analysis range)",
    }
    # ---- declared sensitivity envelope ------------------------------------
    # The analysis ranges define a reference envelope: at each
    # slip speed the admissible traction lies between
    #   F_lo = min(ks_lo * v, mu_lo * N)  and  F_hi = min(ks_hi * v, mu_hi * N)
    # with declared ks in [10, 100] N s/m and mu in [0.3, 0.7]. The midpoint
    # (ks_nom = 55 N s/m, mu_nom = 0.5) is used only as a scale reference.
    ks_lo, ks_hi = 10.0, 100.0
    mu_lo, mu_hi = 0.3, 0.7
    ks_nom, mu_nom = 0.5 * (ks_lo + ks_hi), 0.5 * (mu_lo + mu_hi)
    N = p.m * 9.81 / 4.0
    v_grid = np.linspace(0.0, 1.2, 49)
    F_model = np.array([min(p.ks * v, 0.65 * N) for v in v_grid])     # mu=0.65 model
    F_lo = np.array([min(ks_lo * v, mu_lo * N) for v in v_grid])
    F_hi = np.array([min(ks_hi * v, mu_hi * N) for v in v_grid])
    F_nom = np.array([min(ks_nom * v, mu_nom * N) for v in v_grid])
    inside = float(np.mean((F_model >= F_lo - 1e-9) & (F_model <= F_hi + 1e-9)))
    # normalised RMSE against the declared envelope midpoint
    nrmse = float(np.sqrt(np.mean((F_model - F_nom) ** 2)) / (F_nom.max() - F_nom.min()))
    # relative position of the model parameters inside the declared ranges
    ks_rel = float((p.ks - ks_lo) / (ks_hi - ks_lo))      # 0=low end, 1=high end
    mu_rel = float((0.65 - mu_lo) / (mu_hi - mu_lo))
    refs.update({
        "sensitivity_ks_lo": ks_lo, "sensitivity_ks_hi": ks_hi,
        "sensitivity_ks_mid": ks_nom,
        "sensitivity_mu_lo": mu_lo, "sensitivity_mu_hi": mu_hi,
        "sensitivity_mu_mid": mu_nom,
        "N_per_wheel": N,
        "envelope_membership_frac": inside,      # 1.0 = fully inside
        "nrmse_vs_envelope_midpoint": nrmse,
        "ks_model_rel_pos": ks_rel,              # 0.31 -> low-stiffness third
        "mu_model_rel_pos": mu_rel,             # 0.88 -> high-friction end
        "audit_basis": ("declared sensitivity envelope and its midpoint; "
                         "not empirical validation"),
    })
    # persist the envelope columns alongside the model curve for the figure
    env = pd.DataFrame({"v_slip": v_grid, "mu": 0.65,
                        "F_lo": F_lo, "F_hi": F_hi, "F_nom": F_nom})
    df = pd.merge(df, env, on=["v_slip", "mu"], how="left")
    with open(RESULTS_DIR / "e14_benchmark.json", "w") as f:
        json.dump(refs, f, indent=2)
    df.to_csv(RESULTS_DIR / "e14_openloop.csv", index=False)
    # wheel step response (open-loop drive): time constant audit
    tau_val = p.T_tau
    # closed inner-loop time constant: J dw/dt = Kw (w* - w) -> tau = J/Kw
    tau_inner = p.J / p.Kw
    refs["tau_drive_lag_s"] = tau_val
    refs["tau_inner_loop_s"] = tau_inner
    with open(RESULTS_DIR / "e14_benchmark.json", "w") as f:
        json.dump(refs, f, indent=2)
    return df, refs

# ----------------------------------------------------------------------------
# E15: boundedness audit (frozen outputs only)
# ----------------------------------------------------------------------------
def e15_boundedness():
    frames = []
    for f in [RESULTS_DIR / "main_trials.csv", RESULTS_DIR / "e9_lomo_trials.csv",
              RESULTS_DIR / "e10_sweep_trials.csv", RESULTS_DIR / "e11_load_trials.csv",
              RESULTS_DIR / "e12_friction_trials.csv", RESULTS_DIR / "e13_drive_trials.csv",
              RESULTS_DIR / "e8_pid_trials.csv"]:
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
    df = pd.concat(frames, ignore_index=True)
    audit = {
        "n_trials": int(len(df)),
        "n_diverged": int(df["diverged"].sum()) if "diverged" in df else None,
        "max_pos_err": float(df["pos_err"].max()),
        "max_speed": float(df["max_speed"].max()) if "max_speed" in df else None,
        "max_wheel_rpm": float(df["max_wheel"].max()) if "max_wheel" in df else None,
    }
    # blackout recovery statistics
    if (RESULTS_DIR / "main_trials.csv").exists():
        main = pd.read_csv(RESULTS_DIR / "main_trials.csv")
        bl = main[(main.scenario == "blackout")]
        audit["blackout_pos_max"] = float(bl["pos_err"].max())
        audit["blackout_pos_mean"] = float(bl["pos_err"].mean())
    with open(RESULTS_DIR / "e15_boundedness.json", "w") as f:
        json.dump(audit, f, indent=2)
    return audit

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if "all" in which or "e8" in which:
        t0 = time.time(); e8_pid(); print(f"E8 done {time.time()-t0:.0f}s")
    if "all" in which or "e9" in which:
        t0 = time.time(); e9_lomo(); print(f"E9 done {time.time()-t0:.0f}s")
    if "all" in which or "e10" in which:
        t0 = time.time(); e10_sweep(); print(f"E10 done {time.time()-t0:.0f}s")
    if "all" in which or "e11" in which:
        t0 = time.time(); e11_load_transfer(); print(f"E11 done {time.time()-t0:.0f}s")
    if "all" in which or "e12" in which:
        t0 = time.time(); e12_friction(); print(f"E12 done {time.time()-t0:.0f}s")
    if "all" in which or "e13" in which:
        t0 = time.time(); e13_drive(); print(f"E13 done {time.time()-t0:.0f}s")
    if "all" in which or "e14" in which:
        e14_openloop(); print("E14 done")
    if "all" in which or "e15" in which:
        print(json.dumps(e15_boundedness(), indent=2))
