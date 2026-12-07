#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mecanum_v9.py — Dual-rate Mecanum wheel synchronization simulation model.

Implements a frozen parameter set, model equations, communication timing model,
and controller factor matrix. Units: wheel speed rad/s inside
the dynamics, rpm at the controller/communication layer, wheel position in
revolutions, chassis twist nu = [vx, vy, rz] in body frame.

New in v9 (extension experiments E8-E13):
  * B0-PID baseline (E8)
  * C3 leave-one-mechanism-out variants (E9)
  * scaled trajectory families (E10)
  * quasi-static longitudinal load transfer (E11)
  * anisotropic / Stribeck / smooth-saturation friction structures (E12)
  * second-order (electrical + mechanical) drive with back-EMF (E13)

All random streams are seeded per-trial; plant heterogeneity is shared across
methods under the same seed (pairing unit = seed).
"""
from __future__ import annotations

import os as _os
_DEBUG = {}
if _os.environ.get("MEC_DEBUG"):
    _DEBUG["esyn"] = []


import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

RPM = 60.0 / (2.0 * math.pi)          # rad/s -> rpm
RADPS = 2.0 * math.pi / 60.0          # rpm -> rad/s

# ----------------------------------------------------------------------------
# Frozen parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    dt: float = 1e-3                  # integration step [s]
    Tc: float = 10e-3                 # control period [s]
    T_end: float = 15.0               # task duration [s]
    t_primary: float = 13.0           # primary endpoint [s]
    Rw: float = 0.050                 # wheel radius [m]
    l: float = 0.320                  # half-length + half-width [m]
    m: float = 18.0                   # mass [kg]
    Iz: float = 1.10                  # yaw inertia [kg m^2]
    J: float = 0.018                  # nominal wheel inertia [kg m^2]
    bi: float = 0.0025                # wheel viscous friction [N m s/rad]
    Kw: float = 0.090                 # drive-loop gain [N m s/rad]
    tau_max: float = 1.80             # torque limit [N m]
    dx: float = 5.0                   # chassis x damping [N s/m]
    dy: float = 7.0                   # chassis y damping [N s/m]
    dpsi: float = 0.35                # yaw damping [N m s]
    T_tau: float = 0.018              # torque lag [s]
    kt: float = 0.12                  # torque constant [N m/A]
    ks: float = 38.0                  # slip stiffness [N s/m]
    mu: float = 0.65                  # friction coefficient
    q_omega: float = 0.1              # velocity quantization [rpm]
    N_enc: int = 4096                 # encoder counts/rev
    V_nom: float = 12.0               # nominal bus voltage [V]
    V_min: float = 10.4               # minimum bus voltage [V]
    Rs: float = 0.085                 # series resistance [ohm]
    Tv: float = 10e-3                 # velocity frame period [s]
    Tp: float = 30e-3                 # position frame period [s]
    Tf: float = 20e-3                 # full-state frame period [s]
    T_stale: float = 25e-3            # stale threshold [s]
    T_turn: float = 0.45e-3           # bus turnaround [s]
    baud: float = 115200.0            # line rate [bps]
    bits_per_byte: int = 10
    payload_v: int = 9                # velocity frame payload [B]
    payload_p: int = 11               # position frame payload [B]
    payload_f: int = 35               # full-state frame payload [B]
    omega_max_nom: float = 165.0      # nominal wheel speed limit [rpm]
    tau_L: float = 0.38               # load disturbance [N m]
    tau_L_win: Tuple[float, float] = (9.0, 10.5)
    # controller (frozen)
    Kc: float = 0.16
    Kd_min: float = 0.05
    Kd_max: float = 0.28
    Kr: float = 4.5                   # residual gain [rpm/rev]
    rl: float = 0.015                 # residual low threshold [rev]
    rh: float = 0.080                 # residual high threshold [rev]
    esyn_span: float = 0.20
    rho_active: float = 4.0           # active wheel threshold [rpm]
    acc_clip: float = 900.0           # extrapolation accel clip [rpm/s]
    # measurement noise (declared, v9 freeze)
    sigma_v: float = 0.20             # velocity noise [rpm]
    sigma_p: float = 1.0e-4           # position noise [rev]
    # normal additional delay upper bound [s] (Table 2, J = 0.25 ms)
    jitter_nom: float = 0.25e-3
    # load transfer (E11)
    h_cg: float = 0.15                # CoG height [m] (declared assumption)
    L_wb: float = 0.32                # wheelbase [m] (declared assumption)
    # E13 electrical constants (declared assumptions)
    tau_e: float = 0.5e-3             # electrical time constant [s]
    ke: float = 0.012                 # back-EMF constant [V s/rad]
    R_arm: float = 0.5                # armature resistance [ohm]

H = np.array([
    [1.0, -1.0, -0.320],
    [1.0,  1.0,  0.320],
    [1.0,  1.0, -0.320],
    [1.0, -1.0,  0.320],
])                                    # inverse kinematics rows (l filled below)

def build_H(l: float) -> np.ndarray:
    Hh = np.array([
        [1.0, -1.0, -l],
        [1.0,  1.0,  l],
        [1.0,  1.0, -l],
        [1.0, -1.0,  l],
    ])
    return Hh

# ----------------------------------------------------------------------------
# Reference trajectory (Table 4)
# ----------------------------------------------------------------------------
def ref_trajectory_segments() -> List[Tuple[float, float, Tuple[float, float, float]]]:
    """[(t_start, t_end, (vx, vy, rz)), ...] — common feasible task trajectory."""
    return [
        (0.0,  1.0, (0.00, 0.00, 0.00)),
        (1.0,  3.0, (0.35, 0.00, 0.00)),
        (3.0,  5.0, (0.00, 0.20, 0.00)),
        (5.0,  7.0, (0.00, 0.00, 0.30)),
        (7.0, 13.0, (0.30, 0.18, 0.30)),
        (13.0, 15.0, (0.00, 0.00, 0.00)),
    ]

def reference_pose(t: float, scale: float = 1.0) -> Tuple[float, float, float]:
    """Exact integrated reference pose (world frame) at time t.

    Piecewise-constant twist: within a segment psi(t) = psi0 + rz*t, and the
    body-frame velocity is rotated by the *instantaneous* yaw (closed form).
    """
    x = y = psi = 0.0
    for (t0, t1, (vx, vy, rz)) in ref_trajectory_segments():
        if t <= t0:
            break
        dt = min(t, t1) - t0
        vx, vy, rz = scale * vx, scale * vy, scale * rz
        if abs(rz) < 1e-12:
            c, s = math.cos(psi), math.sin(psi)
            x += (c * vx - s * vy) * dt
            y += (s * vx + c * vy) * dt
        else:
            # int_0^dt cos(psi+rz*u) du = (sin(psi+rz*dt)-sin(psi))/rz
            # int_0^dt sin(psi+rz*u) du = (cos(psi)-cos(psi+rz*dt))/rz
            sc = (math.sin(psi + rz * dt) - math.sin(psi)) / rz
            ss = (math.cos(psi) - math.cos(psi + rz * dt)) / rz
            x += vx * sc - vy * ss
            y += vx * ss + vy * sc
        psi += rz * dt
    return x, y, psi

def reference_nu(t: float, scale: float = 1.0) -> np.ndarray:
    for (t0, t1, (vx, vy, rz)) in reversed(ref_trajectory_segments()):
        if t >= t0:
            return np.array([scale * vx, scale * vy, scale * rz])
    return np.zeros(3)

# ----------------------------------------------------------------------------
# Scenario definitions (Table 5)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    name: str
    mu: float = 0.65
    mass: float = 18.0
    Iz: float = 1.10
    p_loss: float = 0.0
    jitter_max: float = 0.25e-3
    blackout: Optional[Tuple[float, float]] = None

SCENARIOS: Dict[str, Scenario] = {
    "normal":      Scenario("normal"),
    "low_fric":    Scenario("low_fric",    mu=0.08),
    "high_mass":   Scenario("high_mass",   mass=24.0, Iz=1.5),
    "high_jitter": Scenario("high_jitter", jitter_max=15e-3),
    "loss5":       Scenario("loss5",       p_loss=0.05),
    "blackout":    Scenario("blackout",    blackout=(9.4, 9.7)),
}

# ----------------------------------------------------------------------------
# Communication pre-generation
# ----------------------------------------------------------------------------
@dataclass
class Sample:
    t_sample: float      # sampling instant
    t_arrive: float      # arrival instant (after service + extra delay)
    value: float = 0.0   # quantized + noisy velocity [rpm]
    value_pos: float = 0.0  # quantized + noisy position [rev] (full-state frames)
    stale: bool = False  # rejected as stale at arrival processing

def _truncnorm(rng, mean, sd, lo, hi, n=4):
    out = np.empty(n)
    for i in range(n):
        while True:
            v = rng.normal(mean, sd)
            if lo <= v <= hi:
                out[i] = v
                break
    return out

def pregen_communication(rng, scen: Scenario, method: str, T_end: float,
                         p: Params, wheel_state_fn) -> Tuple[Dict, Dict, Dict[str, float]]:
    """Pre-generate all communication events for one trial.

    Returns (vel_events, pos_events, stats) where each event dict maps
    wheel index -> list[Sample]. The bus service is simulated exactly:
    frames are queued at their sampling instant on a shared two-wheel FIFO
    bus and served at the line rate plus turnaround; additional delay is
    superimposed on arrival and does not occupy the bus.
    """
    full_state = method == "C2-S"
    wheels_per_bus = [[0, 1], [2, 3]]     # front bus, rear bus
    events = {0: [], 1: [], 2: [], 3: []}  # all frames per wheel

    # schedule sampling instants
    if full_state:
        period = p.Tf
        kinds = ["full"] * 4
    else:
        pass

    # build raw events: (t_sample, wheel, kind, bus)
    raw = []
    if full_state:
        n = int(round(T_end / p.Tf)) + 1
        for k in range(n):
            t = k * p.Tf
            for w in range(4):
                raw.append((t, w, "full", wheels_per_bus[w // 2][0] if False else w // 2))
    else:
        nv = int(round(T_end / p.Tv)) + 1
        for k in range(nv):
            t = k * p.Tv
            for w in range(4):
                raw.append((t, w, "vel", w // 2))
        np_ = int(round(T_end / p.Tp)) + 1
        for k in range(np_):
            t = k * p.Tp
            for w in range(4):
                raw.append((t, w, "pos", w // 2))
    raw.sort(key=lambda e: (e[0], e[2] != "pos", e[1]))  # pos after vel at same instant

    # blackout: samples inside the blackout window are dropped
    blk = scen.blackout

    # loss decisions + service simulation per bus
    line = {"vel": p.payload_v, "pos": p.payload_p, "full": p.payload_f}
    service_time = {k: v * p.bits_per_byte / p.baud + p.T_turn for k, v in line.items()}
    bus_free = {0: 0.0, 1: 0.0}
    frames = {0: [], 1: []}
    for (t_s, w, kind, bus) in raw:
        # packet-loss decision happens before enqueueing
        if blk is not None and blk[0] <= t_s < blk[1]:
            continue
        if scen.p_loss > 0.0 and rng.random() < scen.p_loss:
            continue
        frames[bus].append((t_s, w, kind))

    total_bus_busy = {0: 0.0, 1: 0.0}
    for bus, fl in frames.items():
        t_free = 0.0
        for (t_s, w, kind) in fl:
            st = max(t_free, t_s)                    # queue at sampling instant
            serv = service_time[kind]
            t_free = st + serv
            total_bus_busy[bus] += serv
            extra = rng.uniform(0.0, scen.jitter_max)
            # measurement taken at t_s (quantized + noisy)
            val = wheel_state_fn(w, kind, t_s, rng)
            events[w].append(Sample(t_s, t_free + extra, val))

    # stale rejection: process arrivals in order; a frame whose sample time is
    # older than an already-received frame of the same wheel+kind is stale
    all_frames = []
    for w in range(4):
        for s in events[w]:
            all_frames.append((s.t_arrive, w, s))
    all_frames.sort(key=lambda e: e[0])
    latest = {(w, k): -1.0 for w in range(4) for k in ("vel", "full", "pos")}
    n_stale = 0
    for (_, w, s) in all_frames:
        for k in ("vel", "full", "pos"):
            pass
        # a full-state frame carries both; treat kinds separately below
    # classify kind per sample by re-walking frames
    kind_of = {}
    for bus, fl in frames.items():
        for (t_s, w, kind) in fl:
            kind_of[(w, t_s)] = kind
    for (_, w, s) in all_frames:
        kind = kind_of[(w, s.t_sample)]
        key = (w, kind if kind != "full" else "full")
        if s.t_sample < latest.get((w, "vel"), -1.0) and kind == "vel":
            pass
        # simpler: stale if an already-arrived frame of same wheel carries a
        # newer sample time
    # redo cleanly
    latest = {}
    stale_count = 0
    for (_, w, s) in all_frames:
        kind = kind_of[(w, s.t_sample)]
        kmap = {"vel": "vel", "pos": "pos", "full": "vel"}  # full-state updates velocity channel
        chan = kmap[kind]
        if (w, chan) in latest and s.t_sample < latest[(w, chan)]:
            s.stale = True
            stale_count += 1
        else:
            latest[(w, chan)] = s.t_sample
            if kind == "full":
                latest[(w, "pos")] = s.t_sample

    vel_events = {w: [] for w in range(4)}
    pos_events = {w: [] for w in range(4)}
    for w in range(4):
        for s in events[w]:
            kind = kind_of[(w, s.t_sample)]
            if kind == "vel":
                vel_events[w].append(s)
            elif kind == "pos":
                pos_events[w].append(s)
            else:  # full-state frame carries both channels
                vel_events[w].append(s)
                pos_events[w].append(s)

    stats = {
        "bus_busy": float(np.mean([total_bus_busy[0] / T_end, total_bus_busy[1] / T_end])),
        "stale_ratio": stale_count / max(1, len(all_frames)),
    }
    return vel_events, pos_events, stats

# ----------------------------------------------------------------------------
# Trial simulation
# ----------------------------------------------------------------------------
@dataclass
class TrialResult:
    pos_err: float
    head_err: float
    sync_rmse: float
    track_rmse: float
    limit_rate: float
    effort: float = 0.0
    slip_integral: float = 0.0
    sat_frac: float = 0.0
    age_v_mean: float = 0.0
    age_p_mean: float = 0.0
    age_v_p95: float = 0.0
    age_p_p95: float = 0.0
    stale_ratio: float = 0.0
    queue_delay_mean: float = 0.0
    bus_busy: float = 0.0
    max_pos_err: float = 0.0
    max_speed: float = 0.0
    max_wheel_rpm: float = 0.0
    diverged: bool = False
    blackout_recovery: Optional[float] = None
    sync_n_rec: int = 0
    ctrl_n_rec: int = 0
    feedback_valid_n_rec: int = 0

METHODS = ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N", "B0",
           "C3-R0", "C3-NG", "C3-KF", "C3-NX"]

def simulate_trial(method: str, scen: Scenario, seed: int,
                   traj_scale: float = 1.0,
                   p: Optional[Params] = None,
                   load_transfer: bool = False,
                   friction_variant: str = "baseline",
                   drive_variant: str = "first-order",
                   pid_gains: Optional[Tuple[float, float, float]] = None,
                   collect_timeseries: bool = False) -> TrialResult:
    """Run one 15 s trial of the frozen model."""
    p = p or Params()
    Hm = build_H(p.l)
    m = scen.mass
    Iz = scen.Iz
    mu = scen.mu
    rng = np.random.default_rng(seed)

    # --- per-wheel heterogeneity (shared across methods under same seed) ---
    f_in = _truncnorm(rng, 1.0, 0.08, 0.80, 1.20)
    f_trq = _truncnorm(rng, 1.0, 0.04, 0.90, 1.10)
    f_fric = _truncnorm(rng, 1.0, 0.06, 0.85, 1.15)
    mu_i = mu * f_fric

    # wheel/chassis state
    omega = np.zeros(4)               # rad/s
    tau = np.zeros(4)                 # N m
    i_arm = np.zeros(4)               # A (E13 second-order drive)
    nu = np.zeros(3)                  # body twist
    pose = np.array([0.0, 0.0, 0.0])  # world x, y, psi
    theta = np.zeros(4)               # wheel position [rev]

    # nominal reference (frozen per trajectory scale)
    def omega_nom_rpm(t: float) -> np.ndarray:
        nu_ref = reference_nu(t, traj_scale)
        return (p.RPM_scale if False else 60.0 / (2.0 * math.pi * p.Rw)) * (Hm @ nu_ref)

    # theta_nom integration (rev) precomputed at control instants on the fly
    theta_nom = np.zeros(4)           # integrated nominal wheel position [rev]

    # communication pre-generation: wheel_state_fn captures the true state at
    # sampling instants. Because frames are pre-generated BEFORE the run, we
    # evaluate measurements by re-simulating?  No: we need the true state at
    # sampling time, which depends on the closed-loop run.  Two-pass approach
    # is expensive; instead we generate measurement VALUES during the run.
    # => pre-generate only the *schedule* (arrival times), and fill values at
    # the sampling instant during the main loop.

    # --- schedule pre-generation (loss/jitter/service) ---
    # We need a wheel_state_fn placeholder; we pre-generate timing with dummy
    # values and patch values during the run at sampling time.
    timing = _pregen_timing(rng, scen, method, p)

    # controller state
    integ = np.zeros(4)               # B0-PID integrator
    e_prev = np.zeros(4)
    vel_hist = {w: [] for w in range(4)}   # last two (t, rpm) samples per wheel
    pos_hist = {w: [] for w in range(4)}

    # metrics accumulators
    sync_sq = 0.0; sync_n = 0
    track_sq = 0.0; track_n = 0
    limit_count = 0; ctrl_count = 0
    effort_acc = 0.0
    slip_acc = 0.0; slip_n = 0
    sat_steps = 0; sat_total = 0
    age_v_list = []; age_p_list = []
    ts = {"t": [], "pos_err": [], "nu": []} if collect_timeseries else None
    pose13 = None                       # pose snapshot at the primary endpoint
    max_speed_run = 0.0                 # running envelope of |nu|
    max_wheel_run = 0.0                 # running envelope of wheel rpm
    max_pos_run = 0.0                   # running envelope of position error
    feedback_valid_count = 0            # all wheel-velocity channels are fresh
    blackout_excursion = 0.0            # peak pos err during/after blackout

    n_steps = int(round(p.T_end / p.dt))
    t = 0.0
    V_bus = p.V_nom
    omega_lim_rpm = p.omega_max_nom
    nu_dot_prev = np.zeros(3)
    blackout_end_seen = None
    pre_blackout_pos_err = None
    arrivals = timing["arrivals"]
    arr_ptr = 0

    for k in range(n_steps):
        t = k * p.dt

        # ---- sampling events at this instant: capture measurement values ----
        # (the frame VALUE is fixed at the sampling instant; it only becomes
        #  available to the controller at its ARRIVAL instant t_arrive)
        for s in timing["frames_at"].get(round(t, 6), []):
            w, kind, sample = s
            if kind in ("vel", "full"):
                v_rpm = omega[w] * RPM + rng.normal(0.0, p.sigma_v)
                sample.value = round(v_rpm / p.q_omega) * p.q_omega
            if kind in ("pos", "full"):
                th = theta[w] + rng.normal(0.0, p.sigma_p)
                sample.value_pos = round(th * p.N_enc) / p.N_enc

        # ---- frame arrivals: deliver captured values to the controller ----
        while arr_ptr < len(arrivals) and arrivals[arr_ptr][0] <= t + 1e-12:
            (_, w, kind, sample) = arrivals[arr_ptr]
            arr_ptr += 1
            if sample.stale:
                continue
            if kind in ("vel", "full"):
                vel_hist[w].append((sample.t_sample, sample.value))
                if len(vel_hist[w]) > 2:
                    vel_hist[w].pop(0)
            if kind in ("pos", "full"):
                pos_hist[w].append((sample.t_sample, sample.value_pos))
                if len(pos_hist[w]) > 2:
                    pos_hist[w].pop(0)

        # ---- control instant ----
        is_ctrl = abs((t / p.Tc) - round(t / p.Tc)) < 1e-9 and t < p.T_end
        omega_nom = omega_nom_rpm(t)
        # nominal wheel position integration (rectangular, control-rate)
        if is_ctrl:
            theta_nom += omega_nom * (p.Tc / 60.0)

        if is_ctrl:
            ctrl_count += 1
            active = np.abs(omega_nom) >= p.rho_active

            # feedback freshness + extrapolation
            omega_hat = np.zeros(4); vel_valid = np.zeros(4, dtype=bool)
            theta_hat = np.zeros(4); pos_valid = np.zeros(4, dtype=bool)
            for w in range(4):
                if vel_hist[w]:
                    (t1, v1) = vel_hist[w][-1]
                    age = t - t1
                    if age <= p.T_stale:
                        a = 0.0
                        if len(vel_hist[w]) >= 2:
                            (t0, v0) = vel_hist[w][-2]
                            if t1 > t0:
                                a = (v1 - v0) / (t1 - t0)
                                a = max(-p.acc_clip, min(p.acc_clip, a))
                        if method in ("C0", "C1", "C2-A"):
                            omega_hat[w] = v1          # no extrapolation
                        elif method == "C3-NX":
                            omega_hat[w] = v1          # LOMO: extrapolation off
                        else:
                            omega_hat[w] = v1 + a * age
                        vel_valid[w] = True
                        age_v_list.append(age)
                    else:
                        omega_hat[w] = v1
                if pos_hist[w]:
                    (t1, th1) = pos_hist[w][-1]
                    age = t - t1
                    if age <= 2.0 * p.T_stale:
                        pv = 0.0
                        if len(pos_hist[w]) >= 2:
                            (t0, th0) = pos_hist[w][-2]
                            if t1 > t0:
                                pv = (th1 - th0) / (t1 - t0)   # rev/s
                        if method in ("C0", "C1", "C2-A"):
                            theta_hat[w] = th1
                        else:
                            theta_hat[w] = th1 + pv * age
                        pos_valid[w] = True
                        age_p_list.append(age)
                    else:
                        theta_hat[w] = th1

            if vel_valid.all():
                feedback_valid_count += 1

            # synchronization error (active wheels only)
            if active.sum() >= 2 and vel_valid[active].all():
                rho = omega_hat[active] / omega_nom[active]
                rho_bar = rho.mean()
                e_syn = np.zeros(4)
                e_syn[active] = rho_bar - rho
            else:
                e_syn = None

            # corrections
            c = np.zeros(4)
            if e_syn is not None:
                if method == "C1":
                    c = np.sign(omega_nom) * p.Kc * np.abs(omega_nom) * e_syn
                elif method in ("C2", "C2-S", "C2-A"):
                    Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * np.clip(
                        np.abs(e_syn) / p.esyn_span, 0.0, 1.0)
                    c = np.sign(omega_nom) * Ki * np.abs(omega_nom) * e_syn
                elif method in ("C3", "C3-N", "C3-R0", "C3-NG", "C3-KF", "C3-NX"):
                    if method == "C3-KF":
                        Ki = np.full(4, p.Kd_max)
                    else:
                        Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * np.clip(
                            np.abs(e_syn) / p.esyn_span, 0.0, 1.0)
                    c = np.sign(omega_nom) * Ki * np.abs(omega_nom) * e_syn
                    # position-residual term
                    e_pos = theta_nom - theta_hat
                    q = np.clip((np.abs(e_pos) - p.rl) / (p.rh - p.rl), 0.0, 1.0)
                    g = np.clip(0.65 * np.abs(e_syn) / p.esyn_span + 0.35 * q, 0.0, 1.0)
                    if method == "C3-R0":
                        pass                                   # residual off
                    elif method == "C3-NG":
                        c = c + p.Kr * e_pos                   # gating forced to 1
                    else:
                        c = c + g * p.Kr * e_pos
                    # invalid position feedback disables the residual only
                    if not pos_valid.all():
                        c = np.sign(omega_nom) * Ki * np.abs(omega_nom) * e_syn
                elif method == "B0":
                    kp, ki, kd = pid_gains or (0.1, 0.2, 0.01)
                    e = omega_nom - omega_hat
                    integ += e * p.Tc
                    c = kp * e + ki * integ + kd * (e - e_prev) / p.Tc
                    e_prev = e
            # invalid velocity feedback => zero correction (all coupling methods)
            if e_syn is None:
                c = np.zeros(4)

            # record sync/track metrics (active wheels, valid feedback)
            if e_syn is not None:
                if _os.environ.get('MEC_DEBUG'):
                    _DEBUG['esyn'].append((t, float(np.max(np.abs(e_syn[active])))))
                sync_sq += float(np.mean(e_syn[active] ** 2)); sync_n += 1
                # Table 1: tracking error is against the ACTUAL wheel speed
                track = (omega[active] * RPM - omega_nom[active]) / np.abs(omega_nom[active])
                track_sq += float(np.mean(track ** 2)); track_n += 1

            # command limiting
            z = omega_nom + c
            if method == "C3-N":
                z = np.clip(z, -p.omega_max_nom, p.omega_max_nom)
            else:
                mz = np.max(np.abs(z))
                if mz > p.omega_max_nom:
                    z = z * (p.omega_max_nom / mz)
            # bus-proxy instantaneous limit
            z = np.sign(z) * np.minimum(np.abs(z), omega_lim_rpm)
            if np.any(np.abs(omega_nom + c) >= p.omega_max_nom - 1e-9):
                limit_count += 1
            omega_cmd_rpm = z
        else:
            omega_cmd_rpm = omega_cmd_rpm if k > 0 else omega_nom_rpm(t)
            # nominal scaling also applies between control instants (zero-order hold)

        # ---- drive layer + dynamics (explicit Euler) ----
        omega_star = omega_cmd_rpm * RADPS
        if drive_variant == "first-order":
            tau_cmd = np.clip(f_trq * p.Kw * (omega_star - omega), -p.tau_max, p.tau_max)
            tau = tau + p.dt / p.T_tau * (tau_cmd - tau)
        else:  # second-order (electrical + mechanical) drive with back-EMF (E13)
            V_cmd = np.clip(f_trq * p.Kw * (omega_star - omega),
                            -p.tau_max, p.tau_max) / p.kt * p.R_arm
            i_ss = (V_cmd - p.ke * omega) / p.R_arm
            i_ss = np.clip(i_ss, -p.tau_max / p.kt, p.tau_max / p.kt)
            decay = math.exp(-p.dt / p.tau_e)
            i_arm = i_ss + (i_arm - i_ss) * decay
            tau_new = p.kt * i_arm
            tau = tau + p.dt / p.T_tau * (tau_new - tau)

        # slip force
        v_slip = p.Rw * omega - Hm @ nu
        N_i = np.full(4, m * 9.81 / 4.0)
        if load_transfer:
            # quasi-static longitudinal load transfer from previous-step ax
            ax = nu_dot_prev[0]
            dN = m * ax * p.h_cg / p.L_wb
            N_i = N_i + np.array([-1.0, -1.0, +1.0, +1.0]) * dN / 2.0
            N_i = np.maximum(N_i, 0.10 * m * 9.81 / 4.0)
        F = np.zeros(4)
        F_vec_xy = np.zeros((4, 2))    # planar force vectors (anisotropic variant)
        if friction_variant == "anisotropic":
            # orthotropic roller contact (Manzl-type structure, declared probe):
            # roller-axis orthotropy modeled as reduced LATERAL force transfer
            # (factor r_aniso), wheel-plane (longitudinal) channel unchanged;
            # yaw coupling unchanged. Declared structural sensitivity probe,
            # not a calibrated orthotropic contact model.
            r_aniso = 2.0
            for w in range(4):
                F[w] = _clip(p.ks * v_slip[w], -mu_i[w] * N_i[w], mu_i[w] * N_i[w])
            Fch = Hm.T @ F
            Fch[1] = Fch[1] / r_aniso
        else:
            for w in range(4):
                if friction_variant in ("baseline",):
                    F[w] = _clip(p.ks * v_slip[w], -mu_i[w] * N_i[w], mu_i[w] * N_i[w])
                elif friction_variant == "stribeck":
                    vs = abs(v_slip[w])
                    Fsat = mu_i[w] * N_i[w] * (1.0 + 0.2 * math.exp(-vs / 0.05))
                    F[w] = _clip(p.ks * v_slip[w], -Fsat, Fsat)
                elif friction_variant == "smooth":
                    Fsat = mu_i[w] * N_i[w]
                    F[w] = Fsat * math.tanh(p.ks * v_slip[w] / Fsat)
                else:
                    raise ValueError(friction_variant)
            Fch = Hm.T @ F

        # load disturbance
        tau_L_vec = np.zeros(4)
        if p.tau_L_win[0] <= t < p.tau_L_win[1]:
            sgn = 1.0 if abs(omega[1]) < 1.0 else math.copysign(1.0, omega[1])
            tau_L_vec[1] = p.tau_L * sgn

        # wheel dynamics
        omega_dot = (tau - p.bi * omega - p.Rw * F - tau_L_vec) / (f_in * p.J)
        omega = omega + p.dt * omega_dot
        theta = theta + omega * RPM * p.dt / 60.0    # rad/s -> rev/s -> rev

        # chassis dynamics (Fch computed in the slip-force block)
        nu_dot = np.array([
            (Fch[0] + m * nu[1] * nu[2] - p.dx * nu[0]) / m,
            (Fch[1] - m * nu[0] * nu[2] - p.dy * nu[1]) / m,
            (Fch[2] - p.dpsi * nu[2]) / Iz,
        ])
        nu_dot_prev = nu_dot.copy()
        nu = nu + p.dt * nu_dot
        # world-frame pose integration
        cpsi, spsi = math.cos(pose[2]), math.sin(pose[2])
        pose = pose + p.dt * np.array([
            nu[0] * cpsi - nu[1] * spsi,
            nu[0] * spsi + nu[1] * cpsi,
            nu[2],
        ])

        # bus proxy for next step
        I_bus = float(np.sum(np.abs(tau)) / p.kt)
        V_bus = max(p.V_min, p.V_nom - p.Rs * I_bus)
        omega_lim_rpm = p.omega_max_nom * (V_bus / p.V_nom)

        # effort / slip / saturation metrics
        effort_acc += float(np.sum(np.abs(tau))) * p.dt
        slip_acc += float(np.sum(np.abs(v_slip))) * p.dt; slip_n += 1
        sat_total += 1
        if np.any(np.abs(v_slip) * p.ks > mu_i * N_i * (1 - 1e-9)):
            sat_steps += 1

        # running envelopes + primary-endpoint snapshot
        max_speed_run = max(max_speed_run, float(np.max(np.abs(nu))))
        max_wheel_run = max(max_wheel_run, float(np.max(np.abs(omega)) * RPM))
        if k % 10 == 0:
            xr_, yr_, _ = reference_pose(t, traj_scale)
            max_pos_run = max(max_pos_run, math.hypot(pose[0] - xr_, pose[1] - yr_))
        if abs(t - p.t_primary) < p.dt / 2:
            pose13 = pose.copy()
        if collect_timeseries and (k % 10 == 0):
            xr, yr, psir = reference_pose(t, traj_scale)
            ts["t"].append(t)
            ts["pos_err"].append(math.hypot(pose[0] - xr, pose[1] - yr))
            ts["nu"].append(nu.copy())

        # blackout bookkeeping: peak excursion in [t_bl_start, t_bl_end + 1.5 s]
        if scen.blackout:
            xr, yr, _ = reference_pose(t, traj_scale)
            pe = math.hypot(pose[0] - xr, pose[1] - yr)
            if t < scen.blackout[0]:
                pre_blackout_pos_err = pe
            elif t < scen.blackout[1] + 1.5:
                blackout_excursion = max(blackout_excursion, pe)

    # ---- endpoints (primary endpoint: 13 s snapshot) ----
    if pose13 is None:
        pose13 = pose.copy()
    xr, yr, psir = reference_pose(p.t_primary, traj_scale)
    pos_err = math.hypot(pose13[0] - xr, pose13[1] - yr)
    head_err = abs(pose13[2] - psir)

    return TrialResult(
        pos_err=pos_err,
        head_err=head_err,
        sync_rmse=math.sqrt(sync_sq / max(1, sync_n)),
        track_rmse=math.sqrt(track_sq / max(1, track_n)),
        limit_rate=limit_count / max(1, ctrl_count),
        effort=effort_acc,
        slip_integral=slip_acc / max(1, slip_n),
        sat_frac=sat_steps / max(1, sat_total),
        age_v_mean=float(np.mean(age_v_list)) if age_v_list else 0.0,
        age_p_mean=float(np.mean(age_p_list)) if age_p_list else 0.0,
        age_v_p95=float(np.percentile(age_v_list, 95)) if age_v_list else 0.0,
        age_p_p95=float(np.percentile(age_p_list, 95)) if age_p_list else 0.0,
        stale_ratio=timing["stats"]["stale_ratio"],
        queue_delay_mean=timing["stats"]["queue_delay"],
        bus_busy=timing["stats"]["bus_busy"],
        max_pos_err=max_pos_run,
        max_speed=max_speed_run,
        max_wheel_rpm=max_wheel_run,
        diverged=bool(max_speed_run > 5.0 or max_wheel_run > 3.0 * p.omega_max_nom
                      or not math.isfinite(pos_err)),
        blackout_recovery=blackout_excursion if scen.blackout else None,
        sync_n_rec=sync_n, ctrl_n_rec=ctrl_count,
        feedback_valid_n_rec=feedback_valid_count,
    )

def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

# ----------------------------------------------------------------------------
# Timing pre-generation (schedule + loss + jitter + service), values filled in-run
# ----------------------------------------------------------------------------
def _pregen_timing(rng, scen: Scenario, method: str, p: Params):
    full_state = method == "C2-S"
    wheels_per_bus = [[0, 1], [2, 3]]
    raw = []
    if full_state:
        n = int(round(p.T_end / p.Tf)) + 1
        for k in range(n):
            t = k * p.Tf
            for w in range(4):
                raw.append((t, w, "full"))
    else:
        nv = int(round(p.T_end / p.Tv)) + 1
        for k in range(nv):
            t = k * p.Tv
            for w in range(4):
                raw.append((t, w, "vel"))
        np_ = int(round(p.T_end / p.Tp)) + 1
        for k in range(np_):
            t = k * p.Tp
            for w in range(4):
                raw.append((t, w, "pos"))
    raw.sort(key=lambda e: (round(e[0], 6), e[2] != "pos", e[1]))

    blk = scen.blackout
    payload = {"vel": p.payload_v, "pos": p.payload_p, "full": p.payload_f}
    service = {k: v * p.bits_per_byte / p.baud + p.T_turn for k, v in payload.items()}
    frames_per_bus = {0: [], 1: []}
    for (t_s, w, kind) in raw:
        if blk is not None and blk[0] <= t_s < blk[1]:
            continue
        if scen.p_loss > 0.0 and rng.random() < scen.p_loss:
            continue
        frames_per_bus[w // 2].append((t_s, w, kind))

    samples = []           # all admitted frames
    total_busy = {0: 0.0, 1: 0.0}
    for bus, fl in frames_per_bus.items():
        t_free = 0.0
        for (t_s, w, kind) in fl:
            st = max(t_free, t_s)
            serv = service[kind]
            t_free = st + serv
            total_busy[bus] += serv
            extra = rng.uniform(0.0, scen.jitter_max)
            samples.append((t_free + extra, t_s, w, kind))

    # stale rejection by arrival order
    samples.sort(key=lambda e: e[0])
    latest = {}
    stale_count = 0
    all_frames = []
    for (t_arr, t_s, w, kind) in samples:
        chan_v = (w, "vel"); chan_p = (w, "pos")
        is_stale = False
        if kind == "vel":
            if chan_v in latest and t_s < latest[chan_v]:
                is_stale = True
        elif kind == "pos":
            if chan_p in latest and t_s < latest[chan_p]:
                is_stale = True
        else:
            if chan_v in latest and t_s < latest[chan_v]:
                is_stale = True
        if is_stale:
            stale_count += 1
        else:
            latest[chan_v] = t_s
            if kind in ("full", "pos"):
                latest[chan_p] = t_s
        s = Sample(t_s, t_arr, 0.0, is_stale)
        all_frames.append((t_s, w, kind, s))

    # index frames by sampling instant for value filling + arrival queue
    frames_at = {}
    queue_delays = []
    arrivals = []
    for (t_s, w, kind, s) in all_frames:
        key = round(t_s, 6)
        frames_at.setdefault(key, []).append((w, kind, s))
        queue_delays.append(s.t_arrive - t_s)
        arrivals.append((s.t_arrive, w, kind, s))
    arrivals.sort(key=lambda e: e[0])

    stats = {
        "bus_busy": float(np.mean([total_busy[0] / p.T_end, total_busy[1] / p.T_end])),
        "stale_ratio": stale_count / max(1, len(all_frames)),
        "queue_delay": float(np.mean(queue_delays)),
    }
    return {"frames_at": frames_at, "arrivals": arrivals, "stats": stats}

# keep an alias used inside simulate_trial
def _pregen_communication(*a, **k):
    return _pregen_timing(*a, **k)

if __name__ == "__main__":
    # quick smoke test
    r = simulate_trial("C3", SCENARIOS["normal"], seed=1)
    print("C3 normal seed1:", r.pos_err, r.head_err, r.sync_rmse, r.track_rmse, r.limit_rate)
    r = simulate_trial("C2-S", SCENARIOS["normal"], seed=1)
    print("C2-S normal seed1:", r.pos_err, r.head_err, r.sync_rmse, r.track_rmse, r.limit_rate)
