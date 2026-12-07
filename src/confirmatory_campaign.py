#!/usr/bin/env python3
"""Run frozen confirmatory campaigns. All outputs are SIMULATED."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict, replace
from multiprocessing import Pool, freeze_support
from pathlib import Path

from campaign import run_one
from diffdrive_case import Params as DiffParams
from diffdrive_case import simulate_trial as simulate_diffdrive
from experiments import peak_demand_rpm
from mecanum_v9 import Params as MecanumParams

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "regime_config.json"
OUTPUT_DIR = ROOT / "data" / "confirmatory"


def _config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _seeds(config):
    campaign = config["confirmatory_campaign"]
    return range(
        campaign["validation_seed_start"],
        campaign["validation_seed_start"] + campaign["validation_seed_count"],
    )


def _write_atomic(path: Path, rows, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite frozen output: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _case_a_job(job):
    method, demand, resource, seed, protocol_version = job
    base = MecanumParams()
    scale = demand * base.omega_max_nom / peak_demand_rpm(1.0)
    params = replace(base, baud=base.baud * resource)
    row = run_one(
        (method, "normal", seed, {"traj_scale": scale, "p": params})
    )
    row.update(
        {
            "case": "A",
            "evidence_label": "SIMULATED",
            "protocol_version": protocol_version,
            "demand_ratio": demand,
            "resource_ratio": resource,
            "trajectory_scale": scale,
        }
    )
    return row


def _case_b_job(job):
    controller, demand, resource, seed, protocol_version, gains = job
    params = DiffParams(
        kp=gains["kp"],
        ki=gains["ki"],
        sync_gain=gains["sync_gain"],
        acceleration_clip=gains["acceleration_clip_rpm_per_s"],
    )
    row = asdict(simulate_diffdrive(controller, demand, resource, seed, params))
    row.update(
        {
            "case": "B",
            "evidence_label": "SIMULATED",
            "protocol_version": protocol_version,
        }
    )
    return row


def _run_with_progress(worker, jobs, workers: int, label: str):
    rows = []
    total = len(jobs)
    started = time.time()
    with Pool(processes=workers) as pool:
        for index, row in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            rows.append(row)
            if index % 250 == 0 or index == total:
                elapsed = time.time() - started
                print(
                    f"{label}: {index}/{total} trials, elapsed={elapsed:.1f}s",
                    flush=True,
                )
    return rows


def run_case_a(config, workers: int, force: bool) -> Path:
    campaign = config["confirmatory_campaign"]
    jobs = [
        (method, demand, resource, seed, config["protocol_version"])
        for demand in campaign["demand_ratios"]
        for resource in campaign["case_a_resource_ratios"]
        for seed in _seeds(config)
        for method in config["case_a"]["primary_pair"]
    ]
    rows = _run_with_progress(_case_a_job, jobs, workers, "Case A")
    rows.sort(key=lambda row: (row["demand_ratio"], row["resource_ratio"], row["seed"], row["method"]))
    path = OUTPUT_DIR / "case_a_trials.csv"
    _write_atomic(path, rows, force)
    return path


def run_case_b(config, workers: int, force: bool) -> Path:
    campaign = config["confirmatory_campaign"]
    gains = config["case_b"]["controller_gains"]
    jobs = [
        (controller, demand, resource, seed, config["protocol_version"], gains)
        for demand in campaign["demand_ratios"]
        for resource in campaign["case_b_resource_ratios"]
        for seed in _seeds(config)
        for controller in config["case_b"]["primary_pair"]
    ]
    rows = _run_with_progress(_case_b_job, jobs, workers, "Case B")
    rows.sort(key=lambda row: (row["demand_ratio"], row["resource_ratio"], row["seed"], row["controller"]))
    path = OUTPUT_DIR / "case_b_trials.csv"
    _write_atomic(path, rows, force)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("A", "B", "all"), default="all")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    config = _config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    if args.case in ("A", "all"):
        outputs.append(run_case_a(config, args.workers, args.force))
    if args.case in ("B", "all"):
        outputs.append(run_case_b(config, args.workers, args.force))
    for output in outputs:
        print(f"wrote frozen SIMULATED output: {output}", flush=True)


if __name__ == "__main__":
    freeze_support()
    main()

