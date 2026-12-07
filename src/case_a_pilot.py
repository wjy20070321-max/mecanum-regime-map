#!/usr/bin/env python3
"""Run the protocol-development two-axis pilot for Mecanum Case A."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from campaign import run_jobs
from experiments import peak_demand_rpm
from mecanum_v9 import Params

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "regime_config.json"
OUTPUT_PATH = ROOT / "data" / "generated" / "case_a_pilot.csv"
PRIMARY_PAIR = ("C3", "C2-S")


def trajectory_scale(demand_ratio: float, p: Params) -> float:
    return demand_ratio * p.omega_max_nom / peak_demand_rpm(1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    pilot = config["pilot"]
    resources = (
        [0.35, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70]
        if args.refine
        else pilot["resource_ratios"]
    )
    output_path = (
        ROOT / "data" / "generated" / "case_a_resource_refine.csv"
        if args.refine
        else OUTPUT_PATH
    )
    base = Params()
    jobs = []
    cell_metadata = []
    for demand in pilot["demand_ratios"]:
        scale = trajectory_scale(demand, base)
        for resource in resources:
            params = replace(base, baud=base.baud * resource)
            for seed in pilot["seeds"]:
                for method in PRIMARY_PAIR:
                    jobs.append(
                        (
                            method,
                            "normal",
                            seed,
                            {"traj_scale": scale, "p": params},
                        )
                    )
                    cell_metadata.append((demand, resource, scale))

    records = run_jobs(jobs)
    for record, (demand, resource, scale) in zip(records, cell_metadata):
        record["demand_ratio"] = demand
        record["resource_ratio"] = resource
        record["trajectory_scale"] = scale

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"SIMULATED Case A pilot: {len(records)} trials -> {output_path}")
    for demand in pilot["demand_ratios"]:
        for resource in resources:
            selected = [
                record
                for record in records
                if record["demand_ratio"] == demand
                and record["resource_ratio"] == resource
            ]
            by_seed = {}
            for record in selected:
                by_seed.setdefault(record["seed"], {})[record["method"]] = record
            pose_differences = [
                pair["C3"]["pos_err"] - pair["C2-S"]["pos_err"]
                for pair in by_seed.values()
            ]
            sync_differences = [
                pair["C3"]["sync_rmse"] - pair["C2-S"]["sync_rmse"]
                for pair in by_seed.values()
            ]
            failures = sum(record["diverged"] for record in selected)
            print(
                f"d={demand:.2f} r={resource:.2f} "
                f"pose_diff={np.mean(pose_differences):+.5f} "
                f"sync_diff={np.mean(sync_differences):+.5f} "
                f"diverged={failures}"
            )


if __name__ == "__main__":
    main()
