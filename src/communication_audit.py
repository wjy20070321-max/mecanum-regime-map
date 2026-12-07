#!/usr/bin/env python3
"""Communication-only feasibility audit for both SIMULATED cases."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from diffdrive_case import Params as DiffParams
from diffdrive_case import _communication_schedule
from mecanum_v9 import Params as MecanumParams
from mecanum_v9 import SCENARIOS, _pregen_timing

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "regime_config.json"
OUTPUT_PATH = ROOT / "data" / "generated" / "communication_feasibility_audit.csv"


def mecanum_valid_rate(method: str, resource: float, seed: int):
    base = MecanumParams()
    params = replace(base, baud=base.baud * resource)
    timing = _pregen_timing(np.random.default_rng(seed), SCENARIOS["normal"], method, params)
    arrivals = timing["arrivals"]
    latest = [None] * 4
    pointer = 0
    valid = 0
    count = 0
    for t in np.arange(0.0, params.T_end, params.Tc):
        while pointer < len(arrivals) and arrivals[pointer][0] <= t + 1.0e-12:
            _, wheel, kind, sample = arrivals[pointer]
            pointer += 1
            if kind in ("vel", "full"):
                latest[wheel] = sample.t_sample
        count += 1
        if all(value is not None and t - value <= params.T_stale for value in latest):
            valid += 1
    return valid / count, timing["stats"]["bus_busy"]


def diffdrive_valid_rate(resource: float, seed: int):
    params = DiffParams()
    _, arrivals, utilization = _communication_schedule(
        np.random.default_rng(seed), resource, params
    )
    latest = [None] * 2
    pointer = 0
    valid = 0
    count = 0
    for t in np.arange(0.0, params.duration, params.control_period):
        while pointer < len(arrivals) and arrivals[pointer].arrival_time <= t + 1.0e-12:
            frame = arrivals[pointer]
            pointer += 1
            latest[frame.wheel] = frame.sample_time
        count += 1
        if all(
            value is not None and t - value <= params.stale_threshold
            for value in latest
        ):
            valid += 1
    return valid / count, utilization


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    audit = config["feasibility_audit"]
    seeds = range(audit["seed_start"], audit["seed_start"] + audit["seed_count"])
    rows = []
    for resource in audit["resource_ratios"]:
        for seed in seeds:
            for method in ("C3", "C2-S"):
                valid_rate, utilization = mecanum_valid_rate(method, resource, seed)
                rows.append(
                    {
                        "case": "A",
                        "comparator": method,
                        "resource_ratio": resource,
                        "seed": seed,
                        "feedback_valid_rate": valid_rate,
                        "bus_utilization": utilization,
                    }
                )
            valid_rate, utilization = diffdrive_valid_rate(resource, seed)
            for method in ("PI", "SYNC_AOI"):
                rows.append(
                    {
                        "case": "B",
                        "comparator": method,
                        "resource_ratio": resource,
                        "seed": seed,
                        "feedback_valid_rate": valid_rate,
                        "bus_utilization": utilization,
                    }
                )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    minimum_valid = audit["minimum_feedback_valid_rate"]
    maximum_utilization = audit["maximum_bus_utilization"]
    print(f"SIMULATED communication audit: {len(rows)} rows -> {OUTPUT_PATH}")
    for case in ("A", "B"):
        comparators = sorted({row["comparator"] for row in rows if row["case"] == case})
        for resource in audit["resource_ratios"]:
            selected = [
                row
                for row in rows
                if row["case"] == case and row["resource_ratio"] == resource
            ]
            by_method = []
            for comparator in comparators:
                values = [row for row in selected if row["comparator"] == comparator]
                mean_valid = float(np.mean([row["feedback_valid_rate"] for row in values]))
                mean_utilization = float(np.mean([row["bus_utilization"] for row in values]))
                by_method.append((comparator, mean_valid, mean_utilization))
            feasible = all(
                valid >= minimum_valid and utilization <= maximum_utilization
                for _, valid, utilization in by_method
            )
            detail = "; ".join(
                f"{name}:valid={valid:.3f},util={utilization:.3f}"
                for name, valid, utilization in by_method
            )
            print(f"Case {case} r={resource:.2f} comparable={feasible} | {detail}")


if __name__ == "__main__":
    main()

