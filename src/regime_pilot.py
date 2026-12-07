#!/usr/bin/env python3
"""Run the protocol-development pilot for independent Case B."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from diffdrive_case import simulate_trial

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "regime_config.json"
OUTPUT_PATH = ROOT / "data" / "generated" / "case_b_pilot.csv"


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    pilot = config["pilot"]
    records = []
    for demand in pilot["demand_ratios"]:
        for resource in pilot["resource_ratios"]:
            for seed in pilot["seeds"]:
                for controller in config["case_b"]["primary_pair"]:
                    result = simulate_trial(controller, demand, resource, seed)
                    records.append(asdict(result))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"SIMULATED Case B pilot: {len(records)} trials -> {OUTPUT_PATH}")
    for demand in pilot["demand_ratios"]:
        for resource in pilot["resource_ratios"]:
            selected = [
                record
                for record in records
                if record["demand_ratio"] == demand
                and record["resource_ratio"] == resource
            ]
            by_seed = {}
            for record in selected:
                by_seed.setdefault(record["seed"], {})[record["controller"]] = record
            pose_differences = [
                pair["SYNC_AOI"]["pose_error"] - pair["PI"]["pose_error"]
                for pair in by_seed.values()
            ]
            sync_differences = [
                pair["SYNC_AOI"]["sync_rmse"] - pair["PI"]["sync_rmse"]
                for pair in by_seed.values()
            ]
            print(
                f"d={demand:.2f} r={resource:.2f} "
                f"pose_diff={np.mean(pose_differences):+.5f} "
                f"sync_diff={np.mean(sync_differences):+.5f}"
            )


if __name__ == "__main__":
    main()

