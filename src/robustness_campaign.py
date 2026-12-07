#!/usr/bin/env python3
"""Run the frozen local grid-refinement audit for Case A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from confirmatory_campaign import _case_a_job, _run_with_progress, _write_atomic

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "robustness_config.json"
OUTPUT_PATH = ROOT / "data" / "confirmatory" / "case_a_refined_trials.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seeds = range(config["seed_start"], config["seed_start"] + config["seed_count"])
    jobs = [
        (method, demand, resource, seed, config["protocol_version"])
        for demand in config["demand_ratios"]
        for resource in config["resource_ratios"]
        for seed in seeds
        for method in config["comparators"]
    ]
    rows = _run_with_progress(_case_a_job, jobs, args.workers, "Case A refinement")
    rows.sort(
        key=lambda row: (
            row["demand_ratio"],
            row["resource_ratio"],
            row["seed"],
            row["method"],
        )
    )
    _write_atomic(OUTPUT_PATH, rows, args.force)
    print(f"wrote frozen SIMULATED output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
