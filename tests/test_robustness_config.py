#!/usr/bin/env python3
"""Check that the post-confirmatory robustness protocol is frozen and disjoint."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
primary = json.loads((ROOT / "experiments" / "regime_config.json").read_text(encoding="utf-8"))
robust = json.loads((ROOT / "experiments" / "robustness_config.json").read_text(encoding="utf-8"))

validation = set(
    range(
        primary["confirmatory_campaign"]["validation_seed_start"],
        primary["confirmatory_campaign"]["validation_seed_start"]
        + primary["confirmatory_campaign"]["validation_seed_count"],
    )
)
robust_seeds = set(range(robust["seed_start"], robust["seed_start"] + robust["seed_count"]))
assert validation.isdisjoint(robust_seeds)
assert set(robust["coarse_reference_demands"]).issubset(robust["demand_ratios"])
assert len(set(robust["demand_ratios"]) - set(robust["coarse_reference_demands"])) == 3
assert robust["comparators"] == primary["case_a"]["primary_pair"]
assert robust["bootstrap_replicates"] >= 10000
assert robust["grid_stability"]["minimum_classification_agreement"] == 0.90
print("robustness config checks passed: frozen refinement and disjoint seeds")
