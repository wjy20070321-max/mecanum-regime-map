#!/usr/bin/env python3
"""Analyze boundary occurrence and grid stability for the Case A refinement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from confirmatory_analysis import max_t_intervals

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "robustness_config.json"
DATA_PATH = ROOT / "data" / "confirmatory" / "case_a_refined_trials.csv"
COARSE_PATH = ROOT / "reports" / "confirmatory_cell_results.csv"
CELL_PATH = ROOT / "reports" / "case_a_refined_cell_results.csv"
SUMMARY_PATH = ROOT / "reports" / "case_a_boundary_robustness.json"


def classify(lower: float, upper: float, margin: float) -> str:
    if upper < -margin:
        return "A_better"
    if lower > margin:
        return "B_better"
    return "indeterminate"


def validate_and_matrix(data: pd.DataFrame, config: dict):
    expected_seeds = list(
        range(config["seed_start"], config["seed_start"] + config["seed_count"])
    )
    expected_rows = (
        len(config["demand_ratios"])
        * len(config["resource_ratios"])
        * len(expected_seeds)
        * len(config["comparators"])
    )
    if len(data) != expected_rows:
        raise AssertionError(f"expected {expected_rows} rows, found {len(data)}")
    if set(data.evidence_label) != {"SIMULATED"}:
        raise AssertionError("refinement data are not exclusively SIMULATED")
    if set(data.protocol_version) != {config["protocol_version"]}:
        raise AssertionError("refinement protocol version mismatch")
    keys = ["demand_ratio", "resource_ratio", "seed", "method"]
    if data.duplicated(keys).any():
        raise AssertionError("duplicate refinement trial keys")
    if data.diverged.astype(bool).any():
        raise AssertionError("refinement contains divergent trials")
    if not np.isfinite(data[["sync_rmse", "pos_err"]].to_numpy()).all():
        raise AssertionError("refinement contains non-finite primary metrics")

    first, second = config["comparators"]
    cells = [
        (float(demand), float(resource))
        for resource in config["resource_ratios"]
        for demand in config["demand_ratios"]
    ]
    differences = []
    for demand, resource in cells:
        cell = data[
            np.isclose(data.demand_ratio, demand)
            & np.isclose(data.resource_ratio, resource)
        ]
        a = cell[cell.method == first].set_index("seed")
        b = cell[cell.method == second].set_index("seed")
        if set(a.index) != set(expected_seeds) or set(b.index) != set(expected_seeds):
            raise AssertionError(f"incomplete paired cell {(demand, resource)}")
        differences.append(
            (a.loc[expected_seeds, "sync_rmse"] - b.loc[expected_seeds, "sync_rmse"]).to_numpy()
        )
    return cells, np.column_stack(differences), expected_seeds


def bootstrap_boundary(differences, cells, config):
    rng = np.random.default_rng(config["bootstrap_seed"] + 1)
    replicates = config["bootstrap_replicates"]
    margin = config["practical_margin"]
    resources = config["resource_ratios"]
    locations = {str(resource): [] for resource in resources}
    occurrences = {str(resource): 0 for resource in resources}
    n = differences.shape[0]
    for _ in range(replicates):
        means = differences[rng.integers(0, n, size=n), :].mean(axis=0)
        for resource in resources:
            indexed = [
                (demand, means[index])
                for index, (demand, cell_resource) in enumerate(cells)
                if np.isclose(cell_resource, resource)
            ]
            states = ["A" if value < -margin else "B" if value > margin else "I" for _, value in indexed]
            candidates = []
            for index in range(len(indexed) - 1):
                if {states[index], states[index + 1]} == {"A", "B"}:
                    candidates.append((indexed[index][0] + indexed[index + 1][0]) / 2.0)
            if candidates:
                occurrences[str(resource)] += 1
                locations[str(resource)].extend(candidates)

    output = {}
    for resource in resources:
        key = str(resource)
        values = np.asarray(locations[key], dtype=float)
        output[key] = {
            "adjacent_opposing_state_probability": occurrences[key] / replicates,
            "location_median": float(np.median(values)) if values.size else None,
            "location_interval_95": (
                [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
                if values.size
                else None
            ),
        }
    return output


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = pd.read_csv(DATA_PATH)
    cells, differences, seeds = validate_and_matrix(data, config)
    rng = np.random.default_rng(config["bootstrap_seed"])
    means, lower, upper, critical = max_t_intervals(
        differences,
        config["familywise_alpha"],
        config["bootstrap_replicates"],
        rng,
    )
    rows = []
    for index, (demand, resource) in enumerate(cells):
        rows.append(
            {
                "case": "A",
                "metric": config["metric"],
                "demand_ratio": demand,
                "resource_ratio": resource,
                "n": len(seeds),
                "mean_difference": means[index],
                "simultaneous_ci_low": lower[index],
                "simultaneous_ci_high": upper[index],
                "practical_margin": config["practical_margin"],
                "classification": classify(lower[index], upper[index], config["practical_margin"]),
                "evidence_label": "SIMULATED",
            }
        )
    refined = pd.DataFrame(rows)
    refined.to_csv(CELL_PATH, index=False)

    coarse = pd.read_csv(COARSE_PATH)
    coarse = coarse[
        (coarse.case == "A")
        & (coarse.metric == config["metric"])
        & coarse.demand_ratio.isin(config["coarse_reference_demands"])
        & coarse.resource_ratio.isin(config["resource_ratios"])
    ][["demand_ratio", "resource_ratio", "classification"]].rename(
        columns={"classification": "coarse_classification"}
    )
    anchors = refined[refined.demand_ratio.isin(config["coarse_reference_demands"])][
        ["demand_ratio", "resource_ratio", "classification"]
    ].rename(columns={"classification": "refined_classification"})
    comparison = coarse.merge(anchors, on=["demand_ratio", "resource_ratio"], validate="one_to_one")
    agreement = float((comparison.coarse_classification == comparison.refined_classification).mean())
    direct_reversals = int(
        comparison.apply(
            lambda row: {row.coarse_classification, row.refined_classification}
            == {"A_better", "B_better"},
            axis=1,
        ).sum()
    )

    zones = {}
    for resource in config["resource_ratios"]:
        panel = refined[np.isclose(refined.resource_ratio, resource)].sort_values("demand_ratio")
        b_demands = panel.loc[panel.classification == "B_better", "demand_ratio"]
        a_demands = panel.loc[panel.classification == "A_better", "demand_ratio"]
        if len(b_demands) and len(a_demands) and b_demands.max() < a_demands.min():
            low = float(b_demands.max())
            high = float(a_demands.min())
            zones[str(resource)] = {"lower": low, "upper": high, "width": high - low}
        else:
            zones[str(resource)] = None

    rule = config["grid_stability"]
    widths = [zone["width"] for zone in zones.values() if zone is not None]
    stable = (
        agreement >= rule["minimum_classification_agreement"]
        and direct_reversals <= rule["maximum_direct_reversals"]
        and bool(widths)
        and max(widths) <= rule["maximum_transition_zone_width"]
    )
    summary = {
        "protocol_version": config["protocol_version"],
        "evidence_label": "SIMULATED",
        "n_seeds": len(seeds),
        "n_trials": len(data),
        "max_t_critical": critical,
        "classification_counts": refined.classification.value_counts().to_dict(),
        "coarse_anchor_agreement": agreement,
        "direct_opposing_reversals": direct_reversals,
        "certified_transition_zones": zones,
        "bootstrap_boundary": bootstrap_boundary(differences, cells, config),
        "grid_stability_rule": rule,
        "grid_stability_pass": stable,
        "interpretation_rule": (
            "No exact boundary is claimed when adjacent certified states are not opposing; "
            "the certified transition zone is reported instead."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {CELL_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
