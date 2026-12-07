#!/usr/bin/env python3
"""Feasibility-aware max-t analysis for frozen confirmatory trials."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "regime_config.json"
DATA_DIR = ROOT / "data" / "confirmatory"
PILOT_DIR = ROOT / "data" / "pilot"
REPORT_PATH = ROOT / "reports" / "confirmatory_cell_results.csv"
SUMMARY_PATH = ROOT / "reports" / "confirmatory_summary.json"


def feasibility_table(config):
    audit = pd.read_csv(PILOT_DIR / "communication_feasibility_audit.csv")
    grouped = audit.groupby(["case", "resource_ratio"]).agg(
        minimum_valid_rate=("feedback_valid_rate", "min"),
        maximum_utilization=("bus_utilization", "max"),
    )
    grouped["feasible"] = (
        (grouped.minimum_valid_rate >= config["feasibility_audit"]["minimum_feedback_valid_rate"])
        & (grouped.maximum_utilization <= config["feasibility_audit"]["maximum_bus_utilization"])
    )
    return grouped


def max_t_intervals(differences, alpha, replicates, rng):
    n, cells = differences.shape
    means = differences.mean(axis=0)
    standard_errors = differences.std(axis=0, ddof=1) / np.sqrt(n)
    maxima = np.empty(replicates)
    batch_size = 250
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        indices = rng.integers(0, n, size=(stop - start, n))
        samples = differences[indices, :]
        bootstrap_means = samples.mean(axis=1)
        bootstrap_se = samples.std(axis=1, ddof=1) / np.sqrt(n)
        t_values = np.zeros_like(bootstrap_means)
        np.divide(
            bootstrap_means - means,
            bootstrap_se,
            out=t_values,
            where=bootstrap_se > 1.0e-15,
        )
        maxima[start:stop] = np.max(np.abs(t_values), axis=1)
    critical = float(np.quantile(maxima, 1.0 - alpha, method="higher"))
    return means, means - critical * standard_errors, means + critical * standard_errors, critical


def analyze_case(case, config, feasible):
    if case == "A":
        data = pd.read_csv(DATA_DIR / "case_a_trials.csv")
        method_column = "method"
        first, second = config["case_a"]["primary_pair"]
        metrics = {"pose_error_m": "pos_err", "synchronization_rmse": "sync_rmse"}
        boundary = config["confirmatory_campaign"]["case_a_boundary_check_ratio"]
    else:
        data = pd.read_csv(DATA_DIR / "case_b_trials.csv")
        method_column = "controller"
        first, second = config["case_b"]["primary_pair"]
        metrics = {"pose_error_m": "pose_error", "synchronization_rmse": "sync_rmse"}
        boundary = config["confirmatory_campaign"]["case_b_boundary_check_ratio"]

    if set(data.evidence_label.unique()) != {"SIMULATED"}:
        raise AssertionError(f"Case {case} contains a non-SIMULATED evidence label")
    cells = sorted({(float(d), float(r)) for d, r in zip(data.demand_ratio, data.resource_ratio)})
    feasible_cells = [cell for cell in cells if bool(feasible.loc[(case, cell[1]), "feasible"])]
    seeds = sorted(data.seed.unique())
    analysis = config["primary_analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"] + (0 if case == "A" else 1))
    output_rows = []
    summary = {"case": case, "n_seeds": len(seeds), "metrics": {}}

    for public_metric, column in metrics.items():
        matrix = []
        for demand, resource in feasible_cells:
            cell = data[(data.demand_ratio == demand) & (data.resource_ratio == resource)]
            a = cell[cell[method_column] == first].set_index("seed")
            b = cell[cell[method_column] == second].set_index("seed")
            if list(a.loc[seeds].index) != seeds or list(b.loc[seeds].index) != seeds:
                raise AssertionError(f"Case {case} incomplete paired seeds at {(demand, resource)}")
            matrix.append((a.loc[seeds, column] - b.loc[seeds, column]).to_numpy())
        differences = np.column_stack(matrix)
        means, lower, upper, critical = max_t_intervals(
            differences,
            analysis["familywise_alpha"],
            analysis["max_t_bootstrap_replicates"],
            rng,
        )
        margin = analysis["practical_margins"][public_metric]
        counts = {"A_better": 0, "B_better": 0, "indeterminate": 0}
        for index, (demand, resource) in enumerate(feasible_cells):
            if upper[index] < -margin:
                classification = "A_better"
            elif lower[index] > margin:
                classification = "B_better"
            else:
                classification = "indeterminate"
            counts[classification] += 1
            output_rows.append(
                {
                    "case": case,
                    "first_comparator": first,
                    "second_comparator": second,
                    "metric": public_metric,
                    "demand_ratio": demand,
                    "resource_ratio": resource,
                    "n": len(seeds),
                    "mean_difference": means[index],
                    "simultaneous_ci_low": lower[index],
                    "simultaneous_ci_high": upper[index],
                    "practical_margin": margin,
                    "classification": classification,
                    "evidence_label": "SIMULATED",
                }
            )
        summary["metrics"][public_metric] = {
            "max_t_critical": critical,
            "familywise_alpha": analysis["familywise_alpha"],
            "practical_margin": margin,
            "cell_counts": counts,
        }

    for demand, resource in cells:
        if bool(feasible.loc[(case, resource), "feasible"]):
            continue
        for public_metric in metrics:
            output_rows.append(
                {
                    "case": case,
                    "first_comparator": first,
                    "second_comparator": second,
                    "metric": public_metric,
                    "demand_ratio": demand,
                    "resource_ratio": resource,
                    "n": len(seeds),
                    "mean_difference": np.nan,
                    "simultaneous_ci_low": np.nan,
                    "simultaneous_ci_high": np.nan,
                    "practical_margin": analysis["practical_margins"][public_metric],
                    "classification": "not_comparable",
                    "evidence_label": "SIMULATED",
                }
            )
    summary["boundary_check_resource_ratio"] = boundary
    return output_rows, summary


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    feasible = feasibility_table(config)
    rows = []
    summaries = []
    for case in ("A", "B"):
        case_rows, case_summary = analyze_case(case, config, feasible)
        rows.extend(case_rows)
        summaries.append(case_summary)
    pd.DataFrame(rows).sort_values(
        ["case", "metric", "demand_ratio", "resource_ratio"]
    ).to_csv(REPORT_PATH, index=False)
    summary = {
        "protocol_version": config["protocol_version"],
        "evidence_label": "SIMULATED",
        "cases": summaries,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {REPORT_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

