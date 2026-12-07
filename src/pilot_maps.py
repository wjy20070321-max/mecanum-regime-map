#!/usr/bin/env python3
"""Plot SIMULATED protocol-development maps with infeasible cells masked."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PNG = ROOT / "figures" / "pilot_regime_maps.png"
OUTPUT_PDF = ROOT / "figures" / "pilot_regime_maps.pdf"


def load_pilot_file(name: str) -> pd.DataFrame:
    generated = ROOT / "data" / "generated" / name
    frozen_pilot = ROOT / "data" / "pilot" / name
    return pd.read_csv(generated if generated.exists() else frozen_pilot)


def paired_grid(case: str, metric: str):
    data = load_pilot_file(f"case_{case}_pilot.csv")
    if case == "a":
        refinement = ROOT / "data" / "generated" / "case_a_resource_refine.csv"
        frozen_refinement = ROOT / "data" / "pilot" / "case_a_resource_refine.csv"
        if refinement.exists() or frozen_refinement.exists():
            data = pd.concat(
                [data, pd.read_csv(refinement if refinement.exists() else frozen_refinement)],
                ignore_index=True,
            )
        method_column = "method"
        first, second = "C3", "C2-S"
        metric_name = {"pose": "pos_err", "sync": "sync_rmse"}[metric]
        utilization = "bus_busy"
    else:
        method_column = "controller"
        first, second = "SYNC_AOI", "PI"
        metric_name = {"pose": "pose_error", "sync": "sync_rmse"}[metric]
        utilization = "bus_utilization"

    demands = sorted(data.demand_ratio.unique())
    resources = sorted(data.resource_ratio.unique())
    values = np.full((len(demands), len(resources)), np.nan)
    feasible = np.zeros_like(values, dtype=bool)
    for row, demand in enumerate(demands):
        for column, resource in enumerate(resources):
            cell = data[
                (data.demand_ratio == demand)
                & (data.resource_ratio == resource)
            ]
            a = cell[cell[method_column] == first].set_index("seed")
            b = cell[cell[method_column] == second].set_index("seed")
            common = sorted(set(a.index) & set(b.index))
            values[row, column] = float(
                (a.loc[common, metric_name] - b.loc[common, metric_name]).mean()
            )
            feasible[row, column] = bool(
                len(common) >= 4
                and cell[utilization].max() <= 1.0
                and cell.feedback_valid_rate.min() >= 0.95
                and cell.diverged.sum() == 0
            )
    return demands, resources, values, feasible


def draw_panel(axis, case: str, metric: str) -> None:
    demands, resources, values, feasible = paired_grid(case, metric)
    masked = np.ma.masked_where(~feasible, values)
    finite = np.abs(values[feasible])
    limit = max(float(finite.max()) if finite.size else 0.0, 1.0e-6)
    image = axis.imshow(masked, origin="lower", cmap="coolwarm", vmin=-limit,
                        vmax=limit, aspect="auto")
    axis.set_xticks(range(len(resources)), [f"{value:.2f}" for value in resources])
    axis.set_yticks(range(len(demands)), [f"{value:.2f}" for value in demands])
    axis.set_xlabel("communication resource ratio")
    axis.set_ylabel("actuation demand ratio")
    pair = "C3 - C2-S" if case == "a" else "SYNC_AOI - PI"
    name = "pose error" if metric == "pose" else "synchronization RMSE"
    axis.set_title(f"Case {case.upper()}: {pair}, {name}")
    for row in range(len(demands)):
        for column in range(len(resources)):
            if feasible[row, column]:
                axis.text(column, row, f"{values[row, column]:+.3f}",
                          ha="center", va="center", fontsize=7)
            else:
                axis.text(column, row, "X", ha="center", va="center",
                          color="0.25", fontsize=9, fontweight="bold")
    plt.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="paired mean difference")


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), constrained_layout=True)
    draw_panel(axes[0, 0], "a", "pose")
    draw_panel(axes[0, 1], "a", "sync")
    draw_panel(axes[1, 0], "b", "pose")
    draw_panel(axes[1, 1], "b", "sync")
    figure.suptitle(
        "SIMULATED protocol-development pilot (n=4 paired seeds/cell; X = not comparable)",
        fontsize=11,
    )
    figure.savefig(OUTPUT_PNG, dpi=220)
    figure.savefig(OUTPUT_PDF)
    print(f"wrote {OUTPUT_PNG}")
    print(f"wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
