#!/usr/bin/env python3
"""Plot categorical SIMULATED confirmatory regime maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "confirmatory_cell_results.csv"
OUTPUT_PNG = ROOT / "figures" / "confirmatory_regime_maps.png"
OUTPUT_PDF = ROOT / "figures" / "confirmatory_regime_maps.pdf"

CLASS_ORDER = ["not_comparable", "indeterminate", "A_better", "B_better"]
CLASS_CODE = {name: index for index, name in enumerate(CLASS_ORDER)}
CLASS_COLOR = {
    "not_comparable": "#343A40",
    "indeterminate": "#D9D9D9",
    "A_better": "#2A9D8F",
    "B_better": "#E76F51",
}
CLASS_MARK = {
    "not_comparable": "X",
    "indeterminate": "?",
    "A_better": "1",
    "B_better": "2",
}


def draw_panel(axis, data: pd.DataFrame, case: str, metric: str) -> None:
    panel = data[(data.case == case) & (data.metric == metric)].copy()
    demands = sorted(panel.demand_ratio.unique())
    resources = sorted(panel.resource_ratio.unique())
    grid = np.empty((len(demands), len(resources)), dtype=int)
    labels = np.empty(grid.shape, dtype=object)
    for row, demand in enumerate(demands):
        for column, resource in enumerate(resources):
            match = panel[
                np.isclose(panel.demand_ratio, demand)
                & np.isclose(panel.resource_ratio, resource)
            ]
            if len(match) != 1:
                raise AssertionError(
                    f"expected one result for {(case, metric, demand, resource)}"
                )
            classification = str(match.iloc[0].classification)
            grid[row, column] = CLASS_CODE[classification]
            labels[row, column] = CLASS_MARK[classification]

    cmap = ListedColormap([CLASS_COLOR[name] for name in CLASS_ORDER])
    norm = BoundaryNorm(np.arange(-0.5, len(CLASS_ORDER) + 0.5), cmap.N)
    axis.imshow(grid, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    axis.set_xticks(range(len(resources)), [f"{value:.2f}" for value in resources])
    axis.set_yticks(range(len(demands)), [f"{value:.2f}" for value in demands])
    axis.set_xlabel("communication resource ratio")
    axis.set_ylabel("actuation demand ratio")
    pair = "C3 vs C2-S" if case == "A" else "SYNC_AOI vs PI"
    metric_label = "pose error" if metric == "pose_error_m" else "synchronization RMSE"
    axis.set_title(f"Case {case}: {pair}, {metric_label}")
    for row in range(len(demands)):
        for column in range(len(resources)):
            color = "white" if grid[row, column] == CLASS_CODE["not_comparable"] else "black"
            axis.text(
                column,
                row,
                labels[row, column],
                ha="center",
                va="center",
                color=color,
                fontsize=8,
                fontweight="bold",
            )


def main() -> None:
    data = pd.read_csv(RESULTS_PATH)
    if set(data.evidence_label) != {"SIMULATED"}:
        raise AssertionError("confirmatory map input is not exclusively SIMULATED")
    if not set(data.classification).issubset(CLASS_CODE):
        raise AssertionError("unknown confirmatory classification")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), constrained_layout=True)
    draw_panel(axes[0, 0], data, "A", "pose_error_m")
    draw_panel(axes[0, 1], data, "A", "synchronization_rmse")
    draw_panel(axes[1, 0], data, "B", "pose_error_m")
    draw_panel(axes[1, 1], data, "B", "synchronization_rmse")
    legend = [
        Patch(facecolor=CLASS_COLOR["A_better"], label="1: first comparator better"),
        Patch(facecolor=CLASS_COLOR["B_better"], label="2: second comparator better"),
        Patch(facecolor=CLASS_COLOR["indeterminate"], label="?: indeterminate"),
        Patch(facecolor=CLASS_COLOR["not_comparable"], label="X: not comparable"),
    ]
    figure.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(
        "SIMULATED confirmatory regime maps (n=30 paired seeds/cell; familywise alpha=0.05)",
        fontsize=11,
    )
    figure.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"wrote {OUTPUT_PNG}")
    print(f"wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
