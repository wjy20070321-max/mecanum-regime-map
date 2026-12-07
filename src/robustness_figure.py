#!/usr/bin/env python3
"""Plot the SIMULATED Case A refined transition-zone audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "robustness_config.json"
RESULTS_PATH = ROOT / "reports" / "case_a_refined_cell_results.csv"
OUTPUT_PNG = ROOT / "figures" / "case_a_transition_zone_audit.png"
OUTPUT_PDF = ROOT / "figures" / "case_a_transition_zone_audit.pdf"


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = pd.read_csv(RESULTS_PATH)
    if set(data.evidence_label) != {"SIMULATED"}:
        raise AssertionError("transition-zone figure input is not SIMULATED")
    margin = config["practical_margin"]
    resources = config["resource_ratios"]

    figure, axes = plt.subplots(1, len(resources), figsize=(10.4, 3.5), sharey=True,
                                constrained_layout=True)
    for axis, resource in zip(axes, resources):
        panel = data[np.isclose(data.resource_ratio, resource)].sort_values("demand_ratio")
        x = panel.demand_ratio.to_numpy()
        mean = panel.mean_difference.to_numpy()
        low = panel.simultaneous_ci_low.to_numpy()
        high = panel.simultaneous_ci_high.to_numpy()
        axis.axhspan(-margin, margin, color="#D9D9D9", alpha=0.8,
                    label="practical-equivalence band")
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.fill_between(x, low, high, color="#457B9D", alpha=0.25,
                          label="simultaneous 95% interval")
        axis.plot(x, mean, color="#1D3557", marker="o", linewidth=1.5,
                  label="paired mean difference")
        for _, row in panel.iterrows():
            mark = {"A_better": "1", "B_better": "2", "indeterminate": "?"}[
                row.classification
            ]
            axis.annotate(mark, (row.demand_ratio, row.mean_difference),
                          xytext=(0, 7), textcoords="offset points", ha="center",
                          fontsize=8, fontweight="bold")
        axis.set_title(f"resource ratio = {resource:.2f}")
        axis.set_xlabel("actuation demand ratio")
        axis.set_xticks(x)
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", color="0.9", linewidth=0.6)
    axes[0].set_ylabel("C3 - C2-S synchronization RMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(
        "SIMULATED Case A transition-zone audit (n=30 paired seeds/cell)",
        fontsize=11,
    )
    figure.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"wrote {OUTPUT_PNG}")
    print(f"wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
