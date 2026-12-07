#!/usr/bin/env python3
"""Check frozen protocol invariants before confirmatory runs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads(
        (ROOT / "experiments" / "regime_config.json").read_text(encoding="utf-8")
    )
    assert config["protocol_version"].startswith("1.0-freeze-")
    assert config["evidence_label"] == "SIMULATED"
    pilot_seeds = set(config["pilot"]["seeds"])
    campaign = config["confirmatory_campaign"]
    validation_seeds = set(
        range(
            campaign["validation_seed_start"],
            campaign["validation_seed_start"] + campaign["validation_seed_count"],
        )
    )
    audit = config["feasibility_audit"]
    audit_seeds = set(range(audit["seed_start"], audit["seed_start"] + audit["seed_count"]))
    assert pilot_seeds.isdisjoint(validation_seeds)
    assert audit_seeds.isdisjoint(validation_seeds)
    assert campaign["case_a_boundary_check_ratio"] < 0.70
    assert campaign["case_b_boundary_check_ratio"] < 0.25
    analysis = config["primary_analysis"]
    assert analysis["max_t_bootstrap_replicates"] >= 10000
    assert analysis["practical_margins"]["pose_error_m"] == 0.01
    assert analysis["practical_margins"]["synchronization_rmse"] == 0.005
    assert config["case_a"]["primary_pair"] == ["C3", "C2-S"]
    assert config["case_b"]["primary_pair"] == ["SYNC_AOI", "PI"]
    print("protocol config checks passed: frozen axes, disjoint seeds, fixed analysis")


if __name__ == "__main__":
    main()

