#!/usr/bin/env python3
"""Fast integrity checks for the independent Case B simulator."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diffdrive_case import CONTROLLERS, base_peak_rpm, simulate_trial  # noqa: E402


def main() -> None:
    source = (ROOT / "src" / "diffdrive_case.py").read_text(encoding="utf-8")
    assert "mecanum_v9" not in source.lower()
    assert 50.0 < base_peak_rpm() < 180.0

    outputs = {}
    for controller in CONTROLLERS:
        first = simulate_trial(controller, 1.0, 1.0, 20270101)
        second = simulate_trial(controller, 1.0, 1.0, 20270101)
        assert first == second, f"{controller} is not deterministic per seed"
        assert not first.diverged
        assert math.isfinite(first.pose_error) and first.pose_error > 0.0
        assert math.isfinite(first.sync_rmse) and first.sync_rmse >= 0.0
        assert 0.0 <= first.limit_rate <= 1.0
        assert 0.0 <= first.feedback_valid_rate <= 1.0
        outputs[controller] = first

    assert outputs["PI"] != outputs["SYNC_AOI"]
    print("Case B checks passed: independent source, deterministic seeds, finite trials")


if __name__ == "__main__":
    main()
