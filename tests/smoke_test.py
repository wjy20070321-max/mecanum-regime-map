#!/usr/bin/env python3
"""Fast smoke test: import the model and run one trial end to end."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mecanum_v9 import SCENARIOS, simulate_trial  # noqa: E402


def main() -> None:
    result = simulate_trial("C0", SCENARIOS["normal"], 20260901)
    assert not result.diverged
    assert result.pos_err > 0
    assert result.max_wheel_rpm > 0
    print("smoke test passed: one simulated trial completed")


if __name__ == "__main__":
    main()
