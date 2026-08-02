"""Run every analysis stage in the order used by the manuscript."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
STAGES = [
    "01_data_cleaning.py",
    "02_baseline_equivalence.py",
    "03_manipulation_check.py",
    "04_reliability_validity.py",
    "05_main_effects_ttest.py",
    "06_information_type_anova.py",
    "07_mediation.py",
    "08_moderated_mediation.py",
    "09_robustness.py",
    "pretest_validation.py",
]


def main() -> None:
    for stage in STAGES:
        print(f"\n=== {stage} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / stage)], cwd=ROOT, check=True)
    print(f"\nAll results are in {ROOT / 'results'}")


if __name__ == "__main__":
    main()
