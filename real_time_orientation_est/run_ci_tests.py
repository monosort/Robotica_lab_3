"""Repeat the three Task 5 recordings for each CI coefficient."""
import argparse
from pathlib import Path

from simulation import main as simulate

DATA = Path(__file__).resolve().parents[1] / "tests_data" / "henrique"
CASES = [
    ("optimized_aquisition_rest_2.csv", 0, (0, 0, 0)),
    ("wave_optimized_aquisition_1.csv", 3, (99.33, -83.21, 0)),
    ("punch_optimized_aquisition_2.csv", 0, (1.61, -0.26, 0)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acc-model", choices=("vector", "magnitude"), default="vector")
    args = parser.parse_args()
    for filename, skip, initial in CASES:
        for alpha in (0, 0.5, 1):
            simulate(["--file", str(DATA / filename), "--M", "5",
                      "--skip", str(skip), "--initial", *map(str, initial),
                      "--alpha", str(alpha), "--acc-model", args.acc_model,
                      "--offline", "--no-show"])


if __name__ == "__main__":
    main()
