"""Numerical experiments for Dong et al. (2021)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        choices=("reduced", "field", "recall", "figures", "check", "validate", "all"),
    )
    task = p.parse_args().task
    if task == "check":
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "test_reproduction.py"], check=True
        )
    if task in ("reduced", "all"):
        import reduced

        reduced.run()
    if task in ("field", "recall", "all"):
        import experiments

        for experiment in ("field", "recall"):
            if task in (experiment, "all"):
                experiments.run(experiment)
    if task in ("figures", "all"):
        import plates

        plates.main()
    if task in ("validate", "all"):
        from validate import report

        report()


if __name__ == "__main__":
    main()
