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
    if task == "all":
        # Independent processes isolate BrainPy's global simulation time step.
        from concurrent.futures import ThreadPoolExecutor

        def run_task(name):
            subprocess.run([sys.executable, __file__, name], check=True)

        workers = int(os.environ.get("ACANN_WORKERS", "1"))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_task, ("field", "recall", "reduced")))
    if task == "reduced":
        import reduced

        reduced.run()
    if task in ("field", "recall"):
        import experiments

        experiments.run(task)
    if task in ("figures", "all"):
        import plates

        plates.main()
    if task in ("validate", "all"):
        from validate import report

        report()


if __name__ == "__main__":
    main()
