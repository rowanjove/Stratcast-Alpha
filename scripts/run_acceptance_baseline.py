"""Run the isolated temporary-directory acceptance baseline and print JSON metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stratcast.compute.acceptance_baseline import run_isolated_acceptance_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated Stratcast API & compute acceptance baseline.")
    parser.add_argument("--repeats", type=int, default=7, help="Number of warm iterations per workload.")
    parser.add_argument("--sims", type=int, default=10_000, help="Simulation trials for Swiss/Pick'Em benchmarks.")
    parser.add_argument("--out", type=Path, default=None, help="Optional file path to write JSON report.")
    args = parser.parse_args()

    report = run_isolated_acceptance_baseline(n_repeats=args.repeats, sim_trials=args.sims)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
