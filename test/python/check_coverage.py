#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Enforce Python coverage thresholds overall and for each package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_THRESHOLDS = Path(__file__).with_name("coverage-thresholds.json")


def _metrics(totals: dict) -> dict[str, float]:
    def percentage(covered: str, total: str) -> float:
        return totals[covered] * 100.0 / totals[total] if totals[total] else 0.0

    return {
        "lines": percentage("covered_lines", "num_statements"),
        "branches": percentage("covered_branches", "num_branches"),
    }


def coverage_checks(report: dict, policy: dict) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    """Pair each scope's weighted coverage with its own minimums."""
    results = {"overall": (_metrics(report["totals"]), policy["minimums"])}
    for package, minimums in policy["packages"].items():
        counts = dict.fromkeys(("covered_lines", "num_statements", "covered_branches", "num_branches"), 0)
        for name, file in report["files"].items():
            if Path(name).is_relative_to(package):
                for key in counts:
                    counts[key] += file["summary"][key]
        results[Path(package).name] = (_metrics(counts), minimums)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("coverage", type=Path)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    args = parser.parse_args()

    report = json.loads(args.coverage.read_text(encoding="utf-8"))
    policy = json.loads(args.thresholds.read_text(encoding="utf-8"))
    if policy.get("version") != 1:
        raise ValueError("unsupported Python coverage threshold schema")

    failures = []
    for scope, (actual, minimums) in coverage_checks(report, policy).items():
        label = "Python coverage" if scope == "overall" else scope
        print(f"{label}: " + ", ".join(f"{metric} {value:.2f}%" for metric, value in actual.items()))
        for metric, minimum in minimums.items():
            if actual[metric] + 1e-9 < minimum:
                failures.append(f"{scope}.{metric}: {actual[metric]:.2f}% < {minimum:.2f}%")
    if failures:
        print("Python coverage threshold not met:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("Python coverage thresholds satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
