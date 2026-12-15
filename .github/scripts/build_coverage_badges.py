#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Build Badgen endpoint documents from CI coverage reports."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from python.check_coverage import coverage_checks as python_coverage_checks


METRIC_ORDER = ("lines", "branches", "functions")
BADGE_LABELS = {
    "cpp-runtime": "c++ coverage",
    "python": "python coverage",
    "web": "web coverage",
}
WEB_SUMMARY_PATTERN = re.compile(
    r"(?m)^# all files\s*\|\s*(?P<lines>[0-9.]+)\s*"
    r"\|\s*(?P<branches>[0-9.]+)\s*"
    r"\|\s*(?P<functions>[0-9.]+)\s*\|"
)


def _coverage_checks(
    kind: str, report_path: Path, thresholds_path: Path
) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    policy = json.loads(thresholds_path.read_text(encoding="utf-8"))
    if policy.get("version") != 1:
        raise ValueError("unsupported coverage threshold schema")

    if kind == "web":
        match = WEB_SUMMARY_PATTERN.search(report_path.read_text(encoding="utf-8"))
        if match is None:
            raise ValueError("web coverage summary was not found")
        metrics = {metric: float(match.group(metric)) for metric in METRIC_ORDER}
        return {"overall": (metrics, policy["minimums"])}

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if kind == "cpp-runtime":
        return {
            segment: (report["segments"][segment], minimums)
            for segment, minimums in policy["segments"].items()
        }

    return python_coverage_checks(report, policy)


def _web_checks_failed(report_path: Path) -> bool:
    return "Web coverage checks failed." in report_path.read_text(encoding="utf-8").splitlines()


def build_badge(kind: str, report_path: Path, thresholds_path: Path) -> dict:
    """Return one Badgen HTTPS endpoint document."""
    checks = _coverage_checks(kind, report_path, thresholds_path)
    passed = True
    for metrics, minimums in checks.values():
        if set(metrics) != set(minimums):
            raise ValueError("coverage metrics do not match configured thresholds")
        passed &= all(metrics[metric] + 1e-9 >= minimum for metric, minimum in minimums.items())
    if kind == "web" and _web_checks_failed(report_path):
        passed = False
    # Keep the published percentage comparable across releases.
    displayed, _ = checks["runtime" if kind == "cpp-runtime" else "overall"]
    return {
        "subject": BADGE_LABELS[kind],
        "status": f"{displayed['lines']:.2f}%",
        "color": "4c1" if passed else "e05d44",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kind", choices=tuple(BADGE_LABELS), required=True
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            build_badge(args.kind, args.report, args.thresholds),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        checks = _coverage_checks(args.kind, args.report, args.thresholds)
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            summary.write(f"### {BADGE_LABELS[args.kind]}\n\n")
            summary.write("| Scope | Metric | Coverage | Minimum | Result |\n| --- | --- | ---: | ---: | --- |\n")
            for scope, (metrics, minimums) in checks.items():
                for metric in METRIC_ORDER:
                    if metric in metrics:
                        passed = metrics[metric] + 1e-9 >= minimums[metric]
                        summary.write(f"| {scope} | {metric} | {metrics[metric]:.2f}% | {minimums[metric]:.2f}% | "
                                      f"{'Pass' if passed else 'Below threshold'} |\n")
            if args.kind == "web":
                summary.write("\nThese totals cover all first-party browser scripts. "
                              "CI also checks individual protected scripts and changed lines.\n")
                if _web_checks_failed(args.report):
                    summary.write("\n**Web checks failed.** See the web test log for details.\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
