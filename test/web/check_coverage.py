#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Check module attribution, protected web modules, and changed lines in Node's LCOV report."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


SCRIPTS = Path("docs/web/assets/js")
METRICS = {"lines": "L", "branches": "BR", "functions": "FN"}


def read_lcov(report: Path) -> dict[Path, dict]:
    files = {}
    for record in report.read_text(encoding="utf-8").split("end_of_record"):
        counts = {}
        hits = {}
        source = None
        for line in record.splitlines():
            key, _, value = line.partition(":")
            if key == "SF":
                source = Path(value)
            elif key == "DA":
                number, count, *_ = value.split(",")
                hits[int(number)] = int(count)
            elif key in {"LH", "LF", "BRH", "BRF", "FNH", "FNF"}:
                counts[key] = int(value)
        if source is not None:
            if source in files:
                raise ValueError(f"Duplicate coverage record for {source}")
            files[source] = {**counts, "hits": hits}
    return files


def changed_lines(base: str, path: Path) -> set[int]:
    diff = subprocess.check_output(
        ["git", "diff", "--no-color", "--no-ext-diff", "--unified=0", base, "--", str(path)],
        text=True,
    )
    lines = set()
    for start, count in re.findall(r"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@", diff, re.M):
        lines.update(range(int(start), int(start) + int(count or 1)))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("lcov", type=Path)
    parser.add_argument("protected", nargs="+", type=Path)
    args = parser.parse_args()
    policy = json.loads(Path(__file__).with_name("coverage-thresholds.json").read_text(encoding="utf-8"))
    files = read_lcov(args.lcov)
    expected = {p for p in SCRIPTS.rglob("*") if p.is_file() and p.suffix in {".js", ".mjs"}}
    missing = (expected | set(args.protected)) - files.keys()
    if missing:
        raise SystemExit("Missing web coverage for " + ", ".join(map(str, sorted(missing))))

    def check(label: str, covered: int, total: int, minimum: float) -> bool:
        if not total:
            raise SystemExit(f"No coverage data for {label}")
        percent = 100 * covered / total
        print(f"{label}: {covered}/{total} ({percent:.2f}%, minimum {minimum:g}%)")
        return percent >= minimum

    passed = True
    for path in args.protected:
        for metric, prefix in METRICS.items():
            covered = files[path][prefix + "H"]
            total = files[path][prefix + "F"]
            passed &= check(f"{path.name} {metric}", covered, total, policy["minimums"][metric])

    base = os.environ.get("WEB_COVERAGE_BASE") or "HEAD"
    # Git diff omits new local files until they are staged.
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", str(SCRIPTS)], text=True
    ).split("\0")
    changed = missed = 0
    for path in sorted(expected):
        hits = files[path]["hits"]
        if not hits or not any(hits.values()):
            raise SystemExit(f"No executed lines attributed to {path}")
        if str(path) in untracked:
            lines = range(1, len(path.read_bytes().splitlines()) + 1)
        else:
            lines = changed_lines(base, path)
        uncovered = sorted(line for line in lines if not hits.get(line))
        if uncovered:
            print(f"{path} uncovered changes: " + ", ".join(map(str, uncovered)))
        changed += len(lines)
        missed += len(uncovered)
    print(f"Web coverage includes all {len(expected)} scripts.")
    if changed:
        passed &= check(f"Changed lines since {base}", changed - missed, changed, policy["changed_lines"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
