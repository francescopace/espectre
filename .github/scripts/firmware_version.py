#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Select the firmware identity for a signed branch build, independently of the SDK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
NUMBER = r"(?:0|[1-9][0-9]*)"
CORE = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
HEADING = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
SNAPSHOT = re.compile(rf"({CORE})-(dev|preview)\.([1-9][0-9]*)\+g[0-9a-f]{{7}}")
LEGACY = re.compile(rf"({CORE})(?:-([0-9]+)-g[0-9a-f]+)?")
# Keep the signed build range in sync with the Matter SoftwareVersion encoding.
MAX_RUN = 99_999


class SupersededSnapshot(ValueError):
    """The target release has already shipped."""


def _core(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def stable_base() -> str:
    """Ignore rolling tags, prereleases, and tags outside the main release history."""
    tags = subprocess.check_output(
        ["git", "tag", "--merged", "origin/main", "--list", "[0-9]*"], cwd=ROOT, text=True,
    ).splitlines()
    stable = [tag for tag in tags if re.fullmatch(CORE, tag)]
    if not stable:
        raise ValueError("No stable release tag on origin/main")
    return max(stable, key=_core)


def branch_version(branch: str, run_number: int, sha: str, stable: str, changelog: str) -> str:
    if not 1 <= run_number <= MAX_RUN or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected a CI run number in 1..99999 and a full commit SHA")
    if not re.fullmatch(CORE, stable):
        raise ValueError(f"Invalid stable firmware base: {stable}")
    heading = HEADING.search(changelog)
    if not heading or not re.fullmatch(rf"{CORE}(?:-rc[1-9])?", heading[1]):
        raise ValueError("Expected the first release heading in docs/CHANGELOG.md to specify X.Y.Z or X.Y.Z-rcN")
    target = heading[1].split("-", 1)[0]
    if _core(target) <= _core(stable):
        raise SupersededSnapshot(f"Move the next release above {stable} in docs/CHANGELOG.md before publishing a snapshot")
    if branch == "main":
        stage = "preview"
    elif branch == "develop" or re.fullmatch(r"release/[^/]+", branch):
        stage = "dev"
    else:
        raise ValueError(f"Unexpected signed firmware branch: {branch}")
    version = f"{target}-{stage}.{run_number}+g{sha[:7]}"
    if len(version.encode("ascii")) > 31:
        raise ValueError("Firmware version exceeds the ESP-IDF application descriptor")
    return version


def _order(version: str) -> tuple[tuple[int, ...], int, int]:
    # Native compares the numeric core first. Development precedes Preview,
    # and both precede the same stable version or a legacy Git build of it.
    if match := SNAPSHOT.fullmatch(version):
        return _core(match[1]), 0 if match[2] == "dev" else 1, int(match[3])
    if match := LEGACY.fullmatch(version):
        return _core(match[1]), 2, int(match[2] or 0)
    raise ValueError(f"Unsupported rolling firmware version: {version}")


def check_publication(previous: dict, candidate: dict) -> None:
    """Allow an identical retry, but never move a rolling catalog backwards."""
    from firmware_signing import verify_manifest

    published = verify_manifest(previous)
    replacement = verify_manifest(candidate)
    if (previous["channel"] not in ("preview", "develop")
            or any(previous[key] != candidate[key] for key in ("channel", "release_tag"))):
        raise ValueError("Rolling firmware channel or tag changed")
    old, new = previous["version"], candidate["version"]
    if published == replacement:
        return
    before, after = _order(old), _order(new)
    if after <= before or after[-1] <= before[-1]:
        raise ValueError(f"Refusing to replace published firmware {old} with {new}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    branch = sub.add_parser("branch")
    branch.add_argument("--branch", required=True)
    branch.add_argument("--run-number", type=int, required=True)
    branch.add_argument("--sha", required=True)
    branch.add_argument("--skip-released", action="store_true", help="Skip a snapshot superseded since CI")
    check = sub.add_parser("check-publication")
    check.add_argument("previous", type=Path)
    check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "branch":
        try:
            print(branch_version(args.branch, args.run_number, args.sha, stable_base(),
                                 (ROOT / "docs/CHANGELOG.md").read_text(encoding="utf-8")))
        except SupersededSnapshot as error:
            if not args.skip_released:
                raise
            print(f"Skipping superseded snapshot. {error}", file=sys.stderr)
    else:
        check_publication(json.loads(args.previous.read_text(encoding="utf-8")),
                          json.loads(args.candidate.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
