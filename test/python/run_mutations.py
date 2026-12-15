# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Exercise sensing decisions with one operator change per isolated pytest run."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib.machinery import SourceFileLoader
import io
from pathlib import Path
import subprocess
import sys
import tokenize
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
DETECTOR_METHODS = {"set_threshold", "is_ready", "update_state"}
REPLACEMENTS = {
    ">": ">=", ">=": ">", "<": "<=", "<=": "<", "==": "!=", "!=": "==",
    "+": "-", "-": "+", "+=": "-=", "-=": "+=", "and": "or", "or": "and",
}


@dataclass(frozen=True)
class Target:
    source: str
    methods: set[str]
    tests: tuple[str, ...]


TARGETS = {
    "lightweight": Target(
        "tools/lib/lightweight_detector.py",
        DETECTOR_METHODS | {"startup_calibration_conclusive"},
        ("micro/test_lightweight_detector.py", "micro/test_detector_interface.py"),
    ),
    "high_accuracy": Target(
        "tools/lib/high_accuracy_detector.py",
        DETECTOR_METHODS,
        ("micro/test_high_accuracy_detector.py", "micro/test_detector_interface.py"),
    ),
    "calibration": Target(
        "src/python/micro_espectre/threshold.py",
        {"observe_detector", "extend_if_inconclusive", "is_complete", "skip", "observe"},
        ("micro/test_threshold.py",),
    ),
    "sampler": Target(
        "tools/lib/temporal_csi_sampler.py",
        {"minimum_valid_slots", "_slot_for_elapsed", "_within_neighbor_tolerance",
         "_contest_pending_slot", "_select_candidate", "_commit_candidate", "admit", "is_ready"},
        ("performance/test_runtime_policy.py::TestTemporalCsiSampler",),
    ),
}


def mutations(target):
    """Use function boundaries and tokens so comments and strings are never mutated."""
    source = (ROOT / target.source).read_text(encoding="utf-8")
    methods = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in target.methods:
            for line in range(node.body[0].lineno, node.end_lineno + 1):
                methods[line] = node.name
    missing = target.methods - set(methods.values())
    if missing:
        raise ValueError(f"{target.source} missing methods: {sorted(missing)}")
    lines = source.splitlines(keepends=True)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        line, column = token.start
        if line in methods and token.string in REPLACEMENTS:
            before, after = token.string, REPLACEMENTS[token.string]
            changed = lines.copy()
            changed[line - 1] = token.line[:column] + after + token.line[token.end[1]:]
            name = f"{methods[line]}:{line}:{column + 1} {before} -> {after}"
            yield name, "".join(changed)


class Results:
    def __init__(self):
        self.failure = None
        self.incomplete = False
        self.properties = set()

    def pytest_collection_modifyitems(self, items):
        # A property gets credit only if all conventional tests have passed.
        self.properties = {item.nodeid for item in items if getattr(item.obj, "is_hypothesis_test", False)}
        items.sort(key=lambda item: item.nodeid in self.properties)

    def pytest_runtest_logreport(self, report):
        if report.skipped or (report.failed and report.when != "call"):
            self.incomplete = True
        elif report.failed:
            self.failure = report.nodeid


def worker(target):
    import pytest

    path = ROOT / target.source
    code = sys.stdin.read()
    loaded = False
    original = SourceFileLoader.get_code

    def load(loader, fullname):
        # The host algorithms and device modules can share a basename.
        nonlocal loaded
        if loader.name.rsplit(".", 1)[-1] == path.stem and Path(loader.path).resolve() == path:
            loaded = True
            if code:
                return compile(code, str(path), "exec")
        return original(loader, fullname)

    results = Results()
    tests = [f"test/python/{test}" for test in target.tests]
    with patch.object(SourceFileLoader, "get_code", load):
        status = pytest.main(
            ["-n", "0", "-xq", "--tb=short", "-p", "no:cacheprovider", *tests],
            plugins=[results],
        )
    if not loaded or results.incomplete:
        raise SystemExit(f"Incomplete run (pytest={status}, target loaded={loaded})")
    if not results.properties:
        raise SystemExit(f"No Hypothesis properties collected for {target.source}")
    if status == pytest.ExitCode.OK:
        print("passed")
    elif status == pytest.ExitCode.TESTS_FAILED and results.failure:
        kind = " (Hypothesis)" if results.failure in results.properties else ""
        print(f"killed {results.failure}{kind}")
    else:
        raise SystemExit(f"Invalid test run (pytest={status}, target loaded={loaded})")


def run(name, code=""):
    try:
        result = subprocess.run(
            [sys.executable, "-B", __file__, "--worker", name],
            cwd=ROOT, input=code, capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    if result.returncode:
        return "error " + (result.stdout + result.stderr)[-800:]
    return result.stdout.strip().splitlines()[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, help="default: all targets")
    parser.add_argument("--jobs", type=int, default=4, help="parallel pytest processes")
    parser.add_argument("--min-score", type=int, default=95, help="minimum percentage detected (default: %(default)s)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not 0 <= args.min_score <= 100:
        parser.error("--min-score must be an integer from 0 to 100")
    errors = 0
    survivors = 0
    total = 0
    by_property = 0
    for name in [args.target] if args.target else TARGETS:
        baseline = run(name)
        if baseline != "passed":
            print(f"{name} baseline failed: {baseline}", file=sys.stderr)
            return 2
        cases = list(mutations(TARGETS[name]))
        if not cases:
            raise ValueError(f"No mutation sites found for {name}")
        total += len(cases)
        print(f"{name} baseline passed, {len(cases)} mutations", flush=True)
        killed = 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            outcomes = pool.map(partial(run, name), (code for _, code in cases))
            for (label, _), result in zip(cases, outcomes, strict=True):
                if result.startswith("killed "):
                    killed += 1
                    by_property += result.endswith(" (Hypothesis)")
                elif result == "passed":
                    survivors += 1
                    result = "survived"
                else:
                    errors += 1
                print(f"{name} {label} {result}", flush=True)
        print(f"{name} killed {killed}/{len(cases)}", flush=True)
    if errors:
        print(f"Incomplete campaign: {errors} errors or timeouts in {total} mutations", file=sys.stderr)
        return 2
    detected = total - survivors
    print(f"Killed {detected}/{total} ({by_property} by Hypothesis), survived {survivors}")
    passed = detected * 100 >= args.min_score * total
    print(f"Python mutation score {detected * 100 / total:.2f}% "
          f"(minimum {args.min_score}%) {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(TARGETS[sys.argv[2]])
    else:
        try:
            sys.exit(main())
        except (OSError, ValueError, SyntaxError) as error:
            print(error, file=sys.stderr)
            sys.exit(2)
