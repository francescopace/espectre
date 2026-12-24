# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Run sensing mutations in isolated, instrumented host CMake builds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from mutation_sites import discover


ROOT = Path(__file__).resolve().parents[2]
SUITES = ("test_lightweight_detector", "test_high_accuracy_detector", "test_core_helpers")
BOUNDS_ERROR = re.compile(
    r"runtime error: index \S+ out of bounds|ERROR: AddressSanitizer: (?:heap|stack|global)-buffer-overflow"
)


def configure(work):
    paths = subprocess.check_output([
        "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
        "src/cpp", "test/cpp", "src/python/micro_espectre/firmware/native_components",
        "data/auto_generated/ml_test_data.parquet",
    ], cwd=ROOT, timeout=30)
    for name in os.fsdecode(paths).split("\0"):
        source = ROOT / name
        if source.suffix in {".cpp", ".h", ".c", ".hpp", ".cmake", ".txt", ".parquet"} and source.is_file():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, work / name)

    args = ["cmake", "-S", "test/cpp", "-B", "build", "-DCMAKE_BUILD_TYPE=Debug",
            "-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DCMAKE_CXX_FLAGS_DEBUG=-O0 -fsanitize=address,undefined -fno-sanitize-recover=all",
            f"-DESPECTRE_SDK_ROOT={work / 'src/cpp'}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG={work / 'bin'}"]
    if shutil.which("ninja"):
        args.extend(["-G", "Ninja"])
    # Reuse fetched dependencies when available. Otherwise let CMake fetch its pinned versions.
    for dep, key, required in (("arduinojson", "ARDUINOJSON_INCLUDE_DIR", "ArduinoJson.h"),
                               ("carquet", "FETCHCONTENT_SOURCE_DIR_CARQUET", "include/carquet/carquet.h"),
                               ("improvwifisdk", "FETCHCONTENT_SOURCE_DIR_IMPROVWIFISDK", "src/improv.cpp")):
        for build in ("build-coverage", "build"):
            source = ROOT / "test/cpp" / build / "_deps" / f"{dep}-src"
            if (source / required).is_file():
                shutil.copytree(source, work / dep)
                args.append(f"-D{key}={work / dep}")
                break
    subprocess.run(args, cwd=work, check=True, timeout=180, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def test_suites(work, baseline=None):
    subprocess.run(["cmake", "--build", "build", "--config", "Debug", "--parallel", "4", "--target", *SUITES],
                   cwd=work, check=True, timeout=180, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    counts = {}
    failures = []
    for suite in SUITES:
        exe = work / "bin" / (suite + (".exe" if os.name == "nt" else ""))
        result = subprocess.run([exe], cwd=work / "test/cpp", timeout=30, text=True, errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        # A bounds violation stops the executable before its summary. Only a
        # specific sanitizer diagnostic on a mutant counts as a detection.
        bounds = BOUNDS_ERROR.search(result.stdout)
        if baseline and result.returncode and bounds:
            failures.append(f"{suite} ({bounds[0]})")
            continue
        summary = re.search(r"^Summary: (\d+) total, (\d+) failed, 0 skipped$", result.stdout, re.M)
        assertions = re.findall(r"^\[FAIL\] (\w+): .+\.(?:cpp|h):\d+: ", result.stdout, re.M)
        if (not summary or not int(summary[1]) or int(summary[2]) != len(assertions)
                or result.returncode != int(bool(assertions)) or bounds):
            raise RuntimeError(f"Unexpected result from {suite} (exit {result.returncode})\n{result.stdout[-1200:]}")
        counts[suite] = int(summary[1])
        if baseline and counts[suite] != baseline[suite]:
            raise RuntimeError(f"Changed test count for {suite}: {counts[suite]} vs {baseline[suite]}")
        failures.extend(assertions)
    return counts, failures


def run_batch(work, cases):
    baseline, failures = test_suites(work)
    if failures:
        raise RuntimeError(f"Baseline failures: {failures}")
    print(f"{work.name} baseline passed, {sum(baseline.values())} tests", flush=True)
    killed = []
    for index, case in cases:
        source = work / "src/cpp/core" / case.file
        original = source.read_bytes()
        try:
            source.write_bytes(case.content)
            _, failures = test_suites(work, baseline)
        except (RuntimeError, subprocess.SubprocessError):
            print(f"Incomplete mutation {case.label}", file=sys.stderr)
            raise
        finally:
            source.write_bytes(original)
        if failures:
            killed.append(case)
        status = f"killed by {failures[0]}" if failures else "survived"
        critical = " [critical]" if case.critical else ""
        print(f"{index}. {case.label}{critical}: {status}", flush=True)
    if test_suites(work) != (baseline, []):
        raise RuntimeError("Restored baseline failed")
    return killed


def score(label, killed, total, minimum):
    print(f"{label}: killed {killed}/{total} ({killed * 100 / total:.2f}%), "
          f"survived {total - killed}, minimum {minimum}%")
    return killed * 100 >= minimum * total


def campaign(directory, args):
    # Independent build trees keep parallel compiler invocations isolated.
    workers = [directory / f"worker-{i + 1}" for i in range(args.jobs)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(configure, workers))
        cases = discover(workers[0])
        critical = sum(m.critical for m in cases)
        print(f"Discovered {len(cases)} distinct mutations, including {critical} critical", flush=True)
        indexed = list(enumerate(cases, start=1))
        batches = [indexed[i::args.jobs] for i in range(args.jobs)]
        killed = [m for batch in pool.map(run_batch, workers, batches) for m in batch]
    overall_ok = score("Full campaign", len(killed), len(cases), args.min_score)
    critical_ok = score("Critical subset", sum(m.critical for m in killed), critical, args.min_critical_score)
    return 0 if overall_ok and critical_ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-score", type=int, default=95, help="minimum overall percentage killed (default: 95)")
    parser.add_argument("--min-critical-score", type=int, default=100, help="minimum critical percentage (default: 100)")
    parser.add_argument("--jobs", type=int, default=2, help="parallel CMake build trees (default: 2)")
    args = parser.parse_args()
    if not 0 <= args.min_score <= 100 or not 0 <= args.min_critical_score <= 100:
        parser.error("minimum percentages must be between 0 and 100")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        with TemporaryDirectory(prefix="espectre-mutations-") as directory:
            return campaign(Path(directory).resolve(), args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stdout:
            print(error.stdout[-2000:].decode(errors="replace"), file=sys.stderr)
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
