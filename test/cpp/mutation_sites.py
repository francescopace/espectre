# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Find single operator changes in the sensing core using Clang source ranges."""

from collections import Counter
from dataclasses import dataclass
import json
import shlex
import subprocess


DETECTORS = ("lightweight_detector.cpp", "high_accuracy_detector.cpp")
TARGETS = (
    (DETECTORS[0], "LightweightDetector", {"is_ready", "set_threshold", "update_state",
                                          "startup_calibration_conclusive"}),
    (DETECTORS[1], "HighAccuracyDetector", {"is_ready", "set_threshold", "update_state"}),
    ("base_detector.h", "BaseDetector", {"is_ready"}),
    ("threshold.h", "is_valid_threshold", {"is_valid_threshold"}),
    ("threshold.h", "CalibrationMotionGuard", {"skip", "observe", "consume_packets_"}),
    ("threshold.h", "StartupThresholdCalibrator", {"observe", "is_complete", "extend_if_inconclusive"}),
    ("temporal_csi_sampler.cpp", "temporal_minimum_valid_slots", {"temporal_minimum_valid_slots"}),
    ("temporal_csi_sampler.cpp", "TemporalCsiSampler", {
        "within_neighbor_tolerance_", "contest_pending_slot_", "select_candidate_",
        "commit_candidate_", "admit", "is_ready",
    }),
)
# A new operator in one file must not mask lost coverage in another.
MINIMUM_SITES = {
    DETECTORS[0]: 12,
    DETECTORS[1]: 11,
    "base_detector.h": 3,
    "threshold.h": 32,
    "temporal_csi_sampler.cpp": 75,
}
PAIRS = ((">", ">="), ("<", "<="), ("==", "!="), ("&&", "||"),
         ("+", "-"), ("+=", "-="), ("++", "--"))
REPLACE = dict(PAIRS) | {b: a for a, b in PAIRS}


@dataclass(frozen=True)
class Mutation:
    file: str
    label: str
    content: bytes
    critical: bool


def _critical_changes():
    for detector in DETECTORS:
        yield detector, "current_metric_ > threshold_", "current_metric_ >= threshold_"
        count = "aggregated_turbulence_.valid_count()"
        yield detector, f"{count} >= minimum_valid_samples_", f"{count} > minimum_valid_samples_"
        yield detector, "BaseDetector::clear_buffer();", "BaseDetector::reset();"

    yield "threshold.h", "motion_metric > reference_threshold_", "motion_metric >= reference_threshold_"
    yield "threshold.h", "remaining_packets_ < window_packets_", "remaining_packets_ <= window_packets_"
    complete = "motion_accepted_ || packet_count_"
    yield "threshold.h", f"{complete} >= target_packets_", f"{complete} > target_packets_"

    sampler = "temporal_csi_sampler.cpp"
    yield sampler, "occupancy_slots_ >= minimum_valid_slots_", "occupancy_slots_ > minimum_valid_slots_"
    yield sampler, "age >= window_size_us_", "age > window_size_us_"
    yield sampler, "delta >= window_size_us_", "delta > window_size_us_"


def _walk(node):
    yield node
    for child in node.get("inner", ()):
        yield from _walk(child)


def _bodies(path, scope, methods, flags):
    # Clang emits a sequence of JSON objects for a filtered dump. Declarations
    # from included headers have no body and must not generate a second site.
    result = subprocess.run(
        ["clang++", *flags, "-x", "c++", "-fsyntax-only", "-Xclang", "-ast-dump=json",
         "-Xclang", f"-ast-dump-filter=espectre::{scope}", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f"Clang could not parse {path.name}: {result.stderr[-1500:]}")
    decoder = json.JSONDecoder()
    stream = result.stdout.lstrip()
    found = set()
    while stream:
        tree, end = decoder.raw_decode(stream)
        stream = stream[end:].lstrip()
        for node in _walk(tree):
            if node.get("kind") not in {"CXXMethodDecl", "FunctionDecl"} or node.get("name") not in methods:
                continue
            for body in node.get("inner", ()):
                if body.get("kind") == "CompoundStmt":
                    found.add(node["name"])
                    yield node["name"], body
    if found != methods:
        raise ValueError(f"Missing definitions in {scope}: {sorted(methods - found)}")


def _offset(node, code, op):
    # Clang reports byte offsets, including when a macro such as UINT16_MAX
    # supplies an operand. Never replace an operator in a comment or macro.
    if node["kind"] == "UnaryOperator":
        position = node["range"]["end" if node.get("isPostfix") else "begin"]["offset"]
    else:
        lhs, rhs = node["inner"]
        end = lhs["range"]["end"]
        start = rhs["range"]["begin"]
        end = end.get("expansionLoc", end)
        start = start.get("expansionLoc", start)
        first = end["offset"] + end["tokLen"]
        gap = code[first:start["offset"]]
        if gap.strip() != op:
            raise ValueError(f"Ambiguous source range for {op!r} at byte {first}")
        position = first + gap.index(op)
    if code[position:position + len(op)] != op:
        raise ValueError(f"Unexpected spelling of {op!r} at byte {position}")
    return position


def discover(work):
    core = work / "src/cpp/core"
    commands = json.loads((work / "build/compile_commands.json").read_text(encoding="utf-8"))
    # The targeted headers belong to the same core library as both detectors.
    entry = next((row for row in commands if row["file"].endswith("/lightweight_detector.cpp")), None)
    if not entry:
        raise ValueError("Missing sensing core flags in compile_commands.json")
    flags = [arg for arg in shlex.split(entry["command"]) if arg.startswith(("-I", "-D", "-U", "-std="))]
    critical = set()
    for file, before, after in _critical_changes():
        code = (core / file).read_bytes()
        if code.count(before.encode()) != 1:
            raise ValueError(f"{file}: expected one critical site for {before!r}")
        critical.add((file, code.replace(before.encode(), after.encode())))

    cases = {}
    for file, scope, methods in TARGETS:
        code = (core / file).read_bytes()
        for method, body in _bodies(core / file, scope, methods, flags):
            for node in _walk(body):
                op = node.get("opcode")
                if op not in REPLACE or node["kind"] not in {"BinaryOperator", "CompoundAssignOperator", "UnaryOperator"}:
                    continue
                if node["kind"] == "UnaryOperator" and op not in {"++", "--"}:
                    continue
                pos = _offset(node, code, op.encode())
                change = REPLACE[op]
                content = code[:pos] + change.encode() + code[pos + len(op):]
                line = code.count(b"\n", 0, pos) + 1
                column = pos - code.rfind(b"\n", 0, pos)
                label = f"{file}:{line}:{column} {method} {op} -> {change}"
                cases[file, pos] = Mutation(file, label, content, (file, content) in critical)

    # The two cold-to-warm reset substitutions are calls, not operators.
    for file in DETECTORS:
        code = (core / file).read_bytes()
        before = b"BaseDetector::clear_buffer();"
        pos = code.index(before)
        line = code.count(b"\n", 0, pos) + 1
        content = code.replace(before, b"BaseDetector::reset();")
        cases[file, pos] = Mutation(file, f"{file}:{line} clear_buffer -> reset", content, True)

    if len(critical) != 12 or {(m.file, m.content) for m in cases.values() if m.critical} != critical:
        raise ValueError("The campaign must contain all 12 unique critical mutations")
    counts = Counter(case.file for case in cases.values())
    for file, minimum in MINIMUM_SITES.items():
        if counts[file] < minimum:
            raise ValueError(f"{file}: expected at least {minimum} mutations, found {counts[file]}. Review the scope.")
    return [cases[key] for key in sorted(cases)]
