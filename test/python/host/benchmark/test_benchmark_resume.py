# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Benchmark Resume contracts."""

from __future__ import annotations

import sys
from datetime import datetime

import pytest

from tools import benchmark_firmware as bench
from tools.lib.firmware_benchmark import report as benchmark_report
from tools.lib.firmware_benchmark.models import (
    BenchmarkCase,
    BenchmarkResult,
    CASES,
    CommandResult,
    RepositoryState,
)


def test_cases_run_frontends_in_hardware_benchmark_order():
    frontends = [case.frontend for case in CASES]

    assert frontends == [
        "native",
        "native",
        "esphome",
        "esphome",
        "matter",
        "matter",
        "micro",
    ]

def test_main_executes_frontends_in_hardware_benchmark_order(tmp_path, monkeypatch):
    observed: list[str] = []
    observed_ports: list[str] = []
    state = RepositoryState("revision", False, "fingerprint")

    def run_direct(cases, _chip, port, *, on_result):
        observed.append(cases[0].frontend)
        observed_ports.append(port)
        direct_results = [BenchmarkResult(case=case, status="PASS") for case in cases]
        for result in direct_results:
            on_result(result)
        return direct_results

    def run_micro(case, _chip, port, **_kwargs):
        observed.append(case.frontend)
        observed_ports.append(port)
        return BenchmarkResult(case=case, status="PASS")

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.explicit"],
    )
    monkeypatch.setattr(bench, "repository_state", lambda: state)
    monkeypatch.setattr(bench, "benchmark_artifact_dir", lambda *_args: tmp_path / "artifacts")
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", run_direct)
    monkeypatch.setattr(bench, "run_micro_case", run_micro)
    monkeypatch.setattr(bench, "write_report", lambda *_args, **_kwargs: tmp_path / "report.md")
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)

    assert bench.main() == 0
    assert observed == ["native", "esphome", "matter", "micro"]
    assert observed_ports == ["/dev/cu.explicit"] * 4


@pytest.mark.parametrize(
    ("frontend", "duration"),
    [("native", 30), ("esphome", 30), ("matter", 30), ("micro", 36)],
)
def test_short_window_fails_before_benchmark_setup(monkeypatch, frontend, duration):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test",
            "--frontend", frontend, "--duration", str(duration),
        ],
    )
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _: pytest.fail("setup started"))
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2


def test_matter_controller_checked_before_first_frontend(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test"])
    monkeypatch.setattr(bench.settings, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "repository_state", lambda: pytest.fail("benchmark started"))

    def missing_controller(*, before_build):
        assert before_build
        raise RuntimeError("missing CHIP Tool")

    monkeypatch.setattr(bench, "resolve_chip_tool", missing_controller)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(("pending", "seconds"), [("native", 31), ("micro", 37)])
def test_resume_preflight_checks_only_pending_frontends(monkeypatch, pending, seconds):
    results = [
        BenchmarkResult(case=case, status="PASS")
        for case in bench.select_cases(chip="c5")
        if case.frontend != pending
    ]
    monkeypatch.setattr(bench, "load_report_results", lambda _: results)
    monkeypatch.setattr(bench.settings, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "resolve_chip_tool", lambda **_: pytest.fail("Matter already passed"))
    monkeypatch.setattr(bench.settings, "MONITOR_DURATION_SECONDS", 60)
    monkeypatch.setattr(bench, "repository_state", lambda: RepositoryState("revision", False, "fingerprint"))
    monkeypatch.setattr(bench, "write_report", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)

    def run_case(case, *_args, **_kwargs):
        assert case.frontend == pending
        assert bench.settings.MONITOR_DURATION_SECONDS == seconds
        return BenchmarkResult(case=case, status="PASS")

    def run_direct(cases, *_args, on_result):
        completed = [run_case(case) for case in cases]
        for result in completed:
            on_result(result)
        return completed

    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", run_direct)
    monkeypatch.setattr(bench, "run_micro_case", run_case)
    monkeypatch.setattr(
        sys, "argv",
        ["benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test", "--resume", "--duration", str(seconds)],
    )
    assert bench.main() == 0


def test_main_passes_explicit_port_unchanged(tmp_path, monkeypatch):
    observed_ports: list[str] = []
    state = RepositoryState("revision", False, "fingerprint")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_firmware.py",
            "--chip",
            "c5",
            "--frontend",
            "native",
            "--port",
            "/dev/cu.requested",
        ],
    )
    monkeypatch.setattr(bench, "repository_state", lambda: state)
    monkeypatch.setattr(bench, "benchmark_artifact_dir", lambda *_args: tmp_path / "artifacts")
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(
        bench,
        "run_direct_frontend_cases_safely",
        lambda _cases, _chip, port, **_kwargs: observed_ports.append(port) or [],
    )
    monkeypatch.setattr(bench, "write_report", lambda *_args, **_kwargs: tmp_path / "report.md")
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)

    assert bench.main() == 1
    assert observed_ports == ["/dev/cu.requested"]


def test_main_stops_after_first_failed_case(tmp_path, monkeypatch, capsys):
    observed: list[str] = []
    state = RepositoryState("revision", False, "fingerprint")

    def run_direct(cases, _chip, _port, *, on_result):
        observed.append(cases[0].frontend)
        flash = CommandResult(["flash"], 0, 1.0, "Flash completed")
        direct_results = [
            BenchmarkResult(
                case=case,
                status="FAIL",
                reasons=["provisioning exited with status 1"],
                flash=flash,
            )
            for case in cases
        ]
        for result in direct_results:
            on_result(result)
        return direct_results

    def fail_micro(*_args, **_kwargs):
        raise AssertionError("Micro must not run after a flash failure")

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test"],
    )
    monkeypatch.setattr(bench, "repository_state", lambda: state)
    monkeypatch.setattr(bench, "benchmark_artifact_dir", lambda *_args: tmp_path / "artifacts")
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", run_direct)
    monkeypatch.setattr(bench, "run_micro_case", fail_micro)
    monkeypatch.setattr(bench, "write_report", lambda *_args, **_kwargs: tmp_path / "report.md")
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)

    assert bench.main() == 1
    assert observed == ["native"]
    assert "stopping the benchmark at the first failed case" in capsys.readouterr().err

def test_main_warns_but_passes_when_sources_change_on_same_revision(
    tmp_path,
    monkeypatch,
    capsys,
):
    state_start = RepositoryState("revision", True, "source-start")
    state_end = RepositoryState("revision", True, "source-end")
    states = iter((state_start, state_end, state_end, state_end, state_end))
    reports: list[tuple[list[str], bool, str]] = []

    def run_direct(cases, _chip, _port, *, on_result):
        direct_results = [BenchmarkResult(case=case, status="PASS") for case in cases]
        for result in direct_results:
            on_result(result)
        return direct_results

    def write_report(_chip, _port, _started_at, results, _expected_cases, **kwargs):
        rendered = benchmark_report.render_report(
            _chip,
            _port,
            _started_at,
            results,
            _expected_cases,
            **kwargs,
        )
        reports.append(
            (
                [result.status for result in results],
                kwargs["source_changed_during_run"],
                rendered,
            )
        )
        return tmp_path / "report.md"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_firmware.py",
            "--chip",
            "c5",
            "--frontend",
            "native",
            "--port",
            "/dev/cu.test",
        ],
    )
    monkeypatch.setattr(bench, "repository_state", lambda: next(states))
    monkeypatch.setattr(bench, "benchmark_artifact_dir", lambda *_args: tmp_path / "artifacts")
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", run_direct)
    monkeypatch.setattr(bench, "write_report", write_report)
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)

    assert bench.main() == 0
    assert [(statuses, changed) for statuses, changed, _rendered in reports] == [
        (["PASS"], True),
        (["PASS", "PASS"], True),
        (["PASS", "PASS"], True),
        (["PASS", "PASS"], True),
    ]
    assert all("Source consistency: **WARNING**" in rendered for _, _, rendered in reports)
    assert all("Source fingerprint: `source-start` → `source-end`" in rendered for _, _, rendered in reports)
    assert capsys.readouterr().err.count("WARNING: firmware or benchmark sources changed") == 1

def test_cases_include_micro_espectre_lightweight_only():
    labels = [case.label for case in CASES]

    assert "Micro-ESPectre Lightweight" in labels
    assert "Micro-ESPectre High Accuracy" not in labels

def test_s2_cases_exclude_only_unsupported_matter_frontend():
    labels = [case.label for case in bench.select_cases(chip="s2")]

    assert "Matter Lightweight" not in labels
    assert "Matter High Accuracy" not in labels
    assert "Native Lightweight" in labels
    assert "Micro-ESPectre Lightweight" in labels
    assert "ESPHome Lightweight" in labels

def test_resume_selects_only_failed_and_missing_requested_cases():
    native_lightweight = BenchmarkCase("native", "lightweight")
    native_high_accuracy = BenchmarkCase("native", "high_accuracy")
    micro_lightweight = BenchmarkCase("micro", "lightweight")
    existing_results = [
        BenchmarkResult(case=native_lightweight, status="PASS"),
        BenchmarkResult(case=native_high_accuracy, status="FAIL"),
    ]

    selected = bench.select_resume_cases(
        (native_lightweight, native_high_accuracy, micro_lightweight),
        existing_results,
    )

    assert selected == (native_high_accuracy, micro_lightweight)

def test_resume_expected_cases_include_existing_and_requested_cases():
    native_lightweight = BenchmarkCase("native", "lightweight")
    micro_lightweight = BenchmarkCase("micro", "lightweight")
    existing_results = [BenchmarkResult(case=native_lightweight, status="PASS")]

    expected = bench.expected_preserved_cases(existing_results, (micro_lightweight,))

    assert expected == (native_lightweight, micro_lightweight)

def test_resume_with_no_failed_or_missing_cases_does_not_access_hardware(
    tmp_path,
    monkeypatch,
    capsys,
):
    report_path = tmp_path / "ESP32-C3.md"
    report_path.write_text(
        """### Micro-ESPectre Lightweight

Result: **PASS**

| Metric | Value |
|---|---:|
| Benchmark mode | runtime |
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bench, "report_path_for_chip", lambda _chip: report_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_firmware.py",
            "--chip",
            "c3",
            "--frontend",
            "micro",
            "--port",
            "/dev/cu.test",
            "--resume",
            "--duration",
            "1",
        ],
    )

    assert bench.main() == 0
    assert "no failed or missing selected cases" in capsys.readouterr().out


@pytest.mark.parametrize("port_args", [[], ["--port="], ["--port", ""], ["--port", " \t"]])
def test_main_requires_explicit_port(monkeypatch, port_args) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_firmware.py", "--chip", "s3", *port_args])
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _: pytest.fail("setup started"))

    with pytest.raises(SystemExit) as exc_info:
        bench.main()

    assert exc_info.value.code == 2


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("completed", [0, 1])
def test_interrupted_update_resumes_only_pending_cases(tmp_path, monkeypatch, with_history, completed):
    state = RepositoryState("revision", False, "fingerprint")
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(benchmark_report, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bench, "repository_state", lambda: state)
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    recorded = []
    monkeypatch.setattr(
        bench, "write_benchmark_artifacts",
        lambda *_args, results, **_kwargs: recorded.append([row.case for row in results]),
    )
    requested = bench.select_cases("native", chip="c5")
    retained = bench.select_cases("micro", chip="c5") if with_history else ()
    report_path = bench.report_path_for_chip("c5")
    if with_history:
        previous = requested + retained
        bench.write_report(
            "c5", "/dev/cu.test", datetime.now(), [BenchmarkResult(case=case, status="PASS") for case in previous],
            previous, repository_state_start=state,
        )

    def interrupt(cases, _chip, _port, *, on_result):
        assert cases == requested
        for case in cases[:completed]:
            on_result(BenchmarkResult(case=case, status="PASS"))
            assert "Overall result: **FAIL**" in report_path.read_text(encoding="utf-8")
        raise KeyboardInterrupt

    argv = ["benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test", "--frontend", "native"]
    monkeypatch.setattr(sys, "argv", [*argv, "--update"])
    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", interrupt)
    assert bench.main() == 130
    assert "Overall result: **FAIL**" in report_path.read_text(encoding="utf-8")
    assert recorded[-1] == list(requested[:completed])
    interrupted = bench.load_report_results(report_path)
    assert tuple(row.case for row in interrupted) == requested + retained
    assert tuple(row.case for row in interrupted if row.status == "PENDING") == requested[completed:]
    assert tuple(row.case for row in interrupted if row.status == "PASS") == requested[:completed] + retained

    def resume(cases, _chip, _port, *, on_result):
        assert cases == requested[completed:]
        results = [BenchmarkResult(case=case, status="PASS") for case in cases]
        for result in results:
            on_result(result)
        return results

    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", resume)
    assert bench.main() == 0
    assert "Overall result: **PASS**" in report_path.read_text(encoding="utf-8")
    assert tuple(row.case for row in bench.load_report_results(report_path)) == requested + retained


@pytest.mark.parametrize("operation", ["--update", "--resume"])
def test_filtered_run_cannot_hide_a_pending_profile(tmp_path, monkeypatch, operation):
    state = RepositoryState("revision", False, "fingerprint")
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(benchmark_report, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bench, "repository_state", lambda: state)
    monkeypatch.setattr(bench, "require_benchmark_prerequisites", lambda _cases: None)
    monkeypatch.setattr(bench, "write_benchmark_artifacts", lambda *_args, **_kwargs: None)
    requested = bench.select_cases("native", chip="c5")
    completed = BenchmarkResult(case=requested[0], status="PASS")
    path = bench.write_report(
        "c5", "/dev/cu.test", datetime.now(), [completed], requested, repository_state_start=state,
    )

    def rerun(cases, _chip, _port, *, on_result):
        assert operation == "--update"
        assert cases == requested[:1]
        on_result(completed)
        return [completed]

    monkeypatch.setattr(bench, "run_direct_frontend_cases_safely", rerun)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_firmware.py", "--chip", "c5", "--port", "/dev/cu.test",
        "--frontend", "native", "--detector", "lightweight", operation,
    ])
    assert bench.main() == 1
    assert "Overall result: **FAIL**" in path.read_text(encoding="utf-8")
    assert bench.select_resume_cases(requested, bench.load_report_results(path)) == requested[1:]
