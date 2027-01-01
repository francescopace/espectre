# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Regression tests for release, rolling, and GitHub Pages automation."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml

from espectre_cli.idf_container import IDF_DOCKER_IMAGE, IDF_VERSION
from idf_component_tools.semver import SimpleSpec, Version
from tools.lib.repo_paths import repo_root


REPO_ROOT = repo_root()
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
ESPHOME_COMPONENTS = REPO_ROOT / "src/cpp/frontend/esphome/components"
PROTOCOL_HEADER = REPO_ROOT / "src" / "cpp" / "runtime" / "espectre_protocol.h"
PYTHON_COVERAGE_THRESHOLDS = REPO_ROOT / "test" / "python" / "coverage-thresholds.json"
PYTHON_COVERAGE_RUNNER = REPO_ROOT / "test" / "python" / "run_coverage.sh"
BUILD_PAGES_ACTION = REPO_ROOT / ".github" / "actions" / "build-pages" / "action.yml"
WEB_COVERAGE_RUNNER = REPO_ROOT / "test" / "web" / "run_coverage.sh"
WEB_COVERAGE_THRESHOLDS = REPO_ROOT / "test" / "web" / "coverage-thresholds.json"


def _markdown_links(document: str) -> list[str]:
    """Return link targets outside fenced blocks and code spans, where C++ like `operator[](size_t)` is not a link."""
    prose = re.sub(r"(?ms)^(`{3,})[^\n]*\n.*?^\1\s*$", "", document)
    prose = re.sub(r"(`+).+?\1", "", prose, flags=re.S)
    return re.findall(r"\]\(([^)]+)\)", prose)


def _workflow_job(source: str, job_name: str) -> str:
    match = re.search(
        rf"(?ms)^  {re.escape(job_name)}:\n(?P<body>.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
        source,
    )
    assert match is not None, f"missing workflow job {job_name}"
    return match.group("body")


def _workflow_chip_matrix(source: str, job_name: str) -> set[str]:
    return set(
        re.findall(
            r"(?m)^\s+- chip: (ESP32(?:-[A-Z0-9]+)?)$",
            _workflow_job(source, job_name),
        )
    )


def test_ci_chip_matrices_follow_production_registries() -> None:
    from support.chip_matrix import ESPHOME_CHIPS, MATTER_CHIPS, NATIVE_CHIPS

    def workflow_label(chip: str) -> str:
        return "ESP32" if chip == "ESP32" else f"ESP32-{chip}"

    source = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    assert _workflow_chip_matrix(source, "build-esphome") == {
        workflow_label(chip) for chip in ESPHOME_CHIPS
    }
    assert _workflow_chip_matrix(source, "build-native") == {
        workflow_label(chip) for chip in NATIVE_CHIPS
    }
    assert _workflow_chip_matrix(source, "build-matter") == {
        workflow_label(chip) for chip in MATTER_CHIPS
    }
    cpp_job = _workflow_job(source, "test-cpp")
    assert "./test/cpp/run_coverage.sh --ci" in cpp_job
    assert "--kind cpp-runtime" in cpp_job
    assert "--report .cache/reports/coverage/cpp/coverage-summary.json" in cpp_job
    assert "--output .cache/reports/coverage/coverage-cpp-runtime.json" in cpp_job
    assert "name: cpp-coverage-badge" in cpp_job
    assert (
        "if: always() && hashFiles('.cache/reports/coverage/cpp/coverage-summary.json') != ''"
        in cpp_job
    )
    assert "if: always() && hashFiles('.cache/reports/coverage/coverage-cpp-runtime.json') != ''" in cpp_job

    python_job = _workflow_job(source, "test-python")
    python_runner = PYTHON_COVERAGE_RUNNER.read_text(encoding="utf-8")
    assert "./test/python/run_coverage.sh" in python_job
    assert "--cov=src/python/micro_espectre" in python_runner
    assert "--cov=src/python/espectre_cli" in python_runner
    assert "--cov-branch" in python_runner
    assert '--cov-report="json:$REPORT"' in python_runner
    assert '.cache/reports/coverage/python-coverage.json' in python_runner
    assert 'test/python/check_coverage.py "$REPORT"' in python_runner
    assert "--kind python" in python_job
    assert "--report .cache/reports/coverage/python-coverage.json" in python_job
    assert "--output .cache/reports/coverage/coverage-python.json" in python_job
    assert "name: python-coverage-badge" in python_job
    assert "if: always() && hashFiles('.cache/reports/coverage/python-coverage.json') != ''" in python_job
    assert "if: always() && hashFiles('.cache/reports/coverage/coverage-python.json') != ''" in python_job


def test_firmware_audits_aggregate_target_sboms_by_frontend() -> None:
    ci_workflow = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    for frontend, job_name in (("esphome", "build-esphome"), ("matter", "build-matter"), ("native", "build-native")):
        audit_job = _workflow_job(ci_workflow, f"audit-{frontend}")
        build_job = _workflow_job(ci_workflow, job_name)
        expected_targets = _workflow_chip_matrix(ci_workflow, job_name)

        assert f"needs: {job_name}" in audit_job
        assert jobs[f"audit-{frontend}"].get("if", "success()") == "success()"
        assert f"pattern: audit-firmware-{frontend}-*" in audit_job
        assert f"category: firmware/{frontend}" in audit_job
        assert "security-events: write" in audit_job
        assert "continue-on-error: true" not in audit_job
        assert "audit_firmware_dependencies.py" not in build_job
        assert "name: audit-firmware-" + frontend + "-${{ matrix.chip }}" in build_job

        for target in expected_targets:
            assert f"--expected-target {target}" in audit_job

    # Publication waits for the replay, which runs only after every audit passes.
    replay = jobs["emulator-replay"]
    assert {"audit-esphome", "audit-matter", "audit-native"} <= set(replay["needs"])
    assert replay.get("if", "success()") == "success()"
    assert "emulator-replay" in jobs["dispatch-publication"]["needs"]
    assert jobs["verify-sdk-component"]["needs"] == "build-sdk"
    assert "verify-sdk-component" in jobs["dispatch-publication"]["needs"]


def _python_coverage_report(metrics: dict, packages: dict) -> dict:
    def counts(values: dict) -> dict:
        return {
            "covered_branches": values["branches"],
            "covered_lines": values["lines"],
            "num_branches": 100,
            "num_statements": 100,
        }

    return {
        "totals": counts(metrics),
        "files": {
            f"{package}/module.py": {"summary": counts(minimums)}
            for package, minimums in packages.items()
        },
    }


@pytest.mark.parametrize("failing_metric", [None, "lines", "branches"])
def test_python_coverage_gate_enforces_each_metric(
    tmp_path: Path,
    failing_metric: str | None,
) -> None:
    policy = json.loads(PYTHON_COVERAGE_THRESHOLDS.read_text(encoding="utf-8"))
    minimums = policy["minimums"]
    data = _python_coverage_report(minimums, policy["packages"])
    failure = None
    if failing_metric:
        measured = minimums[failing_metric] - 1
        data["totals"][f"covered_{failing_metric}"] = measured
        failure = f"{failing_metric}: {measured:.2f}% < {minimums[failing_metric]:.2f}%"
    report = tmp_path / "coverage.json"
    report.write_text(json.dumps(data), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "test/python/check_coverage.py", str(report)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == (1 if failure else 0)
    if failure:
        assert failure in result.stdout
    else:
        assert "Python coverage thresholds satisfied." in result.stdout


@pytest.mark.parametrize("metric", ["covered_lines", "covered_branches", "missing"])
def test_python_coverage_gate_rejects_an_undercovered_package(tmp_path: Path, metric: str) -> None:
    policy = json.loads(PYTHON_COVERAGE_THRESHOLDS.read_text(encoding="utf-8"))
    for package in policy["packages"]:
        data = _python_coverage_report(policy["minimums"], policy["packages"])
        key = f"{package}/module.py"
        if metric == "missing":
            del data["files"][key]
        else:
            data["files"][key]["summary"][metric] -= 1
        report = tmp_path / "coverage.json"
        report.write_text(json.dumps(data), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "test/python/check_coverage.py", str(report)],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 1
        assert f"{Path(package).name}." in result.stdout


def test_web_coverage_gate_uses_canonical_thresholds() -> None:
    workflow = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    build_site = _workflow_job(workflow, "test-site")
    action = BUILD_PAGES_ACTION.read_text(encoding="utf-8")
    runner = WEB_COVERAGE_RUNNER.read_text(encoding="utf-8")
    thresholds = json.loads(WEB_COVERAGE_THRESHOLDS.read_text(encoding="utf-8"))

    assert "./test/web/run_coverage.sh" in action
    assert "test/web/coverage-thresholds.json" in runner
    variables = {
        "branches": "branch_threshold",
        "functions": "function_threshold",
        "lines": "line_threshold",
    }
    for metric, variable in variables.items():
        assert metric in thresholds["minimums"]
        assert f'--test-coverage-{metric}=${{{variable}}}' in runner
    assert "docs/web/assets/js/espectre-direct.js" in runner
    assert "--kind web" in build_site
    assert "--report .cache/reports/coverage/web-coverage.log" in build_site
    assert "--output .cache/reports/coverage/coverage-web.json" in build_site
    assert "name: web-coverage-badge" in build_site
    assert "if: always() && hashFiles('.cache/reports/coverage/web-coverage.log') != ''" in build_site
    assert "if: always() && hashFiles('.cache/reports/coverage/coverage-web.json') != ''" in build_site


@pytest.mark.parametrize(
    ("deleted", "base", "expected"),
    [
        (True, "a" * 40, "HEAD"),
        (True, "", "HEAD"),
        (False, "b" * 40, "b" * 40),
        (False, "", "HEAD^"),
    ],
)
def test_web_coverage_base_on_push(tmp_path: Path, deleted: bool, base: str, expected: str) -> None:
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["test-site"]["steps"]
    step = next(s for s in steps if "WEB_COVERAGE_BASE=" in s.get("run", ""))
    github_env = tmp_path / "github-env"
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "GITHUB_ENV": str(github_env),
            "GITHUB_REF_TYPE": "branch" if base else "tag",
            "GITHUB_REF_NAME": "main",
            "BASE": base,
            "PUSH_DELETED": str(deleted).lower(),
        },
        check=True,
    )
    assert github_env.read_text(encoding="utf-8").strip() == f"WEB_COVERAGE_BASE={expected}"
    if deleted:
        assert step["env"]["PUSH_DELETED"] == "${{ github.event.deleted || false }}"


def test_cd_publishes_stable_coverage_badge_endpoints() -> None:
    workflow = (WORKFLOWS_DIR / "cd.yml").read_text(encoding="utf-8")
    validator = (SCRIPTS_DIR / "validate_publication_source.cjs").read_text(encoding="utf-8")
    release_job = _workflow_job(workflow, "release")
    publisher = _workflow_job(workflow, "publish-coverage")

    caller = _workflow_job((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"), "dispatch-publication")
    assert "success() && github.event_name == 'push'" in caller
    assert "PUBLICATION: ${{ needs.verify-sdk-component.outputs.publication }}" in caller
    assert "source.conclusion !== 'success'" in validator
    assert "core.setOutput('conclusion', source.conclusion)" in validator
    assert "coverage-badges/*.json" not in release_job
    assert "needs.validate-run.outputs.current == 'true'" in release_job
    coverage_job = yaml.safe_load(workflow)["jobs"]["publish-coverage"]
    assert coverage_job["needs"] == "release"
    assert coverage_job.get("if", "success()") == "success()"
    assert "pattern: '*-coverage-badge'" in publisher
    assert "gh release upload" in publisher
    assert "--clobber" in publisher
    assert "Recheck source commit before publishing coverage" in publisher


def test_coverage_badge_builder_reads_each_report_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load_script("build_coverage_badges")
    python_report = tmp_path / "python.json"
    cpp_report = tmp_path / "cpp.json"
    web_report = tmp_path / "web.log"
    cpp_thresholds = REPO_ROOT / "test" / "cpp" / "coverage-thresholds.json"
    python_policy = json.loads(PYTHON_COVERAGE_THRESHOLDS.read_text(encoding="utf-8"))
    python_minimums = python_policy["minimums"]
    cpp_segments = json.loads(cpp_thresholds.read_text(encoding="utf-8"))["segments"]
    cpp_minimums = cpp_segments["runtime"]
    web_minimums = json.loads(WEB_COVERAGE_THRESHOLDS.read_text(encoding="utf-8"))["minimums"]
    python_metrics = {metric: value + 1 for metric, value in python_minimums.items()}
    cpp_metrics = {metric: value + 1 for metric, value in cpp_minimums.items()}
    web_metrics = {metric: value + 1.25 for metric, value in web_minimums.items()}
    python_report.write_text(
        json.dumps(_python_coverage_report(python_metrics, python_policy["packages"])),
        encoding="utf-8",
    )
    cpp_report.write_text(
        json.dumps({"segments": {**cpp_segments, "runtime": cpp_metrics}}),
        encoding="utf-8",
    )
    web_report.write_text(
        f"# all files | {web_metrics['lines']:.2f} | {web_metrics['branches']:.2f} | {web_metrics['functions']:.2f} |\n",
        encoding="utf-8",
    )

    expected_python_badge = {
        "subject": "python coverage",
        "status": f"{python_metrics['lines']:.2f}%",
        "color": "4c1",
    }
    assert builder.build_badge(
        "python", python_report, PYTHON_COVERAGE_THRESHOLDS
    ) == expected_python_badge
    expected_cpp_badge = {
        "subject": "c++ coverage",
        "status": f"{cpp_metrics['lines']:.2f}%",
        "color": "4c1",
    }
    assert builder.build_badge(
        "cpp-runtime",
        cpp_report,
        cpp_thresholds,
    ) == expected_cpp_badge
    failing_cpp = json.loads(cpp_report.read_text(encoding="utf-8"))
    failing_cpp["segments"]["frontend"]["branches"] -= 1
    cpp_report.write_text(json.dumps(failing_cpp), encoding="utf-8")
    assert builder.build_badge("cpp-runtime", cpp_report, cpp_thresholds)["color"] == "e05d44"
    expected_web_badge = {
        "subject": "web coverage",
        "status": f"{web_metrics['lines']:.2f}%",
        "color": "4c1",
    }
    assert builder.build_badge(
        "web", web_report, WEB_COVERAGE_THRESHOLDS
    ) == expected_web_badge

    summary_path = tmp_path / "github-step-summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    cli_environment = os.environ.copy()
    cli_environment.pop("GITHUB_STEP_SUMMARY", None)

    output = tmp_path / "coverage-python.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "build_coverage_badges.py"),
            "--kind",
            "python",
            "--report",
            str(python_report),
            "--thresholds",
            str(PYTHON_COVERAGE_THRESHOLDS),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        env=cli_environment,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8")) == expected_python_badge
    assert not summary_path.exists()

    for package in python_policy["packages"]:
        failing_report = _python_coverage_report(python_metrics, python_policy["packages"])
        failing_report["files"][f"{package}/module.py"]["summary"]["covered_branches"] -= 1
        python_report.write_text(json.dumps(failing_report), encoding="utf-8")
        assert builder.build_badge(
            "python", python_report, PYTHON_COVERAGE_THRESHOLDS
        )["color"] == "e05d44"

    failing_report = _python_coverage_report(python_metrics, python_policy["packages"])
    failing_report["totals"]["covered_lines"] = python_minimums["lines"] - 1
    python_report.write_text(json.dumps(failing_report), encoding="utf-8")
    assert builder.build_badge(
        "python", python_report, PYTHON_COVERAGE_THRESHOLDS
    )["color"] == "e05d44"


def _ota_release_tags() -> tuple[str, str]:
    header = (REPO_ROOT / "src/cpp/frontend/ota_protocol.h").read_text(encoding="utf-8")
    preview = re.search(r'ESPECTRE_OTA_RELEASE_TAG_PREVIEW\s*=\s*"([^"]+)"', header)
    develop = re.search(r'ESPECTRE_OTA_RELEASE_TAG_DEVELOP\s*=\s*"([^"]+)"', header)
    assert preview is not None and develop is not None
    return preview.group(1), develop.group(1)


def load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("apply", [False, True])
def test_sdk_staging_cleanup_keeps_recent_snapshots_and_release_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, apply: bool,
) -> None:
    from idf_component_tools.registry.api_models import ComponentResponse

    cleaner = load_script("cleanup_sdk_registry")
    now = datetime.now(timezone.utc)
    legacy = f"3.0.0-rc2-4-g0150604-snapshot.develop.g{'a' * 40}"
    legacy_main = f"3.0.0-rc2-4-g0150604-snapshot.preview.g{'b' * 40}"
    uploads = [
        ("3.0.0", 100), ("3.0.0-rc2", 100), ("3.0.0-custom", 100),
        ("3.0.0-rc2-99-g123abcd.main", 30),  # Semver order is not upload order.
        ("3.0.0-rc2-1-g123abcd.main", 9),
        ("3.0.0-rc2-2-g123abcd.main", 8), (legacy_main, 20),
        (legacy, 30), ("3.0.0-rc2-1-g123abcd.develop", 3),
        ("3.0.0-rc2-2-g123abcd.develop", 2), ("3.0.0-rc2.develop", 1),
    ]
    component = ComponentResponse(
        namespace="francescopace", name="espectre", versions=[
            {"version": version, "created_at": (now - timedelta(days=age)).isoformat(),
             "component_hash": "a" * 64, "url": "https://example.invalid/component"}
            for version, age in uploads
        ],
    )
    deletions = []

    class Registry:
        def __init__(self, registry_url, api_token=None):
            assert registry_url == "https://components-staging.espressif.com"
            assert api_token in (None, "test-token")

        def get_component_response(self, component_name):
            assert component_name == "francescopace/espectre"
            return component

        def delete_version(self, component_name, component_version):
            assert component_name == "francescopace/espectre"
            deletions.append(component_version)

    monkeypatch.setattr(cleaner, "APIClient", Registry)
    monkeypatch.setenv("IDF_COMPONENT_REGISTRY_URL", "https://components.espressif.com")
    monkeypatch.setenv("IDF_COMPONENT_API_TOKEN", "test-token")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    report_path = tmp_path / "cleanup.json"
    cleaner.main(["--keep-per-branch", "2", "--report", str(report_path)] + (["--apply"] if apply else []))
    report = json.loads(report_path.read_text())
    expected = {legacy, legacy_main, "3.0.0-rc2-99-g123abcd.main", "3.0.0-rc2-1-g123abcd.develop"}
    assert {entry["version"] for entry in report["versions"] if entry["action"] == "delete"} == expected
    for branch in ("main", "develop"):
        assert sum(entry["branch"] == branch and entry["action"] == "keep" for entry in report["versions"]) == 2
    assert set(deletions) == (expected if apply else set())
    assert report["deleted"] == deletions
    assert "test-token" not in report_path.read_text()


@pytest.mark.parametrize("failure", ["missing_time", "naive_time", "wrong_component", "no_token", "delete_error"])
def test_sdk_staging_cleanup_fails_without_unsafe_deletions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from idf_component_tools.registry.api_models import ComponentResponse

    cleaner = load_script("cleanup_sdk_registry")
    old = datetime.now(timezone.utc) - timedelta(days=30)
    component = ComponentResponse(
        namespace="francescopace", name="other" if failure == "wrong_component" else "espectre",
        versions=[{"version": f"3.0.0-{index}-g123abcd.main", "created_at": (old + timedelta(days=index)).isoformat(),
                   "component_hash": "a" * 64, "url": "https://example.invalid/component"}
                  for index in range(3)],
    )
    if failure == "missing_time":
        component.versions[0].created_at = None
    elif failure == "naive_time":
        component.versions[0].created_at = old.replace(tzinfo=None).isoformat()
    deletions = []

    class Registry:
        def __init__(self, **kwargs):
            pass

        def get_component_response(self, **kwargs):
            return component

        def delete_version(self, component_name, component_version):
            if deletions:
                raise RuntimeError("Registry refused deletion")
            deletions.append(component_version)

    monkeypatch.setattr(cleaner, "APIClient", Registry)
    monkeypatch.setenv("IDF_COMPONENT_API_TOKEN", "test-token")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    if failure == "no_token":
        monkeypatch.delenv("IDF_COMPONENT_API_TOKEN")
    report_path = tmp_path / "cleanup.json"
    with pytest.raises((ValueError, RuntimeError)):
        cleaner.main(["--apply", "--keep-per-branch", "1", "--report", str(report_path)])
    if failure == "delete_error":
        assert deletions == ["3.0.0-1-g123abcd.main"]
        assert json.loads(report_path.read_text())["deleted"] == deletions
    else:
        assert not deletions


def assert_sdk_registry_installation(files: dict[str, bytes], version: str,
                                     registry_url: str, tmp_path: Path) -> None:
    examples = load_script("build_sdk_package").SDK_EXAMPLES
    assert {"wifi_motion_detection", "wifi_diagnostics"} <= set(examples)
    for project_name in examples:
        prefix = f"examples/{project_name}/"
        manifest = yaml.safe_load(files[prefix + "main/idf_component.yml"])
        assert manifest["dependencies"] == {
            "francescopace/espectre": {"version": version, "registry_url": registry_url}
        }
        source = REPO_ROOT / "src/cpp" / prefix
        for relative in ("CMakeLists.txt", "sdkconfig.defaults", "partitions.csv", "main/app_main.cpp",
                         "main/CMakeLists.txt", "main/Kconfig.projbuild"):
            assert files[prefix + relative] == (source / relative).read_bytes()
        assert prefix + "sdkconfig" not in files
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    recorder = bin_dir / "idf.py"
    recorder.write_text("""#!/bin/sh
printf '%s\\t' "$@"; printf '\\n'
if [ "$1" = create-project-from-example ]; then mkdir "${4##*:}"; fi
""")
    recorder.chmod(0o755)
    guides = {"README.md": "wifi_motion_detection"}
    guides.update({f"examples/{project_name}/README.md": project_name for project_name in examples})
    for name, project_name in guides.items():
        blocks = re.findall(r"```sh\n(.*?)\n```", files[name].decode(), re.DOTALL)
        commands = "\n".join(block for block in blocks if any(token in block for token in (
            "ESPECTRE_VERSION=", "idf.py add-dependency ", "idf.py create-project-from-example ",
        )))
        # Execute the documented shell expansion, replacing every IDF action with a recorder.
        project = tmp_path / name.removesuffix(".md")
        project.mkdir(parents=True)
        result = subprocess.run(["/bin/sh", "-e", "-c", commands],
                                cwd=project, capture_output=True, text=True,
                                env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"})
        assert result.returncode == 0, result.stderr
        calls = [line.rstrip("\t").split("\t") for line in result.stdout.splitlines()]
        dependency = f"francescopace/espectre={version}"
        assert ["create-project-from-example", "--registry-url", registry_url,
                f"{dependency}:{project_name}"] in calls
        if name == "README.md":
            assert ["add-dependency", "--registry-url", registry_url, dependency] in calls


def test_registry_download_selects_and_verifies_each_independent_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    verifier = load_script("verify_sdk_component")
    files = {}
    metadata = {"examples": []}
    for project in verifier.SDK_EXAMPLES:
        archive = tmp_path / f"{project}.zip"
        metadata["examples"].append({"name": project, "url": archive.as_uri()})
        with zipfile.ZipFile(archive, "w") as bundle:
            for relative in ("CMakeLists.txt", "sdkconfig.defaults", "partitions.csv", "main/app_main.cpp",
                             "main/CMakeLists.txt", "main/Kconfig.projbuild", "main/idf_component.yml"):
                data = (REPO_ROOT / "src/cpp/examples" / project / relative).read_bytes()
                files[f"examples/{project}/{relative}"] = data
                bundle.writestr(relative, data)
    monkeypatch.setattr(verifier, "registry_files", lambda *args: metadata)
    monkeypatch.setattr(verifier, "download", lambda url: (tmp_path / Path(url).name).read_bytes())

    for project in verifier.SDK_EXAMPLES:
        args = argparse.Namespace(destination=tmp_path / f"consumer-{project}", example=project,
                                  registry_url="https://registry.example", package_example=False,
                                  example_dir=None, wait_seconds=0, profile="minimal", target="esp32s3")
        verifier.prepare(args, {}, files)
        main = args.destination / project / "main"
        assert (main.parent / "partitions.csv").read_bytes() == files[f"examples/{project}/partitions.csv"]
        assert (main / "app_main.cpp").read_bytes() == files[f"examples/{project}/main/app_main.cpp"]
        dependency = yaml.safe_load((main / "idf_component.yml").read_text())["dependencies"][verifier.COMPONENT_NAME]
        assert dependency["registry_url"] == args.registry_url

    # A registry entry pointing at the motion example must not pass for diagnostics.
    by_name = {item["name"]: item for item in metadata["examples"]}
    by_name["wifi_diagnostics"]["url"] = by_name["wifi_motion_detection"]["url"]
    with pytest.raises(ValueError, match="Component contents differ"):
        verifier.registry_example("https://registry.example", {}, files, 0, "wifi_diagnostics")


@pytest.mark.parametrize(("capacity", "image_bytes", "error"), [
    (2_097_152, 1_835_008, None),  # Exactly 256 KiB free.
    (2_097_152, 1_835_009, "262143 bytes free"),
    (2_097_152, 0, "empty"),
    (1_536_000, 1_000_000, "2 MiB factory app"),  # Enough free space, wrong layout.
])
def test_sdk_example_flash_budget(tmp_path: Path, capacity: int, image_bytes: int, error: str | None) -> None:
    verifier = load_script("verify_sdk_component")
    # ESP-IDF emits fixed-width entries followed by the checksum or erased padding.
    nvs = struct.pack("<HBBII16sI", 0x50AA, 1, 2, 0x9000, 0x6000, b"nvs", 0)
    factory = struct.pack("<HBBII16sI", 0x50AA, 0, 0, 0x10000, capacity, b"factory", 0)
    verifier.write_files(tmp_path, {
        "sdkconfig.defaults": b"",
        "dependencies.lock": b"dependencies: {idf: {version: 6.1.1}}",
        "build/config/sdkconfig.json": b'{"IDF_TARGET":"esp32c5"}',
        "build/project_description.json": b'{"app_bin":"diagnostics.bin","build_components":["main"]}',
        "build/partition_table/partition-table.bin": (nvs + factory).ljust(0xC00, b"\xff"),
    })
    with (tmp_path / "build/diagnostics.bin").open("wb") as image:
        image.truncate(image_bytes)
    if error is None:
        verifier.verify_build_configuration(tmp_path)
    else:
        with pytest.raises(ValueError, match=error):
            verifier.verify_build_configuration(tmp_path)


@pytest.mark.parametrize("version", ["3.0.0", "3.0.0-rc3"])
def test_sdk_archives_and_manifest_are_reproducible(tmp_path: Path, version: str) -> None:
    builder = load_script("build_sdk_package")
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        args = argparse.Namespace(
            channel="release",
            version=version,
            release_tag=version,
            output_dir=str(output),
            component_output_dir=str(tmp_path / f"component-{output.name}" / "espectre"),
            commit="0123456789abcdef0123456789abcdef01234567",
            source_date_epoch=1_800_000_000,
            url_prefix=None,
        )
        builder.build_sdk_package(args)

    first_files = sorted(path.name for path in outputs[0].iterdir())
    second_files = sorted(path.name for path in outputs[1].iterdir())
    assert first_files == second_files
    for filename in first_files:
        assert (outputs[0] / filename).read_bytes() == (outputs[1] / filename).read_bytes()

    verifier = load_script("verify_sdk_component")
    packages = [tmp_path / f"component-{output.name}" for output in outputs]
    inventories = [verifier.load_package(path / "component-inventory.json") for path in packages]
    assert inventories[0] == inventories[1]
    inventory, component_files = inventories[0]
    assert (packages[0] / inventory["archive"]).read_bytes() == (packages[1] / inventory["archive"]).read_bytes()
    component_manifest = yaml.safe_load(component_files["idf_component.yml"])
    api = component_files["API.md"].decode()
    readme = component_files["README.md"].decode()
    # Shared site navigation may remain above the standalone integration guide.
    readme_sections = readme.split("\n## ", 1)[1]
    assert all(urlparse(link).hostname != "espectre.dev" for link in _markdown_links(readme_sections))
    anchors = re.findall(r'<a id="([^"]+)"></a>', api)
    assert len(anchors) == len(set(anchors))
    for document in (readme, api):
        for link in _markdown_links(document):
            if link.startswith("API.md#") or (document is api and link.startswith("#")):
                assert link.split("#", 1)[1] in anchors
    protocol_reference = f"https://github.com/francescopace/espectre/blob/{inventory['commit']}/docs/API.md"
    assert f"]({protocol_reference}#sensing-update-and-calibration)" in readme
    assert f'#define ESPECTRE_SDK_VERSION_STRING "{inventory["version"]}"' in api
    assert inventory["commit"] in api
    assert "namespaceespectre" in anchors
    assert "classespectre_1_1_runtime_frontend_controller" in anchors
    assert "sdk_integration_1integration_logging" in anchors
    assert "template <typename T, size_t Capacity>" in api
    assert "sdk_integration.dox" not in component_files
    source_manifest = yaml.safe_load((REPO_ROOT / "src/cpp/idf_component.yml").read_text())
    assert component_manifest["dependencies"] == source_manifest["dependencies"]
    assert component_manifest["dependencies"]["espressif/mdns"]["registry_url"] == "https://components.espressif.com"
    assert component_manifest["targets"] == source_manifest["targets"]
    assert component_manifest["license"] == "GPL-3.0-only"
    assert component_manifest["version"] == version
    assert {"LICENSE", "LICENSING.md", "THIRD_PARTY_NOTICES.md", "README.md", "API.md"} <= component_files.keys()
    assert not any(part in {"frontend", "build", "managed_components", ".git"}
                   for name in component_files for part in Path(name).parts)
    assert f'"{version}"'.encode() in component_files["runtime/espectre_sdk_version.h"]
    assert_sdk_registry_installation(component_files, version, "https://components.espressif.com",
                                     tmp_path / "consumer")
    for name in ("README.md", "API.md", "LICENSING.md", "THIRD_PARTY_NOTICES.md"):
        for link in _markdown_links(component_files[name].decode()):
            link = link.strip("<>")
            if not link.startswith(("https://", "mailto:", "#")):
                assert link.split("#", 1)[0] in component_files

    manifest_path = next(outputs[0].glob("sdk-manifest-*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["generated_at"] == "2027-01-15T08:00:00+00:00"
    assert manifest["install_surfaces"]["cmake"]["optional_source_groups"] == [
        "ESPECTRE_RUNTIME_FRONTEND_SUPPORT_SOURCES",
        "ESPECTRE_RUNTIME_ESP_IDF_MQTT_SOURCES",
        "ESPECTRE_RUNTIME_ESP_IDF_PROVISIONING_SOURCES",
        "ESPECTRE_RUNTIME_ESP_IDF_DIRECT_SOURCES",
    ]
    zip_path = next(outputs[0].glob("*.zip"))
    with zipfile.ZipFile(zip_path) as archive:
        archived = set(archive.namelist())
        component_cmake_name = next(
            name for name in archived if name.endswith("/src/cpp/CMakeLists.txt")
        )
        doxy_name = next(name for name in archived if name.endswith("/src/cpp/Doxyfile"))
        bundled_doxyfile = archive.read(doxy_name).decode("utf-8")
        guide_name = next(name for name in archived if name.endswith("/docs/SDK.md"))
        bundled_guide = archive.read(guide_name).decode("utf-8")
        facade_name = next(name for name in archived if name.endswith("/src/cpp/espectre_sdk.h"))
        bundled_facade = archive.read(facade_name).decode("utf-8")
    bundle_root = component_cmake_name.removesuffix("/src/cpp/CMakeLists.txt")
    assert f"{bundle_root}/CMakeLists.txt" not in archived
    assert f"{bundle_root}/src/cpp/sdk_integration.dox" in archived
    guide_sections = bundled_guide.split("\n## ", 1)[1]
    assert all(urlparse(link).hostname != "espectre.dev" for link in _markdown_links(guide_sections))
    assert manifest["install_surfaces"]["esp_idf_component"]["component_root"] == "src/cpp"
    assert re.search(r"(?m)^OUTPUT_DIRECTORY\s*=\s*output\s*$", bundled_doxyfile)
    assert re.search(rf"(?m)^PROJECT_NUMBER\s*=\s*{re.escape(version)}\s*$", bundled_doxyfile)
    assert re.search(r"(?m)^GENERATE_HTML\s*=\s*NO\s*$", bundled_doxyfile)
    assert re.search(r"(?m)^GENERATE_XML\s*=\s*YES\s*$", bundled_doxyfile)
    assert not any("/src/cpp/doxygen/" in path for path in archived)
    assert "docs/web/artifacts/sdk" not in bundled_doxyfile
    assert "https://github.com/francescopace/espectre/blob/0123456789abcdef0123456789abcdef01234567/docs/CSI.md" in bundled_guide
    assert "https://github.com/francescopace/espectre/blob/0123456789abcdef0123456789abcdef01234567/LICENSING.md" in bundled_guide
    assert "https://github.com/francescopace/espectre/blob/0123456789abcdef0123456789abcdef01234567/docs/SDK.md" in bundled_facade
    assert "https://github.com/francescopace/espectre/blob/main/docs/SDK.md" not in bundled_facade
    assert re.search(r"\]\((?!https?://|mailto:|#)[^)]+\.md(?:#[^)]+)?\)", bundled_guide) is None
    repo_doxyfile = (REPO_ROOT / "src" / "cpp" / "Doxyfile").read_text(encoding="utf-8")
    assert re.search(r"(?m)^OUTPUT_DIRECTORY\s*=\s*docs/web/artifacts/sdk\s*$", repo_doxyfile)
    assert re.search(r"(?m)^PROJECT_NUMBER\s*=\s*UNSTAMPED\s*$", repo_doxyfile)
    assert any(path.endswith("/THIRD_PARTY_NOTICES.md") for path in archived)
    for artifact in manifest["artifacts"]:
        assert artifact["sha256"] == file_sha256(outputs[0] / artifact["filename"])


@pytest.mark.parametrize(("manifest_name", "field", "value"), [
    ("idf_component.yml", (), None),
    ("idf_component.yml", ("version",), "3.0.1"),
    ("idf_component.yml", ("license",), "MIT"),
    ("idf_component.yml", ("repository_info", "commit_sha"), "b" * 40),
    ("idf_component.yml", ("dependencies", "idf", "version"), ">=5.0"),
    ("idf_component.yml", ("targets",), ["esp32c3"]),
    ("idf_component.yml", ("targets",), ["esp32s2", "esp32c3"]),
    ("idf_component.yml", ("files", "use_gitignore"), 1),
    ("idf_component.yml", ("description",), "Unexpected field"),
    ("examples/wifi_motion_detection/main/idf_component.yml",
     ("dependencies", "francescopace/espectre", "version"), "3.0.1"),
    ("examples/wifi_motion_detection/main/idf_component.yml",
     ("dependencies", "francescopace/espectre", "registry_url"), "https://other.example"),
    ("examples/wifi_motion_detection/main/idf_component.yml",
     ("dependencies", "francescopace/espectre", "override_path"), "../../espectre"),
])
def test_registry_and_install_checks_preserve_manifest_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    manifest_name: str, field: tuple[str, ...], value: object,
) -> None:
    from idf_component_tools.registry import multi_storage_client

    verifier = load_script("verify_sdk_component")
    manifest = {
        "version": "3.0.0",
        "license": "GPL-3.0-only",
        "repository_info": {"commit_sha": "a" * 40},
        "dependencies": {"idf": {"version": ">=5.5.3"}},
        "targets": ["esp32c3", "esp32s2"],
        "files": {"use_gitignore": True},
    }
    example_name = "examples/wifi_motion_detection/main/idf_component.yml"
    example = {"dependencies": {verifier.COMPONENT_NAME: {
        "version": "3.0.0", "registry_url": "https://registry.example",
    }}}
    manifests = {"idf_component.yml": manifest, example_name: example}
    expected = {
        "idf_component.yml": yaml.safe_dump(manifest, sort_keys=False).encode(),
        "sdk.cpp": b"void setup() {}\n",
        example_name: yaml.safe_dump(example, sort_keys=False).encode(),
    }
    if field:
        parent = manifests[manifest_name]
        for key in field[:-1]:
            parent = parent[key]
        parent[field[-1]] = value
    actual = {**expected, **{name: yaml.safe_dump(data, sort_keys=True).encode()
                            for name, data in manifests.items()}}
    archive = tmp_path / "registry.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, data in actual.items():
            zipped.writestr(name, data)
    metadata = {"download_url": "https://registry.example/component.zip"}

    class RegistryClient:
        registry_storage_client = True

        def __init__(self, **kwargs):
            pass

        def component(self, name, version):
            assert name == verifier.COMPONENT_NAME and version == "==3.0.0"
            return metadata

    monkeypatch.setattr(multi_storage_client, "MultiStorageClient", RegistryClient)
    monkeypatch.setattr(verifier, "download", lambda url: archive.read_bytes())
    inventory = {"version": "3.0.0", "files": verifier.hashes(expected)}
    project = tmp_path / "wifi_motion_detection"
    verifier.write_files(project / "managed_components/francescopace__espectre", actual)
    (project / "dependencies.lock").write_text(yaml.safe_dump({
        "target": "esp32c3",
        "dependencies": {verifier.COMPONENT_NAME: {"version": "3.0.0", "source": {"type": "service"}}},
    }))
    checks = (
        lambda: verifier.registry_files("https://registry.example", inventory, expected, 0),
        lambda: verifier.verify_install(project, inventory, expected, "esp32c3"),
    )
    for check in checks:
        if field:
            with pytest.raises(ValueError, match=f"Component contents differ: {re.escape(manifest_name)}$"):
                check()
        else:
            check()
    if not field:
        # Local artifact hashes remain byte-exact, even for equivalent YAML.
        with pytest.raises(ValueError, match="Component contents differ"):
            verifier.require_same_files(verifier.hashes(actual), inventory["files"])
        for name in expected:
            changed = {**actual, name: actual[name] + b"# changed\n"} if name == "sdk.cpp" else {
                key: data for key, data in actual.items() if key != name
            }
            with pytest.raises(ValueError, match="Component contents differ"):
                verifier.require_same_files(verifier.hashes(changed, normalize_manifest=True),
                                            verifier.hashes(expected, normalize_manifest=True))
        with pytest.raises(ValueError, match="Component contents differ: extra.cpp"):
            verifier.require_same_files(verifier.hashes({**actual, "extra.cpp": b""}, normalize_manifest=True),
                                        verifier.hashes(expected, normalize_manifest=True))


def test_web_sdk_rejects_a_channel_mismatch_before_cleaning(tmp_path: Path) -> None:
    stage = load_script("stage_web_sdk")
    sdk_dir = tmp_path / "sdk"
    output_dir = tmp_path / "output"
    sdk_dir.mkdir()
    output_dir.mkdir()
    (sdk_dir / "sdk-manifest-release.json").write_text(
        json.dumps({"schema_version": 2, "channel": "release"}), encoding="utf-8"
    )
    sentinel = output_dir / "index.html"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="channel mismatch"):
        stage.stage_web_sdk(
            argparse.Namespace(
                sdk_dir=str(sdk_dir),
                output_dir=str(output_dir),
                channel="preview",
            )
        )
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_web_sdk_normalizes_matching_legacy_version_aliases() -> None:
    stage = load_script("stage_web_sdk")
    manifest = {
        "schema_version": 1,
        "version": "3.0.0-rc1",
        "package_version": "3.0.0-rc1",
        "sdk_version": "3.0.0-rc1",
    }

    normalized = stage.normalize_sdk_manifest(manifest)

    assert normalized["schema_version"] == 2
    assert normalized["version"] == "3.0.0-rc1"
    assert "package_version" not in normalized
    assert "sdk_version" not in normalized
    assert manifest["schema_version"] == 1


def test_web_sdk_rejects_conflicting_legacy_version_aliases() -> None:
    stage = load_script("stage_web_sdk")
    manifest = {
        "schema_version": 1,
        "version": "3.0.0-rc1",
        "package_version": "2.8.0",
        "sdk_version": "3.0.0-rc1",
    }

    with pytest.raises(ValueError, match="Legacy SDK version aliases disagree"):
        stage.normalize_sdk_manifest(manifest)


@pytest.mark.parametrize(
    ("version", "expected_stability", "production_ready"),
    [
        ("3.0.0", "final", True),
        ("3.0.0-rc1", "prerelease", False),
    ],
)
def test_release_sdk_page_exposes_version_stability(
    version: str, expected_stability: str, production_ready: bool
) -> None:
    stage = load_script("stage_web_sdk")
    manifest = {
        "channel": "release",
        "version": version,
        "release_tag": version,
        "protocol_version": 1,
        "supported_esp_idf": ">=5.5.0",
        "commit": "0123456789abcdef",
        "artifacts": [
            {
                "url": f"https://example.invalid/espectre-sdk-{version}.zip",
                "format": "zip",
                "filename": f"espectre-sdk-{version}.zip",
            }
        ],
        "install_surfaces": {
            "cmake": {
                "entrypoint": "src/cpp/espectre_sources.cmake",
                "optional_source_groups": [],
            },
            "esp_idf_component": {
                "component_root": "src/cpp",
                "cmake": "src/cpp/CMakeLists.txt",
                "kconfig": "src/cpp/Kconfig.projbuild",
            },
        },
    }

    page = stage.render_page(manifest, "release")

    assert f'data-sdk-stability="{expected_stability}"' in page
    assert ('data-sdk-production-ready="false"' in page) is not production_ready


def test_web_sdk_page_escapes_manifest_metadata() -> None:
    stage = load_script("stage_web_sdk")
    payload = '"><script>alert(1)</script>'
    manifest = {
        "channel": "release",
        "version": payload,
        "release_tag": payload,
        "protocol_version": payload,
        "supported_esp_idf": payload,
        "commit": payload,
        "artifacts": [{"url": f"https://example.invalid/{payload}", "format": "zip", "filename": payload}],
        "install_surfaces": {
            "cmake": {"entrypoint": payload, "optional_source_groups": [payload]},
            "esp_idf_component": {
                "component_root": payload,
                "cmake": payload,
                "kconfig": payload,
            },
        },
    }

    page = stage.render_page(manifest, "release")

    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&quot;&gt;&lt;script&gt;" in page


@pytest.mark.parametrize("artifact_url", ["javascript:alert(1)", "https:artifact.zip"])
def test_web_sdk_manifest_rejects_unsafe_artifact_urls(artifact_url: str) -> None:
    stage = load_script("stage_web_sdk")
    manifest = {
        "schema_version": 2,
        "channel": "preview",
        "version": "3.0.0-1-gabcdef1",
        "release_tag": "snapshot",
        "protocol_version": "1",
        "supported_esp_idf": ">=5.5.0",
        "commit": "abcdef1",
        "artifacts": [{"url": artifact_url, "format": "zip", "filename": "sdk.zip"}],
        "install_surfaces": {
            "cmake": {"entrypoint": "src/cpp/espectre_sources.cmake", "optional_source_groups": []},
            "esp_idf_component": {
                "component_root": "src/cpp",
                "cmake": "src/cpp/CMakeLists.txt",
                "kconfig": "src/cpp/Kconfig.projbuild",
            },
        },
    }

    with pytest.raises(ValueError, match="root-relative or HTTPS"):
        stage.validate_sdk_manifest(manifest, "preview")


@pytest.mark.parametrize("tag", ["v3.0.0", "03.0.0", "3.0.0-01", "3.0", "release"])
def test_release_validator_rejects_non_semver_tags(tag: str) -> None:
    validator = load_script("validate_release")
    with pytest.raises(ValueError, match="semantic versioning"):
        validator.validate(tag)


def test_release_validator_requires_a_finalized_matching_changelog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    validator = load_script("validate_release")
    changelog = tmp_path / "CHANGELOG.md"
    monkeypatch.setattr(validator, "CHANGELOG", changelog)
    monkeypatch.setattr(validator, "detect_git_version", lambda **_kwargs: "3.0.0-rc1")

    changelog.write_text("## [3.0.0-rc1] - Unreleased\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not finalized"):
        validator.validate("3.0.0-rc1")

    changelog.write_text("## [3.0.0-rc1] - 2026-08-12\n", encoding="utf-8")
    validator.validate("3.0.0-rc1")


def test_sdk_packaging_requires_a_stamped_identity(tmp_path: Path) -> None:
    builder = load_script("build_sdk_package")
    with pytest.raises(ValueError, match="Unable to detect ESPECTRE_SDK_VERSION_STRING"):
        builder.detect_sdk_version()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    with pytest.raises(ValueError, match="git describe failed"):
        load_script("detect_git_version").detect_git_version(tmp_path)


@pytest.mark.parametrize(
    ("defines", "descriptor", "expected"),
    [
        ({}, "3.0.0-rc1", "3.0.0-rc1"),
        ({"APP_PROJECT_VER": "idf-build"}, "2026.8.2", "idf-build"),
        ({}, "2026.8.2", "2026.8.2"),
        ({}, "", "unknown"),
        ({}, None, "unknown"),
    ],
)
def test_frontend_firmware_version(
    tmp_path: Path, defines: dict[str, str], descriptor: str | None, expected: str,
) -> None:
    if descriptor is not None:
        (tmp_path / "esp_app_desc.h").write_text(
            'struct esp_app_desc_t { const char *version; };\n'
            'inline const esp_app_desc_t *esp_app_get_description() {\n'
            f'  static const esp_app_desc_t value = {{{json.dumps(descriptor)}}};\n'
            '  return &value;\n}\n',
            encoding="utf-8",
        )
    probe = tmp_path / "version.cpp"
    probe.write_text(
        '#include "frontend/frontend_firmware_version.h"\n'
        '#include "runtime/espectre_sdk_version.h"\n'
        '#include <string_view>\n'
        'int main() {\n'
        f'  return std::string_view(espectre::frontend_firmware_version()) == {json.dumps(expected)}\n'
        '      && std::string_view(espectre::espectre_sdk_version()) == "0.0.0" ? 0 : 1;\n}\n',
        encoding="utf-8",
    )
    cpp = REPO_ROOT / "src/cpp"
    executable = tmp_path / "version"
    subprocess.run(
        ["c++", "-std=c++17", "-Werror", "-I", str(tmp_path), "-I", str(cpp),
         *(f"-D{name}={json.dumps(value)}" for name, value in defines.items()),
         str(cpp / "frontend/frontend_firmware_version.cpp"),
         str(probe), "-o", str(executable)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("stamped", [None, "3.0.0-rc1"])
@pytest.mark.parametrize("override", [None, "3.1.0-ci", "major_only", "string_only"])
def test_sdk_version_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    stamped: str | None, override: str | None,
) -> None:
    builder = load_script("build_sdk_package")
    cpp = tmp_path / "vendor/sdk/src/cpp"
    (cpp / "runtime").mkdir(parents=True)
    header = cpp / "runtime/espectre_sdk_version.h"
    shutil.copyfile(REPO_ROOT / "src/cpp/runtime/espectre_sdk_version.h", header)
    if stamped:
        builder.stamp_sdk_version_header(header, stamped)
        assert builder.detect_sdk_version(header) == stamped

    # A vendored SDK keeps its own identity, even inside a tagged application.
    for command in (
        ["git", "init", "-q", str(tmp_path)],
        ["git", "-C", str(tmp_path), "add", "."],
        ["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c",
         "user.email=test@example.com", "-c", "commit.gpgsign=false",
         "commit", "-qm", "Application fixture"],
        ["git", "-C", str(tmp_path), "tag", "--no-sign", "9.9.9"],
    ):
        subprocess.run(command, check=True, capture_output=True, text=True)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "unrelated-firmware-version")
    partial = override in ("major_only", "string_only")
    expected = "0.0.0" if partial else override or stamped or "0.0.0"
    major, minor, patch = builder.parse_version_core(expected)
    source = (
        '#include "runtime/espectre_sdk_version.h"\n'
        '#include <string_view>\n'
        f'static_assert(std::string_view(espectre::espectre_sdk_version()) == "{expected}");\n'
        f'static_assert(ESPECTRE_SDK_VERSION_MAJOR == {major});\n'
        f'static_assert(ESPECTRE_SDK_VERSION_MINOR == {minor});\n'
        f'static_assert(ESPECTRE_SDK_VERSION_PATCH == {patch});\n'
        f'#if !ESPECTRE_SDK_VERSION_AT_LEAST({major}, {minor}, {patch})\n'
        '#error "SDK must satisfy its own numeric version"\n'
        '#endif\n'
        f'#if ESPECTRE_SDK_VERSION_AT_LEAST({major + 1}, 0, 0)\n'
        '#error "SDK must not satisfy a newer release"\n'
        '#endif\n'
    )
    command = ["c++", "-std=c++17", "-Werror", "-fsyntax-only", "-x", "c++", "-I", str(cpp), "-"]
    if override == "major_only":
        command.append("-DESPECTRE_SDK_VERSION_MAJOR=3")
    elif override == "string_only":
        command.append('-DESPECTRE_SDK_VERSION_STRING="3.1.0-ci"')
    elif override:
        command.extend([
            f'-DESPECTRE_SDK_VERSION_STRING="{override}"',
            f"-DESPECTRE_SDK_VERSION_MAJOR={major}",
            f"-DESPECTRE_SDK_VERSION_MINOR={minor}",
            f"-DESPECTRE_SDK_VERSION_PATCH={patch}",
        ])
    result = subprocess.run(
        command, cwd=cpp, input=source, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_native_loop_processes_wifi_events_before_frontend_updates() -> None:
    source = (
        REPO_ROOT / "src" / "cpp" / "frontend" / "native" / "app" / "main" / "app_main.cpp"
    ).read_text(encoding="utf-8")
    loop = source[source.index("void espectre_loop_task") : source.index("bool init_wifi_station")]

    assert loop.index("g_wifi_manager.loop();") < loop.index("g_frontend->loop();")


@pytest.mark.parametrize("legacy_sdk", [False, True])
@pytest.mark.parametrize(("s2", "log_v2", "idf_patch", "expect_fix"), [
    (False, True, 1, False),
    (True, False, 1, False),
    (True, True, 0, False),
    (True, True, 1, True),
])
def test_native_sdk_startup_compatibility(
    tmp_path: Path, legacy_sdk: bool, s2: bool, log_v2: bool, idf_patch: int, expect_fix: bool,
) -> None:
    """Run Native's component registration with the selected SDK and no firmware toolchain."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not installed")
    sdk = REPO_ROOT / "src/cpp"
    if legacy_sdk:
        sdk = tmp_path
        (sdk / "espectre_sources.cmake").write_text("set(ESPECTRE_CORE_SOURCES core.cpp)\n", encoding="utf-8")
    component = REPO_ROOT / "src/cpp/frontend/native/espectre/CMakeLists.txt"
    script = tmp_path / "probe.cmake"
    script.write_text(
        'set(COMPONENT_LIB native)\n'
        'set(IDF_VERSION_MAJOR 6)\nset(IDF_VERSION_MINOR 1)\n'
        'function(idf_component_register)\nendfunction()\n'
        'function(idf_component_get_property out component property)\n'
        '    set(${out} "${component}" PARENT_SCOPE)\nendfunction()\n'
        'function(target_include_directories)\nendfunction()\n'
        'function(target_link_options)\nendfunction()\n'
        'function(target_compile_definitions)\n    message(STATUS "${ARGV}")\nendfunction()\n'
        f'include("{component.as_posix()}")\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, f"-DESPECTRE_SDK_ROOT={sdk}", f"-DCONFIG_IDF_TARGET_ESP32S2={s2}",
         f"-DCONFIG_LOG_VERSION_2={log_v2}", f"-DIDF_VERSION_PATCH={idf_patch}", "-P", str(script)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("log;PRIVATE;CONFIG_LOG_API_CONSTRAINED_ENV_SAFE=1") == int(expect_fix)


def test_git_version_cmake_honors_environment(tmp_path: Path) -> None:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not installed")
    script = tmp_path / "probe.cmake"
    cmake_file = (REPO_ROOT / "src" / "cpp" / "espectre_git_version.cmake").as_posix()
    script.write_text(
        f'include("{cmake_file}")\n'
        "if(NOT ESPECTRE_GIT_VERSION STREQUAL \"2.8.0-99-gdeadbee\")\n"
        "  message(FATAL_ERROR \"got ${ESPECTRE_GIT_VERSION}\")\n"
        "endif()\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["ESPECTRE_GIT_VERSION"] = "2.8.0-99-gdeadbee"
    result = subprocess.run(
        [cmake, "-P", str(script)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_detect_git_version_ignores_rolling_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = load_script("detect_git_version")

    def fake_run(command, **_kwargs):
        assert command == list(detector.GIT_DESCRIBE_CMD)
        class Result:
            returncode = 0
            stdout = "2.8.0-237-g7439944\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(detector.subprocess, "run", fake_run)
    assert detector.detect_git_version() == "2.8.0-237-g7439944"
    assert detector.parse_version_core("2.8.0-237-g7439944") == (2, 8, 0)
    assert detector.parse_version_core("3.0.0-rc1") == (3, 0, 0)
    with pytest.raises(ValueError, match="numeric MAJOR.MINOR.PATCH"):
        detector.parse_version_core("preview")


def test_firmware_workaround_reviews_match_dependency_pins() -> None:
    """Report each workaround that needs review when its dependencies change."""
    from espectre_cli.micro_firmware import MICROPYTHON_FIRMWARE_BUILD

    lock = REPO_ROOT / "src/python/micro_espectre/firmware/lockfiles/dependencies.lock.esp32s2"
    s2_dependencies = yaml.safe_load(lock.read_text(encoding="utf-8"))["dependencies"]
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    esphome = re.search(r"^esphome==([^\s#]+)", requirements, re.MULTILINE)
    assert esphome, "Expected an exact ESPHome pin in requirements.txt"
    pins = {
        "esp-idf": IDF_VERSION,
        "esphome": esphome.group(1),
        "micropython": MICROPYTHON_FIRMWARE_BUILD,
        "tinyusb": s2_dependencies["espressif/tinyusb"]["version"][:12],
    }
    markers = subprocess.check_output(
        ["git", "grep", "-nF", "WORKAROUND(", "--", "src/cpp", "src/python", ":!**/third_party/**"],
        cwd=REPO_ROOT, text=True,
    )
    stale = []
    for line in markers.splitlines():
        path, number, comment = line.split(":", 2)
        match = re.fullmatch(r"\s*(?:#|//) WORKAROUND\(([\w-]+)\) (.+)", comment)
        assert match, f"Malformed workaround marker at {path}:{number}"
        name, dependencies = match.groups()
        for item in dependencies.split():
            dependency, reviewed = item.split("=")
            current = pins[dependency]
            if reviewed != current:
                stale.append(f"{path}:{number} {name} ({dependency} {reviewed} -> {current})")
    assert not stale, "Review workarounds in docs/RELEASING.md before updating markers:\n" + "\n".join(stale)


@pytest.mark.parametrize(("idf_version", "supported", "external_mqtt"), [
    ("5.5.0", False, False),
    ("5.5.1", False, False),
    ("5.5.2", False, False),
    ("5.5.3", True, False),
    ("5.5.4", True, False),
    ("5.5.5", True, False),
    ("5.5.6", True, False),
    ("6.0.0", True, True),
    ("6.0.3", True, True),
    ("6.1.0", True, True),
    ("6.1.1", True, True),
])
@pytest.mark.parametrize("mqtt_enabled", [False, True])
def test_sdk_idf_and_mqtt_compatibility(idf_version, supported, external_mqtt, mqtt_enabled, monkeypatch):
    from idf_component_tools.manifest import if_parser

    manifest = yaml.safe_load((REPO_ROOT / "src/cpp/idf_component.yml").read_text())
    dependencies = manifest["dependencies"]
    assert SimpleSpec(dependencies["idf"]["version"]).match(Version(idf_version)) is supported
    mqtt = dependencies["espressif/mqtt"]
    assert mqtt["registry_url"] == "https://components.espressif.com"
    monkeypatch.setattr(if_parser, "get_idf_version", lambda: idf_version)
    monkeypatch.setitem(if_parser.KCONFIG_CONTEXT.get().sdkconfig, "ESPECTRE_SDK_ENABLE_MQTT", mqtt_enabled)
    assert all(if_parser.parse_if_clause(rule["if"]).get_value()
               for rule in mqtt["rules"]) is (external_mqtt and mqtt_enabled)


@pytest.mark.parametrize("channel", ["preview", "develop"])
@pytest.mark.parametrize(("source_version", "registry_base"), [
    ("2.8.0-237-g7439944", "2.8.0-237-g7439944"),
    ("3.0.0-rc2-4-g7439944", "3.0.0-rc2-4-g7439944"),
    ("3.0.0-rc2", "3.0.0-rc2"),
    ("3.0.0", "3.0.0-0-g7439944"),
])
def test_sdk_snapshot_stamps_git_describe_identity(
    tmp_path: Path, channel: str, source_version: str, registry_base: str,
) -> None:
    builder = load_script("build_sdk_package")
    preview_tag, develop_tag = _ota_release_tags()
    release_tag = preview_tag if channel == "preview" else develop_tag
    args = argparse.Namespace(
        channel=channel,
        version=source_version,
        release_tag=release_tag,
        output_dir=str(tmp_path),
        component_output_dir=str(tmp_path / "registry" / "espectre"),
        commit="7439944d441e9a8e485a1d610d99265d743e93f8",
        source_date_epoch=1_800_000_000,
        url_prefix=None,
    )
    manifest = builder.build_sdk_package(args)
    manifest_path = tmp_path / f"sdk-manifest-{channel}.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert load_script("detect_git_version").version_from_sdk_dir(tmp_path) == args.version
    assert load_script("stage_web_sdk").load_sdk_manifest(tmp_path) == manifest
    assert manifest["schema_version"] == 2
    assert manifest["version"] == source_version
    assert "package_version" not in manifest
    assert "sdk_version" not in manifest
    assert manifest["release_tag"] == release_tag
    component_manifest = yaml.safe_load(builder.IDF_COMPONENT_MANIFEST.read_text())
    assert manifest["supported_esp_idf"] == component_manifest["dependencies"]["idf"]["version"]
    assert manifest["artifacts"][0]["filename"] == f"espectre-sdk-{channel}.tar.gz"
    assert f"/releases/download/{release_tag}/" in manifest["artifacts"][0]["url"]

    zip_path = tmp_path / f"espectre-sdk-{channel}.zip"
    with zipfile.ZipFile(zip_path) as archive:
        header_name = next(name for name in archive.namelist() if name.endswith("/src/cpp/runtime/espectre_sdk_version.h"))
        header = archive.read(header_name).decode("utf-8")
        yml_name = next(name for name in archive.namelist() if name.endswith("/src/cpp/idf_component.yml"))
        yml = archive.read(yml_name).decode("utf-8")
        doxy_name = next(name for name in archive.namelist() if name.endswith("/src/cpp/Doxyfile"))
        bundled_doxyfile = archive.read(doxy_name).decode("utf-8")
    assert f'#define ESPECTRE_SDK_VERSION_STRING "{source_version}"' in header
    assert f"#define ESPECTRE_SDK_VERSION_MAJOR {Version(source_version).major}" in header
    assert "ESPectre SDK version is unresolved" not in header
    assert f'version: "{source_version}"' in yml
    source_manifest = builder.IDF_COMPONENT_MANIFEST.read_text(encoding="utf-8")
    assert yml.split("\ndependencies:\n", 1)[1] == source_manifest.split("\ndependencies:\n", 1)[1]
    assert yaml.safe_load(yml)["dependencies"]["idf"] == component_manifest["dependencies"]["idf"]
    assert "espressif/mdns:" in yml
    assert set(yaml.safe_load(yml)["dependencies"]) == {"idf", "espressif/mdns", "espressif/mqtt"}
    assert re.search(rf"(?m)^PROJECT_NUMBER\s*=\s*{re.escape(source_version)}\s*$", bundled_doxyfile)

    inventory_path = tmp_path / "registry" / "component-inventory.json"
    inventory, files = load_script("verify_sdk_component").load_package(inventory_path)
    registry_version = inventory["version"]
    assert_sdk_registry_installation(files, registry_version,
                                     "https://components-staging.espressif.com", tmp_path / "consumer")
    branch = "main" if channel == "preview" else "develop"
    assert registry_version == f"{registry_base}.{branch}"
    assert f'#define ESPECTRE_SDK_VERSION_STRING "{registry_version}"'.encode() in files["API.md"]
    assert args.commit.encode() in files["API.md"]
    assert Version(registry_version).prerelease
    assert SimpleSpec(f"=={registry_version}").match(Version(registry_version))
    assert f'#define ESPECTRE_SDK_VERSION_STRING "{registry_version}"'.encode() in files[
        "runtime/espectre_sdk_version.h"
    ]
    assert inventory["commit"] == args.commit
    command = [sys.executable, str(SCRIPTS_DIR / "verify_sdk_component.py"), "check",
               "--inventory", str(inventory_path), "--expected-commit", args.commit,
               "--snapshot-channel"]
    result = subprocess.run([*command, channel], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    other_channel = "develop" if channel == "preview" else "preview"
    result = subprocess.run([*command, other_channel], capture_output=True, text=True)
    assert result.returncode != 0
    assert "snapshot channel" in result.stderr
    command[-2] = "0" * 40
    result = subprocess.run([*command, channel], capture_output=True, text=True)
    assert result.returncode != 0
    assert "source commit" in result.stderr
    for relative_path in (
        "src/cpp/frontend/native/espectre/idf_component.yml",
        "src/cpp/frontend/esphome/components/espectre/idf_component.yml",
        "src/cpp/frontend/matter/espectre/idf_component.yml",
        "src/cpp/frontend/matter/app/main/idf_component.yml",
    ):
        frontend_manifest = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        dependencies = yaml.safe_load(frontend_manifest)["dependencies"]
        idf_spec = dependencies["idf"]["version"]
        assert SimpleSpec(idf_spec).match(Version(IDF_VERSION))
        assert "espressif/esp_tinyusb" not in dependencies

    native_manifest = (
        REPO_ROOT / "src" / "cpp" / "frontend" / "native" / "espectre" / "idf_component.yml"
    ).read_text(encoding="utf-8")
    assert 'improv/improv:\n    version: "1.2.7"' in native_manifest
    assert "git:" not in native_manifest

    matter_manifest = (
        REPO_ROOT / "src" / "cpp" / "frontend" / "matter" / "espectre" / "idf_component.yml"
    ).read_text(encoding="utf-8")
    assert 'improv/improv:\n    version: "1.2.7"' in matter_manifest
    assert "git:" not in matter_manifest
    assert "esp32s2" not in matter_manifest
    for relative_path in (
        "src/cpp/frontend/matter/app/main/idf_component.yml",
        "src/cpp/frontend/esphome/components/espectre/idf_component.yml",
    ):
        assert "improv" not in (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    assert not (
        REPO_ROOT / "src" / "cpp" / "frontend" / "matter" / "app" / "sdkconfig.defaults.esp32s2"
    ).exists()


@pytest.mark.parametrize(("release", "supported"), [
    ("0.9.9", False),
    ("1.0.0", True),
    ("1.1.0", True),
    ("1.9.9", True),
    ("2.0.0", False),
])
def test_sdk_and_native_mqtt_compatibility(release: str, supported: bool) -> None:
    sdk = yaml.safe_load((REPO_ROOT / "src/cpp/idf_component.yml").read_text(encoding="utf-8"))
    native_manifest = REPO_ROOT / "src/cpp/frontend/native/espectre/idf_component.yml"
    native = yaml.safe_load(native_manifest.read_text(encoding="utf-8"))
    sdk_range = sdk["dependencies"]["espressif/mqtt"]["version"]
    assert native["dependencies"]["espressif/mqtt"]["version"] == sdk_range
    assert SimpleSpec(sdk_range).match(Version(release)) is supported


def test_frontend_mdns_and_mqtt_compatibility_with_installed_esphome(tmp_path: Path) -> None:
    config = tmp_path / "mdns.yaml"
    config.write_text(
        "esphome:\n  name: mdns-test\n  build_path: build\n"
        "esp32:\n  variant: ESP32\n  framework:\n    type: esp-idf\n"
        "network: {}\nmdns: {}\nmqtt:\n  broker: 192.0.2.1\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "esphome", "compile", str(config), "--only-generate"],
        env={**os.environ, "ESPHOME_DATA_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    frontend_root = REPO_ROOT / "src/cpp/frontend"
    manifests = {
        "ESPHome": tmp_path / "build/src/idf_component.yml",
        "Native": frontend_root / "native/espectre/idf_component.yml",
        "Matter": frontend_root / "matter/espectre/idf_component.yml",
    }
    dependencies_by_frontend = {
        frontend: yaml.safe_load(path.read_text(encoding="utf-8"))["dependencies"]
        for frontend, path in manifests.items()
    }
    pins = {}
    for frontend, dependencies in dependencies_by_frontend.items():
        assert "espressif/mdns" in dependencies, f"{frontend} is missing espressif/mdns"
        dependency = dependencies["espressif/mdns"]
        pin = dependency.get("version") if isinstance(dependency, dict) else dependency
        try:
            pins[frontend] = Version(pin.removeprefix("==").strip())
        except (AttributeError, ValueError):
            pytest.fail(f"{frontend} must pin an exact espressif/mdns version, got {pin!r}")

    assert len(set(pins.values())) == 1, f"espressif/mdns version mismatch: {pins}"

    sdk = yaml.safe_load((REPO_ROOT / "src/cpp/idf_component.yml").read_text(encoding="utf-8"))
    assert SimpleSpec(sdk["dependencies"]["espressif/mdns"]["version"]).match(pins["ESPHome"])
    mqtt_version = dependencies_by_frontend["ESPHome"]["espressif/mqtt"]["version"].removeprefix("==").strip()
    assert SimpleSpec(sdk["dependencies"]["espressif/mqtt"]["version"]).match(Version(mqtt_version))


def _generate_esphome(
    tmp_path: Path, config: dict, *, sdk_root=None, esphome_version: str | None = None,
) -> subprocess.CompletedProcess:
    """Run ESPHome validation and code generation without building firmware."""
    path = tmp_path / "device.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    env = {**os.environ, "ESPHOME_DATA_DIR": str(tmp_path)}
    env.pop("ESPECTRE_SDK_ROOT", None)
    if sdk_root is not None:
        env["ESPECTRE_SDK_ROOT"] = str(sdk_root)
    command = [sys.executable, "-m", "esphome"]
    if esphome_version is not None:
        # Exercise version gates with the installed validator, without fetching other releases.
        command = [sys.executable, "-c", (
            "import esphome.const, sys\n"
            "esphome.const.__version__ = sys.argv.pop(1)\n"
            "from esphome.__main__ import main\n"
            "sys.exit(main())\n"
        ), esphome_version]
    return subprocess.run(
        [*command, "compile", str(path), "--only-generate"],
        env=env, capture_output=True, text=True, timeout=60,
    )


def _esphome_direct_config(direct, components=ESPHOME_COMPONENTS) -> dict:
    config = {
        "esphome": {"name": "sdk-test", "build_path": "build"},
        "esp32": {"variant": "ESP32C5", "framework": {"type": "esp-idf"}},
        "logger": {},
        "wifi": {"ap": {"ssid": "SDK test"}},
        "espectre": {},
    }
    if direct is not None:
        config["external_components"] = [{
            "source": {"type": "local", "path": str(components)},
            "components": ["espectre_direct"],
        }]
        config["espectre_direct"] = direct
    return config


def _esphome_sdk_dependency(tmp_path: Path, *, direct=None, sdk_root=None, components=ESPHOME_COMPONENTS) -> dict:
    """Read the SDK selected by ESPHome without building firmware."""
    config = _esphome_direct_config(direct, components)
    result = _generate_esphome(tmp_path, config, sdk_root=sdk_root)
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = yaml.safe_load((tmp_path / "build/src/idf_component.yml").read_text(encoding="utf-8"))
    return manifest["dependencies"]["francescopace/espectre"]


def test_esphome_direct_uses_checkout_sdk_when_available(tmp_path: Path) -> None:
    source = REPO_ROOT / "src/cpp"
    selected = _esphome_sdk_dependency(tmp_path, direct={})
    staged = Path(selected["path"])
    assert (staged / "espectre_sdk.h").read_bytes() == (source / "espectre_sdk.h").read_bytes()

    components = tmp_path / "standalone/components"
    shutil.copytree(ESPHOME_COMPONENTS / "espectre_direct", components / "espectre_direct")
    builtin = _esphome_sdk_dependency(tmp_path)
    assert _esphome_sdk_dependency(tmp_path, direct={}, components=components) == builtin
    explicit = _esphome_sdk_dependency(
        tmp_path, direct={"sdk": {"version": "3.2.3"}}, sdk_root=tmp_path / "missing",
    )
    assert explicit["version"] == "3.2.3"


def _esphome_direct_sdk_fixture(tmp_path: Path, limit: int | None) -> tuple[Path, Path]:
    from esphome.components import espectre

    # Exercise the built-in contracts regardless of the ESPHome version installed in CI.
    sdk = tmp_path / "sdk"
    components = sdk / "frontend/esphome/components"
    shutil.copytree(ESPHOME_COMPONENTS / "espectre_direct", components / "espectre_direct")
    builtin = components / "espectre"
    shutil.copytree(Path(espectre.__file__).parent, builtin, ignore=shutil.ignore_patterns("__pycache__"))
    with (builtin / "__init__.py").open("a", encoding="utf-8") as module:
        module.write(f"\nMOTION_HITS_MAX = {limit}\n")

    # The checkout has guest access and a bridge limit, but no RuntimeConfig limit.
    for name in ("espectre_sdk.h", "runtime/esp_idf/runtime_guest_access.h",
                 "runtime/esp_idf/runtime_direct_http_bridge.h"):
        (sdk / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / "src/cpp" / name, sdk / name)
    (sdk / "runtime/runtime_config.h").write_text("struct RuntimeConfig {};\n", encoding="utf-8")
    return sdk, components


@pytest.mark.parametrize(("limit", "selection", "compatible"), [
    (None, "3.2.0", True),
    (20, "3.2.2", True),
    (20, "3.1.0", False),
    (20, "path", True),
    (255, "3.2.2", False),
    (255, "v3.2.2", False),
    (255, "3.2.3", True),
    (255, "path", False),
    (255, "environment", False),
    (255, "current-environment", True),
    (255, "checkout", False),
    (255, "current", True),
])
def test_esphome_direct_checks_selected_sdk(tmp_path: Path, limit: int | None, selection: str, compatible: bool) -> None:
    sdk, components = _esphome_direct_sdk_fixture(tmp_path, limit)
    settings = {}
    sdk_root = None
    if selection == "path":
        settings["sdk"] = {"path": str(sdk)}
        sdk_root = REPO_ROOT / "src/cpp"
    elif selection == "current":
        settings["sdk"] = {"path": str(REPO_ROOT / "src/cpp")}
        sdk_root = sdk
    elif selection == "environment":
        sdk_root = sdk
    elif selection == "current-environment":
        sdk_root = REPO_ROOT / "src/cpp"
    elif selection != "checkout":
        settings["sdk"] = {"version": selection}
    config = _esphome_direct_config(settings, components)
    config["external_components"][0]["components"].append("espectre")
    result = _generate_esphome(tmp_path, config, sdk_root=sdk_root)
    log = result.stdout + result.stderr
    if compatible:
        assert result.returncode == 0, log
        if limit is not None:
            defines = (tmp_path / "build/src/esphome/core/defines.h").read_text(encoding="utf-8")
            assert f"#define ESPECTRE_DIRECT_MOTION_HITS_MAX {limit}" in defines
    else:
        assert result.returncode != 0, log
        assert "espectre_direct.sdk.version" in log
        assert "espectre_direct.sdk.path" in log
        assert ("3.2.3" if limit == 255 else "3.2.0") in log


@pytest.mark.parametrize(("limit", "override", "compatible"), [
    (20, "old-ref", True),
    (20, "old-path", True),
    (255, "old-ref", False),
    (255, "old-path", False),
    (255, "new-ref", True),
    (255, "new-path", True),
    (255, "relative-path", True),
    (255, "git-subdirectory", True),
])
def test_esphome_direct_checks_final_framework_override(
    tmp_path: Path, limit: int, override: str, compatible: bool,
) -> None:
    old, components = _esphome_direct_sdk_fixture(tmp_path, limit)
    current = REPO_ROOT / "src/cpp"
    # The final selection can also repair an incompatible Direct pin.
    initial = "3.2.2" if compatible else "3.2.3"
    config = _esphome_direct_config({"sdk": {"version": initial}}, components)
    config["external_components"][0]["components"].append("espectre")
    dependency = {
        "old-ref": {"ref": "3.2.2"},
        "old-path": {"path": str(old)},
        "new-ref": {"ref": "3.2.3"},
        "new-path": {"path": str(current)},
        "relative-path": {"path": os.path.relpath(current, tmp_path / "build/src")},
        "git-subdirectory": {
            "source": "https://github.com/francescopace/espectre.git", "ref": "v3.2.3", "path": "src/cpp",
        },
    }[override]
    name = "francescopace/espectre"
    config["esp32"]["framework"]["components"] = [{"name": name, **dependency}]
    result = _generate_esphome(tmp_path, config)
    log = result.stdout + result.stderr
    if compatible:
        assert result.returncode == 0, log
        manifest = yaml.safe_load((tmp_path / "build/src/idf_component.yml").read_text(encoding="utf-8"))
        selected = manifest["dependencies"][name]
        assert selected.get("version") == dependency.get("ref")
        assert selected.get("path") == dependency.get("path")
    else:
        assert result.returncode != 0, log
        assert "esp32.framework.components" in log
        assert "3.2.3" in log and "255 motion hits" in log


def test_esphome_direct_accepts_sdk_directory_overrides(tmp_path: Path) -> None:
    source = REPO_ROOT / "src/cpp"
    selected = _esphome_sdk_dependency(tmp_path, direct={}, sdk_root=source)
    staged = Path(selected["path"])
    assert staged.is_relative_to(tmp_path / "build")
    assert staged.name in {"espectre", "francescopace__espectre"}
    for name in ("espectre_sdk.h", "CMakeLists.txt", "idf_component.yml", "core/ml_weights.h",
                 "runtime/espectre_sdk_version.h", "runtime/esp_idf/espectre_config/Kconfig.projbuild"):
        assert (staged / name).read_bytes() == (source / name).read_bytes()

    local = tmp_path / "francescopace__espectre"
    shutil.copytree(staged, local)
    selected = _esphome_sdk_dependency(tmp_path, direct={}, sdk_root=local)
    assert Path(selected["path"]).samefile(local)
    selected = _esphome_sdk_dependency(tmp_path, direct={"sdk": {"path": local.name}}, sdk_root=source)
    assert Path(selected["path"]).samefile(local)


def test_esphome_external_motion_hit_limit_reaches_runtime(tmp_path: Path) -> None:
    config = {
        "esphome": {"name": "hit-test", "build_path": "build"},
        "esp32": {"variant": "ESP32C6", "framework": {"type": "esp-idf"}, "toolchain": "platformio"},
        "logger": {},
        "wifi": {"ap": {"ssid": "Hit test"}},
        "external_components": [{
            "source": {"type": "local", "path": str(ESPHOME_COMPONENTS)},
            "components": ["espectre"],
        }],
        "espectre": {"motion_on_hits": 4, "motion_off_hits": 255},
    }
    result = _generate_esphome(tmp_path, config)
    assert result.returncode == 0, result.stdout + result.stderr
    main = (tmp_path / "build/src/main.cpp").read_text(encoding="utf-8")
    assert "ESpectreComponent(255)" in main
    assert "set_motion_off_hits(255)" in main

    config["espectre"]["motion_off_hits"] = 256
    result = _generate_esphome(tmp_path, config)
    assert result.returncode != 0
    assert "motion_off_hits" in result.stdout + result.stderr


@pytest.mark.parametrize("enable_ipv4", [False, True])
def test_esphome_external_requires_ipv4(tmp_path: Path, enable_ipv4: bool) -> None:
    config = {
        "esphome": {"name": "ip-test", "build_path": "build"},
        "esp32": {"variant": "ESP32S3", "framework": {"type": "esp-idf"}},
        "logger": {},
        # A fallback AP would require IPv4 independently of ESPectre.
        "wifi": {"ssid": "IP test"},
        "network": {"enable_ipv4": enable_ipv4, "enable_ipv6": True},
        "external_components": [{
            "source": {"type": "local", "path": str(ESPHOME_COMPONENTS)},
            "components": ["espectre"],
        }],
        "espectre": {"direct_api": False},
    }
    result = _generate_esphome(tmp_path, config)
    if enable_ipv4:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
        assert "enable_ipv4" in result.stdout + result.stderr


def _esphome_s2_config(uart: str | None = None) -> dict:
    return {
        "esphome": {"name": "usb-test", "build_path": "build"},
        # PlatformIO defers the Improv download until compilation, keeping generation offline.
        "esp32": {"variant": "ESP32S2", "framework": {"type": "esp-idf"}, "toolchain": "platformio"},
        "logger": {"hardware_uart": uart} if uart is not None else {},
        "wifi": {"ap": {"ssid": "USB test"}},
        "external_components": [{
            "source": {"type": "local", "path": str(ESPHOME_COMPONENTS)},
            "components": ["espectre"],
        }],
        "espectre": {},
        "improv_serial": {},
    }


@pytest.mark.parametrize("uart", [None, "USB_CDC", "UART0"])
def test_esphome_external_s2_console(tmp_path: Path, uart: str | None) -> None:
    result = _generate_esphome(tmp_path, _esphome_s2_config(uart))
    assert result.returncode == 0, result.stdout + result.stderr
    sdkconfig = (tmp_path / "build/sdkconfig.usb-test").read_text(encoding="utf-8").splitlines()
    defines = (tmp_path / "build/src/esphome/core/defines.h").read_text(encoding="utf-8").splitlines()
    selected = uart or "USB_CDC"
    assert f"#define USE_LOGGER_UART_SELECTION_{selected}" in defines
    assert "#define USE_LOGGER_CONSOLE" in defines
    assert "#define USE_IMPROV_SERIAL" in defines
    assert ("CONFIG_ESP_CONSOLE_USB_CDC=y" in sdkconfig) == (selected == "USB_CDC")
    assert "CONFIG_ESP_CONSOLE_NONE=y" not in sdkconfig


@pytest.mark.parametrize(("uart", "version", "supported"), [
    (None, "2026.11.3", False),
    ("USB_CDC", "2026.12.0b3", False),
    (None, "2026.12.0b4", True),
    (None, "2026.12.0b10", True),
    (None, "2026.12.0", True),
    ("UART0", "2026.11.3", True),
])
def test_esphome_s2_improv_version(tmp_path: Path, uart: str | None, version: str, supported: bool) -> None:
    result = _generate_esphome(tmp_path, _esphome_s2_config(uart), esphome_version=version)
    if supported:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
        assert "2026.12.0b4" in result.stdout + result.stderr


@pytest.mark.parametrize("dedicated_uart", [False, True])
def test_esphome_s2_usb_logger_without_console_improv(tmp_path: Path, dedicated_uart: bool) -> None:
    config = _esphome_s2_config()
    if dedicated_uart:
        config["uart"] = {"id": "improv_bus", "baud_rate": 115200, "tx_pin": 17, "rx_pin": 18}
        config["improv_serial"] = {"uart_id": "improv_bus"}
    else:
        del config["improv_serial"]
    result = _generate_esphome(tmp_path, config, esphome_version="2026.12.0b3")
    assert result.returncode == 0, result.stdout + result.stderr


def test_release_sdk_rejects_a_version_tag_mismatch(tmp_path: Path) -> None:
    builder = load_script("build_sdk_package")
    args = argparse.Namespace(
        channel="release",
        version="3.0.0-rc1",
        release_tag="3.0.0",
        output_dir=str(tmp_path),
        commit="0123456789abcdef",
        source_date_epoch=1_800_000_000,
        url_prefix=None,
    )

    with pytest.raises(ValueError, match="Release SDK version and release tag must match"):
        builder.build_sdk_package(args)


def test_release_firmware_rejects_a_version_tag_mismatch(tmp_path: Path) -> None:
    builder = load_script("build_firmware_manifest")
    firmware_dir = tmp_path / "firmware"
    output = tmp_path / "firmware-manifest-release.json"
    firmware_dir.mkdir()
    args = argparse.Namespace(
        firmware_dir=str(firmware_dir),
        output=str(output),
        channel="release",
        version="3.0.0-rc1",
        release_tag="3.0.0",
        commit="0123456789abcdef",
        url_prefix=None,
    )

    with pytest.raises(ValueError, match="Release firmware version and release tag must match"):
        builder.build_manifest(args)
    assert not output.exists()


def test_local_release_staging_uses_the_build_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    stager = importlib.import_module("stage_web_firmware")
    existing = {"release_tag": "3.0.0-rc1"}

    assert (
        stager.resolve_local_release_tag(
            "release",
            "2.8.0-408-ga7d5d0a",
            None,
            existing,
        )
        == "2.8.0-408-ga7d5d0a"
    )
    assert stager.resolve_local_release_tag("preview", "snapshot", None, existing) == "3.0.0-rc1"
    assert stager.resolve_local_release_tag("release", "snapshot", "override", existing) == "override"


def test_local_staging_discovers_nested_esphome_builds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    stager = importlib.import_module("stage_web_firmware")
    build_root = tmp_path / "build"
    for chip in ("esp32", "esp32c3"):
        artifact_dir = build_root / f"espectre-{chip}" / "espectre" / "build"
        artifact_dir.mkdir(parents=True)
        (artifact_dir / "firmware.factory.bin").write_bytes(chip.encode("utf-8"))
        (artifact_dir / "project_description.json").write_text(
            json.dumps({"target": chip}),
            encoding="utf-8",
        )
    monkeypatch.setattr(stager, "ESPHOME_BUILD_ROOT", build_root)

    images = stager.discover_esphome_images(None)

    assert [(image.frontend, image.chip) for image in images] == [
        ("esphome", "esp32"),
        ("esphome", "esp32c3"),
    ]


def test_web_firmware_staging_validates_before_cleaning_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    stager = importlib.import_module("stage_web_firmware")
    firmware_dir = tmp_path / "firmware"
    output_dir = tmp_path / "output"
    firmware_dir.mkdir()
    output_dir.mkdir()
    existing = output_dir / "espectre-native-3.0.0-esp32s3.bin"
    existing.write_bytes(b"existing firmware")
    args = argparse.Namespace(
        firmware_dir=str(firmware_dir),
        output_dir=str(output_dir),
        channel="release",
        version="3.0.0-rc1",
        release_tag="3.0.0",
        commit="0123456789abcdef",
        url_prefix="/artifacts/firmware/release",
    )

    with pytest.raises(ValueError, match="Release firmware version and release tag must match"):
        stager.stage_web_firmware(args)
    assert existing.read_bytes() == b"existing firmware"


def test_generate_sdk_api_stamps_a_working_copy_without_mutating_the_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    generator = load_script("generate_sdk_api")
    repo_doxyfile = (REPO_ROOT / "src" / "cpp" / "Doxyfile").read_text(encoding="utf-8")
    stamped_versions: list[str] = []
    api_output = tmp_path / "sdk" / "api"
    api_output.mkdir(parents=True)
    stale_page = api_output / "stale-internal-type.html"
    stale_page.write_text("stale", encoding="utf-8")

    def stamped_output(path: Path) -> Path:
        source = path.read_text(encoding="utf-8")
        match = re.search(r"(?m)^OUTPUT_DIRECTORY\s*=\s*(\S+)\s*$", source)
        assert match is not None
        return Path(match.group(1))

    def fake_doxygen(path: Path) -> None:
        stamped = path.read_text(encoding="utf-8")
        match = re.search(r"(?m)^PROJECT_NUMBER\s*=\s*(\S+)\s*$", stamped)
        assert match is not None
        stamped_versions.append(match.group(1))
        xml = stamped_output(path) / "xml"
        xml.mkdir(parents=True)
        (xml / "index.xml").write_text(
            '<doxygenindex version="1.17">'
            '<compound refid="classespectre_1_1_runtime_frontend_controller" kind="class"><name>espectre::RuntimeFrontendController</name></compound>'
            '<compound refid="espectre__sdk__version_8h" kind="file"><name>espectre_sdk_version.h</name></compound>'
            '<compound refid="integration" kind="page"><name>integration</name></compound>'
            "</doxygenindex>",
            encoding="utf-8",
        )
        (xml / "classespectre_1_1_runtime_frontend_controller.xml").write_text(
            '<doxygen><compounddef><sectiondef kind="private-func"><memberdef prot="private" kind="function"/></sectiondef></compounddef></doxygen>',
            encoding="utf-8",
        )
        (xml / "espectre__sdk__version_8h.xml").write_text(
            '<doxygen><compounddef kind="file"><location file="src/cpp/runtime/espectre_sdk_version.h"/></compounddef></doxygen>'
        )
        (xml / "integration.xml").write_text(
            '<doxygen><compounddef kind="page"><title>Integration title</title></compounddef></doxygen>'
        )
        (xml / "integration_8dox.xml").write_text(
            '<doxygen><compounddef kind="file"><location file="src/cpp/sdk_integration.dox"/></compounddef></doxygen>'
        )

    def fake_mcss(path: Path, _root: Path | None) -> None:
        output = stamped_output(path)
        assert 'prot="private"' not in (
            output / "xml" / "classespectre_1_1_runtime_frontend_controller.xml"
        ).read_text(encoding="utf-8")
        rendered = output / "rendered"
        rendered.mkdir()
        (rendered / "index.html").write_text(
            '<article data-api-reference-fragment="index">'
            '<a href="classespectre_1_1_runtime_frontend_controller.html" '
            'onclick="return toggle(this)">Controller</a>'
            '<script>function toggle() { return false; }</script>'
            '</article>',
            encoding="utf-8",
        )
        (rendered / "classespectre_1_1_runtime_frontend_controller.html").write_text(
            '<article data-api-reference-fragment="classespectre_1_1_runtime_frontend_controller"><h1>Controller</h1><nav class="m-block m-default"><h3>Local navigation</h3></nav><section id="members"><h2>Members</h2></section></article>',
            encoding="utf-8",
        )
        (rendered / "files.html").write_text(
            '<article data-api-reference-fragment="files"><h1>Files</h1></article>',
            encoding="utf-8",
        )
        (rendered / "espectre__sdk__version_8h.html").write_text(
            '<article data-api-reference-fragment="espectre__sdk__version_8h"><section class="m-doc-details">Version defines</section></article>',
            encoding="utf-8",
        )
        for refid in ("integration", "integration_8dox"):
            (rendered / f"{refid}.html").write_text('<article>Integration</article>')

    monkeypatch.setattr(generator, "run_doxygen", fake_doxygen)
    monkeypatch.setattr(generator, "run_mcss", fake_mcss)
    monkeypatch.setattr(generator, "API_OUTPUT_DIR", api_output)
    monkeypatch.setattr(generator, "expected_header_paths", lambda: {"runtime/espectre_sdk_version.h"})
    commit = "a" * 40
    version = generator.generate_sdk_api("3.0.0-12-gabcdef1", commit=commit)
    assert version == "3.0.0-12-gabcdef1"
    assert stamped_versions == ["3.0.0-12-gabcdef1"]
    assert not stale_page.exists()
    manifest = json.loads((api_output / "api-index.json").read_text(encoding="utf-8"))
    assert manifest["sdk_version"] == "3.0.0-12-gabcdef1"
    assert manifest["source_commit"] == commit
    assert manifest["public_headers"] == ["runtime/espectre_sdk_version.h"]
    assert manifest["renderer"] == "m.css"
    entries = {entry["refid"]: entry for entry in manifest["entries"]}
    assert entries["integration"]["name"] == "Integration title"
    assert entries["index"]["discoverable"] is True
    assert entries["classespectre_1_1_runtime_frontend_controller"]["discoverable"] is True
    assert entries["files"]["discoverable"] is False
    assert entries["espectre__sdk__version_8h"]["discoverable"] is True
    controller_fragment = (
        api_output / "fragments" / "classespectre_1_1_runtime_frontend_controller.html"
    ).read_text(encoding="utf-8")
    assert '<nav class="m-block' not in controller_fragment
    assert '<section id="members">' in controller_fragment
    index_fragment = (api_output / "fragments" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in index_fragment
    assert "<script" not in index_fragment
    assert 'href="/sdk/api/?api=classespectre_1_1_runtime_frontend_controller"' in index_fragment
    generator.generate_sdk_api("3.1.0", commit=commit)
    current = json.loads((api_output / "api-index.json").read_text(encoding="utf-8"))
    assert current["sdk_version"] == "3.1.0"
    assert {path.relative_to(api_output).as_posix() for path in api_output.rglob("*") if path.is_file()} == {
        "api-index.json", *(entry["fragment"] for entry in current["entries"]),
    }
    monkeypatch.setattr(generator, "expected_header_paths", lambda: {"runtime/missing.h"})
    with pytest.raises(ValueError, match="missing public headers"):
        generator.generate_sdk_api("3.2.0", commit=commit)
    assert (REPO_ROOT / "src" / "cpp" / "Doxyfile").read_text(encoding="utf-8") == repo_doxyfile
    assert re.search(r"(?m)^PROJECT_NUMBER\s*=\s*UNSTAMPED\s*$", repo_doxyfile)


def test_sdk_bundle_rewrites_the_repo_doxyfile_preamble(tmp_path: Path) -> None:
    packager = load_script("build_sdk_package")
    bundled = tmp_path / "Doxyfile"
    bundled.write_text((REPO_ROOT / "src" / "cpp" / "Doxyfile").read_text(encoding="utf-8"))
    packager.rewrite_bundle_doxyfile(bundled, "3.0.0")
    rewritten = bundled.read_text(encoding="utf-8")
    assert "# Usage, from the unpacked SDK bundle root:" in rewritten
    assert re.search(r"(?m)^OUTPUT_DIRECTORY\s*=\s*output\s*$", rewritten)
    assert re.search(r"(?m)^PROJECT_NUMBER\s*=\s*3\.0\.0\s*$", rewritten)


def test_generate_sdk_api_requires_the_pinned_doxygen_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = load_script("generate_sdk_api")
    required_version = generator.REQUIRED_DOXYGEN_VERSION
    major, minor, patch = map(int, required_version.split("."))
    other_version = f"{major}.{minor}.{patch + 1}"
    monkeypatch.setattr(generator, "detect_doxygen_version", lambda: other_version)
    with pytest.raises(ValueError, match=re.escape(required_version)):
        generator.require_doxygen_version()
    monkeypatch.setattr(generator, "detect_doxygen_version", lambda: required_version)
    generator.require_doxygen_version()


def test_sdk_api_fragment_security_rejects_active_markup() -> None:
    security = load_script("web_html_security")
    for fragment in (
        '<article><iframe src="https://example.com"></iframe></article>',
        '<article><a href="javascript:alert(1)">unsafe</a></article>',
        '<article><a href="//example.com/unsafe">unsafe</a></article>',
        '<article style="background: url(https://example.com)">unsafe</article>',
    ):
        with pytest.raises(ValueError, match="unsafe"):
            security.passivize_api_fragment(fragment)


@pytest.mark.parametrize("script", [
    '<script>alert(1)</script>',
    '<SCRIPT>alert(1)</SCRIPT>',
    '<script data-label=">">alert(1)</script>',
    '<script>alert(1)</script\t\n bar>',
    '<script src="https://example.com/script.js"/>',
])
def test_sdk_api_fragment_removes_script_elements(script: str) -> None:
    security = load_script("web_html_security")
    fragment = f'<article>before\n{script}<code>&lt;script&gt;</code>after</article>'
    assert security.passivize_api_fragment(fragment) == (
        '<article>before\n<code>&lt;script&gt;</code>after</article>'
    )


def test_sdk_api_fragment_rejects_unclosed_script() -> None:
    security = load_script("web_html_security")
    with pytest.raises(ValueError, match="unsafe HTML tag: script"):
        security.passivize_api_fragment('<article><script>alert(1)')


def test_indexnow_retries_transient_failures_and_sends_the_sitemap(tmp_path: Path) -> None:
    indexnow = load_script("notify_indexnow")
    sitemap = tmp_path / "sitemap.xml"
    sitemap.write_text(
        '<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://espectre.dev/</loc></url>"
        "<url><loc>https://espectre.dev/sdk/</loc></url></urlset>",
        encoding="utf-8",
    )
    urls = indexnow.sitemap_urls(sitemap)
    calls: list[tuple[object, float]] = []
    sleeps: list[float] = []

    class Response:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def request(request, *, timeout):
        calls.append((request, timeout))
        if len(calls) < 3:
            raise OSError("temporary failure")
        return Response()

    indexnow.notify(urls, request_fn=request, sleep_fn=sleeps.append, timeout=7.5)

    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert all(timeout == 7.5 for _, timeout in calls)
    payload = json.loads(calls[-1][0].data)
    assert payload["host"] == "espectre.dev"
    assert payload["urlList"] == urls


def test_sitemap_lastmod_dates_use_utc() -> None:
    sitemap_builder = load_script("build_sitemap")
    assert sitemap_builder.normalized_date("2026-08-19T00:41:27+02:00") == "2026-08-18"
    assert sitemap_builder.normalized_date("2026-08-18T23:30:00Z") == "2026-08-18"
    assert sitemap_builder.normalized_date("2026-08-19T00:00:00+00:00") == "2026-08-19"
    assert sitemap_builder.normalized_date("2026-08-19") == "2026-08-19"


def test_sitemap_builder_uses_git_and_sdk_manifest_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sitemap_builder = load_script("build_sitemap")
    web_root = tmp_path / "web"
    release_dir = web_root / "artifacts" / "sdk" / "release"
    preview_dir = web_root / "artifacts" / "sdk" / "preview"
    develop_dir = web_root / "artifacts" / "sdk" / "develop"
    release_dir.mkdir(parents=True)
    preview_dir.mkdir(parents=True)
    develop_dir.mkdir(parents=True)
    (release_dir / "sdk-manifest-release.json").write_text(
        json.dumps({"channel": "release", "generated_at": "2026-08-01T09:30:00Z"}),
        encoding="utf-8",
    )
    (preview_dir / "sdk-manifest-preview.json").write_text(
        json.dumps({"channel": "preview", "generated_at": "2026-08-12T10:45:00+00:00"}),
        encoding="utf-8",
    )
    (develop_dir / "sdk-manifest-develop.json").write_text(
        json.dumps({"channel": "develop", "generated_at": "2026-08-14T11:15:00+00:00"}),
        encoding="utf-8",
    )
    for channel_dir in (release_dir, preview_dir, develop_dir):
        (channel_dir / "index.html").write_text("<main></main>", encoding="utf-8")
    monkeypatch.setattr(sitemap_builder, "WEB_ROOT", web_root)

    def fake_git_date(paths):
        if paths == sitemap_builder.SDK_CHANNEL_PAGE_INPUTS:
            return "2026-08-10"
        if sitemap_builder.DOXYFILE in paths:
            return "2026-08-08"
        return "2026-08-09"

    monkeypatch.setattr(sitemap_builder, "latest_git_date", fake_git_date)
    output = tmp_path / "generated.xml"
    sitemap_builder.build_sitemap(output)

    root = ET.parse(output).getroot()
    namespace = {"s": sitemap_builder.SITEMAP_NAMESPACE}
    entries = {
        entry.findtext("s:loc", namespaces=namespace): entry.findtext("s:lastmod", namespaces=namespace)
        for entry in root.findall("s:url", namespace)
    }
    assert {url: entries[url] for url in (
        "https://espectre.dev/",
        "https://espectre.dev/sdk/api/",
        "https://espectre.dev/artifacts/sdk/release/",
        "https://espectre.dev/artifacts/sdk/preview/",
        "https://espectre.dev/artifacts/sdk/develop/",
    )} == {
        "https://espectre.dev/": "2026-08-09",
        "https://espectre.dev/sdk/api/": "2026-08-08",
        "https://espectre.dev/artifacts/sdk/release/": "2026-08-10",
        "https://espectre.dev/artifacts/sdk/preview/": "2026-08-12",
        "https://espectre.dev/artifacts/sdk/develop/": "2026-08-14",
    }
    assert root.findall("s:url/s:changefreq", namespace) == []

    expected_urls = {
        f"{sitemap_builder.SITE_ORIGIN}{route['staticPath']}"
        for route in sitemap_builder.ROUTE_MANIFEST["routes"]
    } | {
        f"{sitemap_builder.SITE_ORIGIN}{channel['path']}"
        for channel in sitemap_builder.ROUTE_MANIFEST["sdkChannels"]
    }
    assert entries.keys() == expected_urls


def test_sitemap_omits_unstaged_sdk_channels_and_rejects_partial_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sitemap_builder = load_script("build_sitemap")
    web_root = tmp_path / "web"
    monkeypatch.setattr(sitemap_builder, "WEB_ROOT", web_root)
    output = tmp_path / "generated.xml"
    sitemap_builder.build_sitemap(output)
    urls = {
        element.text
        for element in ET.parse(output).getroot().findall(
            f"{{{sitemap_builder.SITEMAP_NAMESPACE}}}url/"
            f"{{{sitemap_builder.SITEMAP_NAMESPACE}}}loc"
        )
    }
    assert not any("/artifacts/sdk/" in str(url) for url in urls)

    release_dir = web_root / "artifacts" / "sdk" / "release"
    release_dir.mkdir(parents=True)
    (release_dir / "sdk-manifest-release.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete staged SDK channel release"):
        sitemap_builder.build_sitemap(output)


def test_pages_build_outputs_do_not_overlap_committed_sources() -> None:
    static_pages = load_script("build_static_pages")
    sitemap_builder = load_script("build_sitemap")
    source_paths = set(
        subprocess.run(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                ".github/scripts",
                "docs/web",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    )
    source_paths.difference_update(
        subprocess.run(
            ["git", "ls-files", "--deleted", "docs/web"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    )
    generated_paths = {
        "docs/web/artifacts",
        "docs/web/node_modules",
        "docs/web/sitemap.xml",
        "docs/web/vendor",
        *(
            f"docs/web/{page['output'].strip('/')}"
            for page in static_pages.PAGES
        ),
    }

    assert sitemap_builder.DEFAULT_SITEMAP_OUTPUT == (
        REPO_ROOT / "docs" / "web" / "sitemap.xml"
    )
    assert "docs/web/routes.json" in source_paths
    for generated_path in generated_paths:
        assert not any(
            path == generated_path or path.startswith(f"{generated_path}/")
            for path in source_paths
        ), f"Pages build output overlaps committed source: {generated_path}"


def test_pages_verifier_spa_routes_match_the_route_registry() -> None:
    verifier = load_script("verify_web_build")
    verifier.verify_spa_routes()


def test_pages_verifier_requires_api_reference_to_show_sdk_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = load_script("verify_web_build")
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    version = "2.8.0-237-g7439944"
    monkeypatch.setattr(verifier, "detect_git_version", lambda: version)
    api = tmp_path / "artifacts" / "sdk" / "api"
    fragments = api / "fragments"
    fragments.mkdir(parents=True)
    refids = (
        "classespectre_1_1_runtime_frontend_controller",
        "structespectre_1_1_runtime_config",
        "classespectre_1_1_i_runtime_listener",
    )
    entries = []
    for refid in refids:
        fragment = f"fragments/{refid}.html"
        (api / fragment).write_text("<article>API reference</article>", encoding="utf-8")
        entries.append({"refid": refid, "fragment": fragment, "discoverable": True})
    manifest = {
        "schema_version": 1,
        "sdk_version": version,
        "source_commit": "a" * 40,
        "public_headers": sorted(verifier.expected_header_paths()),
        "renderer": "m.css",
        "renderer_revision": "0123456789abcdef",
        "default": refids[0],
        "entries": entries,
    }
    manifest_path = api / "api-index.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    verifier.verify_sdk_api_version()
    extra = api / "previous-build" / "api-index.json"
    extra.parent.mkdir()
    extra.write_text("{}")
    with pytest.raises(ValueError, match="current page inventory"):
        verifier.verify_sdk_api_version()
    extra.unlink()
    extra.parent.rmdir()
    for key, value, message in (
        ("source_commit", "short-sha", "full source commit"),
        ("schema_version", 2, "Unsupported SDK API reference schema"),
        ("default", "missing-page", "no default page"),
    ):
        original = manifest[key]
        manifest[key] = value
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            verifier.verify_sdk_api_version()
        manifest[key] = original
    original_fragment = entries[0]["fragment"]
    entries[0]["fragment"] = "../escape.html"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fragment paths"):
        verifier.verify_sdk_api_version()
    entries[0]["fragment"] = original_fragment
    manifest["public_headers"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover the public headers"):
        verifier.verify_sdk_api_version()
    manifest["sdk_version"] = "UNSTAMPED"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not show version"):
        verifier.verify_sdk_api_version()


def test_pages_verifier_rejects_missing_spa_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = load_script("verify_web_build")
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    monkeypatch.setattr(verifier, "ROUTE_MANIFEST", {
        "routes": [
            {"name": "home", "staticPath": "/"},
            {"name": "device", "staticPath": "/device/"},
        ]
    })
    (tmp_path / "index.html").write_text('<main data-page="home"></main>', encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing=\['device'\]"):
        verifier.verify_spa_routes()


def test_pages_verifier_requires_every_registered_static_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = load_script("verify_web_build")
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    monkeypatch.setattr(verifier, "ROUTE_MANIFEST", {
        "siteOrigin": "https://espectre.dev",
        "routes": [
            {
                "name": "guides", "staticPath": "/guides/",
                "title": "Guides | ESPectre", "description": "Guides",
            },
            {
                "name": "guide-home-assistant", "staticPath": "/guides/home-assistant/",
                "title": "Home Assistant | ESPectre", "description": "Home Assistant",
            },
        ]
    })
    guides_dir = tmp_path / "guides"
    guides_dir.mkdir()
    (guides_dir / "index.html").write_text("<main></main>", encoding="utf-8")

    with pytest.raises(
        FileNotFoundError,
        match="guides/home-assistant/index.html",
    ):
        verifier.verify_generated_pages()


def test_static_page_builder_escapes_and_verifies_route_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    static_pages = load_script("build_static_pages")
    verifier = load_script("verify_web_build")
    title = 'A "quoted" <route> | ESPectre'
    description = 'Use "Direct" safely & keep <metadata> intact.'
    spec = {
        **static_pages.PAGES[0],
        "name": "quoted",
        "source": "content/quoted.html",
        "output": "quoted",
        "title": title,
        "description": description,
    }
    content = tmp_path / "content"
    content.mkdir()
    (content / "quoted.html").write_text("<article><h1>Quoted</h1></article>", encoding="utf-8")
    monkeypatch.setattr(static_pages, "WEB_ROOT", tmp_path)
    monkeypatch.setattr(static_pages, "PAGES", (spec,))
    monkeypatch.setattr(static_pages, "asset_version", lambda _path: "0123456789ab")
    static_pages.build()

    route = {
        "name": "quoted",
        "staticPath": "/quoted/",
        "title": title,
        "description": description,
    }
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    monkeypatch.setattr(verifier, "ROUTE_MANIFEST", {
        "siteOrigin": "https://espectre.dev",
        "routes": [route],
    })
    verifier.verify_generated_pages()
    generated = (tmp_path / "quoted" / "index.html").read_text(encoding="utf-8")
    assert '&quot;Direct&quot;' in generated
    assert "&lt;metadata&gt;" in generated


def test_static_page_navigation_is_inserted_at_authored_offsets(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    static_pages = load_script("build_static_pages")
    routes = [
        {"name": "guides", "staticPath": "/guides/", "pathLabel": "Overview"},
        {"name": "guide-a", "group": "guides", "staticPath": "/guides/a/", "pathLabel": "A"},
        {"name": "guide-b", "group": "guides", "staticPath": "/guides/b/", "pathLabel": "B"},
    ]
    monkeypatch.setattr(static_pages, "ROUTE_MANIFEST", {
        "routes": routes,
        "by_name": {route["name"]: route for route in routes},
    })
    # Form feed and U+2028 are line breaks for str.splitlines() but not for HTMLParser.
    content = (
        '<article data-page-toc data-page-path="guides">\n'
        '<p>Lead\x0cwith  separators.</p>\n'
        '<section><h2 id="first" data-toc-label="Start">First.</h2></section>\n'
        '<h2 id="second">Second <em>part</em>:</h2>\n'
        '<h2 data-toc-exclude>Skipped</h2>\n'
        '</article>'
    )

    rendered = static_pages.render_page_navigation(content, {"name": "guide-a"})

    toc = rendered.index('<details class="page-toc"')
    assert rendered.index('separators.</p>') < toc < rendered.index('<section>')
    assert '<a href="#first">Start</a><a href="#second">Second part</a></nav>' in rendered
    assert 'Skipped</a>' not in rendered
    path = rendered.index('<details class="page-path"')
    assert rendered.index('Skipped</h2>') < path < rendered.index('</article>')
    assert '<a href="/guides/a/" aria-current="page">A</a>' in rendered
    assert rendered.replace(rendered[toc:rendered.index('<section>')], '', 1).replace(
        rendered[path:rendered.index('</article>')], '', 1
    ) == content


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            '<article data-page-toc><h2 id="one">One</h2><h2>Two</h2></article>',
            "Section heading needs an explicit id in content/test.html: Two",
        ),
        (
            '<article data-page-toc><div data-page-toc></div></article>',
            "Nested data-page-toc containers are not supported",
        ),
    ],
)
def test_static_page_navigation_rejects_unstable_sections(content: str, message: str) -> None:
    static_pages = load_script("build_static_pages")
    with pytest.raises(ValueError, match=re.escape(message)):
        static_pages.render_page_navigation(content, {"name": "test", "source": "content/test.html"})


def test_pages_verifier_counts_only_article_sections() -> None:
    verifier = load_script("verify_web_build")
    parser = verifier.StaticPageMetadataParser()
    parser.feed(
        '<h2 id="before">Before</h2>'
        '<article data-page-toc><article><h2 id="nested">Nested</h2></article>'
        '<h2 id="inside">Inside</h2></article>'
        '<footer><h2 id="after">After</h2></footer>'
    )
    assert parser.h2_ids == {"nested", "inside"}


def test_generated_pages_have_sitemap_lastmod_ownership() -> None:
    static_pages = load_script("build_static_pages")
    sitemap_builder = load_script("build_sitemap")
    verifier = load_script("verify_web_build")

    sitemap_paths = {urlparse(url).path for url in sitemap_builder.public_urls()}
    generated_pages = {
        f"/{page['output'].strip('/')}/": Path("docs/web") / page["source"]
        for page in static_pages.PAGES
    }

    assert len(generated_pages) == len(static_pages.PAGES), "Generated page routes must be unique"
    assert not generated_pages.keys() - sitemap_paths, (
        "Generated pages missing from the sitemap: "
        f"{sorted(generated_pages.keys() - sitemap_paths)}"
    )
    assert sitemap_paths == verifier.expected_sitemap_paths()

    for route, source in generated_pages.items():
        assert route in sitemap_builder.ROUTE_SOURCES, (
            f"Generated page {route} has no sitemap lastmod ownership mapping"
        )
        ownership = sitemap_builder.ROUTE_SOURCES[route]
        assert source in ownership, f"Sitemap lastmod for {route} does not track {source}"
        assert sitemap_builder.STATIC_PAGE_BUILDER in ownership, (
            f"Sitemap lastmod for {route} does not track the static page builder"
        )
        assert sitemap_builder.WEB_PAGE_SHELL in ownership, (
            f"Sitemap lastmod for {route} does not track the shared page shell"
        )
        assert sitemap_builder.ROUTE_BOOTSTRAP in ownership, (
            f"Sitemap lastmod for {route} does not track the route bootstrap"
        )

    assert sitemap_builder.SDK_API_BUILDER in sitemap_builder.SDK_API_INPUTS
    assert sitemap_builder.MCSS_TEMPLATES in sitemap_builder.SDK_API_INPUTS


def test_sitemap_verifier_requires_accurate_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = load_script("verify_web_build")
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    namespace = verifier.SITEMAP_NAMESPACE
    expected_paths = verifier.expected_sitemap_paths()
    entries = "".join(
        f"<url><loc>https://espectre.dev{path}</loc>"
        + "<lastmod>2026-08-12</lastmod>"
        + "</url>"
        for path in sorted(expected_paths)
    )
    sitemap = tmp_path / "sitemap.xml"
    sitemap.write_text(
        f'<?xml version="1.0"?><urlset xmlns="{namespace}">{entries}</urlset>',
        encoding="utf-8",
    )
    valid_source = sitemap.read_text(encoding="utf-8")
    verifier.verify_sitemap(require_preview=False, require_release=False, require_develop=False)

    future = valid_source.replace(
        "<lastmod>2026-08-12</lastmod>",
        "<lastmod>2099-01-01</lastmod>",
        1,
    )
    sitemap.write_text(future, encoding="utf-8")
    with pytest.raises(ValueError, match="lastmod is in the future"):
        verifier.verify_sitemap(require_preview=False, require_release=False, require_develop=False)
    sitemap.write_text(
        future.replace("<lastmod>2099-01-01</lastmod>", "<lastmod>2026-08-12</lastmod>", 1),
        encoding="utf-8",
    )

    source = sitemap.read_text(encoding="utf-8").replace(
        "<lastmod>2026-08-12</lastmod>",
        "<lastmod>2026-08-12</lastmod><changefreq>daily</changefreq>",
        1,
    )
    sitemap.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="must not contain changefreq"):
        verifier.verify_sitemap(require_preview=False, require_release=False, require_develop=False)

    sitemap.write_text(
        valid_source.replace("<lastmod>2026-08-12</lastmod>", "", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing lastmod"):
        verifier.verify_sitemap(require_preview=False, require_release=False, require_develop=False)


def test_pages_verifier_enforces_exact_artifact_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, firmware_trust
) -> None:
    verifier = load_script("verify_web_build")
    monkeypatch.setattr(verifier, "WEB_ROOT", tmp_path)
    firmware_dir = tmp_path / "artifacts" / "firmware" / "preview"
    sdk_dir = tmp_path / "artifacts" / "sdk" / "preview"
    firmware_dir.mkdir(parents=True)
    sdk_dir.mkdir(parents=True)

    frontends = {}
    for frontend in sorted(verifier.EXPECTED_FRONTENDS):
        artifacts = []
        for chip in sorted(verifier.EXPECTED_CHIPS_BY_FRONTEND[frontend]):
            filename = f"espectre-{frontend}-{chip}.bin"
            (firmware_dir / filename).write_bytes(b"firmware")
            artifacts.append({"build_type": "factory", "chip": chip, "chip_family": chip, "filename": filename,
                              "size": 8, "sha256": hashlib.sha256(b"firmware").hexdigest()})
        frontends[frontend] = {"artifacts": artifacts}
    firmware_manifest = {
        "channel": "preview",
        "commit": "a" * 40,
        "version": "3.2.4-preview.1190+gaaaaaaa",
        "frontends": frontends,
    }
    firmware_manifest["release_tag"] = "snapshot"
    firmware_manifest_path = firmware_dir / "firmware-manifest-preview.json"
    signing, key = firmware_trust
    signing.sign_manifest(firmware_manifest, key)
    firmware_manifest_path.write_text(json.dumps(firmware_manifest), encoding="utf-8")
    verifier.verify_firmware_channel("preview")

    firmware_manifest["version"] = "2.8.0-434-g2a4cfc8"
    firmware_manifest_path.write_text(json.dumps(firmware_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="version 3 or newer"):
        verifier.verify_firmware_channel("preview")
    firmware_manifest["version"] = "3.2.4-preview.1190+gaaaaaaa"

    frontends["native"]["artifacts"].append(frontends["native"]["artifacts"][0])
    firmware_manifest_path.write_text(json.dumps(firmware_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate firmware"):
        verifier.verify_firmware_channel("preview")

    (sdk_dir / "index.html").write_text("SDK", encoding="utf-8")
    sdk_manifest_path = sdk_dir / "sdk-manifest-preview.json"
    sdk_manifest = {
        "schema_version": 2,
        "channel": "preview",
        "commit": "a" * 40,
        "version": "3.0.0-rc1-12-gabcdef1",
        "release_tag": "snapshot",
        "artifacts": [
            {"format": "tar.gz", "sha256": "a" * 64},
            {"format": "zip", "sha256": "b" * 64},
        ],
    }
    sdk_manifest_path.write_text(json.dumps(sdk_manifest), encoding="utf-8")
    frontends["native"]["artifacts"].pop()
    firmware_manifest_path.write_text(json.dumps(firmware_manifest), encoding="utf-8")
    verifier.verify_published_channel("preview")
    for field in ("commit", "release_tag"):
        sdk_manifest_path.write_text(json.dumps({**sdk_manifest, field: "other"}), encoding="utf-8")
        with pytest.raises(ValueError, match=f"{field} mismatch"):
            verifier.verify_published_channel("preview")
    sdk_manifest["version"] = "2.8.0"
    sdk_manifest_path.write_text(json.dumps(sdk_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="version 3 or newer"):
        verifier.verify_sdk_channel("preview")
    sdk_manifest["version"] = "3.0.0-rc1-12-gabcdef1"
    sdk_manifest["artifacts"][0]["sha256"] = "invalid"
    sdk_manifest_path.write_text(json.dumps(sdk_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verifier.verify_sdk_channel("preview")

    with pytest.raises(ValueError, match="escapes"):
        verifier.require_file("../outside")


@pytest.mark.parametrize(("base", "head", "source", "allowed"), [
    ("develop", "feature", "contributor/espectre", True),
    ("main", "develop", "francescopace/espectre", True),
    ("main", "develop", "contributor/espectre", False),
    ("main", "feature", "francescopace/espectre", False),
    ("main", "release/3.3.0", "francescopace/espectre", False),
    ("main", "develop", "", False),
])
def test_only_the_repository_develop_branch_can_target_main(base, head, source, allowed):
    workflow = yaml.load((WORKFLOWS_DIR / "pr-target-check.yml").read_text(), Loader=yaml.BaseLoader)
    ci = yaml.load((WORKFLOWS_DIR / "ci.yml").read_text(), Loader=yaml.BaseLoader)
    for config in (workflow, ci):
        assert base in config["on"]["pull_request"]["branches"]
    step = workflow["jobs"]["check-target"]["steps"][0]
    assert step["env"]["HEAD_REPOSITORY"] == "${{ github.event.pull_request.head.repo.full_name }}"
    result = subprocess.run(
        ["bash", "-eu", "-c", step["run"]], capture_output=True,
        env={"GITHUB_BASE_REF": base, "GITHUB_HEAD_REF": head, "HEAD_REPOSITORY": source,
             "GITHUB_REPOSITORY": "francescopace/espectre"},
    )
    assert result.returncode == (0 if allowed else 1)


def test_firmware_version_tracks_release_targets_across_tags_and_rebases():
    select = load_script("firmware_version").branch_version
    notes = ("# Changelog\n\n## [3.2.4] - work in progress\n## [3.3.0] - work in progress\n"
             "## [3.2.3] - released\n")
    sha = "a" * 40
    assert select("develop", 1185, sha, "3.2.3", notes) == "3.2.4-dev.1185+gaaaaaaa"
    finalized = notes.replace("work in progress", "2027-01-02")
    assert select("main", 1186, sha, "3.2.3", finalized) == "3.2.4-preview.1186+gaaaaaaa"
    # The first heading wins even if a lower, untagged release follows it.
    upcoming = "## [3.3.0] - work in progress\n## [3.2.4] - work in progress\n"
    for stable in ("3.2.3", "3.2.4"):
        assert select("main", 1188, sha, stable, upcoming) == "3.3.0-preview.1188+gaaaaaaa"
    assert select("release/3.3.0", 1189, "b" * 40, "3.2.4", upcoming) == "3.3.0-dev.1189+gbbbbbbb"
    assert select("release/3.3.0", 1190, sha, "3.2.3", notes) == "3.2.4-dev.1190+gaaaaaaa"
    rc = "## [3.2.10-rc1] - 2027-01-02\n"
    assert select("develop", 1191, sha, "3.2.9", rc) == "3.2.10-dev.1191+gaaaaaaa"
    assert select("develop", 99999, sha, "3.2.3", notes).startswith("3.2.4-dev.99999+")
    for number in (0, 100000):
        with pytest.raises(ValueError, match="run number"):
            select("develop", number, sha, "3.2.3", notes)
    for branch in ("release/", "release/3.3.0/topic", "feature"):
        with pytest.raises(ValueError):
            select(branch, 1190, sha, "3.2.3", notes)
    for invalid in ("# Changelog", "## [3.2.04] - invalid\n" + notes, "## [unreleased]\n" + notes):
        with pytest.raises(ValueError, match="first release heading"):
            select("develop", 1190, sha, "3.2.3", invalid)
    for stable in ("3.2.4", "3.3.0"):
        with pytest.raises(ValueError, match="next release"):
            select("develop", 1190, sha, stable, notes)


@pytest.mark.parametrize(("listing", "status"), [
    ("", 0),  # First publication
    ("snapshot-dev/firmware.bin\nsnapshot/firmware-manifest-preview.json", 0),  # Partial upload
    ("snapshot-dev/firmware-manifest-develop.json", 0),
    ("api-failed", 11),
    ("download-failed", 12),
])
def test_cd_snapshot_catalog_lookup(tmp_path, listing, status):
    workflow = yaml.safe_load((WORKFLOWS_DIR / "cd.yml").read_text())
    step = next(s for s in workflow["jobs"]["release"]["steps"] if s.get("name", "").startswith("Check the published snapshot"))
    stubs = """
        gh() {
          if [[ "$1" == api ]]; then
            [[ "$LISTING" != api-failed ]] || return 11
            if [[ "$LISTING" == download-failed ]]; then
              echo snapshot-dev/firmware-manifest-develop.json
            else
              echo "$LISTING"
            fi
          else
            [[ "$LISTING" != download-failed ]] || return 12
            echo "$@"
          fi
        }
        python() { echo "$@"; }
    """
    result = subprocess.run(
        ["bash", "-eu", "-c", stubs + step["run"]], cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), "GITHUB_REPOSITORY": "owner/repo",
             "CHANNEL": "develop", "SNAPSHOT_TAG": "snapshot-dev", "LISTING": listing},
    )
    assert result.returncode == status
    if "snapshot-dev/firmware-manifest-develop.json" in listing:
        assert "release download snapshot-dev --pattern firmware-manifest-develop.json" in result.stdout
        assert f"check-publication {tmp_path}/previous/firmware-manifest-develop.json" in result.stdout
    else:
        assert not result.stdout


def test_rolling_ota_catalog_rejects_reordering_and_allows_identical_retry(tmp_path, firmware_trust):
    signing, key = firmware_trust
    versioning = load_script("firmware_version")
    staging = importlib.import_module("stage_web_firmware")

    def snapshot(version, sha="a", channel="develop"):
        catalog = {
            "channel": channel, "version": version, "frontends": {}, "commit": sha * 40,
            "release_tag": "snapshot-dev" if channel == "develop" else "snapshot",
        }
        signing.sign_manifest(catalog, key)
        return catalog

    legacy = snapshot("3.2.3-107-gaaaaaaa")
    current = snapshot("3.2.4-dev.1000+gaaaaaaa")
    candidate = snapshot("3.2.4-dev.1001+gbbbbbbb", "b")
    versioning.check_publication(legacy, current)
    versioning.check_publication(current, candidate)
    versioning.check_publication(current, snapshot(current["version"]))
    changed = snapshot(current["version"])
    changed["frontends"] = {"native": {"artifacts": [{
        "build_type": "ota", "chip": "esp32c6", "chip_family": "ESP32-C6", "filename": "app.bin",
        "size": 1, "sha256": "a" * 64,
    }]}}
    signing.sign_manifest(changed, key)
    with pytest.raises(ValueError, match="Refusing to replace"):
        versioning.check_publication(current, changed)
    versioning.check_publication(current, snapshot("3.3.0-dev.1100+gaaaaaaa"))
    with pytest.raises(ValueError, match="Refusing to replace"):
        versioning.check_publication(current, snapshot("3.3.0-dev.999+gaaaaaaa"))
    for older in (legacy, snapshot("3.2.4-dev.999+gaaaaaaa"), snapshot("3.2.4-dev.1000+gbbbbbbb", "b"),
                  snapshot(current["version"], "b")):
        with pytest.raises(ValueError, match="Refusing to replace"):
            versioning.check_publication(current, older)
    with pytest.raises(ValueError, match="channel"):
        versioning.check_publication(current, snapshot("3.2.4-preview.1100+gaaaaaaa", channel="preview"))
    preview = snapshot("3.2.4-preview.1190+gaaaaaaa", channel="preview")
    versioning.check_publication(snapshot("3.2.3-28-gaaaaaaa", channel="preview"), preview)
    with pytest.raises(ValueError, match="Refusing to replace"):
        versioning.check_publication(preview, snapshot("3.2.4-preview.1189+gaaaaaaa", channel="preview"))

    path = tmp_path / "firmware-manifest-develop.json"
    path.write_text(json.dumps(candidate))
    assert staging.published_firmware_version(path) == candidate["version"]
    candidate["version"] = "3.3.0-dev.1185+gaaaaaaa"
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="signature"):
        staging.published_firmware_version(path)
    with pytest.raises(ValueError, match="signature"):
        versioning.check_publication(current, candidate)


def _branch_metadata(tmp_path, ref, *, event="push", deleted=False, fork=False, sha):
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))
    step = next(s for s in workflow["jobs"]["prepare"]["steps"] if s.get("id") == "metadata")
    assert step["env"]["REPOSITORY_FORK"] == "${{ github.event.repository.fork }}"
    output = tmp_path / "outputs"
    output.write_text("")
    kind, name = ref.split("/", 1)
    subprocess.run(
        ["bash", "-eu", "-c", step["run"]], cwd=tmp_path, check=True,
        env={
            "PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output), "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": f"refs/{ref}", "GITHUB_REF_NAME": name,
            "GITHUB_REF_TYPE": "tag" if kind == "tags" else "branch",
            "PUSH_DELETED": str(deleted).lower(), "REPOSITORY_FORK": str(fork).lower(),
            "GITHUB_SHA": sha, "GITHUB_RUN_NUMBER": "1185",
        },
    )
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


def test_main_retry_after_stable_tag_keeps_tests_without_publishing_preview(tmp_path):
    scripts = tmp_path / ".github" / "scripts"
    scripts.mkdir(parents=True)
    for script in ("detect_git_version.py", "firmware_version.py"):
        shutil.copy(SCRIPTS_DIR / script, scripts)
    changelog = tmp_path / "docs" / "CHANGELOG.md"
    changelog.parent.mkdir()
    changelog.write_text("## [3.2.4] - 2027-01-02\n")
    _git("init", "--quiet", cwd=tmp_path)

    def main_commit(message):
        _git("-c", "user.name=CI", "-c", "user.email=ci@example.org", "commit", "--allow-empty",
             "--no-gpg-sign", "-m", message, cwd=tmp_path)
        _git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=tmp_path)
        return _git("rev-parse", "HEAD", cwd=tmp_path)

    main_commit("stable")
    _git("-c", "tag.gpgSign=false", "tag", "3.2.3", cwd=tmp_path)
    sha = main_commit("next release")
    _git("-c", "tag.gpgSign=false", "tag", "3.2.4-rc1", cwd=tmp_path)
    before = _branch_metadata(tmp_path, "heads/main", sha=sha)
    assert before["publication"] == "snapshot" and before["sign"] == "true"
    assert before["firmware_version"] == f"3.2.4-preview.1185+g{sha[:7]}"

    _git("-c", "tag.gpgSign=false", "tag", "3.2.4", cwd=tmp_path)
    after = _branch_metadata(tmp_path, "heads/main", sha=sha)
    assert after["publication"] == "none" and after["sign"] == "false"
    assert after["release_tag"] == after["artifact_suffix"] == "ci"
    assert after["firmware_version"] == after["version"]

    sha = main_commit("post-release change")
    with pytest.raises(subprocess.CalledProcessError):
        _branch_metadata(tmp_path, "heads/main", sha=sha)
    changelog.write_text("## [3.3.0] - work in progress\n")
    assert _branch_metadata(tmp_path, "heads/main", sha=sha)["firmware_version"] == f"3.3.0-preview.1185+g{sha[:7]}"


@pytest.mark.parametrize(
    ("event", "ref", "deleted", "fork", "signed", "publication"),
    [
        ("push", "heads/release/3.3.0", False, False, True, "none"),
        ("push", "heads/release/3.3.0", True, False, False, "none"),
        ("push", "heads/release/3.3.0", False, True, False, "none"),
        ("push", "heads/release/3.3.0/topic", False, False, False, "none"),
        ("push", "heads/feature/3.3.0", False, False, False, "none"),
        ("push", "tags/release/3.3.0", False, False, False, "none"),
        ("pull_request", "pull/42/merge", False, False, False, "none"),
        ("workflow_dispatch", "heads/release/3.3.0", False, False, False, "none"),
        ("push", "heads/main", False, False, True, "snapshot"),
        ("push", "heads/develop", False, False, True, "snapshot"),
    ],
)
def test_branch_signing_and_publication(tmp_path, event, ref, deleted, fork, signed, publication):
    scripts = tmp_path / ".github" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "detect_git_version.py").write_text('print("3.2.3-83-gbf303b8")\n')
    shutil.copy(SCRIPTS_DIR / "firmware_version.py", scripts)
    (tmp_path / "docs").mkdir()
    first = "3.3.0" if ref.startswith("heads/release/") else "3.2.4"
    (tmp_path / "docs/CHANGELOG.md").write_text(f"## [{first}] - work in progress\n## [3.2.3] - released\n")
    _git("init", "--quiet", cwd=tmp_path)
    _git("-c", "user.name=CI", "-c", "user.email=ci@example.org", "commit", "--allow-empty",
         "--no-gpg-sign", "-m", "stable", cwd=tmp_path)
    for tag in ("3.2.3", "3.2.1", "3.3.0-rc1", "snapshot-dev"):
        _git("-c", "tag.gpgSign=false", "tag", tag, cwd=tmp_path)
    _git("-c", "user.name=CI", "-c", "user.email=ci@example.org", "commit", "--allow-empty",
         "--no-gpg-sign", "-m", "branch tip", cwd=tmp_path)
    _git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=tmp_path)
    output = tmp_path / "outputs"
    name = ref.split("/", 1)[1]
    metadata = _branch_metadata(tmp_path, ref, event=event, deleted=deleted, fork=fork, sha="bf303b8" + "0" * 33)
    assert metadata["sign"] == str(signed).lower()
    assert metadata["publication"] == publication
    assert metadata["version"] == "3.2.3-83-gbf303b8"
    signed_versions = {
        "main": "3.2.4-preview.1185+gbf303b8",
        "develop": "3.2.4-dev.1185+gbf303b8",
        "release/3.3.0": "3.3.0-dev.1185+gbf303b8",
    }
    assert metadata["firmware_version"] == (signed_versions[name] if signed else metadata["version"])
    if publication == "none":
        assert metadata["release_tag"] == metadata["artifact_suffix"] == "ci"
        assert metadata["ota_channel"] == "release"
    else:
        cd = yaml.safe_load((WORKFLOWS_DIR / "cd.yml").read_text(encoding="utf-8"))
        resolve = next(s for s in cd["jobs"]["validate-run"]["steps"] if s.get("id") == "firmware")
        assert resolve["env"]["CI_NUMBER"] == "${{ fromJSON(steps.source.outputs.metadata).run_number }}"
        def resolve_version():
            output.unlink()
            subprocess.run(
                ["bash", "-eu", "-c", resolve["run"]], cwd=tmp_path, check=True,
                env={"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output), "GITHUB_REF_NAME": name,
                     "GITHUB_REF_TYPE": "branch", "GITHUB_SHA": "bf303b8" + "0" * 33,
                     "CI_NUMBER": "1185", "GITHUB_RUN_NUMBER": "32"},
            )
            return output.read_text().strip()

        assert resolve_version() == f"version={metadata['firmware_version']}"
        _git("-c", "tag.gpgSign=false", "tag", "3.2.4", cwd=tmp_path)
        assert resolve_version() == "version="
        assert "steps.firmware.outputs.version != ''" in cd["jobs"]["validate-run"]["outputs"]["current"]


@pytest.mark.parametrize(("branch", "tagged", "channel"), [
    ("main", False, "preview"),
    ("main", True, None),
    ("3.2.4", True, "release"),
])
def test_pages_retry_respects_stable_tag_on_same_commit(branch, tagged, channel):
    workflow = yaml.safe_load((WORKFLOWS_DIR / "pages.yml").read_text())
    source, *steps = workflow["jobs"]["deploy-pages"]["steps"]
    assert source["id"] == "source"
    assert all(step["if"] == "steps.source.outputs.deploy == 'true'" for step in steps)
    harness = """
    const {branch, tagged} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    const sha = 'a'.repeat(40);
    const repository = {full_name: 'francescopace/espectre'};
    const context = {ref: 'refs/heads/main', payload: {repository,
      inputs: {pages_run_id: '42', pages_run_attempt: '2'}}};
    const run = {head_repository: repository, head_branch: branch, head_sha: sha,
      path: '.github/workflows/cd.yml', event: 'workflow_dispatch', run_attempt: 2};
    const results = {
      tags: [{name: '3.2.4', commit: {sha: tagged ? sha : 'b'.repeat(40)}},
             {name: '3.2.4-rc1', commit: {sha}}, {name: 'snapshot', commit: {sha}}],
      jobs: ['Validate Source Run', 'Create Release', 'Publish Website']
        .map(name => ({name, run_attempt: 1, conclusion: 'success'})),
      artifacts: [{name: 'github-pages-1'}, {name: 'website-sitemap-1'}],
    };
    const github = {
      rest: {
        repos: {compareCommitsWithBasehead: async () => ({data: {status: 'identical'}}), listTags: 'tags'},
        actions: {getWorkflowRun: async () => ({data: run}), listJobsForWorkflowRun: 'jobs',
                  listWorkflowRunArtifacts: 'artifacts'},
      },
      paginate: async method => results[method],
    };
    const outputs = {};
    const core = {setOutput: (key, value) => outputs[key] = value, notice() {}, info() {},
                  summary: {addLink: () => ({write() {}})}};
    (async () => {
    """ + source["with"]["script"] + """
    })().then(() => console.log(JSON.stringify(outputs)));
    """
    result = subprocess.run(
        ["node", "-e", harness], check=True, capture_output=True, text=True,
        input=json.dumps({"branch": branch, "tagged": tagged}),
    )
    outputs = json.loads(result.stdout)
    assert outputs.get("channel") == channel
    assert (outputs.get("deploy") == "true") is (channel is not None)
    if channel:
        assert outputs["pages_artifact"] == "github-pages-1"
        assert outputs["sitemap_artifact"] == "website-sitemap-1"


def _run_publication_validation(
    ref="heads/develop", *, inputs=None, source=None, dispatch_sha=None, retry=None, dispatch="success",
):
    """Run CD's actual source step against a synthetic push and GitHub API responses."""
    workflow = yaml.load((WORKFLOWS_DIR / "cd.yml").read_text(), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["validate-run"]["steps"]
    script = next(step for step in steps if step.get("id") == "source")["with"]["script"]
    sha = "a" * 40
    repository = "francescopace/espectre"
    run = {
        "path": ".github/workflows/ci.yml", "event": "push", "status": "completed",
        "conclusion": "success", "head_sha": sha, "head_branch": ref.split("/", 1)[1],
        "run_attempt": 2, "run_number": 1185, "head_repository": {"full_name": repository}, **(source or {}),
    }
    context = {
        "eventName": "workflow_dispatch", "ref": f"refs/{ref}", "sha": dispatch_sha or sha,
        "repo": {"owner": "francescopace", "repo": "espectre"},
        "payload": {
            "inputs": {
                "source_run_id": "42", "source_run_attempt": "2", "source_sha": sha, **(inputs or {}),
            },
        },
    }
    jobs = [
        {"name": "Build SDK Package", "run_attempt": 1, "conclusion": "success"},
        {"name": "Dispatch Publication", "run_attempt": 2, "conclusion": dispatch},
    ]
    if retry:
        jobs.append({"name": retry, "run_attempt": 2, "conclusion": "failure"})
    # Stub only the runner and API boundary. Route the ref and select the latest checks in production code.
    harness = """
    const {context, run, branch, jobs} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    const github = {
      rest: {
        repos: {
          getBranch: async ({branch: name}) => ({data: name === run.head_branch ? branch : null}),
        },
        actions: {
          getWorkflowRun: async ({run_id}) => ({data: run_id === 42 ? run : null}),
          listJobsForWorkflowRun: () => {},
        },
      },
      paginate: async (_, {filter, run_id}) => filter === 'all' && run_id === 42 ? jobs : [],
    };
    const outputs = {};
    const core = {
      info() {}, setOutput(name, value) { outputs[name] = value; },
      summary: {addLink() {return this;}, async write() {}},
    };
    (async () => {
    """ + script + """
    })().then(() => console.log(JSON.stringify({outputs})),
              error => console.log(JSON.stringify({outputs, error: error.message})));
    """
    branch = {"commit": {"sha": sha}}
    result = subprocess.run(
        ["node", "-e", harness], cwd=REPO_ROOT,
        input=json.dumps({"context": context, "run": run, "branch": branch, "jobs": jobs}),
        check=True, capture_output=True, text=True, timeout=10,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(("overrides", "error"), [
    ({"ref": "heads/release/3.3.0"}, "dispatch reference"),
    ({"ref": "heads/release/nested/3.3.0"}, "dispatch reference"),
    ({"ref": "heads/feature/test"}, "dispatch reference"),
    ({"dispatch_sha": "b" * 40}, "validated source revision"),
    ({"source": {"conclusion": "failure"}}, "cannot publish"),
    ({"source": {"event": "pull_request"}}, "matching CI push"),
    ({"source": {"run_number": 0}}, "matching CI push"),
    ({"source": {"path": ".github/workflows/other.yml"}}, "matching CI push"),
    ({"source": {"head_repository": {"full_name": "other/espectre"}}}, "matching CI push"),
    ({"source": {"head_branch": "release/3.4.0"}}, "matching CI push"),
    ({"inputs": {"source_sha": "b" * 40}}, "matching CI push"),
    ({"inputs": {"source_run_attempt": "1"}}, "matching CI push"),
    ({"inputs": {"source_run_id": "0"}}, "CI run ID"),
    ({"retry": "Build SDK Package"}, "authorize publication"),
])
def test_cd_rejects_untrusted_or_failed_sources(overrides, error):
    result = _run_publication_validation(**overrides)
    assert error in result["error"]
    assert result["outputs"] == {}


@pytest.mark.parametrize(("ref", "channel"), [
    ("heads/develop", "develop"), ("heads/main", "preview"), ("tags/3.3.0", "release"),
])
def test_cd_selects_the_authorized_publication_channel(ref, channel):
    result = _run_publication_validation(ref)
    assert "error" not in result
    assert result["outputs"]["current"] == "true"
    assert json.loads(result["outputs"]["metadata"])["channel"] == channel
    assert json.loads(result["outputs"]["metadata"])["run_number"] == 1185
    assert _run_publication_validation(ref, dispatch="skipped")["outputs"] == {}


def test_workflows_keep_publication_and_supply_chain_guardrails() -> None:
    workflow_sources = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(WORKFLOWS_DIR.glob("*.yml"))
    }
    combined = "\n".join(workflow_sources.values())
    assert "ubuntu-latest" not in combined
    assert combined.count("runs-on:") == combined.count("timeout-minutes:")

    external_action = re.compile(r"^\s*uses:\s*([^./\s][^@\s]*)@([^\s#]+)", re.MULTILINE)
    refs = external_action.findall(combined)
    assert refs
    assert all(re.fullmatch(r"[0-9a-f]{40}", ref) for _, ref in refs)

    ci = workflow_sources["ci.yml"]
    cd = workflow_sources["cd.yml"]
    assert "HEAD~1" not in cd
    assert "gh release delete" not in cd
    assert "git.getRef" in cd
    assert "git.updateRef" in cd and "git.createRef" in cd
    ci_config = yaml.load(ci, Loader=yaml.BaseLoader)
    ci_jobs = ci_config["jobs"]
    assert ci_config["on"]["push"] == {"branches": ["**"], "tags": ["**"]}
    initial_checks = {"prepare", "test-site", "test-cpp", "test-python"}
    for job in initial_checks:
        assert not ci_jobs[job].get("needs")
    for frontend in ("esphome", "native", "matter", "sdk"):
        assert set(ci_jobs[f"build-{frontend}"]["needs"]) == initial_checks
    sdk = ci_jobs["build-sdk"]
    assert sdk.get("if", "success()") == "success()"
    assert sdk["outputs"]["publication"] == "${{ needs.prepare.outputs.publication }}"
    assert ci_jobs["verify-sdk-component"]["needs"] == "build-sdk"
    assert ci_jobs["verify-sdk-component"]["with"]["publication"] == "${{ needs.build-sdk.outputs.publication }}"
    sdk_config = yaml.load(workflow_sources["sdk-component.yml"], Loader=yaml.BaseLoader)
    assert sdk_config["on"]["workflow_call"]["outputs"]["publication"]["value"] == "${{ jobs.verify.outputs.publication }}"
    sdk_build = sdk_config["jobs"]["verify"]
    assert sdk_build["outputs"]["publication"] == "${{ inputs.publication }}"
    assert not sdk_build.get("needs")
    sdk_steps = sdk_build["steps"]
    consumer = next(step for step in sdk_steps if "verify_sdk_component.py prepare" in step.get("run", ""))
    assert '--registry-url "$REGISTRY_URL" --package-example' in consumer["run"]
    matrix = sdk_build["strategy"]["matrix"]["include"]
    downloads = {entry.get("example", "wifi_motion_detection")
                 for entry in matrix if entry.get("download_example") == "true"}
    examples = set(load_script("build_sdk_package").SDK_EXAMPLES)
    assert downloads == examples
    for chip in ("esp32c5", "esp32c6"):
        full = {entry.get("example", "wifi_motion_detection") for entry in matrix
                if entry["target"] == chip and entry["profile"] == "all"
                and entry.get("idf", IDF_VERSION) == IDF_VERSION}
        assert examples <= full
    for step in sdk_steps:
        if any(f"verify_sdk_component.py {command}" in step.get("run", "") for command in ("prepare", "build")):
            assert '--example "$SDK_EXAMPLE"' in step["run"]
    # Compatibility builds use digest-pinned images and include the manifest's minimum ESP-IDF.
    compatibility = load_script("verify_sdk_component").IDF_COMPATIBILITY_IMAGES
    assert all(re.fullmatch(rf"espressif/idf:v{re.escape(version)}@sha256:[0-9a-f]{{64}}", image)
               for version, image in compatibility.items())
    matrix_idf = {entry["idf"] for entry in sdk_build["strategy"]["matrix"]["include"] if "idf" in entry}
    assert matrix_idf <= set(compatibility)
    idf_floor = yaml.safe_load((REPO_ROOT / "src/cpp/idf_component.yml").read_text(encoding="utf-8"))
    assert idf_floor["dependencies"]["idf"]["version"].removeprefix(">=") in matrix_idf
    caller = ci_jobs["dispatch-publication"]
    assert set(caller["needs"]) == {
        "emulator-replay", "verify-sdk-component",
        "build-traffic-generator-image", "build-arduino",
    }
    image_build = ci_jobs["build-traffic-generator-image"]
    assert set(image_build["needs"]) == initial_checks
    image_upload = next(step for step in image_build["steps"] if step.get("uses", "").startswith("actions/upload-artifact@"))
    assert image_upload["if"] == "github.event_name == 'push'"
    assert image_upload["with"]["name"] == "traffic-generator-image"
    assert "github.event_name == 'push'" in caller["if"]
    assert "!github.event.deleted" in caller["if"]
    assert caller["if"].strip() == (
        "success() && github.event_name == 'push' && !github.event.deleted && "
        "contains(fromJSON('[\"snapshot\", \"release\"]'), needs.verify-sdk-component.outputs.publication)"
    )
    dispatch = _workflow_job(ci, "dispatch-publication")
    assert "ref: context.ref" in dispatch
    assert "source_run_id: String(context.runId)" in dispatch
    assert "source_run_attempt: process.env.GITHUB_RUN_ATTEMPT" in dispatch
    assert "source_sha: context.sha" in dispatch
    assert "workflow_id: 'cd.yml'" in dispatch
    config = yaml.load(cd, Loader=yaml.BaseLoader)
    assert set(config["on"]) == {"workflow_dispatch"}
    assert set(config["on"]["workflow_dispatch"]["inputs"]) == {
        "source_run_id", "source_run_attempt", "source_sha",
    }
    assert "validate_publication_source.cjs" in cd
    for job in config["jobs"].values():
        for step in job.get("steps", []):
            if step.get("uses", "").startswith("actions/download-artifact@"):
                download = step["with"]
                if download.get("name") == "signed-firmware-catalog":
                    continue  # Produced by CD, not by CI.
                assert "run-id" in download and "github-token" in download
    validator = (SCRIPTS_DIR / "validate_publication_source.cjs").read_text(encoding="utf-8")
    for guard in (
        "source.path !== '.github/workflows/ci.yml'",
        "source.event !== 'push'",
        "source.head_repository?.full_name",
        "source.head_sha !== sha",
        "source.run_attempt !== attempt",
        "context.sha !== sha",
        "source.conclusion !== 'success'",
        "latest('Build SDK Package')?.conclusion !== 'success'",
        "latest('Dispatch Publication')?.conclusion !== 'success'",
    ):
        assert guard in validator
    cd_jobs = config["jobs"]
    assert {
        job_id: [job["needs"]] if isinstance(job.get("needs"), str) else job.get("needs", [])
        for job_id, job in cd_jobs.items()
    } == {
        "validate-run": [],
        "release": ["validate-run"],
        "publish-sdk": ["release"],
        "verify-sdk": ["publish-sdk"],
        "publish-arduino": ["release"],
        "publish-coverage": ["release"],
        "publish-pages": ["release"],
        "dispatch-pages": ["publish-pages"],
        "publish-traffic-generator-image": ["release"],
    }
    assert cd_jobs["validate-run"]["outputs"]["metadata"] == "${{ steps.source.outputs.metadata }}"
    assert cd_jobs["release"]["if"] == "needs.validate-run.outputs.current == 'true'"
    assert cd_jobs["release"]["outputs"]["metadata"] == "${{ needs.validate-run.outputs.metadata }}"
    assert cd_jobs["publish-sdk"]["outputs"]["metadata"] == "${{ needs.release.outputs.metadata }}"
    assert cd_jobs["publish-sdk"]["environment"] == "${{ fromJSON(needs.release.outputs.metadata).environment }}"
    upload = next(step for step in cd_jobs["publish-sdk"]["steps"] if step.get("uses", "").startswith("espressif/upload-components-ci-action@"))
    assert upload["with"]["registry_url"] == "${{ fromJSON(needs.release.outputs.metadata).registry_url }}"
    assert upload["with"]["skip_pre_release"] == "${{ fromJSON(needs.release.outputs.metadata).stable }}"
    verification = cd_jobs["verify-sdk"]
    assert verification["uses"] == "./.github/workflows/sdk-component.yml"
    assert verification["if"] == "needs.publish-sdk.outputs.published == 'true'"
    assert verification["with"]["registry_url"] == (
        "${{ fromJSON(needs.publish-sdk.outputs.metadata).registry_url }}"
    )
    assert verification["with"]["source_run_id"] == (
        "${{ fromJSON(needs.publish-sdk.outputs.metadata).run_id }}"
    )
    image_publish = cd_jobs["publish-traffic-generator-image"]
    # The image shares the SDK publication gate: the same allowed refs and release approval.
    assert image_publish["environment"] == "${{ fromJSON(needs.release.outputs.metadata).environment }}"
    assert image_publish["permissions"] == {"actions": "read", "contents": "read", "packages": "write"}
    image_download = next(step for step in image_publish["steps"] if step.get("uses", "").startswith("actions/download-artifact@"))
    assert image_download["with"]["name"] == "traffic-generator-image"
    assert image_download["with"]["run-id"] == "${{ fromJSON(needs.release.outputs.metadata).run_id }}"
    image_push = next(step for step in image_publish["steps"] if "skopeo copy" in step.get("run", ""))
    assert "--preserve-digests" in image_push["run"]
    assert "docker build" not in image_push["run"] and "buildx" not in image_push["run"]
    for job_id in ("publish-sdk", "publish-coverage", "dispatch-pages", "publish-traffic-generator-image"):
        assert cd_jobs[job_id].get("if", "success()") == "success()"
    assert cd_jobs["publish-pages"]["if"] == "fromJSON(needs.release.outputs.metadata).publish_website"
    pages_checkout = next(
        step for step in cd_jobs["publish-pages"]["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    # validate-run proves that the dispatch revision is the successful CI source;
    # keep the checkout on that trusted workflow revision instead of accepting a
    # dynamic ref from job output.
    assert "ref" not in pages_checkout["with"]
    coverage_steps = cd_jobs["publish-coverage"]["steps"]
    assert coverage_steps[0]["with"]["run-id"] == "${{ fromJSON(needs.release.outputs.metadata).run_id }}"
    assert coverage_steps[0]["with"]["pattern"] == "*-coverage-badge"
    assert coverage_steps[-1]["env"]["COVERAGE_TAG"] == "${{ fromJSON(needs.release.outputs.metadata).release_tag }}"
    release_validator = _workflow_job(cd, "validate-run")
    assert "git merge-base --is-ancestor" in release_validator
    assert 'validate_release.py --tag "$GITHUB_REF_NAME"' in release_validator
    tag_validation = next(step for step in cd_jobs["validate-run"]["steps"] if "validate_release.py" in step.get("run", ""))
    assert tag_validation["if"] == "github.ref_type == 'tag'"
    prepare_job = ci_jobs["prepare"]
    metadata = next(step for step in prepare_job["steps"] if step.get("id") == "metadata")
    for output in ("publication", "version", "firmware_version", "channel", "release_tag", "artifact_suffix",
                   "ota_channel", "sign"):
        assert prepare_job["outputs"][output] == "${{ steps.metadata.outputs." + output + " }}"
    prepare = metadata["run"]
    assert "git merge-base --is-ancestor" in prepare
    assert 'validate_release.py --tag "$GITHUB_REF_NAME"' in prepare
    preview_tag, develop_tag = _ota_release_tags()
    for tag in (preview_tag, develop_tag):
        assert re.search(rf"(?m)^\s+release_tag={re.escape(tag)}$", prepare)
    assert "detect_git_version.py" in ci
    assert "detect_git_version.py" in cd
    for job in ("build-esphome", "build-native", "build-matter", "build-sdk"):
        build = _workflow_job(ci, job)
        assert "prepare" in ci_jobs[job]["needs"]
        version_key = "version" if job == "build-sdk" else "firmware_version"
        assert f"needs.prepare.outputs.{version_key}" in build
    assert cd_jobs["publish-pages"]["env"]["VERSION"] == "${{ needs.release.outputs.firmware_version }}"
    assert "needs.release.outputs.sdk_version" in _workflow_job(cd, "publish-arduino")
    for job in ("build-esphome", "build-native"):
        build = _workflow_job(ci, job)
        assert "needs.prepare.outputs.sign == 'true' && secrets.FIRMWARE_SIGNING_KEY_RSA" in build
        assert "needs.prepare.outputs.sign != 'true' && '--test-key'" in build
    published_channel_action = (
        REPO_ROOT / ".github" / "actions" / "stage-published-web-channel" / "action.yml"
    ).read_text(encoding="utf-8")
    assert "published_firmware_version" in published_channel_action
    assert "--require-signature" in published_channel_action
    assert cd.count("uses: ./.github/actions/stage-published-web-channel") == 3
    for tag in (preview_tag, develop_tag):
        assert f"release-tag: {tag}" in cd
        assert f"'{tag}'" in validator
    assert "release-tag: latest" in cd
    for expected in (
        "gh release view",
        "gh release download",
        ".github/scripts/stage_web_firmware.py",
        ".github/scripts/stage_web_sdk.py",
        "firmware-compliance-*.zip",
    ):
        assert expected in published_channel_action
    for source in (ci, cd):
        assert "uses: ./.github/actions/build-pages" in source
        assert "fetch-depth: 0" in source
    assert "docs/web/artifacts/firmware/release" in cd
    assert "name: website-sitemap-${{ github.run_attempt }}" in cd
    assert "path: docs/web/sitemap.xml" in cd
    assert "workflow_id: 'pages.yml'" in cd
    pages = workflow_sources["pages.yml"]
    assert "path: deployed-website" in pages
    assert "notify_indexnow.py --sitemap deployed-website/sitemap.xml" in pages
    assert "run.run_attempt !== attempt" in pages
    assert "latest?.conclusion !== 'success'" in pages
    assert "github.rest.actions.listWorkflowRunArtifacts" in pages
    assert "pages_artifact', `github-pages-${artifactAttempt}`" in pages
    assert "sitemap_artifact', `website-sitemap-${artifactAttempt}`" in pages
    assert "ref: ${{ steps.source.outputs.head_sha }}" in pages
    assert "run.path !== '.github/workflows/cd.yml'" in pages
    assert "const snapshot = run.head_branch === 'main'" in pages
    assert "['Validate Source Run', 'Create Release', 'Publish Website']" in pages
    build_pages = next(step for step in cd_jobs["publish-pages"]["steps"] if step.get("uses") == "./.github/actions/build-pages")
    for channel in ("preview", "release"):
        assert build_pages["with"][f"require-{channel}"] == (
            "${{ fromJSON(needs.release.outputs.metadata).channel == '" + channel +
            "' && 'true' || steps." + channel + "-assets.outputs.staged }}"
        )
    pages_action = (REPO_ROOT / ".github" / "actions" / "build-pages" / "action.yml").read_text(
        encoding="utf-8"
    )
    assert ".github/scripts/build_sitemap.py" in pages_action
    assert ".github/scripts/generate_sdk_api.py" in pages_action
    assert "doxygen src/cpp/Doxyfile" not in pages_action
    generator = load_script("generate_sdk_api")
    doxygen_action = (REPO_ROOT / ".github/actions/setup-doxygen/action.yml").read_text(encoding="utf-8")
    assert f'version="{generator.REQUIRED_DOXYGEN_VERSION}"' in doxygen_action
    assert "doxygen-${version}.linux.bin.tar.gz" in doxygen_action
    assert ".github/actions/setup-doxygen" in pages_action
    for job in ("build-sdk", "test-python"):
        assert ".github/actions/setup-doxygen" in _workflow_job((WORKFLOWS_DIR / "ci.yml").read_text(), job)

    for script_name in (
        "build_matter_firmware.sh",
        "build_native_firmware.sh",
    ):
        source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
        assert IDF_DOCKER_IMAGE in source
        if script_name == "build_native_firmware.sh":
            assert 'BUILD_DIR="${NATIVE_BUILD_DIR:-build-container-${NATIVE_TARGET}}"' in source
        else:
            assert 'BUILD_DIR="build-container-${' in source
        assert 'detect_git_version.py' in source
        assert '-e ESPECTRE_GIT_VERSION="${ESPECTRE_GIT_VERSION}"' in source
        assert ".espectre-requirements-\\${REQUIREMENTS_HASH}" in source
        assert "--backend local" in source


@pytest.fixture(scope="module")
def firmware_rsa_key():
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(65537, 3072)


@pytest.fixture
def firmware_trust(tmp_path, monkeypatch, firmware_rsa_key):
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    signing = importlib.import_module("firmware_signing")
    registry = tmp_path / "firmware-signing-keys.json"
    registry.write_text(json.dumps({"schema_version": 1, "keys": [signing.key_record(firmware_rsa_key)]}))
    monkeypatch.setattr(signing, "PUBLIC_KEYS", registry)
    return signing, firmware_rsa_key


def test_signed_catalog_survives_staging_and_rejects_tampering(tmp_path, firmware_trust):
    signing, key = firmware_trust
    builder = load_script("build_firmware_manifest")
    stager = importlib.import_module("stage_web_firmware")
    source = tmp_path / "source"
    source.mkdir()
    filename = "espectre-matter-3.0.0-esp32c6.bin"
    (source / filename).write_bytes(b"firmware")
    args = argparse.Namespace(firmware_dir=source, output=source / "firmware-manifest-release.json",
                              channel="release", version="3.0.0", release_tag="3.0.0",
                              commit="a" * 40, url_prefix=None)
    manifest = builder.build_manifest(args)
    signing.sign_manifest(manifest, key)
    args.output.write_text(json.dumps(manifest))
    signing.verify_manifest(manifest, firmware_dir=source)
    output = tmp_path / "web"
    staged = stager.stage_web_firmware(argparse.Namespace(
        firmware_dir=source, output_dir=output, channel="release", version="3.0.0",
        release_tag="3.0.0", commit=None, url_prefix="/artifacts/firmware/release", require_signature=True))
    web = json.loads(staged.read_text())
    assert web["authentication"] == manifest["authentication"]
    assert web["frontends"]["matter"]["artifacts"][0]["url"].startswith("/artifacts/")
    signing.verify_manifest(web, firmware_dir=output)
    for field, value in (("version", "3.1.0"), ("channel", "preview"), ("commit", "b" * 40)):
        altered = {**web, field: value}
        with pytest.raises(ValueError, match="identity"):
            signing.verify_manifest(altered)
    unsigned = {name: value for name, value in web.items() if name != "authentication"}
    with pytest.raises(ValueError, match="not signed"):
        signing.verify_manifest(unsigned)
    with pytest.raises(ValueError, match="untrusted"):
        signing.verify_manifest({**web, "authentication": {**web["authentication"], "key_id": "unknown"}})
    corrupt = {**web, "authentication": {**web["authentication"], "signature": "AA=="}}
    with pytest.raises(ValueError, match="signature"):
        signing.verify_manifest(corrupt)
    (output / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="signed hash"):
        signing.verify_manifest(web, firmware_dir=output)
    web["frontends"]["matter"]["artifacts"][0]["chip"] = "esp32c3"
    with pytest.raises(ValueError, match="metadata"):
        signing.verify_manifest(web)


def test_signing_requires_enrolled_release_secrets(monkeypatch, firmware_trust):
    from cryptography.hazmat.primitives import serialization

    signing, key = firmware_trust
    monkeypatch.delenv(signing.RSA_SECRET, raising=False)
    with pytest.raises(ValueError, match="not configured"):
        signing.private_key_from_secret(signing.RSA_SECRET, "rsa3072")
    monkeypatch.setenv(signing.RSA_SECRET, key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()).decode())
    assert signing.key_record(signing.private_key_from_secret(signing.RSA_SECRET, "rsa3072")) == signing.key_record(key)
    with pytest.raises(ValueError, match="enrolled"):
        signing.private_key_from_secret(signing.RSA_SECRET, "ecdsa_v1")


@pytest.mark.parametrize("legacy", [False, True])
def test_esp_idf_signatures_reject_unsigned_corrupt_and_wrong_key_images(tmp_path, firmware_trust, legacy):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    signing, rsa_key = firmware_trust
    key = ec.generate_private_key(ec.SECP256R1()) if legacy else rsa_key
    private = tmp_path / "test.pem"
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    image = tmp_path / "app.bin"
    payload = bytearray(b"firmware payload" * 256)
    payload[32:36] = (0xABCD5432).to_bytes(4, "little")
    version = "3.3.0-rc." + "a" * 22  # Longest version that fits with its NUL terminator.
    payload[48:80] = version.encode() + b"\0"
    image.write_bytes(payload)
    with pytest.raises(ValueError, match="signature"):
        signing.verify_app(image, key.public_key(), legacy=legacy)
    subprocess.run([sys.executable, "-m", "espsecure", "sign-data", str(image), "--version", "1" if legacy else "2",
                    "--keyfile", str(private)], check=True, capture_output=True)
    signing.verify_app(image, key.public_key(), legacy=legacy)
    signing.PUBLIC_KEYS.write_text(json.dumps({"schema_version": 1, "keys": [signing.key_record(key)]}))
    factory = bytearray(b"\xff" * 0x20000)
    factory[0x8000:0x8004] = b"\xaa\x50\x00\x10"
    factory[0x8004:0x8008] = (0x10000).to_bytes(4, "little")
    factory[0x8008:0x800C] = (0x10000).to_bytes(4, "little")
    signed_app = image.read_bytes()
    factory[0x10000:0x10000 + len(signed_app)] = signed_app
    (tmp_path / "factory.bin").write_bytes(factory)
    builder = load_script("build_signed_firmware")
    builder.validate_images(tmp_path / "factory.bin", image, key, legacy=legacy, expected_version=version)
    with pytest.raises(ValueError, match="Signed OTA image version"):
        builder.validate_images(tmp_path / "factory.bin", image, key, legacy=legacy, expected_version="3.3.0")
    catalog = {"version": version, "frontends": {
        "native": {"artifacts": [
            {"build_type": "ota", "chip": "esp32" if legacy else "esp32c6", "filename": "app.bin"},
            {"build_type": "factory", "chip": "esp32" if legacy else "esp32c6", "filename": "factory.bin"},
        ]}, "esphome": {"artifacts": []},
    }}
    signing.verify_published_apps(catalog, tmp_path)
    with pytest.raises(ValueError, match="image version"):
        signing.verify_published_apps({**catalog, "version": "3.2.4-dev.1185+gbf303b8"}, tmp_path)
    matter = {"version": version, "frontends": {
        "native": {"artifacts": []}, "esphome": {"artifacts": []},
        "matter": {"artifacts": [{"build_type": "factory", "filename": "factory.bin"}]},
    }}
    signing.verify_published_apps(matter, tmp_path)
    with pytest.raises(ValueError, match="Matter image version"):
        signing.verify_published_apps({**matter, "version": "3.2.4-preview.1185+gbf303b8"}, tmp_path)
    factory[0x10000 + len(signed_app) - 1] ^= 1
    (tmp_path / "factory.bin").write_bytes(factory)
    with pytest.raises(ValueError, match="signed OTA app"):
        signing.verify_published_apps(catalog, tmp_path)
    wrong = ec.generate_private_key(ec.SECP256R1()) if legacy else rsa.generate_private_key(65537, 3072)
    with pytest.raises(ValueError, match="signature"):
        signing.verify_app(image, wrong.public_key(), legacy=legacy)
    data = bytearray(image.read_bytes())
    data[10] ^= 1
    image.write_bytes(data)
    with pytest.raises(ValueError, match="signature"):
        signing.verify_app(image, key.public_key(), legacy=legacy)


def test_signed_esphome_build_rejects_versions_that_idf_would_truncate(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    builder = load_script("build_signed_firmware")
    monkeypatch.setattr(sys, "argv", ["build_signed_firmware.py", "esphome", "--config", "example.yaml",
                                      "--target", "esp32c5", "--version", "3.3.0-" + "é" * 13])
    with pytest.raises(SystemExit) as exc:
        builder.main()
    assert exc.value.code == 2
    assert "31 UTF-8 bytes" in capsys.readouterr().err


@pytest.mark.parametrize("legacy", [False, True])
def test_signed_build_gate_rejects_disabled_verification_and_efuse_policy(tmp_path, firmware_trust, legacy):
    builder = load_script("build_signed_firmware")
    config = tmp_path / "sdkconfig"
    profile = builder.native_profile("/temporary/test.pem", legacy=legacy)
    config.write_text(profile)
    builder.validate_sdkconfig(config, legacy=legacy)
    config.write_text(profile.replace("CONFIG_SECURE_SIGNED_ON_UPDATE_NO_SECURE_BOOT=y",
                                      "CONFIG_SECURE_SIGNED_ON_UPDATE_NO_SECURE_BOOT=n"))
    with pytest.raises(ValueError, match="does not enforce"):
        builder.validate_sdkconfig(config, legacy=legacy)
    for name in ("SECURE_BOOT", "SECURE_FLASH_ENC_ENABLED", "BOOTLOADER_APP_ANTI_ROLLBACK"):
        config.write_text(profile.replace(f"CONFIG_{name}=n", f"CONFIG_{name}=y"))
        with pytest.raises(ValueError, match="eFuse"):
            builder.validate_sdkconfig(config, legacy=legacy)


def test_sdk_reference_keeps_public_nested_types_and_hides_private_types(tmp_path: Path) -> None:
    generator = load_script("generate_sdk_api")
    xml = tmp_path / "service.xml"
    xml.write_text(
        '<doxygen><compounddef id="service">'
        '<innerclass refid="public_config" prot="public">Config</innerclass>'
        '<innerclass refid="private_response" prot="private">CompletedResponse</innerclass>'
        '<sectiondef kind="public-func"><memberdef prot="public" id="setup"/></sectiondef>'
        '<sectiondef kind="private-attrib"><memberdef prot="private" id="queue"/></sectiondef>'
        '</compounddef></doxygen>',
        encoding="utf-8",
    )
    (tmp_path / "private_response.xml").write_text(
        '<doxygen><compounddef id="private_response" prot="private"/></doxygen>', encoding="utf-8"
    )
    index = tmp_path / "index.xml"
    index.write_text(
        '<doxygenindex><compound refid="service"/><compound refid="private_response"/></doxygenindex>',
        encoding="utf-8",
    )
    generator.prune_private_members(tmp_path)
    compound = ET.parse(xml).getroot().find("compounddef")
    assert compound is not None
    assert [node.get("refid") for node in compound.findall("innerclass")] == ["public_config"]
    assert [node.get("id") for node in compound.findall(".//memberdef")] == ["setup"]
    assert [node.get("refid") for node in ET.parse(index).getroot().findall("compound")] == ["service"]


def test_arduino_library_ships_only_the_sensing_sources_it_can_compile(tmp_path: Path) -> None:
    """Arduino compiles every source under src/, and its includes must resolve there."""
    builder = load_script("build_arduino_package")
    sdk_builder = load_script("build_sdk_package")
    args = argparse.Namespace(version="3.2.0-rc1", output_dir=str(tmp_path), source_date_epoch=1_800_000_000)
    archive = builder.build_arduino_package(args)
    assert archive.name == "espectre-arduino-3.2.0-rc1.zip"
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(tmp_path / "extracted")
    library = tmp_path / "extracted" / builder.LIBRARY_NAME
    src = library / "src"

    properties = dict(
        line.split("=", 1) for line in (library / "library.properties").read_text(encoding="utf-8").splitlines() if line
    )
    assert properties["version"] == "3.2.0-rc1"
    assert properties["architectures"] == "esp32"
    for include in properties["includes"].split(","):
        assert (src / include).is_file()
    examples_root = builder.ARDUINO_ROOT / "examples"
    sketches = sorted(examples_root.glob("*/*.ino"))
    assert {"MotionDetection", "Diagnostics"} <= {sketch.stem for sketch in sketches}
    for sketch in sketches:
        # Arduino opens a sketch only when its folder and main file share a name.
        assert sketch.stem == sketch.parent.name
        for source in sketch.parent.iterdir():
            assert (library / "examples" / source.relative_to(examples_root)).is_file()
        packaged = library / "examples" / sketch.relative_to(examples_root)
        assert packaged.read_bytes() == sketch.read_bytes()
        for include in re.findall(r'^\s*#include\s+"([^"]+)"', packaged.read_text(), re.MULTILINE):
            assert (packaged.parent / include).is_file() or (src / include).is_file()
    assert sdk_builder.detect_sdk_version(src / "runtime" / "espectre_sdk_version.h") == "3.2.0-rc1"

    groups = builder.cmake_source_groups()
    shipped = {path.relative_to(src).as_posix() for path in src.rglob("*") if path.suffix in {".c", ".cpp"}}
    expected = {source for group in builder.SOURCE_GROUPS for source in groups[group]}
    assert shipped == expected
    optional = {source for group in sdk_builder.OPTIONAL_SOURCE_GROUPS for source in groups[group]}
    assert not shipped & optional

    local_include = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
    unresolved: list[str] = []
    for source in sorted(src.rglob("*")):
        if source.suffix not in {".c", ".cpp", ".h"}:
            continue
        for include in local_include.findall(source.read_text(encoding="utf-8")):
            packaged = (source.parent / include).is_file() or (src / include).is_file()
            if not packaged and (builder.CPP_ROOT / include).is_file():
                unresolved.append(f"{source.relative_to(src)} -> {include}")
    assert not unresolved, f"SDK headers missing from the Arduino library: {unresolved}"


def test_arduino_mirror_takes_ci_built_releases_and_develop_snapshots() -> None:
    ci_jobs = yaml.load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]
    cd_jobs = yaml.load((WORKFLOWS_DIR / "cd.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]
    upload = next(
        step for step in ci_jobs["build-arduino"]["steps"] if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    mirror = cd_jobs["publish-arduino"]
    assert mirror["needs"] == "release"
    assert mirror["if"] == (
        "fromJSON(needs.release.outputs.metadata).stable || "
        "fromJSON(needs.release.outputs.metadata).channel == 'develop'"
    )
    assert mirror["permissions"] == {"contents": "read", "actions": "read"}
    download = next(step for step in mirror["steps"] if step.get("uses", "").startswith("actions/download-artifact@"))
    assert download["with"]["name"] == upload["with"]["name"]
    assert download["with"]["run-id"] == "${{ fromJSON(needs.release.outputs.metadata).run_id }}"
    publish = next(step for step in mirror["steps"] if "publish_arduino_mirror.py" in step.get("run", ""))
    assert "StrictHostKeyChecking=yes" in publish["run"]
    assert "ssh-keyscan" not in publish["run"]
    assert 'if [ "$PUBLICATION" = "snapshot" ]; then\n  args+=(--snapshot)' in publish["run"]
    recheck = next(step for step in mirror["steps"] if step.get("name", "").startswith("Recheck source commit"))
    assert recheck["if"] == "fromJSON(needs.release.outputs.metadata).publication == 'snapshot'"
    assert mirror["steps"].index(recheck) < mirror["steps"].index(publish)


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def isolated_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the developer's Git configuration, such as signing, out of the publisher."""
    config = tmp_path / "gitconfig"
    config.write_text("[init]\n\tdefaultBranch = trunk\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    remote = tmp_path / "espectre-arduino.git"
    _git("init", "--quiet", "--bare", str(remote))
    return remote


def test_arduino_mirror_publishes_the_library_at_its_root(tmp_path: Path, isolated_git: Path) -> None:
    builder = load_script("build_arduino_package")
    publisher = load_script("publish_arduino_mirror")

    def publish(version: str, snapshot: bool = False) -> str:
        archive = builder.build_arduino_package(
            argparse.Namespace(version=version, output_dir=str(tmp_path / "dist"), source_date_epoch=1_800_000_000)
        )
        return publisher.publish(argparse.Namespace(
            archive=str(archive), version=version, snapshot=snapshot, remote=str(isolated_git),
            source_repository="francescopace/espectre", source_sha="a" * 40,
        ))

    def mirror(*args: str) -> str:
        return _git("--git-dir", str(isolated_git), *args)

    funding = (REPO_ROOT / ".github" / "FUNDING.yml").read_text(encoding="utf-8").strip()
    snapshot = publish("3.1.0-6-gc300314", snapshot=True)
    assert mirror("rev-parse", "refs/heads/develop") == snapshot
    assert mirror("tag", "--list") == ""
    assert "version=3.1.0-6-gc300314" in mirror("show", "develop:library.properties").splitlines()
    assert mirror("show", "develop:.github/FUNDING.yml") == funding
    assert mirror("log", "-1", "--format=%s", "develop") == "snapshot 3.1.0-6-gc300314"
    assert publish("3.1.0-6-gc300314", snapshot=True) == snapshot
    newer = publish("3.1.0-7-gdeadbee", snapshot=True)
    assert mirror("rev-parse", "develop^") == snapshot
    assert mirror("tag", "--list") == ""

    first = publish("3.2.0")
    assert mirror("rev-parse", "refs/heads/develop") == newer
    assert mirror("rev-list", "--max-parents=0", "main") == first
    assert _git("--git-dir", str(isolated_git), "rev-parse", "refs/heads/main") == first
    assert _git("--git-dir", str(isolated_git), "rev-parse", "refs/tags/3.2.0^{commit}") == first
    assert _git("--git-dir", str(isolated_git), "cat-file", "-t", "refs/tags/3.2.0") == "tag"
    files = set(_git("--git-dir", str(isolated_git), "ls-tree", "--name-only", "3.2.0").splitlines())
    assert {"library.properties", "README.md", "src", "examples", "LICENSE"} <= files
    assert "ESPectre" not in files
    assert mirror("show", "main:.github/FUNDING.yml") == funding
    properties = _git("--git-dir", str(isolated_git), "show", "3.2.0:library.properties")
    assert "version=3.2.0" in properties.splitlines()
    readme = _git("--git-dir", str(isolated_git), "show", "3.2.0:README.md").splitlines()
    heading = next(index for index, line in enumerate(readme) if line.startswith("# "))
    assert all(not line or line.startswith("[![") for line in readme[:heading])
    assert readme[heading + 2].startswith("> This repository is generated from")
    assert "francescopace/espectre@" + "a" * 40 in _git("--git-dir", str(isolated_git), "log", "-1", "--format=%B", "main")

    assert publish("3.2.0") == first
    assert _git("--git-dir", str(isolated_git), "rev-list", "--count", "main") == "1"

    second = publish("3.2.1")
    assert _git("--git-dir", str(isolated_git), "rev-parse", "main^") == first
    assert _git("--git-dir", str(isolated_git), "rev-parse", "refs/tags/3.2.1^{commit}") == second


def test_arduino_mirror_rejects_prereleases_and_changed_releases(tmp_path: Path, isolated_git: Path) -> None:
    builder = load_script("build_arduino_package")
    publisher = load_script("publish_arduino_mirror")
    archive = builder.build_arduino_package(
        argparse.Namespace(version="3.2.0", output_dir=str(tmp_path / "dist"), source_date_epoch=1_800_000_000)
    )

    def publish(version: str, path: Path = archive) -> str:
        return publisher.publish(argparse.Namespace(
            archive=str(path), version=version, snapshot=False, remote=str(isolated_git),
            source_repository="francescopace/espectre", source_sha="b" * 40,
        ))

    with pytest.raises(ValueError, match="Only stable versions"):
        publish("3.2.0-rc1")
    with pytest.raises(ValueError, match="holds version 3.2.0"):
        publish("3.2.1")
    publish("3.2.0")

    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(changed, "w") as target:
        for item in source.infolist():
            data = source.read(item)
            if item.filename == "ESPectre/README.md":
                data += b"\nChanged.\n"
            target.writestr(item, data)
    with pytest.raises(ValueError, match="different contents"):
        publish("3.2.0", changed)

    escaping = tmp_path / "escaping.zip"
    with zipfile.ZipFile(escaping, "w") as target:
        target.writestr("ESPectre/../outside.txt", "x")
    with pytest.raises(ValueError, match="Unexpected path"):
        publish("3.2.0", escaping)
