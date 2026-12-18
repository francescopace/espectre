# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Enforce ESPectre's FreeRTOS task priorities and startup checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tools.lib.repo_paths import repo_root


REPO_ROOT = repo_root()
CPP_ROOT = REPO_ROOT / "src" / "cpp"
SHARED_KCONFIG = CPP_ROOT / "runtime" / "esp_idf" / "espectre_config" / "Kconfig.projbuild"
NATIVE_KCONFIG = CPP_ROOT / "frontend" / "native" / "espectre" / "Kconfig.projbuild"
NATIVE_APP = CPP_ROOT / "frontend" / "native" / "app" / "main" / "app_main.cpp"
SCHEDULING_HEADER = CPP_ROOT / "runtime" / "esp_idf" / "task_scheduling_config.h"
MICRO_ROOT = REPO_ROOT / "src" / "python" / "micro_espectre"
MICRO_KCONFIG = (
    MICRO_ROOT / "firmware" / "components" / "espectre_core" / "Kconfig.projbuild"
)


def _config_block(path: Path, symbol: str) -> str:
    content = path.read_text(encoding="utf-8")
    match = re.search(
        rf"(?ms)^\s*config {re.escape(symbol)}\s*$\n"
        rf"(?P<body>.*?)(?=^\s*(?:config|choice|menu|endchoice|endmenu)\b|\Z)",
        content,
    )
    assert match is not None, f"missing Kconfig symbol {symbol} in {path}"
    return match.group("body")


def test_shared_task_priorities_have_safe_advanced_defaults() -> None:
    content = SHARED_KCONFIG.read_text(encoding="utf-8")
    assert 'menu "Advanced task scheduling"' in content
    expected = {
        "ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY": 1,
        "ESPECTRE_DIRECT_WORKER_TASK_PRIORITY": 2,
        "ESPECTRE_RAW_WORKER_TASK_PRIORITY": 3,
        "ESPECTRE_TRAFFIC_TASK_PRIORITY": 1,
    }
    header = SCHEDULING_HEADER.read_text(encoding="utf-8")
    for symbol, default in expected.items():
        block = _config_block(SHARED_KCONFIG, symbol)
        assert re.search(r"(?m)^\s*range 1 10\s*$", block)
        assert re.search(rf"(?m)^\s*default {default}\s*$", block)
        assert f"#define CONFIG_{symbol} {default}" in header


def test_native_loop_priority_is_frontend_owned() -> None:
    block = _config_block(NATIVE_KCONFIG, "ESPECTRE_NATIVE_LOOP_TASK_PRIORITY")
    assert re.search(r"(?m)^\s*range 1 10\s*$", block)
    assert re.search(r"(?m)^\s*default 5\s*$", block)
    assert "#define CONFIG_ESPECTRE_NATIVE_LOOP_TASK_PRIORITY 5" in NATIVE_APP.read_text(
        encoding="utf-8"
    )
    assert "NATIVE_LOOP" not in SCHEDULING_HEADER.read_text(encoding="utf-8")
    assert "ESPECTRE_NATIVE_LOOP_TASK_PRIORITY" not in SHARED_KCONFIG.read_text(
        encoding="utf-8"
    )


def test_httpd_priority_uses_shared_default_for_all_targets() -> None:
    block = _config_block(SHARED_KCONFIG, "ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY")
    defaults = re.findall(r"(?m)^\s*default[ \t]+([^\n]+)$", block)
    assert [value.strip() for value in defaults] == ["1"]
    for frontend in ("native", "matter"):
        app_dir = CPP_ROOT / "frontend" / frontend / "app"
        for defaults in app_dir.glob("sdkconfig.defaults.*"):
            assert "CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY=" not in defaults.read_text(
                encoding="utf-8"
            )

    esphome_example = (
        CPP_ROOT / "frontend" / "esphome" / "examples" / "espectre-esp32.yaml"
    ).read_text(encoding="utf-8")
    assert "CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY" not in esphome_example


def test_matter_main_task_stack_covers_app_main_on_every_target() -> None:
    # The 3584-byte IDF default overflowed during app_main on ESP32-S3.
    app_dir = CPP_ROOT / "frontend" / "matter" / "app"
    defaults = (app_dir / "sdkconfig.defaults").read_text(encoding="utf-8")
    match = re.search(r"(?m)^CONFIG_ESP_MAIN_TASK_STACK_SIZE=(\d+)$", defaults)
    assert match is not None
    assert int(match.group(1)) >= 4608
    for target_defaults in app_dir.glob("sdkconfig.defaults.*"):
        assert "CONFIG_ESP_MAIN_TASK_STACK_SIZE=" not in target_defaults.read_text(
            encoding="utf-8"
        )


def test_micro_native_tasks_use_the_shared_build_policy_names() -> None:
    expected = {
        "ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY": 1,
        "ESPECTRE_TRAFFIC_TASK_PRIORITY": 1,
    }
    defaults = (
        MICRO_ROOT / "firmware" / "boards" / "sdkconfig.micro_espectre"
    ).read_text(encoding="utf-8")
    for symbol, default in expected.items():
        block = _config_block(MICRO_KCONFIG, symbol)
        assert re.search(r"(?m)^\s*range 1 10\s*$", block)
        assert re.search(rf"(?m)^\s*default {default}\s*$", block)
        assert f"CONFIG_{symbol}={default}" in defaults

    direct = (
        MICRO_ROOT / "firmware" / "native_components" / "native_direct.c"
    ).read_text(encoding="utf-8")
    traffic_bridge = (
        MICRO_ROOT / "firmware" / "native_components" / "native_traffic.cpp"
    ).read_text(encoding="utf-8")
    traffic_manager = (
        CPP_ROOT / "runtime" / "esp_idf" / "traffic_generator_service.cpp"
    ).read_text(encoding="utf-8")
    assert "CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY" in direct
    assert "TrafficGeneratorService" in traffic_bridge
    assert "task_scheduling::kTrafficPriority" in traffic_manager
    assert "NATIVE_TRAFFIC_TASK_PRIORITY" not in traffic_bridge


def test_task_creation_uses_policy_constants_without_chip_conditionals() -> None:
    direct = (
        CPP_ROOT / "runtime" / "esp_idf" / "direct_http_service_esp_idf.cpp"
    ).read_text(encoding="utf-8")
    traffic = (
        CPP_ROOT / "runtime" / "esp_idf" / "traffic_generator_service.cpp"
    ).read_text(encoding="utf-8")
    native = NATIVE_APP.read_text(encoding="utf-8")

    assert "task_scheduling::kDirectHttpdPriority" in direct
    assert "task_scheduling::kDirectWorkerPriority" in direct
    assert "task_scheduling::kRawWorkerPriority" in direct
    assert "CONFIG_IDF_TARGET_ESP32" not in direct
    assert "task_scheduling::kTrafficPriority" in traffic
    assert "kNativeLoopPriority, nullptr" in native


@pytest.mark.parametrize("frontend", ["native", "matter"])
def test_firmware_startup_requires_loop_task_creation(frontend: str) -> None:
    # These entrypoints are built only by ESP-IDF. FreeRTOS can return a
    # nonzero allocation error, so only pdPASS means the loop was started.
    entrypoint = CPP_ROOT / "frontend" / frontend / "app" / "main" / "app_main.cpp"
    source = entrypoint.read_text(encoding="utf-8")
    assert re.search(
        r"if\s*\(\s*xTaskCreate\(\s*espectre_loop_task\s*,[^;]+?\)\s*!=\s*pdPASS\s*\)"
        r"\s*\{\s*ESP_LOGE\([^;]+;\s*return\s*;\s*\}\s*ESP_LOGI\(",
        source,
    )
