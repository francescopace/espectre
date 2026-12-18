# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Micro-ESPectre startup, live sensing, recalibration, and recovery contracts."""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest

from config import EXPECTED_CSI_LEN
from detector_interface import MotionState

ROOT = Path(__file__).resolve().parents[3] / "src/python/micro_espectre"


class StopBoot(Exception):
    """Raised by fakes to end main() once the path under test is decided."""


@pytest.fixture
def runtime(monkeypatch):
    package = ModuleType("src")
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "src", package)
    for name in ("config", "device_utils", "detector_interface", "runtime_motion_policy",
                 "console_output", "threshold"):
        module = importlib.import_module(name)
        monkeypatch.setitem(sys.modules, "src." + name, module)
        setattr(package, name, module)
    monkeypatch.setitem(sys.modules, "src.temporal_csi_sampler",
                        importlib.import_module("temporal_csi_sampler"))
    monkeypatch.setitem(sys.modules, "src.wifi_bootstrap", SimpleNamespace(
        cleanup_wifi=Mock(), connect_wifi=Mock(), print_wifi_status=Mock(), recover_wifi=Mock(),
    ))
    spec = importlib.util.spec_from_file_location("runtime_main_under_test", ROOT / "runtime_main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "time", SimpleNamespace(
        ticks_ms=lambda: 0, ticks_us=lambda: 0, ticks_diff=lambda a, b: a - b,
        sleep=lambda _: None, sleep_us=lambda _: None,
    ))
    monkeypatch.setattr(module, "gc", SimpleNamespace(
        collect=lambda: None, mem_free=lambda: 1, mem_alloc=lambda: 1,
    ))
    monkeypatch.setattr(module, "print_log", Mock())
    return module


@pytest.mark.parametrize("machine, expected", [
    ("ESP32S3 module with ESP32-S3", "S3"),
    ("ESP32C6 module", "C6"),
    ("ESP32C3 module", "C3"),
    ("ESP32C5 module", "C5"),
    ("ESP32S2 module", "S2"),
    ("Generic ESP32 module", "ESP32"),
    ("RP2040", "RP2040"),
])
def test_chip_type_prefers_the_specific_variant(runtime, monkeypatch, machine, expected):
    monkeypatch.setattr(runtime.os, "uname", lambda: SimpleNamespace(machine=machine))

    assert runtime.get_chip_type() == expected


def test_capture_context_follows_the_active_channel(runtime):
    runtime.g_state.chip_type = "S3"
    wlan = SimpleNamespace(config=lambda key: 6)

    runtime.refresh_csi_capture_context(wlan)

    assert runtime.g_state.current_channel == 6
    assert runtime.g_state.csi_capture_profile == runtime.select_csi_capture_profile("S3", 6)


def test_capture_context_survives_an_unreadable_channel(runtime):
    runtime.g_state.chip_type = "S3"

    def unreadable(_key):
        raise OSError("not associated")

    runtime.refresh_csi_capture_context(SimpleNamespace(config=unreadable))

    assert runtime.g_state.current_channel == 0


def test_capture_context_reports_a_profile_change(runtime, monkeypatch):
    runtime.g_state.chip_type = "S3"
    monkeypatch.setattr(runtime, "select_csi_capture_profile", lambda chip, channel: "lltf20")
    runtime.g_state.csi_capture_profile = "ht20"
    wlan = SimpleNamespace(config=lambda key: 1)

    assert runtime.refresh_csi_capture_context(wlan) is True
    assert runtime.refresh_csi_capture_context(wlan) is False


def test_recalibration_reuses_the_threshold_only_for_the_calibrated_setup(runtime):
    detector = SimpleNamespace(get_threshold=lambda: 0.42)
    runtime.g_state.current_channel = 6
    runtime.g_state.csi_capture_profile = "ht20"

    runtime.g_state.calibrated_setup = None
    assert runtime.recalibration_reference_threshold(detector) is None
    runtime.g_state.calibrated_setup = (11, "ht20")
    assert runtime.recalibration_reference_threshold(detector) is None
    runtime.g_state.calibrated_setup = (6, "lltf20")
    assert runtime.recalibration_reference_threshold(detector) is None
    runtime.g_state.calibrated_setup = (6, "ht20")
    assert runtime.recalibration_reference_threshold(detector) == 0.42


def test_heap_snapshot_reports_idf_regions_when_available(runtime, monkeypatch, capsys):
    esp32 = SimpleNamespace(
        HEAP_DATA=1,
        idf_heap_info=lambda kind: [(0, 100, 60, 10), (1, 50, 40, 5)],
    )
    monkeypatch.setitem(sys.modules, "esp32", esp32)

    runtime.print_heap("boot")

    line = capsys.readouterr().out
    assert "[MEM] boot:" in line
    assert "idf_free=150 idf_largest=60 idf_min=15" in line


def test_heap_snapshot_works_without_the_idf_module(runtime, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "esp32", None)

    runtime.collect_and_print_heap("boot")

    assert "idf_free" not in capsys.readouterr().out


@pytest.mark.parametrize("enabled, start_results, expected_starts", [
    (False, [], 0),
    (True, [True], 1),
    (True, [False, True], 2),
])
def test_traffic_generator_restart_retries_once(runtime, monkeypatch, enabled, start_results, expected_starts):
    monkeypatch.setattr(runtime.config, "TRAFFIC_GENERATOR_ENABLED", enabled, raising=False)
    traffic_gen = Mock()
    traffic_gen.start.side_effect = start_results

    runtime.restart_traffic_generator(traffic_gen)

    assert traffic_gen.start.call_count == expected_starts
    if expected_starts == 2:
        runtime.print_log.assert_any_call("WARN", "Failed to restart traffic generator, retrying...")


def test_traffic_generator_restart_ignores_a_missing_generator(runtime):
    runtime.restart_traffic_generator(None)


def test_unknown_detector_algorithm_is_rejected(runtime, monkeypatch):
    def unknown(_name):
        raise ValueError("unknown")

    monkeypatch.setattr(runtime, "load_detector_class", unknown)

    with pytest.raises(ValueError, match="Unsupported Micro detector: nope"):
        runtime.create_detector("nope", 100)


@pytest.mark.parametrize("backend", [None, "python"])
def test_detector_must_use_the_shared_core_backend(runtime, monkeypatch, backend):
    class Detector:
        def __init__(self, **_kwargs):
            pass

        def get_backend(self):
            return backend

    monkeypatch.setattr(runtime, "load_detector_class", lambda _name: Detector)

    with pytest.raises(RuntimeError, match="espectre_core detector backend"):
        runtime.create_detector("lightweight", 100)


def test_core_backed_detector_is_configured_from_the_runtime_config(runtime, monkeypatch):
    captured = {}

    class Detector:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_backend(self):
            return "espectre_core"

    monkeypatch.setattr(runtime, "load_detector_class", lambda _name: Detector)

    detector = runtime.create_detector("lightweight", 128)

    assert isinstance(detector, Detector)
    assert captured["window_size"] == 128
    assert captured["enable_lowpass"] == runtime.config.ENABLE_LOWPASS_FILTER
    assert captured["hampel_window"] == runtime.config.HAMPEL_WINDOW


@pytest.fixture
def boot(runtime, monkeypatch):
    """Drive main() with a stubbed network, traffic generator, and CSI source."""
    runtime.g_state.__init__()
    monkeypatch.setattr(runtime, "get_chip_type", lambda: "S3")
    wlan = SimpleNamespace(config=lambda key: 6, isconnected=lambda: True)
    traffic_gen = Mock()
    traffic_gen.start.return_value = True
    traffic_gen.get_mode.return_value = "ping"
    traffic_gen_module = SimpleNamespace(TrafficGenerator=lambda *_a, **_k: traffic_gen)
    monkeypatch.setitem(sys.modules, "src.traffic_generator", traffic_gen_module)
    machine = SimpleNamespace(reset=Mock(side_effect=StopBoot))
    monkeypatch.setitem(sys.modules, "machine", machine)
    monkeypatch.setattr(runtime.config, "TRAFFIC_GENERATOR_ENABLED", True, raising=False)
    return SimpleNamespace(runtime=runtime, traffic_gen=traffic_gen, machine=machine, wlan=wlan)


def test_boot_reboots_when_the_traffic_generator_cannot_start(boot):
    boot.traffic_gen.start.return_value = False

    with pytest.raises(StopBoot):
        boot.runtime.main(boot.wlan)

    boot.machine.reset.assert_called_once()
    assert boot.runtime.g_state.chip_type == "S3"


def test_boot_exits_when_no_csi_arrives_after_every_retry(boot, monkeypatch):
    monkeypatch.setattr(boot.runtime, "csi_read_frame", lambda *_args: None)

    with pytest.raises(SystemExit) as exit_info:
        boot.runtime.main(boot.wlan)

    assert exit_info.value.code == 1
    # One initial start plus one restart for each of the two failed probes.
    assert boot.traffic_gen.start.call_count == 3
    assert boot.traffic_gen.stop.call_count == 2


def test_boot_marks_c6_phy_metadata_as_missing(boot, monkeypatch):
    monkeypatch.setattr(boot.runtime, "get_chip_type", lambda: "C6")
    boot.traffic_gen.start.return_value = False

    with pytest.raises(StopBoot):
        boot.runtime.main(boot.wlan)

    assert boot.runtime.g_state.csi_phy_metadata_missing is True


def test_external_traffic_must_provide_advancing_timestamps(boot, monkeypatch):
    monkeypatch.setattr(boot.runtime.config, "TRAFFIC_GENERATOR_ENABLED", False, raising=False)
    monkeypatch.setattr(boot.runtime, "csi_read_frame", lambda *_args: [0, 6, 0, 0, 5000, b""])

    with pytest.raises(RuntimeError, match="advancing timestamps"):
        boot.runtime.main(boot.wlan)


def test_boot_stops_when_the_socket_cannot_reopen_after_detector_allocation(boot, monkeypatch):
    runtime = boot.runtime
    monkeypatch.setattr(runtime, "csi_read_frame", lambda *_args: [0, 6, 0, 0, 1, b""])
    detector = Mock()
    monkeypatch.setattr(runtime, "create_detector", lambda *_args: detector)
    boot.traffic_gen.start.side_effect = [True, False]
    cleanup = Mock()
    monkeypatch.setattr(runtime, "cleanup_wifi", cleanup)

    with pytest.raises(RuntimeError, match="restart failed after detector initialization"):
        runtime.main(boot.wlan)

    cleanup.assert_called_once_with(boot.wlan)
    detector.set_minimum_valid_samples.assert_called_once()


@pytest.mark.parametrize("running", [True, False])
def test_boot_stops_when_startup_calibration_fails(boot, monkeypatch, running):
    runtime = boot.runtime
    monkeypatch.setattr(runtime, "csi_read_frame", lambda *_args: [0, 6, 0, 0, 1, b""])
    monkeypatch.setattr(runtime, "create_detector", lambda *_args: Mock())
    monkeypatch.setattr(runtime, "run_startup_calibration", lambda *_args, **_kwargs: False)
    boot.traffic_gen.is_running.return_value = running
    cleanup = Mock()
    monkeypatch.setattr(runtime, "cleanup_wifi", cleanup)

    with pytest.raises(RuntimeError, match="Startup calibration failed"):
        runtime.main(boot.wlan)

    cleanup.assert_called_once_with(boot.wlan)
    assert boot.traffic_gen.stop.call_count == (2 if running else 1)


def _frame(timestamp_us, channel=6, payload=bytes(range(EXPECTED_CSI_LEN))):
    return (0, channel, 0, 0, timestamp_us, payload, 0, 1, 0, 0)


@pytest.fixture
def sensing(boot, monkeypatch):
    """Run finite CSI traces through the live loop, including its normal cleanup."""
    runtime = boot.runtime
    boot.traffic_gen.is_running.return_value = True
    boot.traffic_gen.get_packet_count.return_value = 0
    boot.detector = Mock()
    boot.detector.get_threshold.return_value = 0.42
    boot.direct = Mock()
    boot.direct.take_recalibration_request.return_value = False
    runtime.recover_wifi.return_value = True
    monkeypatch.setattr(runtime.config, "CSI_TARGET_PPS", 100)
    monkeypatch.setattr(runtime, "create_detector", lambda *_args: boot.detector)
    boot.real_calibration = runtime._calibrate_threshold
    boot.calibrate = Mock(return_value=True)
    monkeypatch.setattr(runtime, "_calibrate_threshold", boot.calibrate)
    runtime.g_state.calibrated_setup = (6, "ht20")
    monkeypatch.setitem(sys.modules, "src.branding", SimpleNamespace(ASCII_BANNER=""))
    monkeypatch.setitem(sys.modules, "src.runtime_diagnostics", importlib.import_module("runtime_diagnostics"))
    monkeypatch.setitem(sys.modules, "src.direct_api", SimpleNamespace(DirectApi=lambda *_args: boot.direct))

    boot.now_ms = 0
    runtime.time.ticks_ms = lambda: boot.now_ms if boot.direct.start.called else 0

    def run(*frames, idle_ms=0):
        # Feed the flow probe independently of how many frames startup needs.
        trace = Mock(side_effect=[*frames, KeyboardInterrupt])

        def read_frame(*_):
            return trace() if boot.direct.start.called else _frame(1)

        def idle(_):
            boot.now_ms += idle_ms

        runtime.time.sleep_us = idle
        monkeypatch.setattr(runtime, "csi_read_frame", read_frame)
        runtime.main(boot.wlan)

    boot.run = run
    return boot


def test_sensing_only_publishes_ready_evaluations(sensing, monkeypatch):
    config = sensing.runtime.config
    monkeypatch.setattr(config, "EVALUATION_INTERVAL_MS", 10)
    monkeypatch.setattr(config, "MOTION_ON_HITS", 1)
    sensing.detector.update_state.side_effect = [
        {"state": MotionState.IDLE, "motion_metric": 0.0, "threshold": 0.42},
        {"state": MotionState.MOTION, "motion_metric": 0.8, "threshold": 0.42},
    ]
    sensing.detector.is_ready.side_effect = [False, True]

    sensing.run(_frame(10_000), _frame(20_000), _frame(30_000), _frame(40_000))

    # Each new slot emits the preceding candidate with its own RX timestamp.
    packets = sensing.detector.process_packet.call_args_list
    assert [packet.kwargs["timestamp_us"] for packet in packets] == [10_000, 20_000, 30_000]
    assert sensing.detector.update_state.call_count == 2
    sensing.direct.publish_motion.assert_called_once_with(0.8, MotionState.MOTION, 0.42, sensing.now_ms)
    sensing.detector.close.assert_called_once()
    sensing.runtime.cleanup_wifi.assert_called_once_with(sensing.wlan)


def test_channel_change_discards_the_pending_sample_and_resets_the_detector(sensing):
    sensing.run(_frame(10_000), _frame(20_000), _frame(30_000, 11), _frame(40_000, 11))

    sensing.detector.reset.assert_called_once()
    assert sensing.runtime.g_state.current_channel == 11
    packets = sensing.detector.process_packet.call_args_list
    assert [packet.kwargs["timestamp_us"] for packet in packets] == [10_000, 30_000]


def test_rejected_frames_do_not_extend_detector_freshness(sensing, monkeypatch):
    runtime = sensing.runtime
    monkeypatch.setattr(runtime, "DIAGNOSTIC_INTERVAL_MS", 1000)
    monkeypatch.setattr(runtime.config, "SEGMENTATION_WINDOW_SIZE_MS", 1000)

    # One admitted sample, then a duplicate and a malformed frame half a window later.
    sensing.run(
        _frame(10_000), _frame(20_000), None,
        _frame(20_000), _frame(30_000, payload=b""), None, None,
        idle_ms=500,
    )

    sensing.detector.process_packet.assert_called_once()
    assert runtime.g_state.last_detector_input_ms is None
    sensing.direct.refresh_diagnostics.assert_called_once()
    timestamp, diagnostics = sensing.direct.refresh_diagnostics.call_args.args
    assert timestamp == 1000
    assert diagnostics["csi_filtered_pps"] == 2
    assert diagnostics["csi_admitted_pps"] == 1
    assert diagnostics["csi_occupancy"] == 0


def _cycle(state):
    return state.calibration_id, state.calibration_reason, state.calibration_result


@pytest.mark.parametrize("outcome, result", [
    (True, "success"), (False, "failure"), (KeyboardInterrupt, "cancelled"),
])
def test_manual_recalibration_reports_progress_and_reuses_the_live_threshold(sensing, outcome, result):
    runtime = sensing.runtime
    assert _cycle(runtime.g_state) == (0, "none", "none")
    sensing.now_ms = runtime.HEARTBEAT_INTERVAL_MS
    sensing.direct.take_recalibration_request.side_effect = [True]
    sensing.calibrate.side_effect = [True, outcome]
    calibration_states = []
    sensing.direct.start.side_effect = lambda: calibration_states.append(_cycle(runtime.g_state))
    sensing.direct.refresh_status.side_effect = lambda _: calibration_states.append(
        (runtime.g_state.calibration_mode, *_cycle(runtime.g_state))
    )

    sensing.run()

    sensing.calibrate.assert_called_with(
        sensing.wlan, sensing.detector, sensing.traffic_gen, reference_threshold=0.42,
    )
    assert calibration_states == [
        (1, "boot", "success"),
        (True, 2, "manual", "running"),
        (False, 2, "manual", result),
    ]
    if outcome is not KeyboardInterrupt:
        sensing.detector.reset.assert_called_once()
    sensing.direct.refresh_config.assert_called_once()
    sensing.direct.complete_recalibration.assert_called_once()


def test_calibration_counter_skips_zero_and_clears_running_on_error(sensing):
    runtime = sensing.runtime
    runtime.g_state.calibration_id = 0xFFFFFFFE
    sensing.calibrate.side_effect = [True, OSError("CSI failure")]
    assert runtime.run_startup_calibration(sensing.wlan, sensing.detector, sensing.traffic_gen)
    assert _cycle(runtime.g_state) == (0xFFFFFFFF, "boot", "success")
    with pytest.raises(OSError, match="CSI failure"):
        runtime.run_startup_calibration(sensing.wlan, sensing.detector, sensing.traffic_gen, reason="automatic")
    assert _cycle(runtime.g_state) == (1, "automatic", "failure")
    assert runtime.g_state.calibration_mode is False


def test_persistent_stall_rearms_then_reconnects_before_restarting_direct(sensing):
    runtime = sensing.runtime
    timeout = runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS
    sensing.now_ms = timeout

    lifecycle = Mock()
    lifecycle.attach_mock(sensing.direct.start, "start")
    lifecycle.attach_mock(sensing.direct.stop, "stop")
    lifecycle.attach_mock(runtime.recover_wifi, "recover")
    lifecycle.attach_mock(sensing.calibrate, "calibrate")

    sensing.run(None, None, idle_ms=timeout)

    assert _cycle(runtime.g_state) == (2, "automatic", "success")
    lifecycle.assert_has_calls([
        call.start(),
        call.recover(sensing.wlan, force_reconnect=False),
        call.stop(),
        call.recover(sensing.wlan, force_reconnect=True),
        call.calibrate(sensing.wlan, sensing.detector, sensing.traffic_gen, reference_threshold=0.42),
        call.start(),
        call.stop(),
    ])


def test_outage_keeps_services_stopped_until_wifi_and_calibration_recover(sensing):
    runtime = sensing.runtime
    sensing.now_ms = runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS
    sensing.wlan.isconnected = lambda: False
    runtime.recover_wifi.side_effect = [False, False, True]
    lifecycle = Mock()
    lifecycle.attach_mock(sensing.traffic_gen.stop, "stop_traffic")
    lifecycle.attach_mock(sensing.traffic_gen.start, "start_traffic")
    lifecycle.attach_mock(sensing.direct.stop, "stop_direct")
    lifecycle.attach_mock(sensing.direct.start, "start_direct")
    lifecycle.attach_mock(runtime.recover_wifi, "recover")
    lifecycle.attach_mock(sensing.calibrate, "calibrate")
    runtime.time.sleep = lifecycle.sleep

    sensing.run(None, _frame(10_000), _frame(20_000))

    lifecycle.assert_has_calls([
        call.start_direct(),
        call.stop_traffic(),
        call.stop_direct(),
        call.recover(sensing.wlan, force_reconnect=False),
        call.sleep(5),
        call.recover(sensing.wlan, force_reconnect=False),
        call.sleep(5),
        call.recover(sensing.wlan, force_reconnect=False),
        call.start_traffic(100),
        call.calibrate(sensing.wlan, sensing.detector, sensing.traffic_gen, reference_threshold=0.42),
        call.start_direct(),
    ])
    sensing.detector.process_packet.assert_called_once()
    sensing.machine.reset.assert_not_called()


def test_wifi_retry_is_interruptible_and_releases_resources(sensing):
    runtime = sensing.runtime
    sensing.now_ms = runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS
    sensing.wlan.isconnected = lambda: False
    runtime.recover_wifi.side_effect = [False, KeyboardInterrupt]

    sensing.run(None)

    sensing.direct.start.assert_called_once()
    sensing.detector.close.assert_called_once()
    runtime.cleanup_wifi.assert_called_once_with(sensing.wlan)


@pytest.mark.parametrize("managed", [True, False])
def test_wifi_loss_during_boot_probe_retries_before_calibration(sensing, monkeypatch, managed):
    runtime = sensing.runtime
    monkeypatch.setattr(runtime.config, "TRAFFIC_GENERATOR_ENABLED", managed)
    # MicroPython's zip accepts positional arguments only.
    monkeypatch.setattr(runtime, "zip", lambda *streams: zip(*streams, strict=False), raising=False)
    sensing.wlan.isconnected = lambda: runtime.recover_wifi.called
    timestamps = iter(range(10_000, 180_000, 10_000))

    def read_frame(*_):
        if sensing.direct.start.called:
            raise KeyboardInterrupt
        if sensing.wlan.isconnected():
            return _frame(next(timestamps))
        return None

    monkeypatch.setattr(runtime, "csi_read_frame", read_frame)
    runtime.main(sensing.wlan)

    runtime.recover_wifi.assert_called_once()
    assert _cycle(runtime.g_state) == (1, "boot", "success")
    sensing.direct.start.assert_called_once()
    sensing.machine.reset.assert_not_called()
    if not managed:
        sensing.traffic_gen.start.assert_not_called()


@pytest.mark.parametrize("socket_starts, expected_recoveries", [
    pytest.param([False, True, True], [1], id="probe"),
    pytest.param([True, False, True], [1], id="detector"),
    pytest.param([True, True, False, True], [0, 2], id="reconnect"),
])
def test_wifi_loss_while_opening_traffic_socket_retries_offline(
    sensing, socket_starts, expected_recoveries,
):
    runtime = sensing.runtime
    sensing.wlan.isconnected = lambda: False
    sensing.traffic_gen.start.side_effect = socket_starts
    if len(expected_recoveries) > 1:
        sensing.now_ms = runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS
    starts = []
    sensing.direct.start.side_effect = lambda: starts.append(runtime.recover_wifi.call_count)

    sensing.run(None)

    assert starts == expected_recoveries
    sensing.machine.reset.assert_not_called()


@pytest.mark.parametrize("outage_cycle, channel", [(1, 6), (2, 6), (2, 11)])
def test_csi_outage_during_calibration_retries_before_direct(
    sensing, monkeypatch, outage_cycle, channel,
):
    runtime = sensing.runtime
    state = runtime.g_state
    monkeypatch.setattr(runtime.config, "CALIBRATION_DURATION_MS", 100)
    monkeypatch.setattr(runtime.config, "EVALUATION_INTERVAL_MS", 50)
    sensing.detector.STARTUP_THRESHOLD_FACTOR = 1.0
    sensing.detector.CALIBRATION_MOTION_CEILING = 0.99
    sensing.detector.NOISY_LINK_THRESHOLD = 0.89
    sensing.detector.STARTUP_GATE = False
    sensing.detector.get_motion_metric.return_value = 0.1
    sensing.calibrate.side_effect = sensing.real_calibration
    runtime.time.ticks_ms = lambda: sensing.now_ms
    # A second stall can occur even while the station reports an association.
    sensing.wlan.isconnected = lambda: runtime.recover_wifi.called or not sensing.direct.start.called
    sensing.wlan.config = lambda _: channel if runtime.recover_wifi.call_count == outage_cycle else 6
    starts = []

    def start_direct():
        starts.append((_cycle(state), state.last_detector_input_ms))
        sensing.now_ms += runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS

    def sleep(seconds):
        if seconds == 5:
            assert sensing.traffic_gen.method_calls[-1] == call.stop()
            assert sensing.direct.start.call_count == sensing.direct.stop.call_count
            assert state.calibration_result == "failure"

    def read_frame(*_):
        if state.calibration_mode:
            assert state.calibration_id <= outage_cycle + 1
            if state.calibration_id == outage_cycle:
                sensing.now_ms += 15_000
                return None
            sensing.now_ms += 10
            return _frame(sensing.now_ms * 1000, state.current_channel)
        if not starts:
            return _frame(1)
        if state.calibration_id < outage_cycle:
            return None
        raise KeyboardInterrupt

    sensing.direct.start.side_effect = start_direct
    runtime.time.sleep = Mock(side_effect=sleep)
    monkeypatch.setattr(runtime, "csi_read_frame", read_frame)
    runtime.main(sensing.wlan)

    if outage_cycle == 1:
        assert starts == [((2, "boot", "success"), None)]
    else:
        assert starts == [((1, "boot", "success"), None), ((3, "automatic", "success"), None)]
    assert runtime.recover_wifi.call_count == outage_cycle
    runtime.time.sleep.assert_any_call(5)
    assert state.calibrated_setup == (channel, "ht20")
    reference = 0.42 if outage_cycle == 2 and channel == 6 else None
    assert sensing.calibrate.call_args.kwargs["reference_threshold"] == reference
    assert sensing.detector.set_adaptive_threshold.call_count == outage_cycle
    sensing.detector.on_startup_calibration_abandoned.assert_called_once()
    sensing.direct.publish_motion.assert_not_called()
    sensing.machine.reset.assert_not_called()


@pytest.mark.parametrize("outage_cycle, wifi_drops", [(1, True), (2, True), (1, False)])
def test_short_gap_late_in_calibration_retries_only_after_wifi_loss(
    sensing, monkeypatch, outage_cycle, wifi_drops,
):
    runtime = sensing.runtime
    state = runtime.g_state
    sensing.detector.STARTUP_THRESHOLD_FACTOR = 1.0
    sensing.detector.CALIBRATION_MOTION_CEILING = 0.99
    sensing.detector.NOISY_LINK_THRESHOLD = 0.89
    sensing.detector.STARTUP_GATE = False
    sensing.detector.get_motion_metric.return_value = 0.1
    sensing.calibrate.side_effect = sensing.real_calibration
    runtime.time.ticks_ms = lambda: sensing.now_ms
    starts = []
    attempt_start = {}

    def in_gap():
        return (
            outage_cycle in attempt_start
            and 9000 <= sensing.now_ms - attempt_start[outage_cycle] < 12_000
        )

    def connected():
        if starts and not runtime.recover_wifi.called:
            return False  # Trigger the automatic calibration after a successful boot.
        return not (wifi_drops and in_gap())

    def start_direct():
        starts.append((_cycle(state), sensing.now_ms - attempt_start[state.calibration_id]))
        sensing.now_ms += runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS

    def sleep(seconds):
        if seconds == 5:
            assert in_gap()
            assert sensing.direct.start.call_count == sensing.direct.stop.call_count
            assert sensing.traffic_gen.method_calls[-1] == call.stop()
            sensing.now_ms += 5000  # Reassociated before the retry.

    def read_frame(*_):
        if state.calibration_mode:
            assert state.calibration_id <= outage_cycle + 1
            attempt_start.setdefault(state.calibration_id, sensing.now_ms)
            sensing.now_ms += 10
            return None if in_gap() else _frame(sensing.now_ms * 1000)
        if not starts:
            return _frame(1)
        if state.calibration_id < outage_cycle:
            return None
        raise KeyboardInterrupt

    sensing.wlan.isconnected = connected
    sensing.direct.start.side_effect = start_direct
    runtime.time.sleep = sleep
    monkeypatch.setattr(runtime, "csi_read_frame", read_frame)
    if not wifi_drops:
        with pytest.raises(RuntimeError, match="Startup calibration failed"):
            runtime.main(sensing.wlan)
        assert state.calibration_timeout == "coverage"
        deadline = 2 * runtime.config.CALIBRATION_DURATION_MS + runtime.config.SEGMENTATION_WINDOW_SIZE_MS
        assert sensing.now_ms - attempt_start[1] == deadline
        runtime.recover_wifi.assert_not_called()
        sensing.detector.set_adaptive_threshold.assert_not_called()
        assert not starts
        return

    runtime.main(sensing.wlan)
    assert len(starts) == outage_cycle
    reason = "boot" if outage_cycle == 1 else "automatic"
    assert starts[-1][0] == (outage_cycle + 1, reason, "success")
    assert starts[-1][1] >= runtime.config.CALIBRATION_DURATION_MS
    runtime.recover_wifi.assert_called_with(sensing.wlan, force_reconnect=False)
    sensing.detector.on_startup_calibration_abandoned.assert_called_once()
    assert sensing.detector.set_adaptive_threshold.call_count == outage_cycle


def test_failed_recalibration_after_channel_change_keeps_direct_offline(sensing):
    runtime = sensing.runtime
    sensing.now_ms = runtime.config.CSI_LINK_RECOVERY_TIMEOUT_MS
    sensing.wlan.isconnected = lambda: False
    sensing.wlan.config = Mock(side_effect=[6, 11])
    sensing.calibrate.side_effect = [True, False]

    with pytest.raises(RuntimeError, match="recovery calibration failed"):
        sensing.run(None)

    assert _cycle(runtime.g_state) == (2, "automatic", "failure")
    sensing.calibrate.assert_called_with(
        sensing.wlan, sensing.detector, sensing.traffic_gen, reference_threshold=None,
    )
    sensing.direct.start.assert_called_once()
    sensing.detector.close.assert_called_once()
    runtime.cleanup_wifi.assert_called_once_with(sensing.wlan)
