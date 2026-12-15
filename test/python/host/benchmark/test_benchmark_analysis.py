# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Benchmark Analysis contracts."""

from __future__ import annotations

import pytest

from tools.lib.firmware_benchmark import analysis as bench
from tools.lib.firmware_benchmark import settings as benchmark_settings


def _performance_poll(second, peak, *, detections=4):
    return {
        "host_elapsed_seconds": second,
        "timestamp_ms": int(second * 1000),
        "uptime": int(second),
        "csi_admitted_pps": 90.0,
        "csi_occupancy_percent": 90.0,
        "free_memory_kb": 42.0,
        "performance_window_ready": peak is not None,
        "runtime_load_percent": 10.0 if peak == 9_000 else 40.0,
        "loop_avg_us": 800 if peak == 9_000 else 1_400,
        "loop_max_us": peak,
        "detection_timing_supported": True,
        "detection_samples": detections,
        "detection_sum_us": detections * 200,
        "detection_avg_us": 200 if detections else 0,
        "detection_min_us": 100 if detections else 0,
        "detection_max_us": 300 if detections else 0,
    }


@pytest.mark.parametrize("micro", [False, True])
def test_motion_stream_uses_device_time_and_covers_the_scored_window(micro):
    interval = benchmark_settings.MICRO_DIRECT_DIAGNOSTICS_INTERVAL_SECONDS if micro else 1.0
    tolerance = benchmark_settings.MICRO_RUNTIME_STATUS_GAP_TOLERANCE_MS if micro else 500
    # Micro's first poll can be cached. C++ starts SSE during readiness.
    times = [i * interval for i in range(1, 14)] if micro else [i + 0.125 for i in range(60)]
    samples = [_performance_poll(t, None) for t in times]
    events = [
        {"event": "motion", "timestamp_ms": i * 250, "host_elapsed_seconds": 25 + i / 4}
        for i in range(240)
    ]

    def score(stream):
        return bench.analyze_direct_evidence(
            samples, stream, duration_seconds=60, require_motion=True, require_detection_timing=False,
            sample_interval_seconds=interval, status_gap_tolerance_ms=tolerance,
        )[1]

    assert score(events) == []
    assert any("motion events were received" in error for error in score([]))
    assert any("full scored window" in error for error in score(events[:5]))
    assert any("full scored window" in error for error in score(events[32:]))
    # Other event types cannot bridge a gap in motion publications.
    interrupted = [dict(e, event="health") if 80 <= i < 104 else e for i, e in enumerate(events)]
    assert any("motion gap" in error for error in score(interrupted))
    # A two-second gap fits the slower Micro cadence only.
    reasons = score(events[:80] + events[87:])
    if micro:
        assert reasons == []
    else:
        assert any("motion gap" in error for error in reasons)


@pytest.mark.parametrize("timestamp", [None, 500, 450])
def test_motion_events_need_increasing_timestamps(timestamp):
    samples = [_performance_poll(t, None) for t in range(60)]
    events = [{"event": "motion", "timestamp_ms": i * 250} for i in range(240)]
    events[3]["timestamp_ms"] = timestamp
    _, reasons = bench.analyze_direct_evidence(
        samples, events, duration_seconds=60, require_motion=True, require_detection_timing=False,
    )
    assert any("SSE motion" in error and "timestamp" in error for error in reasons)


@pytest.mark.parametrize("initial_peak", [145_561, None])
def test_performance_scoring_excludes_cached_and_overlapping_windows(initial_peak):
    # The first publication at t=8 spans the start. Only t=18, 28, and 38
    # have both boundaries in the capture, regardless of the initial cache.
    samples = [_performance_poll(t, initial_peak) for t in range(8)]
    samples.extend(_performance_poll(t, 100_000) for t in range(8, 18))
    samples.extend(_performance_poll(t, 9_000) for t in range(18, 28))
    samples.extend(_performance_poll(t, 120_000, detections=0) for t in range(28, 38))
    samples.extend(_performance_poll(t, 9_000) for t in range(38, 40))
    samples[0]["csi_occupancy_percent"] = 50.0
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=40, require_motion=False, require_detection_timing=True,
    )

    assert reasons == []
    assert metrics.scored_performance_windows == 3
    assert metrics.initial_loop_max_us == (initial_peak or 100_000)
    assert metrics.loop_max_us_max == 120_000
    assert metrics.loop_avg_us_mean == 1_000
    assert metrics.runtime_load_mean == 20.0
    assert metrics.detection_samples == 8
    assert metrics.detection_avg_us_mean == 200
    assert metrics.detection_min_us == 100
    assert metrics.detection_max_us == 300
    assert metrics.occupancy_mean == 89.0
    assert metrics.heap_free_settled_delta == 0


def test_performance_scoring_rejects_late_or_initial_timing_as_only_evidence():
    samples = [_performance_poll(t, 150_000 if t < 8 else 8_000) for t in range(18)]
    samples.append(_performance_poll(18.1, 200_000))
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=18, require_motion=False, require_detection_timing=True,
    )
    assert metrics.scored_performance_windows == 0
    assert metrics.initial_loop_max_us == 150_000
    assert metrics.loop_max_us_max is None
    assert metrics.detection_samples == 0
    assert "No complete performance window was observed during scoring" in reasons


def test_initial_detections_cannot_satisfy_the_scored_timing_requirement():
    samples = [_performance_poll(t, 6_000) for t in range(5)]
    samples.extend(_performance_poll(t, 7_000) for t in range(5, 15))
    samples.extend(_performance_poll(t, 8_000, detections=0) for t in range(15, 40))
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=40, require_motion=False, require_detection_timing=True,
    )
    assert metrics.detection_samples == 0
    assert metrics.detection_avg_us_mean is None
    assert metrics.loop_max_us_max == 8_000
    assert "Direct diagnostics did not report detector timing" in reasons


@pytest.mark.parametrize(
    ("counter", "label"),
    (
        ("direct_rejected_connections", "rejected connection"),
        ("direct_send_failures", "send failure"),
    ),
)
def test_direct_evidence_fails_when_transport_health_counters_increase(counter, label):
    samples = [
        {
            "host_elapsed_seconds": 0.0,
            "timestamp_ms": 1_000,
            "uptime": 1,
            "csi_admitted_pps": 84.0,
            "csi_occupancy_percent": 84.0,
            "free_memory_kb": 120.0,
            "direct_rejected_connections": 0,
            "direct_send_failures": 0,
        },
        {
            "host_elapsed_seconds": 1.0,
            "timestamp_ms": 2_000,
            "uptime": 2,
            "csi_admitted_pps": 84.0,
            "csi_occupancy_percent": 84.0,
            "free_memory_kb": 120.0,
            "direct_rejected_connections": 0,
            "direct_send_failures": 0,
        },
    ]
    samples[-1][counter] = 1

    _metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=2,
        require_motion=False,
        require_detection_timing=False,
    )

    assert f"Direct transport recorded a {label} during the scored window" in reasons


def test_direct_evidence_counts_censored_attempts_as_failures():
    attempts = [
        {"method": "status", "succeeded": True, "censored": False, "duration_ms": 12.0},
        {
            "method": "diagnostics",
            "succeeded": False,
            "censored": True,
            "duration_ms": 30_000.0,
        },
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        [{"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1}],
        [],
        duration_seconds=1,
        require_motion=False,
        require_detection_timing=False,
        attempts=attempts,
    )

    assert metrics.direct_request_attempts == 2
    assert metrics.direct_request_failures == 1
    assert metrics.direct_request_censored == 1
    assert "1/2 Direct control attempts failed (1 censored)" in reasons


@pytest.mark.parametrize("missing_boundary", [0, 2])
def test_direct_evidence_requires_both_available_transport_counter_boundaries(missing_boundary):
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1, "direct_send_failures": 0},
        {"host_elapsed_seconds": 1.0, "timestamp_ms": 2_000, "uptime": 2, "direct_send_failures": None},
        {"host_elapsed_seconds": 2.0, "timestamp_ms": 3_000, "uptime": 3, "direct_send_failures": 0},
    ]
    _metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=3, require_motion=False, require_detection_timing=False,
    )
    assert not any("counter boundary values" in reason for reason in reasons)

    samples[missing_boundary]["direct_send_failures"] = None
    _metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=3, require_motion=False, require_detection_timing=False,
    )
    assert "Direct transport did not report both send failure counter boundary values" in reasons


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("timestamp_ms", None),
        ("timestamp_ms", float("inf")),
        ("uptime", False),
        ("uptime", 1.5),
        ("csi_admitted_pps", -1),
        ("csi_admitted_pps", float("nan")),
        ("csi_occupancy_percent", 101),
        ("free_memory_kb", 0),
        ("free_memory_kb", float("inf")),
    ],
)
def test_direct_evidence_requires_valid_fields_on_each_received_poll(field, invalid):
    samples = [_performance_poll(t, 1_000 + t // 10) for t in range(40)]
    samples[25][field] = invalid
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=40, require_motion=False, require_detection_timing=True,
    )
    assert metrics.status_samples == metrics.status_expected_samples
    assert len(reasons) == 1
    assert "39/40" in reasons[0]


@pytest.mark.parametrize(
    ("field", "valid_count"),
    [("timestamp_ms", 0), ("uptime", 0), ("csi_admitted_pps", 1), ("csi_occupancy_percent", 1)],
)
def test_direct_evidence_rejects_missing_time_series_even_with_full_poll_count(field, valid_count):
    samples = [_performance_poll(t, 1_000 + t // 10) for t in range(40)]
    for sample in samples[valid_count:]:
        del sample[field]
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=40, require_motion=False, require_detection_timing=True,
    )
    assert len(reasons) == 1
    assert field in reasons[0]
    if field == "timestamp_ms":
        assert metrics.status_interval_max_ms is None


@pytest.mark.parametrize("field", ["timestamp_ms", "uptime"])
def test_direct_evidence_rejects_device_clock_regression_despite_regular_host_polls(field):
    samples = [_performance_poll(t, 1_000 + t // 10) for t in range(40)]
    samples[-1][field] = samples[-2][field] - 1
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=40, require_motion=False, require_detection_timing=True,
    )
    assert len(reasons) == 1
    assert metrics.device_reboots == int(field == "uptime")


def test_direct_evidence_uses_device_time_when_host_clock_hides_a_gap():
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1},
        {"host_elapsed_seconds": 1.0, "timestamp_ms": 31_000, "uptime": 31},
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=2,
        require_motion=False,
        require_detection_timing=False,
    )

    assert metrics.status_interval_max_ms == 30_000
    assert metrics.status_gap_count == 1
    assert "Direct diagnostics gap reached 30.00s" in reasons

def test_direct_evidence_does_not_treat_host_latency_as_a_runtime_gap():
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1},
        {"host_elapsed_seconds": 3.0, "timestamp_ms": 2_000, "uptime": 2},
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=2,
        require_motion=False,
        require_detection_timing=False,
    )

    assert metrics.status_interval_max_ms == 1_000
    assert metrics.status_gap_count == 0
    assert not any("diagnostics gap" in reason for reason in reasons)

def test_direct_evidence_rejects_a_frozen_device_timestamp():
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1},
        {"host_elapsed_seconds": 1.0, "timestamp_ms": 1_000, "uptime": 1},
    ]

    _metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=2,
        require_motion=False,
        require_detection_timing=False,
    )

    assert "Direct diagnostics timestamp did not advance in 1 sampled interval(s)" in reasons

def test_direct_evidence_accepts_micro_diagnostics_cadence():
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1},
        {"host_elapsed_seconds": 4.5, "timestamp_ms": 6_008, "uptime": 6},
        {"host_elapsed_seconds": 9.0, "timestamp_ms": 10_000, "uptime": 10},
        {"host_elapsed_seconds": 13.5, "timestamp_ms": 14_000, "uptime": 14},
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=18,
        require_motion=False,
        require_detection_timing=False,
        sample_interval_seconds=benchmark_settings.MICRO_DIRECT_DIAGNOSTICS_INTERVAL_SECONDS,
        status_gap_tolerance_ms=benchmark_settings.MICRO_RUNTIME_STATUS_GAP_TOLERANCE_MS,
    )

    assert metrics.status_expected_samples == 4
    assert metrics.status_interval_max_ms == 5_008
    assert metrics.status_gap_count == 0
    assert not any("diagnostics gap" in reason for reason in reasons)


def test_direct_evidence_rejects_micro_diagnostics_refresh_gap():
    samples = [
        {"host_elapsed_seconds": 0.0, "timestamp_ms": 1_000, "uptime": 1},
        {"host_elapsed_seconds": 4.5, "timestamp_ms": 7_000, "uptime": 7},
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=9,
        require_motion=False,
        require_detection_timing=False,
        sample_interval_seconds=benchmark_settings.MICRO_DIRECT_DIAGNOSTICS_INTERVAL_SECONDS,
        status_gap_tolerance_ms=benchmark_settings.MICRO_RUNTIME_STATUS_GAP_TOLERANCE_MS,
    )

    assert metrics.status_interval_max_ms == 6_000
    assert metrics.status_gap_count == 1
    assert "Direct diagnostics gap reached 6.00s" in reasons


@pytest.mark.parametrize("heap_polls", [set(), {11, 47, 59}])
def test_direct_evidence_rejects_missing_or_sparse_heap(heap_polls):
    samples = [_performance_poll(t, 1_000 + t // 10) for t in range(60)]
    for t, sample in enumerate(samples):
        if t not in heap_polls:
            del sample["free_memory_kb"]
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=60, require_motion=False, require_detection_timing=True,
    )
    assert len(reasons) == 1
    assert "free heap" in reasons[0]
    assert metrics.heap_free_settled_delta_percent is None


@pytest.mark.parametrize("shifted_polls", [1, 2])
def test_direct_evidence_applies_poll_tolerance_to_each_heap_window(shifted_polls):
    samples = [_performance_poll(t, 1_000 + t // 10) for t in range(60)]
    # Host latency shifts responses across the t=49 boundary while device cadence holds.
    for index in range(shifted_polls):
        samples[49 - index]["host_elapsed_seconds"] = 49.75 - index / 2
    metrics, reasons = bench.analyze_direct_evidence(
        samples, [], duration_seconds=60, require_motion=False, require_detection_timing=True,
    )
    if shifted_polls == 1:
        assert reasons == []
        assert metrics.heap_free_settled_delta_percent == 0
    else:
        assert len(reasons) == 1
        assert "two complete consecutive" in reasons[0]
        assert metrics.heap_free_settled_delta_percent is None


def test_direct_evidence_accepts_heap_that_reaches_a_final_plateau():
    samples = [
        {
            "host_elapsed_seconds": float(second),
            "timestamp_ms": second * 1_000,
            "uptime": second,
            "free_memory_kb": 120.0 if second < 35 else 100.0,
        }
        for second in range(60)
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=60,
        require_motion=False,
        require_detection_timing=False,
    )

    assert metrics.heap_free_settled_first == 100 * 1024
    assert metrics.heap_free_settled_last == 100 * 1024
    assert metrics.heap_free_settled_delta_percent == 0.0
    assert not any("free heap did not stabilize" in reason for reason in reasons)


def test_direct_evidence_rejects_heap_that_keeps_declining_in_final_window():
    samples = [
        {
            "host_elapsed_seconds": float(second),
            "timestamp_ms": second * 1_000,
            "uptime": second,
            "free_memory_kb": 100.0 if second < 50 else 90.0,
        }
        for second in range(60)
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=60,
        require_motion=False,
        require_detection_timing=False,
    )

    assert metrics.heap_free_settled_first == 100 * 1024
    assert metrics.heap_free_settled_last == 90 * 1024
    assert metrics.heap_free_settled_delta_percent == -10.0
    assert any("free heap did not stabilize" in reason for reason in reasons)


@pytest.mark.parametrize("duration_seconds", [5, 15])
def test_direct_evidence_rejects_incomplete_heap_stability_windows(duration_seconds):
    samples = [
        {
            "host_elapsed_seconds": float(second),
            "timestamp_ms": second * 1_000,
            "uptime": second,
            "free_memory_kb": 100.0,
        }
        for second in range(duration_seconds)
    ]

    metrics, reasons = bench.analyze_direct_evidence(
        samples,
        [],
        duration_seconds=duration_seconds,
        require_motion=False,
        require_detection_timing=False,
    )

    assert metrics.heap_free_settled_first is None
    assert metrics.heap_free_settled_last is None
    assert metrics.heap_free_settled_delta_percent is None
    assert any("two complete consecutive 10-second windows" in reason for reason in reasons)
