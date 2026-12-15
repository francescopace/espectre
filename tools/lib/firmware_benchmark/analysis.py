# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Firmware benchmark analysis owner."""

from __future__ import annotations

import math
import re
import statistics
from itertools import chain, pairwise
from typing import Sequence

from tools.lib.firmware_benchmark.models import RuntimeMetrics
from tools.lib.firmware_benchmark.settings import (
    DIRECT_SAMPLE_INTERVAL_SECONDS,
    HEAP_STABILITY_MAX_DECLINE_PERCENT,
    HEAP_STABILITY_WINDOW_SECONDS,
    MINIMUM_OCCUPANCY_PERCENT,
    MIN_MOTION_SAMPLES,
    RUNTIME_STATUS_BOUNDARY_TOLERANCE_SAMPLES,
    RUNTIME_STATUS_GAP_TOLERANCE_MS,
    STARTUP_GRACE_SECONDS,
)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


LOG_TIMESTAMP_RE = re.compile(r"\((?P<timestamp_ms>\d+)\)")

PERFORMANCE_WINDOW_FIELDS = (
    "performance_window_ms",
    "runtime_load_percent",
    "loop_samples",
    "loop_avg_us",
    "loop_max_us",
    "detection_samples",
    "detection_sum_us",
    "detection_min_us",
    "detection_max_us",
)


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _numeric(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _integer(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return int(value) if isinstance(value, float) and value.is_integer() else None


def _minimum_samples(expected: int) -> int:
    return max(1, expected - RUNTIME_STATUS_BOUNDARY_TOLERANCE_SAMPLES)


def _score_heap(
    metrics: RuntimeMetrics,
    host_times: Sequence[float],
    heap_kb: Sequence[float],
    sample_interval_seconds: float,
) -> str | None:
    metrics.heap_free_last = int(heap_kb[-1] * 1024.0)
    final_start = host_times[-1] - HEAP_STABILITY_WINDOW_SECONDS
    previous_start = final_start - HEAP_STABILITY_WINDOW_SECONDS
    settled = [
        (elapsed, value) for elapsed, value in zip(host_times, heap_kb, strict=True)
        if elapsed >= STARTUP_GRACE_SECONDS
    ]
    previous = [value for elapsed, value in settled if previous_start < elapsed <= final_start]
    final = [value for elapsed, value in settled if elapsed > final_start]
    minimum_polls = _minimum_samples(math.ceil(HEAP_STABILITY_WINDOW_SECONDS / sample_interval_seconds))
    if (
        not settled
        or settled[0][0] > previous_start
        or len(previous) < minimum_polls
        or len(final) < minimum_polls
    ):
        return (
            "free heap stability requires two complete consecutive "
            f"{HEAP_STABILITY_WINDOW_SECONDS}-second windows after startup grace"
        )
    metrics.heap_free_settled_first = int(statistics.median(previous) * 1024.0)
    metrics.heap_free_settled_last = int(statistics.median(final) * 1024.0)
    metrics.heap_free_settled_delta = metrics.heap_free_settled_last - metrics.heap_free_settled_first
    metrics.heap_free_settled_delta_percent = 100.0 * metrics.heap_free_settled_delta / metrics.heap_free_settled_first
    if metrics.heap_free_settled_delta_percent < -HEAP_STABILITY_MAX_DECLINE_PERCENT:
        return (
            "free heap did not stabilize: the final window median declined by more than "
            f"{HEAP_STABILITY_MAX_DECLINE_PERCENT:.0f}%"
        )
    return None


def _counter_rate(current: int | None, previous: int | None, elapsed_ms: int | None) -> float | None:
    if current is None or previous is None or elapsed_ms is None or elapsed_ms <= 0:
        return None
    delta = current - previous if current >= previous else (1 << 64) - previous + current
    return delta * 1000.0 / elapsed_ms

def _performance_windows(
    samples: Sequence[dict[str, object]], duration_seconds: int,
) -> tuple[list[dict[str, object]], int | None]:
    """Keep only completed performance windows whose start was observed during scoring."""
    scored: list[dict[str, object]] = []
    initial_max: int | None = None
    previous_signature: tuple[object, ...] | None = None
    observed_boundary = False
    # Micro can filter the first poll from the time series, even though its
    # snapshot identifies the window in effect when scoring started.
    initial = samples[0].get("initial_performance") if samples else None
    polls = chain((initial,), samples) if isinstance(initial, dict) else samples
    for index, sample in enumerate(polls):
        if float(sample["host_elapsed_seconds"]) > duration_seconds:
            break
        if sample.get("performance_window_ready") is not True:
            continue
        # Direct repeats the latest completed window until the next publication.
        signature = tuple(sample.get(field) for field in PERFORMANCE_WINDOW_FIELDS)
        if signature == previous_signature:
            continue
        previous_signature = signature
        if observed_boundary:
            scored.append(sample)
            continue

        # A snapshot present at the first poll predates scoring. The first
        # publication after that poll can still straddle the start of the run.
        # Its end establishes the start of the first fully observed window.
        observed_boundary = index > 0
        maximum = _integer(sample.get("loop_max_us"))
        if maximum is not None:
            initial_max = maximum if initial_max is None else max(initial_max, maximum)
    return scored, initial_max


def _motion_stream_error(
    motion: Sequence[dict[str, object]],
    samples: Sequence[dict[str, object]],
    duration_seconds: int,
    max_gap_ms: int,
) -> str | None:
    if len(motion) < MIN_MOTION_SAMPLES:
        return f"only {len(motion)}/{MIN_MOTION_SAMPLES} Direct motion events were received"
    timestamps = [
        value for event in motion if (value := _integer(event.get("timestamp_ms"))) is not None and value >= 0
    ]
    if len(timestamps) != len(motion):
        return "Direct SSE motion event is missing a valid timestamp"
    for left, right in pairwise(timestamps):
        if right <= left:
            return "Direct SSE motion timestamps did not advance"
        if right - left > max_gap_ms:
            return f"Direct SSE motion gap reached {(right - left) / 1000.0:.2f}s"

    # SSE can start during readiness. Only device timestamps share an origin
    # across streams. Account for the first cached poll that Micro may skip.
    for sample, event_ms, edge_seconds in (
        (samples[0], timestamps[0], 0),
        (samples[-1], timestamps[-1], duration_seconds),
    ):
        device_ms = _integer(sample.get("timestamp_ms"))
        if device_ms is None:
            return "Direct diagnostics cannot establish the SSE scoring window"
        edge_ms = device_ms + round((edge_seconds - float(sample["host_elapsed_seconds"])) * 1000)
        if abs(event_ms - edge_ms) > max_gap_ms:
            return "Direct SSE motion events did not cover the full scored window"
    return None


def analyze_direct_evidence(
    samples: Sequence[dict[str, object]],
    events: Sequence[dict[str, object]],
    *,
    duration_seconds: int,
    require_motion: bool,
    require_detection_timing: bool,
    sample_interval_seconds: float = DIRECT_SAMPLE_INTERVAL_SECONDS,
    status_gap_tolerance_ms: int = RUNTIME_STATUS_GAP_TOLERANCE_MS,
    attempts: Sequence[dict[str, object]] = (),
) -> tuple[RuntimeMetrics, list[str]]:
    metrics = RuntimeMetrics()
    reasons: list[str] = []
    metrics.status_samples = len(samples)
    metrics.direct_request_attempts = len(attempts)
    failed_attempts = [
        attempt for attempt in attempts if attempt.get("succeeded") is False
    ]
    metrics.direct_request_failures = len(failed_attempts)
    metrics.direct_request_censored = sum(
        attempt.get("censored") is True for attempt in failed_attempts
    )
    if failed_attempts:
        reasons.append(
            f"{len(failed_attempts)}/{len(attempts)} Direct control attempts failed "
            f"({metrics.direct_request_censored} censored)"
        )
    metrics.status_expected_samples = max(1, math.ceil(duration_seconds / sample_interval_seconds))
    motion = [event for event in events if event.get("event") == "motion"]
    metrics.motion_samples = len(motion)
    metrics.motion_expected_samples = MIN_MOTION_SAMPLES if require_motion else 0
    timestamps = [
        value for sample in samples if (value := _integer(sample.get("timestamp_ms"))) is not None and value >= 0
    ]
    uptimes = [
        value for sample in samples if (value := _integer(sample.get("uptime"))) is not None and value >= 0
    ]
    if timestamps:
        metrics.status_first_timestamp_ms = timestamps[0]
        metrics.status_last_timestamp_ms = timestamps[-1]
    host_times = [float(sample["host_elapsed_seconds"]) for sample in samples]
    max_gap_ms = int(sample_interval_seconds * 1000) + status_gap_tolerance_ms
    if len(timestamps) == len(samples) and len(timestamps) > 1:
        gaps = [right - left for left, right in pairwise(timestamps)]
        stale_timestamps = sum(gap <= 0 for gap in gaps)
        if stale_timestamps:
            reasons.append(
                f"Direct diagnostics timestamp did not advance in {stale_timestamps} sampled interval(s)"
            )
        else:
            metrics.status_interval_mean_ms = statistics.fmean(gaps)
            metrics.status_interval_max_ms = max(gaps)
            metrics.status_gap_count = sum(gap > max_gap_ms for gap in gaps)
            if metrics.status_gap_count:
                reasons.append(f"Direct diagnostics gap reached {max(gaps) / 1000.0:.2f}s")
    if len(samples) < _minimum_samples(metrics.status_expected_samples):
        reasons.append(
            f"only {len(samples)}/{metrics.status_expected_samples} expected Direct diagnostics samples were received"
        )
    if require_motion and samples:
        motion_error = _motion_stream_error(motion, samples, duration_seconds, max_gap_ms)
        if motion_error:
            reasons.append(motion_error)
    if any(right < left for left, right in pairwise(uptimes)):
        metrics.device_reboots = 1
        reasons.append("Direct uptime regressed during the scored window")

    pps = [
        value for sample in samples if (value := _numeric(sample.get("csi_admitted_pps"))) is not None and value >= 0
    ]
    metrics.packet_rate_samples = len(pps)
    if pps:
        metrics.pps_mean = statistics.fmean(pps)
        metrics.pps_min = int(min(pps))
        metrics.pps_max = int(max(pps))
        metrics.pps_stddev = statistics.pstdev(pps) if len(pps) > 1 else 0.0
        if metrics.pps_mean <= 0:
            reasons.append("Direct diagnostics reported no admitted CSI packets")
    occupancy = [
        value for sample in samples
        if (value := _numeric(sample.get("csi_occupancy_percent"))) is not None and 0 <= value <= 100
    ]
    metrics.occupancy_samples = len(occupancy)
    if occupancy:
        metrics.occupancy_mean = statistics.fmean(occupancy)
        metrics.occupancy_min = int(min(occupancy))
        metrics.occupancy_max = int(max(occupancy))
        if metrics.occupancy_mean < MINIMUM_OCCUPANCY_PERCENT:
            reasons.append(
                f"Direct mean CSI occupancy {metrics.occupancy_mean:.1f}% is below the "
                f"{MINIMUM_OCCUPANCY_PERCENT:.0f}% detector-ready floor"
            )

    heap = [
        value for sample in samples
        if (value := _numeric(sample.get("free_memory_kb"))) is not None and value >= 1 / 1024
    ]
    # A boundary may omit a poll. Every received poll still needs all five fields.
    for field, values in (
        ("timestamp_ms", timestamps),
        ("uptime", uptimes),
        ("csi_admitted_pps", pps),
        ("csi_occupancy_percent", occupancy),
        ("free heap", heap),
    ):
        if len(values) < len(samples):
            reasons.append(f"Direct diagnostics reported valid {field} in only {len(values)}/{len(samples)} samples")

    if heap and len(heap) == len(samples):
        heap_error = _score_heap(metrics, host_times, heap, sample_interval_seconds)
        if heap_error:
            reasons.append(heap_error)
    minimum_heap = [
        value for sample in samples if (value := _numeric(sample.get("minimum_free_memory_kb"))) is not None
    ]
    largest_heap = [
        value for sample in samples if (value := _numeric(sample.get("largest_free_memory_kb"))) is not None
    ]
    metrics.heap_min = int(minimum_heap[-1] * 1024.0) if minimum_heap else None
    metrics.heap_largest_last = int(largest_heap[-1] * 1024.0) if largest_heap else None

    performance_samples, metrics.initial_loop_max_us = _performance_windows(samples, duration_seconds)
    metrics.scored_performance_windows = len(performance_samples)
    loads = [value for sample in performance_samples if (value := _numeric(sample.get("runtime_load_percent"))) is not None]
    loop_averages = [value for sample in performance_samples if (value := _numeric(sample.get("loop_avg_us"))) is not None]
    loop_maxima = [value for sample in performance_samples if (value := _integer(sample.get("loop_max_us"))) is not None]
    metrics.runtime_load_mean = statistics.fmean(loads) if loads else None
    metrics.loop_avg_us_mean = statistics.fmean(loop_averages) if loop_averages else None
    metrics.loop_max_us_max = max(loop_maxima) if loop_maxima else None
    detection_windows = [
        sample for sample in performance_samples
        if sample.get("detection_timing_supported") is True
        and (_integer(sample.get("detection_samples")) or 0) > 0
    ]
    detection_counts = [value for sample in detection_windows if (value := _integer(sample.get("detection_samples"))) is not None]
    detection_averages = [value for sample in detection_windows if (value := _numeric(sample.get("detection_avg_us"))) is not None]
    detection_minima = [value for sample in detection_windows if (value := _integer(sample.get("detection_min_us"))) is not None]
    detection_maxima = [value for sample in detection_windows if (value := _integer(sample.get("detection_max_us"))) is not None]
    metrics.detection_samples = sum(detection_counts)
    metrics.detection_avg_us_mean = statistics.fmean(detection_averages) if detection_averages else None
    metrics.detection_min_us = min(detection_minima) if detection_minima else None
    metrics.detection_max_us = max(detection_maxima) if detection_maxima else None
    if require_detection_timing and not performance_samples:
        reasons.append("No complete performance window was observed during scoring")
    elif require_detection_timing and metrics.detection_samples <= 0:
        reasons.append("Direct diagnostics did not report detector timing")

    for key, label in (
        ("direct_rejected_connections", "rejected connection"),
        ("direct_send_failures", "send failure"),
    ):
        values = [value for sample in samples if (value := _integer(sample.get(key))) is not None]
        if len(values) == 1:
            reasons.append(f"Direct transport did not report both {label} counter boundary values")
        elif len(values) > 1 and values[-1] > values[0]:
            reasons.append(f"Direct transport recorded a {label} during the scored window")
    return metrics, reasons
