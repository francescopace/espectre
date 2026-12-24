# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Dataset Metadata

Dataset metadata helpers for tool-side workflows.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping as MappingABC
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Collection,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from .atomic_io import atomic_write_text
from .bootstrap import setup_paths
from .repo_paths import data_dir
from tools.lib.lightweight_detector import LightweightDetector
from tools.lib.runtime_policy import (
    PacketTimingTracker,
    RuntimeMotionPolicy,
    derive_detector_timing,
    nominal_packet_interval_us,
    production_filter_kwargs,
)
from tools.lib.temporal_csi_sampler import minimum_valid_slots, temporal_window_slots

setup_paths()

try:
    import config
except ImportError:
    import src.config as config

try:
    from threshold import (
        StartupThresholdCalibrator,
        get_detector_auto_factor,
        get_detector_startup_gate,
    )
except ImportError:  # pragma: no cover
    from src.threshold import (
        StartupThresholdCalibrator,
        get_detector_auto_factor,
        get_detector_startup_gate,
    )

from .temporal_replay import (
    apply_temporal_admission,
    iter_temporal_admissions,
    target_pps_for_packets,
)


DATASET_FORMAT_VERSION = "1.2"
ADMITTED_DATASET_ROLES = frozenset({"train", "selection", "holdout"})
DATASET_ROLES = ADMITTED_DATASET_ROLES | {"exclude"}
DEFAULT_DATASET_ROLE = "exclude"
MIXED_LABEL = "mixed"
MIXED_LABEL_DESCRIPTION = "Activity changes during the recording, with no single motion or stillness label"


def dataset_info_path(directory: Path) -> Path:
    """Keep local imports separate from the downloaded motion catalog."""
    root = Path(directory)
    name = "recordings.json" if root.resolve() == data_dir().resolve() else "dataset_info.json"
    return root / name


DATA_DIR = data_dir()
DATASET_INFO_FILE = dataset_info_path(DATA_DIR)
_DATASET_LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def validate_dataset_label(value: Any) -> str:
    """Return a safe dataset directory label or reject ambiguous path input."""
    if not isinstance(value, str):
        raise ValueError("dataset label must be a string")
    label = value.strip()
    if not _DATASET_LABEL_PATTERN.fullmatch(label):
        raise ValueError(
            "dataset label must contain 1-64 ASCII letters, digits, underscores, or "
            "hyphens, and must start with a letter or digit"
        )
    return label


def dataset_role(entry: Mapping[str, Any]) -> str:
    """Return one normalized role, defaulting unclassified entries to exclude."""
    role = str(entry.get("dataset_role", DEFAULT_DATASET_ROLE)).strip().lower()
    return role or DEFAULT_DATASET_ROLE


def excluded_vht20_capture(entry: Mapping[str, Any]) -> bool:
    """Identify explicitly excluded VHT20 recordings outside the HT20 view."""
    return entry.get("capture_profile") == "vht20" and entry.get("dataset_role") == "exclude"


def admitted_dataset_role(
    entry: Mapping[str, Any],
    admitted_roles: Collection[str] = ADMITTED_DATASET_ROLES,
) -> Optional[str]:
    """Return an admitted role, or None for missing, excluded, or invalid roles."""
    role = dataset_role(entry)
    return role if role in admitted_roles else None


def paired_dataset_role(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    admitted_roles: Collection[str] = ADMITTED_DATASET_ROLES,
) -> Optional[str]:
    """Return the shared admitted role of a pair, or None when it is unsafe."""
    first_role = admitted_dataset_role(first, admitted_roles)
    second_role = admitted_dataset_role(second, admitted_roles)
    if first_role is None or first_role != second_role:
        return None
    return first_role


@dataclass(frozen=True)
class ResolvedDataset:
    """One dataset entry resolved from dataset_info plus optional pair metadata."""

    label: str
    entry: Dict[str, Any]
    path: Path
    counterpart_label: Optional[str] = None
    counterpart_entry: Optional[Dict[str, Any]] = None
    counterpart_path: Optional[Path] = None


@dataclass(frozen=True)
class ResolvedPair:
    """Resolved static_presence/motion pair.

    Detection thresholds are intentionally not resolved here: they are
    detector-specific, so consumers replay the startup calibration of the
    detector they evaluate (`estimate_runtime_threshold` for classic) on the
    static capture of the pair.
    """

    static_presence: ResolvedDataset
    motion: ResolvedDataset
    chip: str
    num_subcarriers: int


@contextmanager
def dataset_info_lock(path: Optional[Path] = None) -> Iterator[None]:
    """Serialize catalog writers across processes, including atomic replacements."""
    catalog = DATASET_INFO_FILE if path is None else Path(path)
    catalog.parent.mkdir(parents=True, exist_ok=True)
    # Keep the sibling file in place. Replacing or unlinking it would let
    # another writer lock a different inode while a waiter holds this one.
    with catalog.with_name(f".{catalog.name}.lock").open("a+b") as handle:
        if os.name == "nt":  # pragma: no cover - Windows
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        # Closing the descriptor releases the lock on both platforms.
        yield


def load_dataset_info(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load or create dataset info."""
    info_path = DATASET_INFO_FILE if path is None else Path(path)
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    now = datetime.now().isoformat()
    return {
        "format_version": DATASET_FORMAT_VERSION,
        "created_at": now,
        "updated_at": now,
        "labels": {},
        "files": {},
        "contributors": [],
        "environments": [],
    }


def save_dataset_info(info: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Persist dataset info to disk with stable formatting."""
    info_path = DATASET_INFO_FILE if path is None else Path(path)
    atomic_write_text(info_path, json.dumps(info, indent=2) + "\n")


def dataset_info_revision(path: Optional[Path] = None) -> str:
    """Return the SHA-256 revision of the exact dataset catalog bytes."""
    info_path = DATASET_INFO_FILE if path is None else Path(path)
    return hashlib.sha256(info_path.read_bytes()).hexdigest()


def generated_input_revision(paths: Iterable[Path]) -> str:
    """Return a stable digest of all inputs that determine a generated report."""
    digest = hashlib.sha256()
    for raw_path in sorted({Path(path).resolve() for path in paths}, key=str):
        if not raw_path.is_file():
            digest.update(b"missing\0")
            digest.update(str(raw_path).encode("utf-8"))
            digest.update(b"\0")
            continue
        try:
            identity = str(raw_path.relative_to(DATA_DIR.parent))
        except ValueError:
            identity = str(raw_path)
        digest.update(identity.encode("utf-8"))
        digest.update(b"\0")
        with raw_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def generated_report_is_current(
    report_path: Path,
    dataset_info_path: Optional[Path] = None,
    *,
    input_paths: Optional[Iterable[Path]] = None,
) -> bool:
    """Return whether a report names its current catalog and implementation inputs."""
    output_path = Path(report_path)
    if not output_path.exists():
        return False
    lines = output_path.read_text(encoding="utf-8").splitlines()
    expected = f"Dataset revision: `sha256:{dataset_info_revision(dataset_info_path)}`"
    if expected not in lines:
        return False
    if input_paths is None:
        return True
    input_expected = (
        f"Input revision: `sha256:{generated_input_revision(input_paths)}`"
    )
    return input_expected in lines


def get_dataset_stats() -> Dict[str, Any]:
    """Get dataset statistics by scanning dataset directories."""
    stats = {
        "labels": {},
        "total_samples": 0,
        "total_packets": 0,
        "labels_count": 0,
    }
    if not DATA_DIR.exists():
        return stats

    for label_dir in DATA_DIR.iterdir():
        if label_dir.is_dir() and not label_dir.name.startswith("."):
            samples = list(label_dir.glob("*.parquet"))
            if not samples:
                continue
            stats["labels"][label_dir.name] = {"samples": len(samples)}
            stats["total_samples"] += len(samples)
            stats["labels_count"] += 1

    return stats


def get_dataset_catalog_stats(dataset_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Summarize dataset_info into environment tables with chip columns."""
    info = load_dataset_info() if dataset_info is None else dataset_info
    files_section = info.get("files", {})
    env_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    all_chips: set[str] = set()
    total_samples = 0

    for label, entries in files_section.items():
        for raw_entry in entries:
            if not isinstance(raw_entry, MappingABC):
                continue
            entry = dict(raw_entry)
            environment = str(entry.get("environment") or "unknown")
            chip = str(entry.get("chip") or "unknown").upper()
            env_counts.setdefault(environment, {}).setdefault(label, {})
            env_counts[environment][label][chip] = env_counts[environment][label].get(chip, 0) + 1
            all_chips.add(chip)
            total_samples += 1

    ordered_chips = sorted(all_chips)
    environments = []
    for environment in sorted(env_counts):
        label_counts = env_counts[environment]
        rows = []
        environment_total = 0
        for label in sorted(label_counts):
            counts = {chip: int(label_counts[label].get(chip, 0)) for chip in ordered_chips}
            row_total = sum(counts.values())
            environment_total += row_total
            rows.append({"label": label, "counts": counts, "total": row_total})
        environments.append(
            {
                "environment": environment,
                "chips": ordered_chips,
                "rows": rows,
                "total_samples": environment_total,
            }
        )

    return {
        "chips": ordered_chips,
        "environments": environments,
        "total_samples": total_samples,
    }


def _dataset_sort_key(entry: Dict[str, Any]) -> Tuple[str, str]:
    """Sort entries newest-first by collected_at, then by filename."""
    return (str(entry.get("collected_at") or ""), str(entry.get("filename") or ""))


def _entry_matches_filters(
    entry: Dict[str, Any],
    *,
    label: Optional[str] = None,
    chip: Optional[str] = None,
    environment: Optional[str] = None,
    num_sc: Optional[int] = None,
) -> bool:
    """Return True when one dataset_info entry matches the requested filters."""
    if label is not None and str(label) != str(entry.get("_label", label)):
        return False
    if chip is not None and str(entry.get("chip", "")).upper() != str(chip).upper():
        return False
    if environment is not None and str(entry.get("environment", "")) != str(environment):
        return False
    if num_sc is not None and int(entry.get("subcarriers", 0) or 0) != int(num_sc):
        return False
    return True


def resolve_entry_path(label: str, entry: Dict[str, Any]) -> Path:
    """Resolve one dataset_info entry to its Parquet path."""
    relative_path = entry.get("relative_path")
    if relative_path:
        return DATA_DIR / str(relative_path)
    filename = entry.get("filename")
    if not filename:
        raise KeyError("filename")
    return DATA_DIR / str(label) / str(filename)


def estimate_average_packet_rate(
    num_packets: Optional[int],
    duration_ms: Optional[float],
) -> Optional[float]:
    """Estimate the effective capture packet rate from stored metadata."""
    try:
        packets = int(num_packets or 0)
    except (TypeError, ValueError):
        packets = 0
    try:
        duration = float(duration_ms or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if packets <= 0 or duration <= 0.0:
        return None
    return float(packets) * 1000.0 / duration


def measure_packet_interval_us(
    packets: Sequence[Dict[str, Any]],
    *,
    samples: int = 4096,
) -> int:
    """Return a legacy capture's effective packet interval, in microseconds.

    New captures record ``csi_target_pps`` and replay on that configured temporal
    grid. This whole-capture estimate is retained only for legacy provenance and
    timing diagnostics; it never resizes a live detector. Clean deltas are
    averaged across the stream so an opening burst does not define the fallback.
    """
    nominal = nominal_packet_interval_us(config.CSI_TARGET_PPS)
    total = len(packets)
    if total < 2:
        return nominal

    tracker = PacketTimingTracker(nominal)
    stride = max(1, total // max(1, int(samples)))
    total_us = 0
    counted = 0
    for index, packet in enumerate(packets):
        timing = tracker.observe_packet(packet)
        if not index or index % stride:
            continue
        if timing["source"] == "missing" or timing["contaminated"]:
            continue
        total_us += int(timing["delta_us"])
        counted += 1
    if not counted:
        return nominal
    return max(1, int(round(float(total_us) / float(counted))))


def detector_window_packets(
    packets: Sequence[Dict[str, Any]],
    window_size_ms: Optional[int] = None,
) -> int:
    """Resolve the configured temporal detector window for one capture."""
    configured_ms = (
        int(config.SEGMENTATION_WINDOW_SIZE_MS)
        if window_size_ms is None
        else int(window_size_ms)
    )
    interval_us = measure_packet_interval_us(packets)
    target_pps = target_pps_for_packets(packets, interval_us)
    return temporal_window_slots(target_pps, configured_ms)


def build_lightweight_detector(
    *,
    threshold: float = 1.0,
    enable_hampel: Optional[bool] = None,
    timing: Optional[Dict[str, int]] = None,
) -> LightweightDetector:
    """Build a LightweightDetector with the production runtime configuration."""
    filters = production_filter_kwargs()
    if enable_hampel is not None:
        filters['enable_hampel'] = bool(enable_hampel)
    resolved = timing or derive_detector_timing(
        nominal_packet_interval_us(config.CSI_TARGET_PPS),
        config.SEGMENTATION_WINDOW_SIZE_MS,
    )
    detector = LightweightDetector(
        window_size=resolved["window_packets"],
        threshold=threshold,
        autocorr_lag=resolved["autocorr_lag"],
        **filters,
    )
    detector.set_minimum_valid_samples(
        minimum_valid_slots(resolved["window_packets"])
    )
    return detector


def _packet_field(packet: Any, key: str) -> Any:
    """Return one optional packet field from dict-like packets or objects."""
    if isinstance(packet, MappingABC):
        return packet.get(key)
    return getattr(packet, key, None)


def _calibration_runtime(target_pps: int) -> tuple[RuntimeMotionPolicy, int]:
    """Return the shared timing helpers used by time-aware classic startup."""
    interval_us = nominal_packet_interval_us(target_pps)
    cadence = RuntimeMotionPolicy(
        evaluation_interval_ms=config.EVALUATION_INTERVAL_MS,
        motion_on_hits=1,
        motion_off_hits=1,
        segmentation_window_size_ms=config.SEGMENTATION_WINDOW_SIZE_MS,
    )
    return cadence, interval_us


def estimate_runtime_threshold(
    packets: Iterable[Dict[str, Any]],
    *,
    selected_subcarriers: Optional[Iterable[int]] = None,
) -> Optional[float]:
    """Replay the classic startup calibration and return a production-aligned threshold."""
    calibrated = build_calibrated_lightweight_detector(
        packets,
        selected_subcarriers=selected_subcarriers,
    )
    if calibrated is None:
        return None
    return calibrated[1]


def build_calibrated_lightweight_detector(
    packets: Iterable[Dict[str, Any]],
    *,
    selected_subcarriers: Optional[Iterable[int]] = None,
    threshold: float = 1.0,
    enable_hampel: Optional[bool] = None,
) -> Optional[Tuple[LightweightDetector, float]]:
    """
    Return a LightweightDetector calibrated exactly like the production startup flow.

    The returned detector has its detector-specific startup threshold applied.
    ``enable_hampel`` defaults to the runtime configuration and is exposed so
    tests can exercise both branches without mutating global configuration.
    """
    packets = list(packets)
    measured_interval_us = measure_packet_interval_us(packets)
    target_pps = target_pps_for_packets(packets, measured_interval_us)
    timing = derive_detector_timing(
        nominal_packet_interval_us(target_pps),
        config.SEGMENTATION_WINDOW_SIZE_MS,
    )
    timing["window_packets"] = temporal_window_slots(
        target_pps,
        config.SEGMENTATION_WINDOW_SIZE_MS,
    )
    detector = build_lightweight_detector(
        threshold=threshold, enable_hampel=enable_hampel, timing=timing
    )
    if hasattr(detector, "set_minimum_valid_samples"):
        detector.set_minimum_valid_samples(
            minimum_valid_slots(timing["window_packets"])
        )
    band = config.DEFAULT_SUBCARRIERS if selected_subcarriers is None else tuple(selected_subcarriers)
    detector.on_startup_calibration_begin()
    cadence, nominal_interval_us = _calibration_runtime(target_pps)
    calibration_target_packets = temporal_window_slots(
        target_pps,
        config.CALIBRATION_DURATION_MS,
    )
    calibrator = StartupThresholdCalibrator(
        calibration_target_packets,
        auto_factor=get_detector_auto_factor(detector),
        gate_enabled=get_detector_startup_gate(detector),
    )
    for admission in iter_temporal_admissions(
        packets,
        target_pps=target_pps,
        window_size_ms=config.SEGMENTATION_WINDOW_SIZE_MS,
        fallback_interval_us=measured_interval_us,
    ):
        pkt = admission.packet
        csi_data = pkt["csi_data"] if isinstance(pkt, MappingABC) else pkt
        # The detector indexes this payload element by element dozens of times
        # per packet, and a NumPy element read builds a NumPy scalar. `int8` is
        # already signed, so this preserves every value exactly.
        if hasattr(csi_data, "tolist"):
            csi_data = csi_data.tolist()
        rssi_dbm = _packet_field(pkt, "rssi_dbm")
        if admission.reset_required:
            apply_temporal_admission(detector, admission)
            detector.on_startup_calibration_begin()
            calibrator = StartupThresholdCalibrator(
                calibration_target_packets,
                auto_factor=get_detector_auto_factor(detector),
                gate_enabled=get_detector_startup_gate(detector),
            )
            cadence.reset()
        else:
            apply_temporal_admission(detector, admission)
        detector.process_packet(csi_data, band, rssi_dbm=rssi_dbm)
        cadence.note_packet(elapsed_us=admission.coverage_us)
        if not cadence.should_evaluate():
            continue
        detector.update_state()
        if detector.is_ready():
            calibrator.observe_detector(
                detector,
                packet_weight=cadence.equivalent_packets_since_evaluation(
                    nominal_interval_us
                ),
            )
        cadence.after_evaluation()
        if calibrator.is_complete():
            break
    if not calibrator.is_successful():
        return None
    startup_threshold, _ = calibrator.calculate_threshold()
    detector.set_adaptive_threshold(float(startup_threshold))
    applied_threshold = detector.get_threshold()
    detector.reset()
    return detector, float(applied_threshold)


def resolve_dataset_selection(
    dataset: Optional[str] = None,
    *,
    label: Optional[str] = None,
    chip: Optional[str] = None,
    environment: Optional[str] = None,
    num_sc: Optional[int] = 64,
    require_pair: bool = False,
    prefer_latest: bool = True,
    dataset_info: Optional[Dict[str, Any]] = None,
) -> ResolvedDataset:
    """Resolve one dataset entry from dataset_info, optionally by filename or stem."""
    info = load_dataset_info() if dataset_info is None else dataset_info
    files_section = info.get("files", {})

    dataset_key = str(dataset).strip() if dataset is not None else None
    dataset_key_lower = dataset_key.lower() if dataset_key else None
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    for current_label, entries in files_section.items():
        for raw_entry in entries:
            entry = dict(raw_entry)
            entry["_label"] = current_label
            if not _entry_matches_filters(
                entry,
                label=label,
                chip=chip,
                environment=environment,
                num_sc=num_sc,
            ):
                continue
            if dataset_key_lower:
                filename = str(entry.get("filename") or "")
                stem = Path(filename).stem
                dataset_id = (
                    f"{str(entry.get('chip', '')).lower()}_"
                    f"{str(entry.get('environment', 'unknown'))}_{stem}"
                )
                if dataset_key_lower not in {
                    filename.lower(),
                    stem.lower(),
                    dataset_id.lower(),
                }:
                    continue
            if require_pair:
                if current_label not in ("static_presence", "motion"):
                    continue
                pair_field = (
                    "optimal_pair_motion_file"
                    if current_label == "static_presence"
                    else "optimal_pair_static_presence_file"
                )
                if not entry.get(pair_field):
                    continue
            candidates.append((current_label, entry))

    if not candidates:
        detail = dataset_key or chip or label or "requested filters"
        raise FileNotFoundError(f"No dataset found in the catalog for {detail}")

    if len(candidates) > 1:
        candidates.sort(key=lambda item: _dataset_sort_key(item[1]), reverse=prefer_latest)

    resolved_label, entry = candidates[0]
    resolved_path = resolve_entry_path(resolved_label, entry)
    counterpart_label = None
    counterpart_entry = None
    counterpart_path = None
    if resolved_label == "static_presence":
        counterpart_label = "motion"
        counterpart_name = entry.get("optimal_pair_motion_file")
    elif resolved_label == "motion":
        counterpart_label = "static_presence"
        counterpart_name = entry.get("optimal_pair_static_presence_file")
    else:
        counterpart_name = None

    if counterpart_label and counterpart_name:
        for raw_entry in files_section.get(counterpart_label, []):
            if raw_entry.get("filename") == counterpart_name:
                counterpart_entry = dict(raw_entry)
                counterpart_path = resolve_entry_path(counterpart_label, counterpart_entry)
                break

    return ResolvedDataset(
        label=resolved_label,
        entry=entry,
        path=resolved_path,
        counterpart_label=counterpart_label,
        counterpart_entry=counterpart_entry,
        counterpart_path=counterpart_path,
    )


def resolve_explicit_pair(
    dataset: Optional[str] = None,
    *,
    chip: Optional[str] = None,
    environment: Optional[str] = None,
    num_sc: int = 64,
    prefer_latest: bool = True,
    dataset_info: Optional[Dict[str, Any]] = None,
) -> ResolvedPair:
    """Resolve one explicit static_presence/motion pair from dataset metadata."""
    resolved = resolve_dataset_selection(
        dataset,
        chip=chip,
        environment=environment,
        num_sc=num_sc,
        require_pair=True,
        prefer_latest=prefer_latest,
        dataset_info=dataset_info,
    )
    if resolved.label not in ("static_presence", "motion"):
        raise ValueError(
            f"Dataset '{resolved.path.name}' has label '{resolved.label}', "
            "expected static_presence or motion"
        )
    if resolved.counterpart_entry is None or resolved.counterpart_path is None:
        raise FileNotFoundError(
            f"Dataset '{resolved.path.name}' is missing explicit pair metadata in the catalog"
        )

    if resolved.label == "static_presence":
        static_dataset = resolved
        motion_dataset = ResolvedDataset(
            label="motion",
            entry=resolved.counterpart_entry,
            path=resolved.counterpart_path,
            counterpart_label="static_presence",
            counterpart_entry=resolved.entry,
            counterpart_path=resolved.path,
        )
    else:
        static_dataset = ResolvedDataset(
            label="static_presence",
            entry=resolved.counterpart_entry,
            path=resolved.counterpart_path,
            counterpart_label="motion",
            counterpart_entry=resolved.entry,
            counterpart_path=resolved.path,
        )
        motion_dataset = resolved

    return ResolvedPair(
        static_presence=static_dataset,
        motion=motion_dataset,
        chip=str(static_dataset.entry.get("chip", motion_dataset.entry.get("chip", "UNKNOWN"))).upper(),
        num_subcarriers=int(static_dataset.entry.get("subcarriers", num_sc) or num_sc),
    )


def select_dataset_interactively(
    *,
    label: Optional[str] = None,
    chip: Optional[str] = None,
    environment: Optional[str] = None,
    num_sc: Optional[int] = 64,
    require_pair: bool = False,
    prompt: str = "Select dataset",
    dataset_info: Optional[Dict[str, Any]] = None,
) -> ResolvedDataset:
    """Interactive chooser backed by dataset_info metadata."""
    info = load_dataset_info() if dataset_info is None else dataset_info
    files_section = info.get("files", {})
    options: List[Tuple[str, Dict[str, Any]]] = []
    for current_label, entries in files_section.items():
        for raw_entry in entries:
            entry = dict(raw_entry)
            entry["_label"] = current_label
            if not _entry_matches_filters(
                entry,
                label=label,
                chip=chip,
                environment=environment,
                num_sc=num_sc,
            ):
                continue
            if require_pair:
                if current_label not in ("static_presence", "motion"):
                    continue
                pair_field = (
                    "optimal_pair_motion_file"
                    if current_label == "static_presence"
                    else "optimal_pair_static_presence_file"
                )
                if not entry.get(pair_field):
                    continue
            options.append((current_label, entry))

    if not options:
        raise FileNotFoundError("No datasets available for the requested interactive selection")

    options.sort(
        key=lambda item: (
            str(item[1].get("environment", "unknown")),
            str(item[1].get("chip", "unknown")).upper(),
            str(item[1].get("collected_at", "")),
            str(item[1].get("filename", "")),
        ),
        reverse=True,
    )
    print()
    print(prompt)
    last_environment = None
    last_chip = None
    for idx, (current_label, entry) in enumerate(options, start=1):
        filename = str(entry.get("filename", "<missing>"))
        chip_label = str(entry.get("chip", "unknown")).upper()
        env_label = str(entry.get("environment", "unknown"))
        collected_at = str(entry.get("collected_at", "unknown"))
        if env_label != last_environment:
            print(f"\nEnvironment: {env_label}")
            last_environment = env_label
            last_chip = None
        if chip_label != last_chip:
            print(f"  Chip: {chip_label}")
            last_chip = chip_label
        print(f"    {idx:>2}. [{current_label}] {filename} | at={collected_at}")

    while True:
        try:
            selection = input("Enter dataset number: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSelection cancelled.")
            raise SystemExit(130)
        try:
            selected_index = int(selection)
        except ValueError:
            print("Invalid selection. Enter a number from the list.")
            continue
        if 1 <= selected_index <= len(options):
            _, selected_entry = options[selected_index - 1]
            return resolve_dataset_selection(
                str(selected_entry.get("filename")),
                dataset_info=info,
                prefer_latest=True,
            )
        print("Selection out of range.")
