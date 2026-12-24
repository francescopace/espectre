# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Dataset Metadata Resolution Tests

Tests for dataset metadata resolution helpers used by training and cache identity.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import pyarrow as pa
import pyarrow.parquet as pq

from support.dataset_cases import validate_testable_catalog
from tools.lib.atomic_io import atomic_save_parquet
from tools.lib import dataset_metadata, motion_dataset


def _write_testable_catalog(root: Path) -> Path:
    """Write one minimal admitted pair and return its catalog path."""
    (root / "static_presence").mkdir(parents=True)
    (root / "motion").mkdir(parents=True)
    atomic_save_parquet(root / "static_presence" / "static.parquet", {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
    })
    atomic_save_parquet(root / "motion" / "motion.parquet", {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
    })
    catalog = root / "dataset_info.json"
    catalog.write_text(
        json.dumps(
            {
                "files": {
                    "static_presence": [
                        {
                            "filename": "static.parquet",
                            "chip": "S2",
                            "subcarriers": 64,
                            "dataset_role": "selection",
                            "optimal_pair_motion_file": "motion.parquet",
                        }
                    ],
                    "motion": [
                        {
                            "filename": "motion.parquet",
                            "chip": "S2",
                            "subcarriers": 64,
                            "dataset_role": "selection",
                        }
                    ],
                    "empty": [],
                }
            }
        ),
        encoding="utf-8",
    )
    return catalog


def _motion_snapshot(root, monkeypatch):
    snapshot = root / "release"
    name = "captures/empty/example.parquet"
    capture = snapshot / name
    atomic_save_parquet(capture, {"csi_data": np.zeros((2, 128), dtype=np.int8)})

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    index = snapshot / "recordings.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "filename": name, "label": "empty", "dataset_role": "train", "chip": "S3",
        "sha256": digest(capture), "day_index": 1, "offset_us": 1234,
        "receiver_id": "receiver-01", "num_packets": 2, "subcarriers": 64,
    }]), index)
    manifest = snapshot / "SHA256SUMS"
    manifest.write_text(f"{digest(index)}  recordings.parquet\n{digest(capture)}  {name}\n")
    monkeypatch.setattr(motion_dataset, "MANIFEST_SHA256", digest(manifest))
    return snapshot, capture


def test_motion_snapshot_installs_offline_and_preserves_local_work(tmp_path, monkeypatch):
    snapshot, capture = _motion_snapshot(tmp_path, monkeypatch)
    root = tmp_path / "installed"
    assert motion_dataset.materialize(root, snapshot) == 1
    assert motion_dataset.materialize(root, snapshot) == 1
    catalog = root / "recordings.json"
    validate_testable_catalog(catalog)
    local = root / "empty" / capture.name
    assert local.read_bytes() == capture.read_bytes()
    local.write_bytes(b"edited")
    with pytest.raises(ValueError, match="modified capture"):
        motion_dataset.materialize(root, snapshot)
    assert local.read_bytes() == b"edited"
    catalog.write_text("{}")
    with pytest.raises(ValueError, match="catalog"):
        motion_dataset.materialize(root, snapshot)
    assert catalog.read_text() == "{}"


@pytest.mark.parametrize("damaged", ["SHA256SUMS", "recordings.parquet", "captures/empty/example.parquet"])
def test_motion_snapshot_verifies_every_input_before_publishing_catalog(tmp_path, monkeypatch, damaged):
    snapshot, _ = _motion_snapshot(tmp_path, monkeypatch)
    (snapshot / damaged).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        motion_dataset.materialize(tmp_path / "installed", snapshot)
    assert not (tmp_path / "installed" / "recordings.json").exists()


def test_repository_testable_dataset_catalog_is_consistent() -> None:
    validate_testable_catalog()


def test_collector_only_catalog_requires_motion_snapshot(tmp_path) -> None:
    catalog = tmp_path / "recordings.json"
    files = {"motion": [{"filename": "local.parquet", "dataset_role": "exclude"}]}
    catalog.write_text(json.dumps({"files": files}), encoding="utf-8")
    with pytest.raises(AssertionError, match="tools.lib.motion_dataset"):
        validate_testable_catalog(catalog)


def test_testable_catalog_missing_file_fails_instead_of_skipping(tmp_path) -> None:
    catalog = _write_testable_catalog(tmp_path)
    (tmp_path / "motion" / "motion.parquet").unlink()

    with pytest.raises(AssertionError, match="file is missing"):
        validate_testable_catalog(catalog)


def test_testable_catalog_broken_pair_fails_instead_of_skipping(tmp_path) -> None:
    catalog = _write_testable_catalog(tmp_path)
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    payload["files"]["motion"] = []
    catalog.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AssertionError, match="missing motion metadata"):
        validate_testable_catalog(catalog)


def test_testable_catalog_corrupt_parquet_fails_instead_of_skipping(tmp_path) -> None:
    catalog = _write_testable_catalog(tmp_path)
    (tmp_path / "motion" / "motion.parquet").write_bytes(b"invalid file")

    with pytest.raises(AssertionError, match="corrupt or unreadable"):
        validate_testable_catalog(catalog)


def test_testable_catalog_missing_or_malformed_metadata_fails(tmp_path) -> None:
    catalog = tmp_path / "dataset_info.json"
    with pytest.raises(AssertionError, match="catalog is missing"):
        validate_testable_catalog(catalog)

    catalog.write_text("not-json", encoding="utf-8")
    with pytest.raises(AssertionError, match="not readable JSON"):
        validate_testable_catalog(catalog)


def test_dataset_roles_are_normalized_and_admitted_centrally() -> None:
    assert dataset_metadata.dataset_role({}) == "exclude"
    assert dataset_metadata.dataset_role({"dataset_role": ""}) == "exclude"
    assert dataset_metadata.dataset_role({"dataset_role": " Train "}) == "train"
    assert dataset_metadata.admitted_dataset_role({}) is None
    assert (
        dataset_metadata.admitted_dataset_role({"dataset_role": "selection"})
        == "selection"
    )
    assert (
        dataset_metadata.admitted_dataset_role({"dataset_role": "invalid"})
        is None
    )
    assert (
        dataset_metadata.paired_dataset_role(
            {"dataset_role": "holdout"},
            {"dataset_role": " HOLDOUT "},
        )
        == "holdout"
    )
    assert (
        dataset_metadata.paired_dataset_role(
            {"dataset_role": "train"},
            {"dataset_role": "selection"},
        )
        is None
    )
    assert (
        dataset_metadata.paired_dataset_role(
            {"dataset_role": "train"},
            {},
        )
        is None
    )


def test_generated_report_revision_tracks_exact_dataset_catalog(tmp_path) -> None:
    dataset_info_path = tmp_path / "dataset_info.json"
    report_path = tmp_path / "REPORT.md"
    dataset_info_path.write_text('{"files": {}}\n', encoding="utf-8")

    revision = dataset_metadata.dataset_info_revision(dataset_info_path)
    report_path.write_text(
        f"Dataset revision: `sha256:{revision}`\n",
        encoding="utf-8",
    )

    assert dataset_metadata.generated_report_is_current(
        report_path,
        dataset_info_path,
    )

    dataset_info_path.write_text('{"files": {"empty": []}}\n', encoding="utf-8")
    assert not dataset_metadata.generated_report_is_current(
        report_path,
        dataset_info_path,
    )


def test_generated_report_revision_tracks_implementation_inputs(tmp_path) -> None:
    dataset_info_path = tmp_path / "dataset_info.json"
    dependency_path = tmp_path / "detector.py"
    report_path = tmp_path / "REPORT.md"
    dataset_info_path.write_text('{"files": {}}\n', encoding="utf-8")
    dependency_path.write_text("VERSION = 1\n", encoding="utf-8")
    report_path.write_text(
        "\n".join(
            (
                "Dataset revision: "
                f"`sha256:{dataset_metadata.dataset_info_revision(dataset_info_path)}`",
                "Input revision: "
                f"`sha256:{dataset_metadata.generated_input_revision([dependency_path])}`",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    assert dataset_metadata.generated_report_is_current(
        report_path,
        dataset_info_path,
        input_paths=[dependency_path],
    )
    dependency_path.write_text("VERSION = 2\n", encoding="utf-8")
    assert not dataset_metadata.generated_report_is_current(
        report_path,
        dataset_info_path,
        input_paths=[dependency_path],
    )


def _write_dataset_info(tmp_path: Path, payload: dict) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "empty").mkdir(exist_ok=True)
    (data_dir / "static_presence").mkdir(exist_ok=True)
    (data_dir / "motion").mkdir(exist_ok=True)
    (data_dir / "dataset_info.json").write_text(json.dumps(payload), encoding="utf-8")


def test_resolve_explicit_pair_uses_metadata_pair(monkeypatch, tmp_path) -> None:
    info = {
        "files": {
            "static_presence": [
                {
                    "filename": "static_presence_c6_64sc_lab_001.parquet",
                    "chip": "C6",
                    "environment": "lab",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T10:00:00",
                    "optimal_pair_motion_file": "motion_c6_64sc_lab_001.parquet",
                }
            ],
            "motion": [
                {
                    "filename": "motion_c6_64sc_lab_001.parquet",
                    "chip": "C6",
                    "environment": "lab",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T10:01:00",
                    "optimal_pair_static_presence_file": "static_presence_c6_64sc_lab_001.parquet",
                }
            ],
        }
    }
    _write_dataset_info(tmp_path, info)
    data_dir = tmp_path / "data"
    static_path = data_dir / "static_presence" / "static_presence_c6_64sc_lab_001.parquet"
    motion_path = data_dir / "motion" / "motion_c6_64sc_lab_001.parquet"
    static_path.write_bytes(b"")
    motion_path.write_bytes(b"")

    monkeypatch.setattr(dataset_metadata, "DATA_DIR", data_dir)
    monkeypatch.setattr(dataset_metadata, "DATASET_INFO_FILE", data_dir / "dataset_info.json")

    pair = dataset_metadata.resolve_explicit_pair(dataset="motion_c6_64sc_lab_001", num_sc=64)

    assert pair.static_presence.path == static_path
    assert pair.motion.path == motion_path
    assert pair.chip == "C6"
    assert pair.num_subcarriers == 64


def test_resolve_dataset_selection_returns_counterpart_for_motion(monkeypatch, tmp_path) -> None:
    info = {
        "files": {
            "static_presence": [
                {
                    "filename": "static_presence_s3_64sc_room_001.parquet",
                    "chip": "S3",
                    "environment": "room",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T12:00:00",
                    "optimal_pair_motion_file": "motion_s3_64sc_room_001.parquet",
                }
            ],
            "motion": [
                {
                    "filename": "motion_s3_64sc_room_001.parquet",
                    "chip": "S3",
                    "environment": "room",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T12:01:00",
                    "optimal_pair_static_presence_file": "static_presence_s3_64sc_room_001.parquet",
                }
            ],
        }
    }
    _write_dataset_info(tmp_path, info)
    data_dir = tmp_path / "data"
    (data_dir / "static_presence" / "static_presence_s3_64sc_room_001.parquet").write_bytes(b"")
    (data_dir / "motion" / "motion_s3_64sc_room_001.parquet").write_bytes(b"")

    monkeypatch.setattr(dataset_metadata, "DATA_DIR", data_dir)
    monkeypatch.setattr(dataset_metadata, "DATASET_INFO_FILE", data_dir / "dataset_info.json")

    selected = dataset_metadata.resolve_dataset_selection("motion_s3_64sc_room_001", num_sc=64)

    assert selected.label == "motion"
    assert selected.counterpart_label == "static_presence"
    assert selected.counterpart_entry["filename"] == "static_presence_s3_64sc_room_001.parquet"


def test_resolve_dataset_selection_require_pair_excludes_non_pair_labels(monkeypatch, tmp_path) -> None:
    info = {
        "files": {
            "empty": [
                {
                    "filename": "empty_s3_64sc_room_001.parquet",
                    "chip": "S3",
                    "environment": "room",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T12:02:00",
                }
            ],
            "static_presence": [
                {
                    "filename": "static_presence_s3_64sc_room_001.parquet",
                    "chip": "S3",
                    "environment": "room",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T12:00:00",
                    "optimal_pair_motion_file": "motion_s3_64sc_room_001.parquet",
                }
            ],
            "motion": [
                {
                    "filename": "motion_s3_64sc_room_001.parquet",
                    "chip": "S3",
                    "environment": "room",
                    "subcarriers": 64,
                    "collected_at": "2026-07-05T12:01:00",
                    "optimal_pair_static_presence_file": "static_presence_s3_64sc_room_001.parquet",
                }
            ],
        }
    }
    _write_dataset_info(tmp_path, info)
    data_dir = tmp_path / "data"
    (data_dir / "empty" / "empty_s3_64sc_room_001.parquet").write_bytes(b"")
    (data_dir / "static_presence" / "static_presence_s3_64sc_room_001.parquet").write_bytes(b"")
    (data_dir / "motion" / "motion_s3_64sc_room_001.parquet").write_bytes(b"")

    monkeypatch.setattr(dataset_metadata, "DATA_DIR", data_dir)
    monkeypatch.setattr(dataset_metadata, "DATASET_INFO_FILE", data_dir / "dataset_info.json")

    selected = dataset_metadata.resolve_dataset_selection(
        "static_presence_s3_64sc_room_001",
        num_sc=64,
        require_pair=True,
    )
    assert selected.label == "static_presence"

    try:
        dataset_metadata.resolve_dataset_selection(
            "empty_s3_64sc_room_001",
            num_sc=64,
            require_pair=True,
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("require_pair=True should reject non-pairable labels")
