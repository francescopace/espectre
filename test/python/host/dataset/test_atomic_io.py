# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tools.lib import atomic_io
from tools.lib.parquet_io import read_parquet_arrays, read_parquet_scalars


def test_atomic_write_set_rolls_back_existing_and_new_files(monkeypatch, tmp_path):
    existing = tmp_path / "existing.txt"
    created = tmp_path / "created.txt"
    existing.write_bytes(b"before")
    real_replace = os.replace
    commit_calls = 0

    def fail_second_commit(source, destination):
        nonlocal commit_calls
        if str(source).endswith(".set.tmp"):
            commit_calls += 1
            if commit_calls == 2:
                raise OSError("simulated commit failure")
        return real_replace(source, destination)

    monkeypatch.setattr(atomic_io.os, "replace", fail_second_commit)

    with pytest.raises(OSError, match="simulated commit failure"):
        atomic_io.atomic_write_set({
            existing: b"after",
            created: b"new",
        })

    assert existing.read_bytes() == b"before"
    assert not created.exists()


def test_atomic_save_parquet_preserves_cache_shapes_and_dtypes(tmp_path):
    destination = tmp_path / "sample.parquet"
    payload = {
        "values": np.arange(8, dtype=np.int8),
        "features": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        "empty": np.empty((0, 7)),
        "mask": np.array([True, False]),
        "manifest_json": np.array('{"version":1}'),
    }
    atomic_io.atomic_save_parquet(destination, payload)
    restored = read_parquet_arrays(destination)
    for key, values in payload.items():
        np.testing.assert_array_equal(restored[key], values, strict=True)
    assert read_parquet_scalars(destination).keys() == {"manifest_json"}
    assert not list(tmp_path.glob("*.tmp.parquet"))


@pytest.mark.parametrize("with_phy", [False, True])
def test_parquet_capture_preserves_signed_bytes_and_timing(tmp_path, with_phy):
    destination = tmp_path / "capture.parquet"
    payload = {
        "csi_data": np.arange(-128, 128, dtype=np.int8).reshape(2, 128),
        "device_ticks_us": np.array([2**63, 2**63 + 1], dtype=np.uint64),
        "wifi_rx_ts_us": np.array([2**32 - 1, 0], dtype=np.uint32),
        "csi_target_pps": np.uint64(100),
        "device_id": np.uint64(2**64 - 1),
        "augmentation_seed": np.uint32(0),
    }
    if with_phy:
        payload.update(
            phy_mode=np.array(["ht", "vht"]),
            ltf_type=np.array(["ht-ltf", "vht-ltf"]),
            channel_width=np.array(["20", "20"]),
        )
    atomic_io.atomic_save_parquet(destination, payload)
    file = pq.ParquetFile(destination)
    assert file.num_row_groups == 1
    assert file.schema_arrow.field("csi_data").type == pa.binary(128)
    assert all(not field.nullable for field in file.schema_arrow)
    assert file.schema_arrow.metadata[b"csi_target_pps"] == b"100"
    restored = read_parquet_arrays(destination)
    assert restored.keys() == payload.keys()
    scalars = read_parquet_scalars(destination)
    assert scalars.keys() == {"csi_target_pps", "device_id", "augmentation_seed"}
    for key, values in payload.items():
        np.testing.assert_array_equal(restored[key], np.asarray(values), strict=True)
        if key in scalars:
            np.testing.assert_array_equal(scalars[key], restored[key], strict=True)


@pytest.mark.parametrize("key", [b"dtypes", b"csi_target_pps"])
def test_incomplete_capture_metadata_fails_both_readers(tmp_path, key):
    destination = tmp_path / "capture.parquet"
    atomic_io.atomic_save_parquet(destination, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "csi_target_pps": np.uint64(100),
    })
    table = pq.ParquetFile(destination).read()
    metadata = table.schema.metadata
    del metadata[key]
    pq.write_table(table.replace_schema_metadata(metadata), destination)
    for reader in (read_parquet_scalars, read_parquet_arrays):
        with pytest.raises(ValueError):
            reader(destination)


def test_parquet_inference_vectors_are_flat_float_columns(tmp_path):
    destination = tmp_path / "vectors.parquet"
    payload = {
        "features": np.arange(16, dtype=np.float32).reshape(2, 8),
        "labels": np.array([0, 1], dtype=np.int32),
        "expected_outputs": np.array([0.3, 0.9], dtype=np.float32),
    }
    atomic_io.atomic_save_parquet(destination, payload)
    schema = pq.read_schema(destination)
    assert schema.names == [f"features_{i}" for i in range(8)] + ["labels", "expected_outputs"]
    assert schema.types == [pa.float32()] * 8 + [pa.int32(), pa.float32()]
    restored = read_parquet_arrays(destination)
    for key, values in payload.items():
        np.testing.assert_array_equal(restored[key], values, strict=True)


def test_parquet_rejects_objects_without_replacing_existing_file(tmp_path):
    destination = tmp_path / "sample.parquet"
    destination.write_bytes(b"before")
    with pytest.raises(ValueError, match="object arrays"):
        atomic_io.atomic_save_parquet(destination, {"values": np.array([object()])})
    assert destination.read_bytes() == b"before"
    assert not list(tmp_path.glob("*.tmp.parquet"))
