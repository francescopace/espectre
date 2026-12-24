# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Typed Parquet storage for captured packets, inference vectors, and host caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa


def _checked_dtype(dtype: str | np.dtype) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.hasobject:
        raise ValueError("Unsafe Parquet dataset: object arrays are not supported")
    if dtype.kind not in "biufUS":
        raise ValueError(f"Unsupported Parquet array dtype: {dtype}")
    return dtype


def _packet_columns(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> dict[str, pa.Array]:
    """Keep the original signed I/Q bytes in one fixed-width value per packet."""
    import pyarrow as pa

    iq = np.ascontiguousarray(arrays["csi_data"])
    scalars = {
        k: v.item().hex() if v.dtype.kind == "S" else v.item()
        for k, v in arrays.items()
        if not v.ndim
    }
    metadata["scalars"] = json.dumps(scalars)
    if "csi_target_pps" in scalars:
        metadata["csi_target_pps"] = str(int(scalars["csi_target_pps"]))
    columns = {
        "csi_data": pa.Array.from_buffers(
            pa.binary(iq.shape[1]), len(iq), [None, pa.py_buffer(iq)]
        )
    }
    for key, values in arrays.items():
        if key != "csi_data" and values.ndim:
            columns[key] = pa.array(values)
    return columns


def _array_columns(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> dict[str, pa.Array]:
    """Represent independent cache arrays as typed lists with their original shapes."""
    import pyarrow as pa

    metadata["shapes"] = json.dumps({k: v.shape for k, v in arrays.items()})
    columns = {}
    for key, values in arrays.items():
        flat = pa.array(values.reshape(-1))
        columns[key] = pa.ListArray.from_arrays([0, len(flat)], flat)
    return columns


def write_parquet_arrays(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write one row group. Use atomic_save_parquet to publish a file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    arrays = {key: np.asarray(value) for key, value in payload.items()}
    dtypes = {k: _checked_dtype(v.dtype).str for k, v in arrays.items()}
    metadata = {"dtypes": json.dumps(dtypes)}
    iq = arrays.get("csi_data")
    if (
        iq is not None
        and iq.ndim == 2
        and iq.dtype == np.int8
        and iq.shape[1]
        and all(
            k == "csi_data" or not v.ndim or v.shape == (len(iq),)
            for k, v in arrays.items()
        )
    ):
        columns = _packet_columns(arrays, metadata)
    elif arrays.keys() == {"features", "labels", "expected_outputs"}:
        features = arrays["features"]
        if (
            features.ndim != 2
            or not features.shape[1]
            or features.dtype != np.float32
            or arrays["labels"].dtype != np.int32
            or arrays["expected_outputs"].dtype != np.float32
        ):
            raise ValueError("Expected float32 features and outputs, and int32 labels")
        columns = {f"features_{i}": pa.array(v) for i, v in enumerate(features.T)}
        for key in ("labels", "expected_outputs"):
            columns[key] = pa.array(arrays[key])
    else:
        columns = _array_columns(arrays, metadata)
    schema = pa.schema(
        [pa.field(k, v.type, nullable=False) for k, v in columns.items()],
        metadata=metadata,
    )
    table = pa.table(columns, schema=schema)
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=3,
        use_dictionary=[k for k, v in columns.items() if pa.types.is_string(v.type)],
        row_group_size=max(1, table.num_rows),
        write_statistics=False,
    )


def decode_csi(column: pa.ChunkedArray) -> np.ndarray:
    """View the raw, signed capture bytes without changing subcarrier order."""
    import pyarrow as pa

    if not pa.types.is_fixed_size_binary(column.type) or column.null_count:
        raise ValueError("Expected complete, fixed-size binary CSI rows")
    width = column.type.byte_width
    data = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    return np.frombuffer(
        data.buffers()[1],
        dtype=np.int8,
        count=len(data) * width,
        offset=data.offset * width,
    ).reshape(len(data), width)


def _metadata_mapping(metadata: dict[bytes, bytes], key: bytes) -> dict[str, Any]:
    if key not in metadata:
        raise ValueError(f"Missing Parquet metadata: {key.decode()}")
    value = json.loads(metadata[key])
    if not isinstance(value, dict):
        raise ValueError(f"Invalid Parquet metadata: {key.decode()}")
    return value


def _read_dtypes(metadata: dict[bytes, bytes]) -> dict[str, np.dtype]:
    types = _metadata_mapping(metadata, b"dtypes")
    if not all(isinstance(value, str) for value in types.values()):
        raise ValueError("Invalid Parquet array types")
    try:
        return {key: _checked_dtype(value) for key, value in types.items()}
    except TypeError as exc:
        raise ValueError("Invalid Parquet array types") from exc


def _read_scalars(
    metadata: dict[bytes, bytes], dtypes: dict[str, np.dtype]
) -> dict[str, np.ndarray]:
    scalars = _metadata_mapping(metadata, b"scalars")
    if not scalars.keys() <= dtypes.keys():
        raise ValueError("Missing Parquet scalar types")
    if "csi_target_pps" in scalars and (
        b"csi_target_pps" not in metadata
        or int(metadata[b"csi_target_pps"]) != scalars["csi_target_pps"]
    ):
        raise ValueError("Inconsistent CSI target rate in Parquet metadata")
    return {
        k: np.asarray(bytes.fromhex(v) if dtypes[k].kind == "S" else v, dtype=dtypes[k])
        for k, v in scalars.items()
    }


def read_parquet_scalars(path: str | Path) -> dict[str, np.ndarray]:
    """Read capture metadata without decoding packet columns."""
    import pyarrow.parquet as pq

    metadata = pq.read_schema(path).metadata or {}
    if b"scalars" in metadata:
        return _read_scalars(metadata, _read_dtypes(metadata))
    if b"shapes" in metadata:
        shapes = _metadata_mapping(metadata, b"shapes")
        keys = [k for k, shape in shapes.items() if not shape]
        return read_parquet_arrays(path, columns=keys)
    return {}


def read_parquet_arrays(
    path: str | Path,
    *,
    columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Materialize typed arrays in stored order. CSI normalization belongs to csi_io."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
    metadata = table.schema.metadata or {}
    if b"dtypes" not in metadata or any(c.null_count for c in table.columns):
        raise ValueError(f"Missing array types or incomplete Parquet data in {path}")
    dtypes = _read_dtypes(metadata)
    if b"shapes" in metadata:
        shapes = _metadata_mapping(metadata, b"shapes")
        if shapes.keys() != dtypes.keys() or not set(table.column_names) <= shapes.keys():
            raise ValueError(f"Incomplete cache metadata in {path}")
        arrays = {}
        for key in table.column_names:
            values = table[key][0].values
            if values.null_count:
                raise ValueError(f"Missing values in cached column {key}")
            flat = values.to_numpy(zero_copy_only=False)
            arrays[key] = flat.astype(dtypes[key], copy=False).reshape(shapes[key])
        return arrays
    if dtypes.keys() == {"features", "labels", "expected_outputs"}:
        features = np.column_stack(
            [table[f"features_{i}"].to_numpy() for i in range(table.num_columns - 2)]
        )
        return {
            "features": features,
            "labels": table["labels"].to_numpy(),
            "expected_outputs": table["expected_outputs"].to_numpy(),
        }
    if not set(table.column_names) <= dtypes.keys():
        raise ValueError(f"Missing packet column types in {path}")
    arrays = _read_scalars(metadata, dtypes)
    for key in table.column_names:
        if key == "csi_data":
            arrays[key] = decode_csi(table[key])
        else:
            arrays[key] = table[key].to_numpy().astype(dtypes[key], copy=False)
    return arrays
