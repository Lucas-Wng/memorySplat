from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

SPLAT_SOURCES_MAGIC = b"MSRC"
SPLAT_SOURCES_VERSION = 1
SPLAT_SOURCES_TOP_K = 3
INVALID_IMAGE_ID = 0xFFFF

_PLY_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "float": ("<f4", 4),
    "float32": ("<f4", 4),
    "double": ("<f8", 8),
    "float64": ("<f8", 8),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "ushort": ("<u2", 2),
    "uint16": ("<u2", 2),
    "short": ("<i2", 2),
    "int16": ("<i2", 2),
    "uint": ("<u4", 4),
    "uint32": ("<u4", 4),
    "int": ("<i4", 4),
    "int32": ("<i4", 4),
}


@dataclass(frozen=True)
class AttributionCamera:
    vantage_id: int
    camtoworld: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def read_ply_positions(ply_path: Path) -> np.ndarray:
    with ply_path.open("rb") as f:
        magic = f.readline().decode("utf-8", errors="ignore").strip()
        if magic != "ply":
            raise ValueError(f"Invalid PLY file: {ply_path}")

        is_binary_le = False
        is_ascii = False
        in_vertex = False
        vertex_count = 0
        properties: list[tuple[str, str, int]] = []
        offset = 0

        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {ply_path}")
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                is_binary_le = parts[1] == "binary_little_endian"
                is_ascii = parts[1] == "ascii"
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                dtype_str, size = _PLY_DTYPE_MAP[parts[1]]
                properties.append((parts[2], dtype_str, offset))
                offset += size

        if vertex_count == 0:
            return np.zeros((0, 3), dtype=np.float32)

        prop_map = {name: (dtype_str, off) for name, dtype_str, off in properties}
        if is_binary_le:
            stride = offset
            raw = np.frombuffer(f.read(vertex_count * stride), dtype=np.uint8)
            if raw.size < vertex_count * stride:
                raise ValueError(f"Truncated binary PLY payload: {ply_path}")
            rows = raw.reshape(vertex_count, stride)
            xyz = np.empty((vertex_count, 3), dtype=np.float32)
            for axis, name in enumerate(("x", "y", "z")):
                dtype_str, prop_off = prop_map[name]
                prop_size = np.dtype(dtype_str).itemsize
                col = np.ascontiguousarray(rows[:, prop_off : prop_off + prop_size])
                xyz[:, axis] = col.view(dtype_str).reshape(vertex_count).astype(np.float32)
            return xyz

        if is_ascii:
            prop_indices = {name: idx for idx, (name, _, _) in enumerate(properties)}
            ix, iy, iz = prop_indices["x"], prop_indices["y"], prop_indices["z"]
            xyz = np.empty((vertex_count, 3), dtype=np.float32)
            for i in range(vertex_count):
                vals = f.readline().decode("utf-8").split()
                xyz[i, 0] = float(vals[ix])
                xyz[i, 1] = float(vals[iy])
                xyz[i, 2] = float(vals[iz])
            return xyz

        raise ValueError(f"Unsupported PLY format in {ply_path}")


def compute_top_k_sources(
    positions: np.ndarray,
    cameras: list[AttributionCamera],
    top_k: int = SPLAT_SOURCES_TOP_K,
    min_depth: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    num_splats = int(positions.shape[0])
    top_ids = np.full((num_splats, top_k), INVALID_IMAGE_ID, dtype=np.uint16)
    top_scores = np.zeros((num_splats, top_k), dtype=np.float32)

    if num_splats == 0 or not cameras:
        return top_ids, np.zeros((num_splats, top_k), dtype=np.uint8)

    xyz = np.asarray(positions, dtype=np.float32)

    for cam in cameras:
        c2w = np.asarray(cam.camtoworld, dtype=np.float32)
        cam_pos = c2w[:3, 3]
        r_cw = c2w[:3, :3]

        p_cam = (xyz - cam_pos) @ r_cw
        z = p_cam[:, 2]
        valid = z > min_depth
        if not np.any(valid):
            continue

        idx = np.flatnonzero(valid)
        pc = p_cam[idx]
        inv_z = 1.0 / pc[:, 2]
        u = cam.fx * pc[:, 0] * inv_z + cam.cx
        v = cam.fy * pc[:, 1] * inv_z + cam.cy

        in_bounds = (u >= 0.0) & (u < float(cam.width)) & (v >= 0.0) & (v < float(cam.height))
        if not np.any(in_bounds):
            continue

        idx = idx[in_bounds]
        inv_z = inv_z[in_bounds]
        u = u[in_bounds]
        v = v[in_bounds]

        dx = (u - cam.cx) / max(cam.width * 0.5, 1.0)
        dy = (v - cam.cy) / max(cam.height * 0.5, 1.0)
        center_weight = np.clip(1.0 - 0.35 * (dx * dx + dy * dy), 0.15, 1.0)
        scores = (cam.fx * cam.fy) * (inv_z * inv_z) * center_weight

        cur_min_slot = np.argmin(top_scores[idx], axis=1)
        cur_min_val = top_scores[idx, cur_min_slot]
        better = scores > cur_min_val
        if np.any(better):
            b_idx = idx[better]
            b_slot = cur_min_slot[better]
            top_scores[b_idx, b_slot] = scores[better]
            top_ids[b_idx, b_slot] = np.uint16(cam.vantage_id)

    order = np.argsort(-top_scores, axis=1)
    row_indices = np.arange(num_splats)[:, None]
    top_ids = top_ids[row_indices, order]
    top_scores = top_scores[row_indices, order]

    score_sum = top_scores.sum(axis=1, keepdims=True)
    has_any = score_sum[:, 0] > 0.0
    weights = np.zeros((num_splats, top_k), dtype=np.uint8)
    if np.any(has_any):
        norm = np.round((top_scores[has_any] / score_sum[has_any]) * 255.0)
        weights[has_any] = np.clip(norm, 0, 255).astype(np.uint8)
    top_ids[top_scores <= 0.0] = INVALID_IMAGE_ID

    return top_ids, weights


def write_splat_sources_binary(
    output_path: Path,
    top_ids: np.ndarray,
    weights: np.ndarray,
) -> Path:
    num_splats = int(top_ids.shape[0])
    top_k = int(top_ids.shape[1])
    if top_k != SPLAT_SOURCES_TOP_K:
        raise ValueError(f"Expected top_k={SPLAT_SOURCES_TOP_K}, got {top_k}")

    record_dtype = np.dtype(
        [
            ("ids", "<u2", (3,)),
            ("pad0", "<u2"),
            ("weights", "u1", (3,)),
            ("pad1", "u1"),
        ]
    )
    records = np.zeros(num_splats, dtype=record_dtype)
    if num_splats > 0:
        records["ids"] = top_ids.astype("<u2", copy=False)
        records["weights"] = weights.astype("u1", copy=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(
            struct.pack(
                "<4sIII",
                SPLAT_SOURCES_MAGIC,
                SPLAT_SOURCES_VERSION,
                num_splats,
                top_k,
            )
        )
        f.write(records.tobytes())
    return output_path


def read_splat_sources_binary(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        magic, version, num_splats, top_k = struct.unpack("<4sIII", f.read(16))
        if magic != SPLAT_SOURCES_MAGIC or version != SPLAT_SOURCES_VERSION or top_k != SPLAT_SOURCES_TOP_K:
            raise ValueError(f"Invalid splat_sources.bin header in {path}")
        record_dtype = np.dtype(
            [
                ("ids", "<u2", (3,)),
                ("pad0", "<u2"),
                ("weights", "u1", (3,)),
                ("pad1", "u1"),
            ]
        )
        records = np.frombuffer(f.read(num_splats * record_dtype.itemsize), dtype=record_dtype)
        return records["ids"].copy(), records["weights"].copy()
