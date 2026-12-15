from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
import zipfile

import numpy as np

_CAMERA_MODEL_NUM_PARAMS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]

    def fov_y_deg(self) -> float:
        if self.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            fy = self.params[1]
        else:
            fy = self.params[0]
        return math.degrees(2.0 * math.atan(self.height / (2.0 * max(fy, 1e-6))))


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    qvec_wxyz: tuple[float, float, float, float]
    tvec: tuple[float, float, float]
    camera_id: int
    name: str


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with path.open("rb") as f:
        (num_cameras,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_cameras):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = _CAMERA_MODEL_NUM_PARAMS[model_id]
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            cameras[camera_id] = ColmapCamera(camera_id, model_name, width, height, params)
    return cameras


def read_images_binary(path: Path) -> dict[int, ColmapImage]:
    images: dict[int, ColmapImage] = {}
    with path.open("rb") as f:
        (num_images,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_images):
            image_id = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            camera_id = struct.unpack("<i", f.read(4))[0]

            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")

            (num_points2d,) = struct.unpack("<Q", f.read(8))
            f.seek(num_points2d * 24, 1)

            images[image_id] = ColmapImage(image_id, qvec, tvec, camera_id, name)
    return images


def _quat_wxyz_to_rotmat(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_xyzw(r: np.ndarray) -> tuple[float, float, float, float]:
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / norm, y / norm, z / norm, w / norm)


def colmap_pose_to_viewer_y_up(
    qvec_wxyz: tuple[float, float, float, float],
    tvec: tuple[float, float, float],
) -> tuple[list[float], list[float]]:
    r_wc = _quat_wxyz_to_rotmat(qvec_wxyz)
    t_wc = np.array(tvec, dtype=np.float64)
    c_cv = -(r_wc.T @ t_wc)
    r_cw = r_wc.T

    flip = np.diag([1.0, -1.0, -1.0])
    pos_yup = flip @ c_cv
    r_yup = flip @ r_cw @ flip
    quat_xyzw = _rotmat_to_quat_xyzw(r_yup)
    return [float(pos_yup[0]), float(pos_yup[1]), float(pos_yup[2])], [float(v) for v in quat_xyzw]


def package_memory_scene(
    ply_path: Path,
    sparse_dir: Path,
    output_dir: Path,
    ingest_manifest_path: Path | None = None,
    include_anchor_vantages: bool = False,
    create_zip: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ply_path, output_dir / "scene.ply")

    ingest_by_name: dict[str, dict] = {}
    if ingest_manifest_path is not None and ingest_manifest_path.exists():
        raw_manifest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))
        for entry in raw_manifest.get("images", []):
            ingest_by_name[entry["filename"]] = entry

    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")

    vantage_points: list[dict] = []
    for img in sorted(images.values(), key=lambda x: x.name):
        meta = ingest_by_name.get(img.name, {})
        role = meta.get("role", "source_photo")
        if role != "source_photo" and not include_anchor_vantages:
            continue

        pos, rot_xyzw = colmap_pose_to_viewer_y_up(img.qvec_wxyz, img.tvec)
        cam = cameras[img.camera_id]
        vantage_points.append(
            {
                "id": len(vantage_points),
                "filename": meta.get("original_name", img.name),
                "captured_at": meta.get("captured_at") or "",
                "position": pos,
                "rotation_xyzw": rot_xyzw,
                "fov_y_deg": round(cam.fov_y_deg(), 3),
            }
        )

    vantage_points.sort(key=lambda vp: (vp["captured_at"] == "", vp["captured_at"], vp["filename"]))
    for idx, vp in enumerate(vantage_points):
        vp["id"] = idx

    manifest = {
        "schema_version": 1,
        "coordinate_frame": "opencv_y_down",
        "source_ply": "scene.ply",
        "vantage_points": vantage_points,
    }
    (output_dir / "vantage_points.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    if create_zip:
        zip_path = output_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(output_dir / "scene.ply", arcname=f"{output_dir.name}/scene.ply")
            zf.write(
                output_dir / "vantage_points.json",
                arcname=f"{output_dir.name}/vantage_points.json",
            )
        return zip_path

    return output_dir
