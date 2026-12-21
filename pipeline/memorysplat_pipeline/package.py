from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image

from memorysplat_pipeline.attribute import (
    AttributionCamera,
    compute_top_k_sources,
    read_ply_positions,
    write_splat_sources_binary,
)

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

    def intrinsics(self) -> tuple[float, float, float, float]:
        if self.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            return self.params[0], self.params[1], self.params[2], self.params[3]
        return self.params[0], self.params[0], self.params[1], self.params[2]

    def fov_y_deg(self) -> float:
        _, fy, _, _ = self.intrinsics()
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


def z_up_camtoworld_to_viewer_y_up(
    camtoworld: np.ndarray,
) -> tuple[list[float], list[float]]:
    r_z2y = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    cv_to_gl = np.diag([1.0, -1.0, -1.0])
    r_cw = np.asarray(camtoworld[:3, :3], dtype=np.float64)
    pos_zup = np.asarray(camtoworld[:3, 3], dtype=np.float64)
    pos_yup = r_z2y @ pos_zup
    r_yup = r_z2y @ r_cw @ cv_to_gl
    quat_xyzw = _rotmat_to_quat_xyzw(r_yup)
    return [float(pos_yup[0]), float(pos_yup[1]), float(pos_yup[2])], [float(v) for v in quat_xyzw]


def _load_gsplat_normalized_cameras(
    colmap_work_dir: Path,
    gsplat_repo_dir: Path,
    data_factor: int = 1,
) -> dict[str, tuple[np.ndarray, float, float, float, float, int, int]]:
    examples_dir = str(gsplat_repo_dir / "examples")
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from datasets.colmap import Parser\n"
        "p = Parser(data_dir=sys.argv[1], factor=int(sys.argv[2]), normalize=True, test_every=8)\n"
        "out = {}\n"
        "for i, name in enumerate(p.image_names):\n"
        "    cid = p.camera_ids[i]\n"
        "    k = p.Ks_dict[cid]\n"
        "    w, h = p.imsize_dict[cid]\n"
        "    out[Path(name).name] = [p.camtoworlds[i].tolist(), float(k[0,0]), float(k[1,1]), float(k[0,2]), float(k[1,2]), int(w), int(h)]\n"
        "print(json.dumps(out))\n"
    )
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{examples_dir}:{existing_py}" if existing_py else examples_dir
    proc = subprocess.run(
        [sys.executable, "-c", script, str(colmap_work_dir), str(data_factor)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        name: (
            np.asarray(vals[0], dtype=np.float64),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
            float(vals[4]),
            int(vals[5]),
            int(vals[6]),
        )
        for name, vals in raw.items()
    }


def _write_thumbnail(src_path: Path, dst_path: Path, max_edge: int) -> bool:
    if not src_path.exists():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if max_edge > 0 and longest > max_edge:
            scale = max_edge / float(longest)
            rgb = rgb.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
        rgb.save(dst_path, format="JPEG", quality=82)
    return True


def package_memory_scene(
    ply_path: Path,
    sparse_dir: Path,
    output_dir: Path,
    ingest_manifest_path: Path | None = None,
    include_anchor_vantages: bool = False,
    create_zip: bool = False,
    colmap_work_dir: Path | None = None,
    gsplat_repo_dir: Path | None = None,
    images_dir: Path | None = None,
    data_factor: int = 1,
    thumbnail_max_edge: int = 512,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ply_path, output_dir / "scene.ply")

    ingest_by_name: dict[str, dict] = {}
    if ingest_manifest_path is not None and ingest_manifest_path.exists():
        raw_manifest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))
        for entry in raw_manifest.get("images", []):
            ingest_by_name[entry["filename"]] = entry

    gsplat_cams: dict[str, tuple[np.ndarray, float, float, float, float, int, int]] | None = None
    if gsplat_repo_dir is not None and colmap_work_dir is not None:
        gsplat_cams = _load_gsplat_normalized_cameras(
            colmap_work_dir,
            gsplat_repo_dir,
            data_factor=data_factor,
        )

    coordinate_frame = "z_up" if gsplat_cams is not None else "opencv_y_down"
    if images_dir is None and colmap_work_dir is not None and (colmap_work_dir / "images").is_dir():
        images_dir = colmap_work_dir / "images"

    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")

    raw_records: list[tuple[dict, AttributionCamera, str]] = []
    for img in sorted(images.values(), key=lambda x: x.name):
        meta = ingest_by_name.get(img.name, {})
        role = meta.get("role", "source_photo")
        if role != "source_photo" and not include_anchor_vantages:
            continue

        if gsplat_cams is not None:
            cam_info = gsplat_cams.get(img.name)
            if cam_info is None:
                continue
            c2w, fx, fy, cx, cy, width, height = cam_info
            pos, rot_xyzw = z_up_camtoworld_to_viewer_y_up(c2w)
            fov_y_deg = math.degrees(2.0 * math.atan(height / (2.0 * max(fy, 1e-6))))
        else:
            pos, rot_xyzw = colmap_pose_to_viewer_y_up(img.qvec_wxyz, img.tvec)
            cam = cameras[img.camera_id]
            fx, fy, cx, cy = cam.intrinsics()
            width, height = cam.width, cam.height
            fov_y_deg = cam.fov_y_deg()
            r_wc = _quat_wxyz_to_rotmat(img.qvec_wxyz)
            t_wc = np.array(img.tvec, dtype=np.float64)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = r_wc.T
            c2w[:3, 3] = -(r_wc.T @ t_wc)

        vp_dict = {
            "id": 0,
            "filename": meta.get("original_name", img.name),
            "captured_at": meta.get("captured_at") or "",
            "position": pos,
            "rotation_xyzw": rot_xyzw,
            "fov_y_deg": round(fov_y_deg, 3),
        }
        attr_cam = AttributionCamera(
            vantage_id=0,
            camtoworld=c2w,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
        )
        raw_records.append((vp_dict, attr_cam, img.name))

    raw_records.sort(key=lambda item: (item[0]["captured_at"] == "", item[0]["captured_at"], item[0]["filename"]))

    vantage_points: list[dict] = []
    attr_cameras: list[AttributionCamera] = []
    thumbnail_files: list[Path] = []
    for idx, (vp_dict, attr_cam, ingested_name) in enumerate(raw_records):
        vp_dict["id"] = idx
        if images_dir is not None:
            rel_thumb = f"thumbnails/vp_{idx:05d}.jpg"
            dst_thumb = output_dir / rel_thumb
            if _write_thumbnail(images_dir / ingested_name, dst_thumb, thumbnail_max_edge):
                vp_dict["thumbnail"] = rel_thumb
                thumbnail_files.append(dst_thumb)
        vantage_points.append(vp_dict)
        attr_cameras.append(
            AttributionCamera(
                vantage_id=idx,
                camtoworld=attr_cam.camtoworld,
                fx=attr_cam.fx,
                fy=attr_cam.fy,
                cx=attr_cam.cx,
                cy=attr_cam.cy,
                width=attr_cam.width,
                height=attr_cam.height,
            )
        )

    splat_sources_file: Path | None = None
    positions = read_ply_positions(ply_path)
    if positions.shape[0] > 0 and attr_cameras:
        top_ids, weights = compute_top_k_sources(positions, attr_cameras)
        splat_sources_file = write_splat_sources_binary(
            output_dir / "splat_sources.bin",
            top_ids,
            weights,
        )

    manifest = {
        "schema_version": 1,
        "coordinate_frame": coordinate_frame,
        "source_ply": "scene.ply",
        "vantage_points": vantage_points,
    }
    if splat_sources_file is not None:
        manifest["splat_sources"] = splat_sources_file.name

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
            if splat_sources_file is not None:
                zf.write(
                    splat_sources_file,
                    arcname=f"{output_dir.name}/{splat_sources_file.name}",
                )
            for thumb in thumbnail_files:
                rel = thumb.relative_to(output_dir).as_posix()
                zf.write(thumb, arcname=f"{output_dir.name}/{rel}")
        return zip_path

    return output_dir
