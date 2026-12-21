from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image

from memorysplat_pipeline.attribute import (
    AttributionCamera,
    INVALID_IMAGE_ID,
    compute_top_k_sources,
    read_splat_sources_binary,
    write_splat_sources_binary,
)
from memorysplat_pipeline.ingest import IngestConfig, ingest_capture_set
from memorysplat_pipeline.package import (
    colmap_pose_to_viewer_y_up,
    package_memory_scene,
    read_cameras_binary,
    read_images_binary,
    z_up_camtoworld_to_viewer_y_up,
)


def _write_synthetic_colmap_sparse(sparse_dir: Path) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)

    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 1, 1600, 1200))
        f.write(struct.pack("<4d", 1000.0, 1000.0, 800.0, 600.0))

    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))

        f.write(struct.pack("<i", 1))
        f.write(struct.pack("<4d", 1.0, 0.0, 0.0, 0.0))
        f.write(struct.pack("<3d", 0.0, -1.5, 2.0))
        f.write(struct.pack("<i", 1))
        f.write(b"photo_00000.jpg\x00")
        f.write(struct.pack("<Q", 0))

        f.write(struct.pack("<i", 2))
        f.write(struct.pack("<4d", 1.0, 0.0, 0.0, 0.0))
        f.write(struct.pack("<3d", 1.0, 0.0, 0.0))
        f.write(struct.pack("<i", 1))
        f.write(b"anchor_00000.jpg\x00")
        f.write(struct.pack("<Q", 0))


def test_ingest_normalizes_orientation_resizes_and_reads_exif(tmp_path: Path) -> None:
    capture_dir = tmp_path / "capture"
    photos_dir = capture_dir / "photos"
    photos_dir.mkdir(parents=True)

    img = Image.new("RGB", (2400, 1200), color=(120, 80, 40))
    exif = img.getexif()
    exif[36867] = "2026:12:14 23:15:42"
    img.save(photos_dir / "IMG_1001.jpg", exif=exif)

    work_dir = tmp_path / "work"
    manifest = ingest_capture_set(capture_dir, work_dir, IngestConfig(max_edge=1200))

    assert len(manifest) == 1
    assert manifest[0].filename == "photo_00000.jpg"
    assert manifest[0].original_name == "IMG_1001.jpg"
    assert manifest[0].role == "source_photo"
    assert manifest[0].captured_at == "2026-12-14T23:15:42"
    assert manifest[0].width == 1200
    assert manifest[0].height == 600
    assert (work_dir / "images" / "photo_00000.jpg").exists()
    assert (work_dir / "ingest_manifest.json").exists()


def test_colmap_pose_conversion_preserves_forward_and_up_vectors() -> None:
    angle = math.radians(90.0)
    q_wxyz = (math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0)
    t_wc = (0.0, 0.0, 0.0)

    pos_yup, quat_xyzw = colmap_pose_to_viewer_y_up(q_wxyz, t_wc)
    assert np.allclose(pos_yup, [0.0, 0.0, 0.0], atol=1e-6)

    x, y, z, w = quat_xyzw
    r = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )
    forward = r @ np.array([0.0, 0.0, -1.0])
    up = r @ np.array([0.0, 1.0, 0.0])
    assert np.allclose(forward, [-1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(up, [0.0, 1.0, 0.0], atol=1e-6)


def test_package_memory_scene_filters_anchors_and_creates_zip(tmp_path: Path) -> None:
    sparse_dir = tmp_path / "sparse" / "0"
    _write_synthetic_colmap_sparse(sparse_dir)

    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    assert len(cameras) == 1
    assert len(images) == 2

    manifest_path = tmp_path / "ingest_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "images": [
                    {
                        "filename": "photo_00000.jpg",
                        "original_name": "IMG_4812.jpg",
                        "role": "source_photo",
                        "captured_at": "2026-12-14T22:14:03",
                        "width": 1600,
                        "height": 1200,
                    },
                    {
                        "filename": "anchor_00000.jpg",
                        "original_name": "v00_00001.jpg",
                        "role": "anchor_walkthrough",
                        "captured_at": None,
                        "width": 1600,
                        "height": 1200,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    ply_path = tmp_path / "raw.ply"
    ply_path.write_bytes(b"ply\nformat binary_little_endian 1.0\nend_header\n")

    out_dir = tmp_path / "night_room"
    zip_path = package_memory_scene(
        ply_path,
        sparse_dir,
        out_dir,
        ingest_manifest_path=manifest_path,
        include_anchor_vantages=False,
        create_zip=True,
    )

    assert zip_path.exists()
    bundle = json.loads((out_dir / "vantage_points.json").read_text(encoding="utf-8"))
    assert bundle["schema_version"] == 1
    assert bundle["coordinate_frame"] == "opencv_y_down"
    assert len(bundle["vantage_points"]) == 1
    vp = bundle["vantage_points"][0]
    assert vp["filename"] == "IMG_4812.jpg"
    assert vp["captured_at"] == "2026-12-14T22:14:03"
    assert np.allclose(vp["position"], [0.0, -1.5, 2.0], atol=1e-5)

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "night_room/scene.ply" in names
        assert "night_room/vantage_points.json" in names


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "reconstruct_memory_scene.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_splat_attribution_top3_and_binary_roundtrip(tmp_path: Path) -> None:
    positions = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -5.0],
        ],
        dtype=np.float32,
    )
    cameras = [
        AttributionCamera(0, np.eye(4, dtype=np.float64), 800.0, 800.0, 400.0, 300.0, 800, 600),
        AttributionCamera(
            1,
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            800.0,
            800.0,
            400.0,
            300.0,
            800,
            600,
        ),
        AttributionCamera(
            2,
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.1],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            800.0,
            800.0,
            400.0,
            300.0,
            800,
            600,
        ),
    ]

    top_ids, weights = compute_top_k_sources(positions, cameras)
    assert list(top_ids[0]) == [1, 0, 2]
    assert weights[0, 0] > weights[0, 1] > weights[0, 2] > 0
    assert list(top_ids[1]) == [INVALID_IMAGE_ID, INVALID_IMAGE_ID, INVALID_IMAGE_ID]
    assert list(weights[1]) == [0, 0, 0]

    bin_path = write_splat_sources_binary(tmp_path / "splat_sources.bin", top_ids, weights)
    loaded_ids, loaded_weights = read_splat_sources_binary(bin_path)
    assert np.array_equal(loaded_ids, top_ids)
    assert np.array_equal(loaded_weights, weights)


def test_z_up_camtoworld_to_viewer_y_up_identity_facing_plus_y() -> None:
    c2w = np.array(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, -1.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pos, quat_xyzw = z_up_camtoworld_to_viewer_y_up(c2w)
    assert np.allclose(pos, [1.0, 3.0, -2.0], atol=1e-6)
    assert np.allclose(quat_xyzw, [0.0, 0.0, 0.0, 1.0], atol=1e-6)
