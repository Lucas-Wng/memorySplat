from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
from typing import Iterable

from PIL import ExifTags, Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}

_EXIF_DATE_TAG_IDS = {
    tag_id
    for tag_id, name in ExifTags.TAGS.items()
    if name in ("DateTimeOriginal", "DateTimeDigitized", "DateTime")
}


@dataclass(frozen=True)
class IngestConfig:
    max_edge: int = 1600
    jpeg_quality: int = 95
    walkthrough_fps: float = 2.0


@dataclass(frozen=True)
class IngestedImage:
    filename: str
    original_name: str
    role: str
    captured_at: str | None
    width: int
    height: int


def _register_heif_if_available() -> None:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass


def _parse_exif_timestamp(image: Image.Image) -> str | None:
    exif = image.getexif()
    if not exif:
        return None

    exif_sub = exif.get_ifd(ExifTags.IFD.Exif)
    for source in (exif_sub, exif):
        for tag_id in _EXIF_DATE_TAG_IDS:
            raw = source.get(tag_id)
            if isinstance(raw, str) and raw.strip():
                try:
                    dt = datetime.strptime(raw.strip(), "%Y:%m:%d %H:%M:%S")
                    return dt.isoformat()
                except ValueError:
                    return raw.strip()
    return None


def _collect_files(directory: Path, extensions: set[str]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )


def _resize_if_needed(img: Image.Image, max_edge: int) -> Image.Image:
    if max_edge <= 0:
        return img
    w, h = img.size
    longest = max(w, h)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)


def _extract_walkthrough_frames(
    video_paths: Iterable[Path],
    output_dir: Path,
    fps: float,
) -> list[Path]:
    extracted: list[Path] = []
    videos = list(video_paths)
    if not videos:
        return extracted

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to extract frames from an Anchor Walkthrough video")

    tmp_dir = output_dir / "_walkthrough_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for vid_idx, video_path in enumerate(videos):
        pattern = tmp_dir / f"v{vid_idx:02d}_%05d.jpg"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps}",
                "-q:v",
                "2",
                str(pattern),
            ],
            check=True,
        )
    extracted = sorted(tmp_dir.glob("*.jpg"))
    return extracted


def ingest_capture_set(
    capture_dir: Path,
    work_dir: Path,
    config: IngestConfig = IngestConfig(),
) -> list[IngestedImage]:
    _register_heif_if_available()

    photos_dir = capture_dir / "photos" if (capture_dir / "photos").is_dir() else capture_dir
    source_photos = _collect_files(photos_dir, IMAGE_EXTENSIONS)

    walkthrough_dir = capture_dir / "walkthrough"
    walkthrough_videos = _collect_files(capture_dir, VIDEO_EXTENSIONS)
    if walkthrough_dir.is_dir():
        walkthrough_videos.extend(_collect_files(walkthrough_dir, VIDEO_EXTENSIONS))
        walkthrough_images = _collect_files(walkthrough_dir, IMAGE_EXTENSIONS)
    else:
        walkthrough_images = []

    images_out_dir = work_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[IngestedImage] = []

    def process_image(src: Path, out_name: str, role: str) -> None:
        with Image.open(src) as raw_img:
            captured_at = _parse_exif_timestamp(raw_img) if role == "source_photo" else None
            oriented = ImageOps.exif_transpose(raw_img).convert("RGB")
            resized = _resize_if_needed(oriented, config.max_edge)
            dst = images_out_dir / out_name
            resized.save(dst, format="JPEG", quality=config.jpeg_quality)
            manifest.append(
                IngestedImage(
                    filename=out_name,
                    original_name=src.name,
                    role=role,
                    captured_at=captured_at,
                    width=resized.width,
                    height=resized.height,
                )
            )

    for idx, photo_path in enumerate(source_photos):
        process_image(photo_path, f"photo_{idx:05d}.jpg", "source_photo")

    extracted_frames = _extract_walkthrough_frames(
        walkthrough_videos, work_dir, config.walkthrough_fps
    )
    anchor_inputs = walkthrough_images + extracted_frames
    for idx, anchor_path in enumerate(anchor_inputs):
        process_image(anchor_path, f"anchor_{idx:05d}.jpg", "anchor_walkthrough")

    tmp_walkthrough = work_dir / "_walkthrough_raw"
    if tmp_walkthrough.exists():
        shutil.rmtree(tmp_walkthrough)

    manifest_path = work_dir / "ingest_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "images": [asdict(item) for item in manifest],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest
