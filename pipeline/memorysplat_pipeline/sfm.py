from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SfmReport:
    total_images: int
    registered_images: int
    num_points3d: int
    sparse_dir: Path
    recommend_anchor_walkthrough: bool


def run_hloc_sfm(
    images_dir: Path,
    sfm_dir: Path,
    max_exhaustive: int = 250,
    retrieval_top_k: int = 50,
) -> SfmReport:
    from hloc import (
        extract_features,
        match_features,
        pairs_from_exhaustive,
        pairs_from_retrieval,
        reconstruction,
    )

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file())
    total_images = len(image_paths)
    if total_images < 3:
        raise RuntimeError(f"Need at least 3 images for SfM, found {total_images}")

    sfm_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = sfm_dir / "pairs.txt"
    feature_conf = extract_features.confs["superpoint_aachen"]
    matcher_conf = match_features.confs["superpoint+lightglue"]

    if total_images <= max_exhaustive:
        pairs_from_exhaustive.main(pairs_path, image_list=[p.name for p in image_paths])
    else:
        retrieval_conf = extract_features.confs["netvlad"]
        retrieval_path = extract_features.main(retrieval_conf, images_dir, sfm_dir)
        pairs_from_retrieval.main(retrieval_path, pairs_path, num_matched=retrieval_top_k)

    feature_path = extract_features.main(feature_conf, images_dir, sfm_dir)
    match_path = match_features.main(matcher_conf, pairs_path, feature_conf["output"], sfm_dir)

    sparse_model_dir = sfm_dir / "sparse" / "0"
    sparse_model_dir.mkdir(parents=True, exist_ok=True)

    model = reconstruction.main(
        sparse_model_dir,
        images_dir,
        pairs_path,
        feature_path,
        match_path,
    )

    registered = len(model.images) if model is not None else 0
    num_points = len(model.points3D) if model is not None else 0
    return SfmReport(
        total_images=total_images,
        registered_images=registered,
        num_points3d=num_points,
        sparse_dir=sparse_model_dir,
        recommend_anchor_walkthrough=(registered < total_images * 0.5),
    )
