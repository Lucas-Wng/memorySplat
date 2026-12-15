from __future__ import annotations

import argparse
from pathlib import Path

from memorysplat_pipeline.ingest import IngestConfig, ingest_capture_set
from memorysplat_pipeline.package import package_memory_scene
from memorysplat_pipeline.sfm import run_hloc_sfm
from memorysplat_pipeline.train import TrainConfig, run_gsplat_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memorysplat-pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest")
    p_ingest.add_argument("--capture-dir", type=Path, required=True)
    p_ingest.add_argument("--work-dir", type=Path, required=True)
    p_ingest.add_argument("--max-edge", type=int, default=1600)
    p_ingest.add_argument("--walkthrough-fps", type=float, default=2.0)

    p_sfm = sub.add_parser("sfm")
    p_sfm.add_argument("--work-dir", type=Path, required=True)
    p_sfm.add_argument("--max-exhaustive", type=int, default=250)

    p_train = sub.add_parser("train")
    p_train.add_argument("--work-dir", type=Path, required=True)
    p_train.add_argument("--gsplat-repo", type=Path, required=True)
    p_train.add_argument("--iterations", type=int, default=30000)
    p_train.add_argument("--data-factor", type=int, default=1)

    p_pack = sub.add_parser("package")
    p_pack.add_argument("--ply", type=Path, required=True)
    p_pack.add_argument("--sparse-dir", type=Path, required=True)
    p_pack.add_argument("--output-dir", type=Path, required=True)
    p_pack.add_argument("--ingest-manifest", type=Path, default=None)
    p_pack.add_argument("--zip", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("--capture-dir", type=Path, required=True)
    p_run.add_argument("--work-dir", type=Path, required=True)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--gsplat-repo", type=Path, required=True)
    p_run.add_argument("--max-edge", type=int, default=1600)
    p_run.add_argument("--walkthrough-fps", type=float, default=2.0)
    p_run.add_argument("--iterations", type=int, default=30000)
    p_run.add_argument("--data-factor", type=int, default=1)
    p_run.add_argument("--zip", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "ingest":
        items = ingest_capture_set(
            args.capture_dir,
            args.work_dir,
            IngestConfig(max_edge=args.max_edge, walkthrough_fps=args.walkthrough_fps),
        )
        print(f"Ingested {len(items)} images into {args.work_dir / 'images'}")
        return 0

    if args.command == "sfm":
        report = run_hloc_sfm(
            args.work_dir / "images",
            args.work_dir,
            max_exhaustive=args.max_exhaustive,
        )
        print(
            f"Registered {report.registered_images}/{report.total_images} images "
            f"({report.num_points3d} sparse points)"
        )
        if report.recommend_anchor_walkthrough:
            print("Warning: fewer than 50% of images registered; consider adding an Anchor Walkthrough.")
        return 0

    if args.command == "train":
        ply_path = run_gsplat_training(
            args.work_dir,
            args.work_dir / "gsplat_out",
            args.gsplat_repo,
            TrainConfig(iterations=args.iterations, data_factor=args.data_factor),
        )
        print(f"Exported raw splat to {ply_path}")
        return 0

    if args.command == "package":
        result = package_memory_scene(
            args.ply,
            args.sparse_dir,
            args.output_dir,
            ingest_manifest_path=args.ingest_manifest,
            create_zip=args.zip,
        )
        print(f"Packaged Memory Scene at {result}")
        return 0

    if args.command == "run":
        ingest_capture_set(
            args.capture_dir,
            args.work_dir,
            IngestConfig(max_edge=args.max_edge, walkthrough_fps=args.walkthrough_fps),
        )
        report = run_hloc_sfm(args.work_dir / "images", args.work_dir)
        print(f"Registered {report.registered_images}/{report.total_images} images")
        ply_path = run_gsplat_training(
            args.work_dir,
            args.work_dir / "gsplat_out",
            args.gsplat_repo,
            TrainConfig(iterations=args.iterations, data_factor=args.data_factor),
        )
        result = package_memory_scene(
            ply_path,
            report.sparse_dir,
            args.output_dir,
            ingest_manifest_path=args.work_dir / "ingest_manifest.json",
            create_zip=args.zip,
        )
        print(f"Memory Scene ready at {result}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
