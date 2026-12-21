from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class TrainConfig:
    iterations: int = 30000
    data_factor: int = 1
    sh_degree: int = 3
    strategy: str = "default"


def run_gsplat_training(
    colmap_dir: Path,
    result_dir: Path,
    gsplat_repo_dir: Path,
    config: TrainConfig = TrainConfig(),
) -> Path:
    trainer_script = gsplat_repo_dir / "examples" / "simple_trainer.py"
    if not trainer_script.exists():
        raise FileNotFoundError(f"gsplat simple_trainer.py not found at {trainer_script}")

    result_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(trainer_script),
        config.strategy,
        "--data_dir",
        str(colmap_dir),
        "--result_dir",
        str(result_dir),
        "--data_factor",
        str(config.data_factor),
        "--max_steps",
        str(config.iterations),
        "--sh_degree",
        str(config.sh_degree),
        "--save_ply",
        "--ply_steps",
        str(config.iterations),
        "--disable_viewer",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    retcode = proc.wait()
    if retcode != 0:
        raise subprocess.CalledProcessError(retcode, cmd)

    ply_candidates = sorted(result_dir.rglob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ply_candidates:
        raise RuntimeError(f"gsplat finished but no .ply output was found under {result_dir}")
    return ply_candidates[0]
