# MemorySplat

Turn candid photographs taken inside a room over the course of a night into an interactive, dreamlike 3D Gaussian splat space.

See [GLOSSARY.md](GLOSSARY.md) for domain terminology and [docs/adr/](docs/adr/) for key architectural decisions.

## Repository Layout

- `viewer/` — Native C++20 / Vulkan 1.3+ / Slang real-time 3D Gaussian Splatting **Viewer** (with a portable core and WGSL-checked Slang shaders for future browser porting).
- `pipeline/` — Offline Python **Reconstruction Pipeline** (`hloc` SuperPoint+LightGlue + raw unmasked `gsplat`) and turnkey Google Colab CUDA notebook (`pipeline/notebooks/reconstruct_memory_scene.ipynb`).
- `docs/adr/` — Architecture Decision Records.

## Quickstart: Native Viewer (macOS / Vulkan)

```bash
cmake -S viewer -B viewer/build -DCMAKE_BUILD_TYPE=Release
cmake --build viewer/build --target memorysplat_viewer -j
./viewer/build/memorysplat_viewer --procedural
```

Open a reconstructed **Memory Scene** bundle or any standard 3DGS `.ply`:

```bash
./viewer/build/memorysplat_viewer /path/to/my_night_room
./viewer/build/memorysplat_viewer /path/to/scene.ply --z-up
./viewer/build/memorysplat_viewer /path/to/scene.ply --flip-y-down
```

**Controls:** Move mouse to look freely, `WASD` move, `Q`/`E` down/up, scroll wheel to adjust speed, `Shift` to boost, `F` to inspect the hovered splat's top-3 source photos (`1`/`2`/`3` to fly to them), `[` / `]` to fly between **Vantage Points**, `Tab` or `H` to toggle the HUD, `Esc` to release cursor (press `Esc` again to quit; click viewport to re-capture).

## Quickstart: Offline Reconstruction (Google Colab)

1. Put a **Capture Set** in Google Drive under `memorySplat/captures/<scene_name>/photos/` (optionally add an **Anchor Walkthrough** video as `walkthrough.mp4`).
2. Open `pipeline/notebooks/reconstruct_memory_scene.ipynb` in Google Colab with an NVIDIA L4 or A100 runtime.
3. Run all cells to generate `<scene_name>.zip` containing `scene.ply` and `vantage_points.json`, unzip locally, and launch `memorysplat_viewer`.

## Tests & Portability Checks

```bash
# C++ unit tests + SPIR-V and WGSL shader portability verification
cmake -S viewer -B viewer/build -DCMAKE_BUILD_TYPE=Debug
cmake --build viewer/build --target memorysplat_tests check_shaders_wgsl -j
ctest --test-dir viewer/build --output-on-failure

# Python pipeline unit tests
python3 -m venv pipeline/.venv
pipeline/.venv/bin/pip install -e "pipeline[dev]"
pipeline/.venv/bin/pytest pipeline/tests -v
```
