# Decoupled Colab CUDA Pipeline and Local Vulkan Viewer

Development happens on an Apple Silicon Mac (M2 Pro, 16 GB unified memory, no local NVIDIA CUDA), while Google AI Pro provides access to Colab CUDA GPUs (T4 / L4 / A100). We decouple the offline **Reconstruction Pipeline** (`pipeline/`, running `hloc` + `gsplat` on Colab CUDA) from the native C++20/Vulkan **Viewer** (`viewer/`, running locally on macOS via MoltenVK) across a plain file-based **Memory Scene** bundle (`scene.ply` with SH degree 3 + `vantage_points.json`).

## Considered Options

- **Local Apple Silicon reconstruction (`Brush` / `OpenSplat`)**: Eliminates cloud handoff, but limits access to CUDA-first learned SfM (`hloc` SuperPoint+LightGlue) and fast `gsplat` experimentation on large photo sets.
- **Custom differentiable 3DGS trainer in C++/Vulkan**: Significant research overhead that delays building the interactive **Viewer** and real-world scene iteration.
