# Portable RHI Boundary and WGSL-Compatible Slang Shaders

We are building the native desktop **Viewer** in C++20 and Vulkan 1.3/1.4 while keeping a future browser port practical. We separate all scene loading, data structures, and camera logic into a platform-agnostic C++20 core behind a thin `ISplatRenderer` interface, implement a native Vulkan backend first (running via MoltenVK on macOS), and author shaders in Slang restricted to WGSL-compatible constructs (`<= 16 KB` workgroup shared memory, no raw subgroup intrinsics, no shader `bufferDeviceAddress`).

## Considered Options

- **Direct Vulkan everywhere**: Faster initial wiring, but couples scene/app code to Vulkan handles and makes a future browser port a full rewrite.
- **Dawn / WebGPU C++ from day one**: Single API for desktop and Emscripten, but sacrifices writing and tuning native Vulkan directly.

## Consequences

- Every `.slang` shader must pass both SPIR-V and WGSL compilation checks in the build.
- GPU depth sorting uses an 8-pass 4-bit workgroup-shared radix sort rather than subgroup-accelerated ballot/shuffle passes so the exact same shader code compiles cleanly to WGSL.
