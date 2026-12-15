# MemorySplat

MemorySplat turns photographs taken inside a room over the course of a night into an interactive, dreamlike 3D Gaussian splat space.

## Language

**Capture Set**:
The collection of **Source Photos**, optionally accompanied by an **Anchor Walkthrough**, gathered from a single night as input to reconstruction.
_Avoid_: Dataset, photo dump, input folder

**Source Photo**:
An individual candid photograph taken inside the room during the night.
_Avoid_: Frame, image, picture

**Anchor Walkthrough**:
An optional continuous video or dense photo pass of the room included in a **Capture Set** to stabilize spatial coverage when **Source Photos** alone lack overlap.
_Avoid_: Room scan, setup video, reference clip

**Memory Scene**:
A self-contained reconstructed 3D room—consisting of its **Splats** and registered **Vantage Points**—ready to explore in the **Viewer**.
_Avoid_: Splat bundle, output folder, project

**Splat**:
A single 3D anisotropic Gaussian primitive (position, scale, orientation, opacity, and view-dependent color) in a **Memory Scene**.
_Avoid_: Point, particle, Gaussian, primitive

**Vantage Point**:
The estimated 3D camera pose and field of view where a registered **Source Photo** was taken inside a **Memory Scene**.
_Avoid_: Camera, viewpoint, bookmark, shot

**Reconstruction Pipeline**:
The offline workflow that converts a **Capture Set** into a **Memory Scene**.
_Avoid_: Trainer, converter, backend

**Viewer**:
The interactive real-time 3D desktop application used to move freely through a **Memory Scene**.
_Avoid_: Player, visualizer, renderer, app
