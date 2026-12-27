# Temporal and Procedural Techniques
## Overview
This family extends direct volume ray casting to handle dynamic data (time-dependent animation, adaptive frame rates) and procedural data generation (clouds, smoke, displacement) without relying on pre-computed static density volumes [G]. It sets itself apart from standard DVR and its siblings ([2447-volumetric-smoke-rendering-with-worley-noise-and-light-maps.md][6767-gpu-accelerated-ray-casting-with-volumetric-lenses.md][8240-procedural-volumetric-cloud-rendering-gpu-shader.md][16905-time-dependent-animation.md][11338-dynamic-multi-frame-rate-rendering.md][18941-auditory-volume-rendering.md][24238-dynamic-resolution-for-autostereoscopic-displays.md]) by modifying the ray definition, sampling strategy, or data source to support real-time procedural evaluation, temporal playback, or optical distortions.

## Shared principles
All methods in this family build on [Direct volume ray casting](19-direct-volume-ray-casting.md) but modify the data source, ray traversal, or temporal management:
1. **Data Source**: Density or attributes are generated procedurally on-the-fly (e.g., noise functions) or selected from a sequence of time steps [2447-volumetric-smoke-rendering-with-worley-noise-and-light-maps.md][16905-time-dependent-animation.md].
2. **Ray Traversal**: Ray paths may be distorted to avoid occlusion [6767-gpu-accelerated-ray-casting-with-volumetric-lenses.md], or traversal parameters (step size, resolution) are adapted dynamically based on performance metrics or visual complexity [11338-dynamic-multi-frame-rate-rendering.md][24238-dynamic-resolution-for-autostereoscopic-displays.md][2447-volumetric-smoke-rendering-with-worley-noise-and-light-maps.md].
3. **Temporal Management**: Multiple data states are handled via file concatenation, sequencer control, or runtime switching between rendering paradigms to maintain interactivity [16905-time-dependent-animation.md][11338-dynamic-multi-frame-rate-rendering.md].

## Subtopics

### [Volumetric Smoke Rendering with Worley Noise and Light Maps](2447-volumetric-smoke-rendering-with-worley-noise-and-light-maps.md)
A real-time volumetric rendering technique for smoke implemented in Unity, combining 3D Worley noise for density generation, ray marching with adaptive step sizes, and front-to-back color blending to simulate light scattering and god rays. It uses Compute Shaders for texture generation and a vertex/fragment shader pipeline for rendering. When to choose it: For real-time smoke simulation requiring procedural density and light scattering effects in Unity.

### [GPU-accelerated ray casting with volumetric lenses](6767-gpu-accelerated-ray-casting-with-volumetric-lenses.md)
A volumetric visualization technique that modifies ray paths to push away occluding geometry, creating a magnified, unobstructed view of a target region while preserving the surrounding context. It solves the problem of inspecting dense volumes where targets and occluders share similar density values, a scenario where standard density filtering fails because it removes both the target and the occluder. Unlike standard Direct Volume Ray Casting (DVR), which uses straight rays, this method distorts ray trajectories based on lens parameters to "open a hole" in the volume. When to choose it: For inspecting dense volumes where targets and occluders share similar density values, requiring optical distortion to reveal hidden regions.

### [Procedural Volumetric Cloud Rendering (GPU Shader)](8240-procedural-volumetric-cloud-rendering-gpu-shader.md)
Procedural Volumetric Cloud Rendering is a GPU-based direct volume ray casting technique that computes cloud density and lighting on-the-fly using mathematical noise functions evaluated at each sample point. It solves the problem of rendering dynamic, high-resolution clouds with a low memory footprint by evaluating Fractal Brownian Motion (fBm) over a 3D noise texture. It sets itself apart from texture-based volume rendering by evaluating noise procedurally via fBm rather than sampling a pre-baked density volume, while differing from CPU-side marching by leveraging parallel GPU execution for real-time performance. When to choose it: For rendering dynamic, high-resolution clouds with a low memory footprint by evaluating noise procedurally on the GPU.

### [Displacement Mapping for Volume Rendering](10659-displacement-mapping-for-volume-rendering.md)
Displacement Mapping for Volume Rendering is a technique for modeling interactive deformations (cuts, peeling, deforming) on volumetric objects by applying unconventional, unorthogonal, and discontinuous displacements, avoiding mesh re-tessellation. It solves the limitation of static volumetric representations by allowing complex geometric changes without explicit surface models, building on the principles of [Direct volume ray casting](19-direct-volume-ray-casting.md). Unlike surface subdivision which requires costly re-meshing for discontinuities, this method uses GPU-based volumetric rendering without mesh structures. It differs from [GPU-accelerated ray casting with volumetric lenses](6767-gpu-accelerated-ray-casting-with-volumetric-lenses.md) by focusing on topological changes rather than optical refraction, and from [Procedural Volumetric Cloud Rendering (GPU Shader)](8240-procedural-volumetric-cloud-rendering-gpu-shader.md) by explicitly separating the proxy geometry sampling from the original object evaluation via an inverse map. When to choose it: For modeling interactive deformations (cuts, peeling) on volumetric objects without explicit surface models or costly re-meshing.

### [Dynamic Multi-Frame Rate Rendering](11338-dynamic-multi-frame-rate-rendering.md)
Dynamic Multi-Frame Rate Rendering is a hybrid rendering system that dynamically switches between multi-frame rate rendering (using image-based warping for low latency) and single-frame rate parallel raycasting (using all GPUs for high quality) based on current workload complexity. It solves the trade-off between the low latency of fast-node rendering and the high throughput of parallel raycasting by selecting the optimal method for the current frame's specific parameters. Unlike its siblings, which focus on procedural evaluation or specific hardware acceleration, this method focuses on runtime adaptation of the rendering paradigm itself. When to choose it: For balancing low latency and high throughput in multi-GPU setups by dynamically switching between image-based warping and parallel raycasting.

### [Time-Dependent Animation](16905-time-dependent-animation.md)
Time-Dependent Animation is a technique for visualizing the temporal development of volumetric data by concatenating all time steps of a variable into a single file and playing them back with VCR-like controls. It solves the problem of exploring dynamic processes by allowing users to start, stop, step forward/backward, set playback speed, and select specific time steps directly. It sets itself apart from static volume rendering by introducing a temporal control layer that manages the selection of data states, distinct from procedural noise generation or dynamic resolution scaling found in sibling methods. When to choose it: For exploring dynamic processes by playing back concatenated time steps with VCR-like controls.

### [Auditory Volume Rendering](18941-auditory-volume-rendering.md)
Auditory Volume Rendering extends conventional direct volume ray casting by computing acoustic properties alongside optical properties using a unified ray-based propagation procedure. It addresses the limitations of visual perception in detecting small, dynamic changes in scalar fields by providing auditory feedback, leveraging the human ear's superior sensitivity to small frequency variations compared to color perception. Unlike pure visual rendering, it treats the scalar field as a "HyperVolume" object with both optical and auditory attributes, mapping scalar values to musical parameters (pitch, duration) via a time-dependent acoustic emission-absorption model. When to choose it: For detecting small, dynamic changes in scalar fields by providing auditory feedback alongside visual rendering.

### [Dynamic Resolution for Autostereoscopic Displays](24238-dynamic-resolution-for-autostereoscopic-displays.md)
Dynamic Resolution for Autostereoscopic Displays is a technique that adjusts the rendering resolution of individual views in a multiview lenticular display pipeline to maintain a target frame rate. It solves the performance bottleneck of rendering high-resolution volumetric data for every view by dynamically lowering the viewport size when fragment throughput is insufficient. It differs from static resolution methods by allowing the Nyquist rectangle to shrink below the Voronoi cell boundary, trading detail for frame rate without introducing aliasing artifacts. When to choose it: For maintaining target frame rates on multiview lenticular displays by dynamically adjusting viewport resolution based on fragment throughput.

### Progressive Monte Carlo Volume Rendering Pipeline
**Definition**: A rendering pipeline designed for interactive exploration, dividing logic into volume rendering (HDR) and post-processing (LDR) stages, using progressive accumulation to improve image quality over time [S1].
**Steps**:
1. **Generate frame**: Calculate ray parametrization for each pixel using camera parameters and volume bounding box transformation. Rays not intersecting the volume sample the environment map [S1].
2. **Integrate frame**: Update accumulated data with the generated frame [S1].
3. **Render frame**: Render the accumulated data into the render buffer (HDR RGB) [S1].
4. **Reset renderer**: Reset accumulated data when parameters change [S1].
**Parameters**: The final render buffer must be an HDR RGB rendering; the final output of the post-processing stage must be an LDR RGB image [S1].
**Layout**: Buffers include Frame buffer (generated frame), Accumulation buffer (accumulated data), and Render buffer (final HDR RGB output) [S1].

### Adaptive Cut Plane Sampling
**Definition**: Only sample slices that contribute most to the final image to quickly build image quality [S2, unofficial].
**Steps**:
1. Sample the raster sparsely initially [S2, unofficial].
2. Fill in gaps based on object complexity of different areas of the volume raster [S2, unofficial].
3. Once image quality reaches a certain threshold, forego the remaining cut planes [S2, unofficial].
**Parameters**: Requires a complexity measure of the voxel data set, taken as polygons are formed from each cut plane [S2, unofficial].

### Old Polygon List Reuse
**Definition**: Reuse old polygons from a former viewpoint when the viewpoint changes to provide a quick, lower-quality image while new polygons are generated [S2, unofficial].
**Steps**:
1. Rotate and scale the old polygon list to yield a quick yet lower-quality image [S2, unofficial].
2. Generate the new polygon list in the background [S2, unofficial].
3. Replace the image from the old list with the higher-quality image from the new list as soon as it is ready [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Real-time interactive platform-agnostic volumetric path tracing in webGL 2.0, https://doi.org/10.1145/3208806.3208814, fetched 2026-10-28
[S2] PDF Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
