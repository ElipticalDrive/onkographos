# Ray-Centric and Hardware-Accelerated Rendering


## Overview
This family encompasses volume rendering methods that compute pixel colors by tracing rays from the camera through the volume data, leveraging graphics hardware (GPUs) for parallel execution [G]. Unlike splatting methods that rasterize primitives, these approaches evaluate the volume function directly along ray paths [G]. They are distinguished from sibling methods like [Splatting](10-splatting.md) by their object-order evaluation (ray-by-ray or batched) rather than primitive-order accumulation, and from [Screen Quad Rendering](2435-screen-quad-rendering.md) by their explicit ray traversal logic rather than simple texture mapping [G].

## Shared principles

## Subtopics

### [Batched Ray Rendering](1547-batched-ray-rendering.md)
A memory-management strategy for object-order volume rendering that prevents GPU Out-Of-Memory (OOM) errors by processing large batches of rays in fixed-size subsets. It solves the problem where the VRAM required to hold intermediate tensors for a full image or large batch exceeds hardware limits. Unlike standard batch rendering, which processes the entire ray bundle in a single forward pass, this method iterates over subsets, concatenating results to maintain full-resolution output. It is distinct from [Chunked Trilinear Volume Rendering](2557-chunked-trilinear-volume-rendering.md), which partitions the 3D volume space, and [Hybrid Splatting/Raycasting with Smooth Transition](14147-hybrid-splatting-raycasting-with-smooth-transition.md), which blends rendering primitives. Choose this method when rendering large neural volume datasets on GPUs with limited VRAM.

### [GPU Implementation Pipeline](2385-gpu-implementation-pipeline.md)
A GPU implementation pipeline for volume rendering that executes ray casting directly within the graphics hardware's fragment shader stage, typically in a single pass per pixel. It solves the problem of visualizing 3D scalar fields by tracing rays from the camera through the volume data, computing color and opacity via transfer functions, and compositing the result front-to-back. It differs from splatting methods ([Splatting](10-splatting.md)) by avoiding the geometric decomposition, sorting, and blending overheads associated with rasterizing primitives, and from isosurface extraction (Marching Cubes) by preserving internal volume information rather than extracting a single surface. Choose this pipeline for real-time visualization of 3D scalar fields on standard graphics hardware.

### OptiX Volume Rendering Pipeline
A volume rendering method implemented using NVIDIA OptiX [S1, unofficial]. It uses a Ray Generation shader, Miss shaders for radiance and shadow, and Hit/Any-Hit/Intersection shaders for volume traversal and shading [S1, unofficial]. Initialization sets `shader_raygen` to `__raygen__default` and adds miss shaders `__miss__radiance` and `__miss__shadow` [S1, unofficial]. The volume object group is configured with `group.type = VOLUME_STRUCTURED_REGULAR` [S1, unofficial]. Hit group shaders are assigned: Closest Hit `__closesthit__volume_radiance` and `__closesthit__volume_shadow`, Any Hit `__anyhit__volume_radiance` and `__anyhit__volume_shadow`, and Intersection `__intersection__volume` [S1, unofficial]. Shader assignments map Ray Gen to `__raygen__default`, Miss to `__miss__radiance` and `__miss__shadow`, Volume Closest Hit to `__closesthit__volume_radiance` and `__closesthit__volume_shadow`, Volume Any Hit to `__anyhit__volume_radiance` and `__anyhit__volume_shadow`, and Volume Intersection to `__intersection__volume` [S1, unofficial].

### Hybrid Splatting/Tracing Rendering
A rendering pipeline that rasterizes primary rays for speed and traces secondary rays for lighting effects (reflections/refractions) within the same 3D representation [S2]. It computes all primary ray intersections with the scene, renders these primary rays using rasterization (splatting), discards Gaussian hits that fall behind a ray's closest intersection, and computes and traces secondary rays using 3DGRT [S2].

### Hardware Accelerated Raycasting
A hardware accelerated raycasting algorithm proposed to achieve high picture quality by offloading computation to graphics hardware [S3]. It includes two optimizations used with software raycasting: empty space skipping and early ray termination [S3]. Proposed by Kruger and Westman in 1999 [S3].

## Background
Hardware-accelerated raycasting was proposed by Kruger and Westman in 1999 to achieve high picture quality by offloading computation to graphics hardware [S3]. The method utilizes optimizations such as empty space skipping and early ray termination [S3]. Another method released by Roeteger in 1999 also used the GPU to cast rays, leveraging parallelization and pre-integration for quality [S3]. More recently, hybrid approaches have emerged that align rasterization (splatting) with ray tracing (3DGRT) to enable secondary rays like reflections and refractions within the same 3D representation [S2].

## Sources
[S1] GitHub - VIDILabs/open-volume-renderer: Open source modular multi ..., https://github.com/VIDILabs/open-volume-renderer, fetched 2026-10-29 (unofficial)
[S2] 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.02425, fetched 2026-10-26
[S3] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
