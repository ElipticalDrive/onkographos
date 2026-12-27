# Ray-Centric and Hardware-Accelerated Rendering


## Overview
Ray-centric rendering traces rays from the camera through volumetric data to compute pixel color and opacity [G]. This family encompasses hardware-accelerated pipelines that execute ray marching in fragment shaders, hybrid rasterization and tracing for secondary rays, and batched processing strategies to manage memory [S1, unofficial][S2, S3]. It differs from [Batched Ray Rendering](1547-batched-ray-rendering.md) by focusing on the general rendering pipeline architecture rather than memory chunking, and from [Hardware Accelerated Raycasting](2779-scatter-samples-to-image.md) by leveraging modern programmable shaders alongside legacy optimization techniques [S2, S3].

## Shared principles
This family builds on the shared principles of [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md).

## Subtopics

### [Batched Ray Rendering](1547-batched-ray-rendering.md)
A memory-management strategy for object-order volume rendering that processes rays in fixed-size chunks to control memory usage. It differs from [GPU Implementation Pipeline](2385-gpu-implementation-pipeline.md) by explicitly chunking ray batches to bound memory usage rather than executing a single-pass fragment shader loop. Choose this when rendering large batches of rays (e.g., for neural radiance fields) where VRAM limits prevent processing all rays simultaneously. See [Batched Ray Rendering](1547-batched-ray-rendering.md).

### [GPU Implementation Pipeline](2385-gpu-implementation-pipeline.md)
A GPU implementation pipeline for volume rendering executes ray casting directly within fragment shaders, tracing rays from the camera through each pixel into a 3D volume to compute color and opacity in a single pass. It differs from splatting ([Splatting](10-splatting.md)) by avoiding blending overheads for dense volumes and from isosurface extraction (e.g., Marching Cubes) by preserving internal volume information. Unlike hardware-specific pipelines constrained by legacy texture limitations [5630-nvidia-geforce3-volume-rendering-pipeline.md], this general approach leverages modern programmable shaders to handle arbitrary transfer functions and lighting models. Choose this for direct, high-performance volume visualization without intermediate mesh generation. See [GPU Implementation Pipeline](2385-gpu-implementation-pipeline.md).

### OptiX Volume Rendering Pipeline
A volume rendering method implemented using NVIDIA OptiX [S1, unofficial]. It uses a Ray Generation shader, Miss shaders for radiance and shadow, and Hit/Any-Hit/Intersection shaders for volume traversal and shading [S1, unofficial]. The pipeline initializes shaders by setting `shader_raygen` to `__raygen__default` and adding miss shaders `__miss__radiance` and `__miss__shadow` [S1, unofficial]. The volume object group is configured with `group.type = VOLUME_STRUCTURED_REGULAR`, assigning hit group shaders: Closest Hit `__closesthit__volume_radiance` and `__closesthit__volume_shadow`, Any Hit `__anyhit__volume_radiance` and `__anyhit__volume_shadow`, and Intersection `__intersection__volume` [S1, unofficial].

### Hybrid Splatting/Tracing Rendering
A rendering pipeline that rasterizes primary rays for speed and traces secondary rays for lighting effects (reflections/refractions) within the same 3D representation [S2]. The steps are: compute all primary ray intersections with the scene; render these primary rays using rasterization (splatting); discard Gaussian hits that fall behind a ray's closest intersection; compute and trace secondary rays using 3DGRT [S2]. This allows achieving complex visual effects like reflections and refractions that would otherwise only be possible with ray tracing [S2].

### Hardware Accelerated Raycasting
A hardware accelerated raycasting algorithm proposed to achieve high picture quality by offloading computation to graphics hardware [S3]. It includes two optimizations used with software raycasting: empty space skipping and early ray termination [S3]. Proposed by Kruger and Westman in 1999 [S3].

## Background
The concept of hardware-accelerated raycasting for volume rendering was proposed by Kruger and Westman in 1999, aiming to leverage GPU speed for high picture quality [S3]. Their method utilized empty space skipping and early ray termination [S3]. Another method by Roeteger in 1999 also used the GPU for ray casting, adding parallelization and pre-integration to achieve speeds dependent on volumetric data nature and classification settings [S3]. Modern implementations, such as the GPU Implementation Pipeline, execute ray casting directly within fragment shaders, supporting multiple rendering modes like Isosurface, Alpha Blending, and MIP via uniform configuration [S2]. Recent developments like 3DGUT enable hybrid rendering by aligning rasterization and tracing formulations within the same 3D representation, allowing secondary rays to be traced for effects like reflections and refractions [S2].

## Sources
[S1] GitHub - VIDILabs/open-volume-renderer: Open source modular multi ..., https://github.com/VIDILabs/open-volume-renderer, fetched 2026-10-29 (unofficial)
[S2] 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.02425, fetched 2026-10-26
[S3] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
