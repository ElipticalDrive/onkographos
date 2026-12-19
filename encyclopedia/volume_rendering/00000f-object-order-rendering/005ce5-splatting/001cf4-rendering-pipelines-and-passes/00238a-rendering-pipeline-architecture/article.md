# Rendering Pipeline Architecture
## Overview
Rendering Pipeline Architecture defines the structural organization of stages required to transform volumetric or point-based data into a 2D image within the splatting family [G]. It solves the problem of efficiently managing visibility, attribute accumulation, and normalization for large datasets by decomposing the rendering task into distinct, often parallelizable, passes [G]. It differs from sibling methods like [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md) by relying on rasterization-based accumulation rather than ray casting, and from [Time-Sliced Pipelined Architecture](1435-time-sliced-pipelined-architecture.md) by focusing on the logical separation of depth testing, color blending, and normalization stages rather than temporal slicing [G].
## Shared principles
See [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md) [G].
## Subtopics

### [Splat Attributes Pass](1066-splat-attributes-pass.md)
A fragment-shader-based stage that accumulates weighted geometric and color attributes from overlapping point sprites into a reconstruction buffer [G]. It solves the problem of correctly blending continuous attributes from front-facing fragments while discarding occluded ones [G]. It differs from siblings by relying on fragment-level depth comparison against a pre-existing depth buffer rather than dedicated depth-sorting [G]. Choose it when subsequent lighting or compositing passes require unified attribute representations [G]. See [Splat Attributes Pass](1066-splat-attributes-pass.md).

### [Single-Pass Splat Rendering Pipeline](1254-single-pass-splat-rendering-pipeline.md)
A real-time pipeline combining splat and mesh rendering to enable high-quality shader effects in a single pass [G]. It solves the problem of multi-pass blending artifacts and high memory workload for dense point sets [G]. It differs from siblings like the [Three-Pass GPU Point Rendering Pipeline](2837-three-pass-gpu-point-rendering-pipeline.md) by replacing screen-space blending with object-space attribute interpolation on elevation map patches [G]. Choose it when superior normal quality and single-pass lighting are required [G]. See [Single-Pass Splat Rendering Pipeline](1254-single-pass-splat-rendering-pipeline.md).

### [Three-Pass GPU Point Rendering Pipeline](2837-three-pass-gpu-point-rendering-pipeline.md)
A method for rendering point clouds or splatted data by separating depth testing, color accumulation, and normalization into distinct stages [G]. It solves the problem of precise normalization by decoupling filter weight accumulation from color values [G]. It differs from the [Single-Pass Splat Rendering Pipeline](1254-single-pass-splat-rendering-pipeline.md) by explicit stage separation and from the [Splat Attributes Pass](1066-splat-attributes-pass.md) by handling visibility and blending within the standard graphics pipeline [G]. Choose it when exact normalization of accumulated splat contributions is critical [G]. See [Three-Pass GPU Point Rendering Pipeline](2837-three-pass-gpu-point-rendering-pipeline.md).

### Pixelview Architecture
An architecture relying on a radically new rendering pipeline [S1]. It is not compatible with existing applications, unlike the brute-force Chromium approach [S1]. Proposed by J. Stewart, E. P. Bennett, and L. McMillan in *Pixelview: A view-independent graphics rendering architecture*, Eurographics Workshop on Graphics Hardware, 2004 [S1]. Choose it for view-independent multi-view parallax display setups requiring novel pipeline designs [G].

## Background
Specialized rendering pipelines for splatting and point-based rendering emerged alongside the need for real-time visualization of large datasets [G]. While early brute-force approaches handled multi-view rendering with high complexity, architectures like Pixelview sought to optimize this through novel pipeline designs [S1].
## Sources
[S1] Distributed rendering for multiview parallax displays, https://doi.org/10.1117/12.650171, fetched 2026-11-01
