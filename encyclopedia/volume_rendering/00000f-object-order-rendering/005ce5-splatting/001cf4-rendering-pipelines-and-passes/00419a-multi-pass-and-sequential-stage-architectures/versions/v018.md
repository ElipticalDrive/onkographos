# Multi-Pass and Sequential Stage Architectures
## Overview
Multi-Pass and Sequential Stage Architectures decompose volume rendering into distinct, ordered processing steps to manage complexity, optimize memory access, or enable specific visual effects that single-pass methods cannot achieve [G]. This separation allows for deferred computation, intermediate storage of per-pixel state (such as fragment lists or G-buffers), and the integration of complex lighting or differentiable gradients [S2].

## Shared principles
Builds on the splatting family's shared principles: [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md).

## Subtopics

### [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md)
The Volume Rendering Pipeline is a sequential processing architecture that transforms a 3D scalar field into a 2D image by directly shading samples and projecting them onto the picture plane without fitting geometric primitives. It solves the problem of visualizing semi-transparent, volumetric data by discretizing the continuous volume rendering integral along viewing rays. It is distinct from its siblings, such as the [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) and [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md), by treating each sample as a reflective, light-emitting, semi-transparent cloud that is composited back-to-front.

See [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md) for implementation details.

### [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md)
The Fragment List-Based Rendering Pipeline is a multi-pass architecture designed for real-time smoke volume rendering that processes volumetric primitives through four distinct stages: Clear, Construction, Insertion, and Evaluation. It solves the problem of maintaining high accuracy in transparent volume visualization while circumventing the computational complexity and self-intersection artifacts inherent in raytracing methods. Unlike standard ray-casting which accumulates contributions along rays, this method rasterizes primitives into per-pixel fragment lists, deferring the final compositing and visualization to a dedicated evaluation pass.

See [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) for implementation details.

### [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md)
The Deferred Rendering Pipeline is a multi-pass architecture that separates geometry shading from lighting calculations. It first renders scene attributes (depth, position, normals, materials) into intermediate textures, then applies lighting and post-processing effects in screen-space passes. It is distinguished from the [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md) by its reliance on rasterized geometry buffers rather than ray-marched volume data, and from the [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) by its use of fixed-framebuffer objects for intermediate storage rather than dynamic fragment lists.

See [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md) for implementation details.

### Eye/Light/Composite Pass Pipeline
Not given in the sources.

### Jrender Rendering Pipeline
- **Definition:** A modular differentiable rendering pipeline containing four stages: vertex processing, rasterization, fragment shading, and post-processing [S2].
- **Steps:** Supports various rasterization algorithms and shading models through efficient interpolation between Jittor and CUDA [S2].
- **Usage:** Supports surface rendering for 3D meshes and volume rendering for 3D volumes. Supports PBR materials and shading effects such as soft shadows, ambient occlusions, subsurface scattering, and global illumination [S2].

### Label Pass
- **Definition:** A pass that renders scene labels into the framebuffer produced by the previous pass, utilizing existing depth information for depth testing [S3].
- **Steps:** Render all labels into the framebuffer from the previous pass [S3].
- **Pitfall:** Depth testing can be enabled for labels because the framebuffer still contains depth information from previous passes [S3].

### Historical Order Overlap
- **Definition:** A method using historical order to overlap stages [S4, unofficial].
- **Context:** Previously computed order can avoid sorting every list from scratch. Methods like GSAcc use historical order to overlap stages, reducing sorting work and list storage [S4, unofficial].

### DepthCube Rendering Pipeline
- **Definition:** A GPU-accelerated rendering method for multiplanar volumetric displays that maps Cartesian geometry to the GPU, leverages the GPU z-buffer for per-pixel depth, and projects synchronized 2D slices onto a stack of liquid crystal panels [S5].
- **Steps:**
    1. Render scene to GPU frame buffer using 3D texture maps, vertex/fragment shaders, and multiple passes [S5].
    2. Read rendered frame buffer contents back to main memory [S5].
    3. Transfer data to DepthCube via API or GLInterceptor [S5].
    4. High-speed digital projector illuminates successive planar regions of the multiplanar optical element (MOE) [S5].
    5. MOE driver synchronizes projector to the single light-scattering panel at the target depth [S5].
    6. Process repeats 50 times per second in noninterlaced mode [S5].
- **Parameters:** Frame rate: 50 Hz in noninterlaced mode. Resolution: 1,024 × 768 × 20 voxels. Color depth: 15-bit per voxel. Update rate: <15 Hz for images containing single 3D surfaces [S5].
- **Layout:** Dual-volume buffer in computer subsystem holds sequence; digital projector relays sequence into MOE; each relayed image corresponds to single liquid crystal panel [S5].

## Background
The concept of multi-pass rendering in volume visualization originated with the need to handle complex lighting and transparency effects that single-pass algorithms could not efficiently support [G]. Early implementations, such as the DVR 1.0 pipeline, established the sequential stages of data traversal, interpolation, classification, and compositing [S3]. More recent developments include differentiable rendering pipelines like Jrender, which integrate volume rendering into gradient-based optimization frameworks [S2], and specialized hardware-driven pipelines like DepthCube for multiplanar displays [S5].

## Sources
[S1] sho3la/GPUGemsVolumeRendering, https://github.com/sho3la/GPUGemsVolumeRendering, fetched 2026-10-26 (unofficial)
[S2] Jrender: An efficient differentiable rendering library based on Jittor, https://www.sciencedirect.com/science/article/pii/S1524070323000322?via%3Dihub, fetched 2026-11-01
[S3] Rendering, https://met3d.readthedocs.io/en/latest/05_developer_manual/04_rendering/index.html, fetched 2026-10-27
[S4] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S5] Volumetric 3D displays and application infrastructure, https://doi.org/10.1109/mc.2005.276, fetched 2026-11-01
