# Hardware and Platform Specific

Also called: GPU (GLSL/HLSL shader), GPU Shader Rendering

## Overview
This family encompasses volume rendering techniques that map computational tasks directly to parallel hardware execution units, primarily GPUs, using specific programming models (CUDA, OpenCL, WebGL) or dedicated hardware architectures. It solves the problem of mapping computational tasks to parallel processors by leveraging specific memory hierarchies, shader languages, or hardware-specific APIs [S1, G][S3, unofficial]. What sets this family apart from siblings like [Tiled Parallel Compositing](1192-tiled-parallel-computing.md) and [Compute Shader Kernel](1202-compute-shader-kernel.md) is its focus on the physical constraints and specific APIs of the target hardware (e.g., texture sampling units, PCIe bandwidth) rather than just algorithmic parallelism [S1, G][S3, unofficial].

## Shared principles
The core mechanism of this family is the mapping of computational tasks (pixels, rays, or data elements) to parallel execution units (threads, warps, or cores) [G]. Common principles include:
1. **Thread Mapping:** Assigning one or more threads to process specific data elements (e.g., one thread per pixel or one thread per voxel sample) [G].
2. **Memory Hierarchy Utilization:** Leveraging global memory for large datasets, shared/local memory for intermediate results (reductions), and registers for per-thread state [G].
3. **Synchronization:** Managing concurrency conflicts using atomic operations, barriers, or spatial partitioning (tiles) to ensure data consistency without excessive serialization [G].
4. **Data Parallelism:** Performing identical operations on different data elements simultaneously, often requiring coalesced memory access patterns to maximize bandwidth [G].

## Subtopics

### [GPU-based Ray-casting for Unstructured Grids](1118-gpu-based-ray-casting-for-unstructured-grids.md)
Uses per-pixel intersection lists to guarantee accuracy for non-convex unstructured meshes on GPUs, avoiding cell-ordering bottlenecks. Choose when rendering irregular grids where geometric accuracy is critical.

### [CUDA Volume Ray Casting](2048-cuda-volume-ray-casting.md)
Direct volume rendering using the CUDA architecture, providing explicit control over memory management (textures vs. global memory) and kernel launch parameters. Choose when targeting NVIDIA GPUs and requiring optimized data access patterns like coalesced reads.

### [VOGUE Architecture](3149-vogue-architecture.md)
A modular, add-on VLSI hardware accelerator for high-performance volume ray-casting. Choose when interactive frame rates for large datasets are required on single-user workstations and hardware acceleration is available.

### [WebGL Volume Rendering](3243-webgl-volume-rendering.md)
Direct volume rendering executed within the fragment shader of a WebGL context. Choose when visualizing 3D scalar fields in web browsers without native plugins.

### [Efficient Ray Casting Pipeline](3863-efficient-ray-casting-pipeline.md)
Covers two implementations: a minimal Wolfenstein 3D-style raycaster for 2D grids and a multi-pass Direct3D 11 pipeline for 3D volumes. Choose for minimal overhead rendering or D3D11-specific optimizations.

### [GPU Raycasting](6192-gpu-raycasting.md)
A general direct volume rendering technique using fragment shaders for parallel resampling and synthesis. Choose for high-quality images with acceleration methods like early ray termination, accepting irregular memory access patterns.

### [GPU-Driven Architecture](6408-gpu-driven-architecture.md)
A paradigm where visibility culling and command buffer generation are performed on the GPU via compute shaders. Choose to minimize CPU-GPU synchronization and draw call overhead in complex scenes.

### [Pinned Memory Data Transfer](6781-pinned-memory-data-transfer.md)
Utilizes page-locked host memory for direct DMA transfers between CPU and GPU. Choose for improving throughput of large, static dataset transfers.

### [Hardware Architectures Considerations](13033-hardware-architectures-considerations.md)
Outlines hardware constraints and architectural trends dictating efficiency. Choose when understanding physical limitations (branching, memory latency) is necessary for implementation.

### Hardware-Assisted Ray-Casting
A ray-casting method that does not require sorting volume cells but relies on auxiliary data structures. It reads the volume from texture and cannot benefit from VBOs and continuous streaming [S2, unofficial].

### OpenCL Staging Buffer Commit Flow
CPU writes changes to a staging buffer in system RAM, then initiates a parallel copy to the GPU, after which the GPU executes the render kernel [S3, unofficial].
*   **Parameters:** PCIe 3.0 bandwidth is ~16 GB/s; Internal GPU memory bandwidth is ~320 GB/s; OpenCL version is 1.2 (due to limited NVIDIA support); Max bricks synchronized per frame is 8192 (512 KB); Top-level grid size sent per frame is 8 MB [S3, unofficial].
*   **Pitfalls:** Requires two OpenCL command queues and events to ensure: 1) Commit starts after copy completes, 2) Render starts after commit completes, 3) Next copy starts after commit completes [S3, unofficial].
*   **Comparison:** OpenCL was chosen over CUDA (excludes many GPUs), Compute Shaders (insufficient low-level control), and Vulkan (too large/complex) [S3, unofficial].

### OpenCL Acceleration
An attempt to speed up parallel computations using Nvidia Quadro FX 1800 graphics card with OpenCL FFT and custom PyMSES Slicemap implementation [S4, unofficial].
*   **Pitfalls:** Code has to give the graphics card a lot of work to do to balance the data-to-device transfer overhead; speed increase only on specific cases with long parallel computation [S4, unofficial].

## Background
The concept of GPU-based rendering using HLSL/GLSL shaders was developed for voxel game engines, supporting desktop NVIDIA/AMD GPUs and high-end mobile GPUs [S1]. It supports OpenGL/ES 3.0+ and Shader Model 3 [S1]. Hardware-assisted methods like HAVS rely on accurate visibility sorting, while others like HARCn use auxiliary data structures to avoid cell sorting [S2, unofficial]. OpenCL acceleration attempts, such as those using PyMSES, highlight the trade-offs between transfer overhead and parallel computation benefits [S4, unofficial].

## Sources
[S1] Voxel Game Engine, http://voxelgames.com/, fetched 2026-10-27
[S2] (PDF) Hardware-Assisted Projected Tetrahedra - Academia.edu, https://www.academia.edu/16536671/Hardware_Assisted_Projected_Tetrahedra, fetched 2026-10-28 (unofficial)
[S3] A Voxel Renderer for Learning C/C++ – Jacco's Blog, https://jacco.ompf2.com/2021/02/01/a-voxel-renderer-for-learning-c-c/, fetched 2026-10-24 (unofficial)
[S4] Volume Rendering of AMR Simulations, https://doi.org/10.48550/arxiv.1210.8014, fetched 2026-10-26 (unofficial)
