# Rendering Pipelines and Passes

Also called: Render Forward Pass

## Overview
Rendering Pipelines and Passes defines the structural organization of stages required to transform volumetric or point-based data into a 2D image within the splatting family [G]. It solves the problem of efficiently managing visibility, attribute accumulation, and normalization for large datasets by decomposing the rendering task into distinct, often parallelizable, passes [G]. It differs from specialized implementations such as [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md) by relying on rasterization-based accumulation rather than ray casting, and from [Time-Sliced Pipelined Architecture](1435-time-sliced-pipelined-architecture.md) by focusing on the logical separation of depth testing, color blending, and normalization stages rather than temporal slicing [G].

## Shared principles

## Subtopics

### [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md)
Plug-and-Play Ray Marching and Rendering is a modular pipeline interface that decouples the acceleration logic of ray marching and volumetric compositing from the specific radiance field representation. It allows efficient, differentiable volumetric rendering to be integrated into any user-defined neural radiance field by implementing two query functions. Unlike specialized implementations such as Instant-NGP which rely on custom CUDA kernels, this method provides a Python API built on PyTorch, prioritizing ease of extension for dynamic and unbounded scenes over raw kernel-level optimization.

### [Time-Sliced Pipelined Architecture](1435-time-sliced-pipelined-architecture.md)
The Time-Sliced Pipelined Architecture is a hardware design methodology for volume rendering that achieves real-time performance by overlapping distinct pipeline stages through time-slicing. It solves sequential processing bottlenecks by allowing multiple tasks to run simultaneously on shared or replicated functional blocks, enabling continuous hardware-software communication and interactive frame rates.

### [Screen Quad Rendering](2435-screen-quad-rendering.md)
Screen Quad Rendering is a rendering pass that composites intermediate volumetric data (color and position textures) into the final display buffer by rasterizing a full-screen primitive. It operates as the second pass in a two-pass pipeline, where the first pass renders splatted data to off-screen render targets and this pass outputs to the default framebuffer.

### [Scatter Samples to Image](2779-scatter-samples-to-image.md)
Scatter Samples to Image is a post-processing step that maps computed sample values from arbitrary screen-space positions into a regular 2D image grid. It aggregates non-uniformly distributed data points into a rasterized texture for visualization or further processing [G]. Unlike [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md) which integrates along rays, this method directly scatters discrete values to pixel coordinates, serving as the final accumulation stage in splatting or point-based rendering pipelines [G].

### [Rendering Pipeline Architecture](3059-rendering-pipeline-architecture.md)
Rendering Pipeline Architecture defines the structural organization of stages required to transform volumetric or point-based data into a 2D image within the splatting family [G]. It solves the problem of efficiently managing visibility, attribute accumulation, and normalization for large datasets by decomposing the rendering task into distinct, often parallelizable, passes [G]. It differs from sibling methods like [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md) by relying on rasterization-based accumulation rather than ray casting, and from [Time-Sliced Pipelined Architecture](1435-time-sliced-pipelined-architecture.md) by focusing on the logical separation of depth testing, color blending, and normalization stages rather than temporal slicing [G].

### [Custom Pass Rendering](3629-custom-pass-rendering.md)
Custom Pass Rendering is a multi-pass, screen-space rendering architecture that decouples volumetric traversal and shading from the standard graphics pipeline by using a sequence of full-screen quad passes. It solves the problem of rendering complex, sparse volumetric data (such as octrees or DAGs) in real-time by first computing geometric hit information (position, normal, depth) via GPU-accelerated ray traversal, and then applying post-processing effects (SSAO, shadows, material lookup) and final shading in subsequent passes. It is distinct from direct ray-marching methods by separating the expensive traversal step into a dedicated "primary rays" pass that writes to intermediate framebuffers, allowing standard rasterization techniques to handle lighting and compositing. It builds on [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md).

### [DirectXSplat Renderer API](8504-directxsplat-renderer-api.md)
DirectXSplat is a C++/Direct3D 12 library for rendering 3D Gaussian Splats, providing a rasterization pipeline that handles scene upload, preparation, rendering, and frame submission with explicit resource management. It differs from general-purpose splatting libraries by enforcing a host-owned device/queue/command list/fence architecture, allowing integration into existing D3D12 applications while managing its own internal COM references and resource transitions. It is optimized for high performance, claiming up to 2.4x faster rendering than `gsplat` in matched-quality benchmarks on NVIDIA hardware.

### [Ray-Centric and Hardware-Accelerated Rendering](8936-ray-centric-and-hardware-accelerated-rendering.md)
Ray-centric rendering traces rays from the camera through volumetric data to compute pixel color and opacity. This family encompasses hardware-accelerated pipelines that execute ray marching in fragment shaders, hybrid rasterization and tracing for secondary rays, and batched processing strategies to manage memory. It differs from [Batched Ray Rendering](1547-batched-ray-rendering.md) by focusing on the general rendering pipeline architecture rather than memory chunking, and from [Hardware Accelerated Raycasting](2779-scatter-samples-to-image.md) by leveraging modern programmable shaders alongside legacy optimization techniques.

### [Multi-Pass and Sequential Stage Architectures](10539-multi-pass-and-sequential-stage-architectures.md)
Multi-Pass and Sequential Stage Architectures decompose volume rendering into distinct, ordered processing steps to manage complexity, optimize memory access, or enable specific visual effects that single-pass methods cannot achieve [G]. This separation allows for deferred computation, intermediate storage of per-pixel state (such as fragment lists or G-buffers), and the integration of complex lighting or differentiable gradients.

### [Interactive Forward Rendering with Approximate Splatting](11491-interactive-forward-rendering-with-approximate-splatting.md)
This method provides an efficient, hardware-accelerated approximation of point reprojection for high-quality free-viewpoint rendering, enabling interactive frame rates by replacing full soft rasterization with a global depth layering system. It uses a fixed number of global depth layers and explicitly manages opacity accumulation via logarithmic blending in screen space.

### [INPC Inference & Rendering Pipeline](18285-inpc-inference-rendering-pipeline.md)
The INPC (Implicit Neural Point Cloud) Inference & Rendering Pipeline is a splatting-based method that renders high-quality radiance fields by blending multisampled splats into feature images, applying global sorting, and refining the output via a U-Net and tone mapping module. It distinguishes itself from explicit point-based siblings like 3D Gaussian Splatting [3DGS](3DGS.md) or TRIPS [TRIPS](TRIPS.md) by using an implicit point cloud formulation with a view-independent sampling algorithm, which allows for superior image quality at the cost of higher computational overhead during the sorting and post-processing stages.

### [Multi-View Point Splatting](23118-multi-view-point-splatting.md)
Multi-View Point Splatting is a rendering algorithm for auto-stereoscopic displays that generates $N$ simultaneous perspective views in a single GPU rendering pass. It solves the linear performance degradation ($N \times t$) and memory overhead of standard multi-pass rendering by calculating view-specific intersections on a per-fragment basis. Unlike conventional approaches that render $N$ full-resolution frame buffers and combine them via masking, this method exploits GPU programmability to interleave views directly into the final spatial image, supporting full resolution without sub-resolution artifacts. It builds on [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md).

### Image-order Splatting
Uses an image-order approach to improve accuracy when using a perspective projection [S2, unofficial].

### Object-Level Editing
Avoids calculating an explicit deformation field by using inverse transformation of rasterized point indices to map edited surface points back to the original encoding space used by the trained AFNet [S3].
1. User interactively selects and transforms target points in the point cloud [S3].
2. Rasterize the edited point cloud to estimate new surface coordinates [S3].
3. Keep indices of points in the pixel buffer during rasterization to query the transformations performed [S3].
4. Perform inverse transformation on the estimated surface coordinates to map them back to the original 3D encoding space [S3].
5. Feed transformed points to the radiance mapping module (AFNet) and refinement module (U-Net) to render the result [S3].

## Background
The splatting family's rendering pipelines decompose the transformation of volumetric or point-based data into distinct passes for visibility management and attribute accumulation [G]. Early work by Westover mapped view-dependent footprints to a generic footprint table to improve rendering speed [S2, unofficial]. Mueller and Yagel later introduced an image-order splatting approach to improve accuracy with perspective projections [S2, unofficial]. Laur and Hanrahan approximated splats with triangle meshes to leverage graphics hardware for footprint scan conversion [S2, unofficial]. Modern pipelines integrate neural radiance fields and point cloud optimization, using volume rendering-based pipelines to optimize geometry by maintaining a depth buffer of $k$ points, computing rectified coordinates, and feeding them into MLPs for color estimation alongside optimizable opacity parameters [S3]. Recent implementations also employ multi-pass screen-space architectures for complex sparse volumetric data, utilizing full-screen quad passes for ray traversal and subsequent shading passes [S1, unofficial].

## Sources
[S1] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
[S3] Frequency-Modulated Point Cloud Rendering with Easy Editing, https://doi.org/10.1109/cvpr52729.2023.00020, fetched 2026-10-29
