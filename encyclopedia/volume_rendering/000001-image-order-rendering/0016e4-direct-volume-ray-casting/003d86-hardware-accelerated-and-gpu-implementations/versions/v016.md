# Hardware-Accelerated and GPU Implementations

Also called: Direct Volume Rendering (DVR) with Ray Tracing, Hardware-Accelerated Direct Volume Rendering, Trazado de rayos

## Overview
Hardware-Accelerated and GPU Implementations execute the direct volume ray casting pipeline on the graphics processing unit (GPU), leveraging fragment processors or compute shaders to iterate along rays, sample volume textures, and accumulate color and opacity [S1]. This approach exploits the intrinsic parallelism of modern graphics hardware to accelerate the per-ray sampling, classification, and compositing loops [G]. Unlike indirect methods that require geometric surface extraction, these implementations process volumetric data directly, often utilizing 3D texture memory for hardware-accelerated trilinear interpolation [G].

## Shared principles
All hardware-accelerated and GPU implementations share the following core mechanism, building on [Direct volume ray casting](19-direct-volume-ray-casting.md):

1.  **GPU Execution Model**: The ray marching loop is executed within a fragment shader (for image-order rendering) or a compute kernel (e.g., CUDA, OpenCL) [G]. Each thread or fragment corresponds to a pixel or a subset of pixels, computing ray parameters from camera matrices [G].
2.  **Texture-Based Volume Storage**: The scalar volume data $V$ is stored in GPU texture memory (3D textures, 2D atlases, or linear buffers) [G].
3.  **Hardware-Accelerated Sampling**: At each sample position $\mathbf{p}_i$ along the ray, the scalar value $V(\mathbf{p}_i)$ is retrieved using hardware-supported interpolation (e.g., trilinear) of the surrounding voxels [G]. This avoids the computational cost of software-based interpolation [G].
4.  **Transfer Function Lookup**: The scalar value is mapped to optical properties (color $\mathbf{c}_i$ and opacity $\alpha_i$) using a 1D or 2D texture lookup (LUT) or a programmable shader function [G].
5.  **Front-to-Back Compositing**: Samples are composited into the final pixel color $\mathbf{C}_{out}$ and accumulated opacity $\alpha_{out}$ using the front-to-back volume rendering equation [G]:
    $$
    \mathbf{C}_{out} = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    In iterative form, for each sample $i$:
    $$
    \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_i \cdot \alpha_i
    $$
    $$
    \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i
    $$
    where $\mathbf{C}_{acc}$ and $\alpha_{acc}$ are initialized to $(0, 0)$ [G].
6.  **Early Ray Termination (ERT)**: To save computation, the ray marching loop is terminated if the accumulated opacity $\alpha_{acc}$ exceeds a threshold (typically 0.95 or 1.0) [G].

## Subtopics

### [Direct Volume Rendering](1184-direct-volume-rendering.md)
Direct Volume Rendering (DVR) projects a 3D volumetric dataset directly onto a 2D image plane without extracting intermediate geometric surfaces. It treats the volume as a semi-transparent participating medium that emits, transmits, and absorbs light, making it uniquely suited for visualizing amorphous structures like clouds, smoke, and internal medical tissues. Unlike Indirect Volume Rendering (IVR), which requires pre-processing to fit geometric primitives, DVR processes the raw voxel data directly, preserving full internal structure. It sets itself apart by its independence from the storage method, using an ACT module to mediate between the DVR technique and the texture representation.

### [Parallel Domain-Decomposed Ray Casting](3625-parallel-domain-decomposed-ray-casting.md)
Parallel Domain-Decomposed Ray Casting is a data-space subdivision technique that distributes a 3D volume dataset and the associated computational load across multiple processing units (engines or nodes) to render high-resolution datasets that exceed the memory capacity of a single machine. Unlike image-order rendering methods that partition the screen, this method partitions the volume into subvolumes (P-Blocks), allowing each engine to perform local ray tracing independently without inter-processor communication during the sampling phase. The final image is constructed by compositing the resulting partial images (subimages) in a specific front-to-back order, leveraging the associativity of the Porter and Duff 'over' compositing operator.

### [Volume Ray-Casting on Graphics Hardware](7443-volume-ray-casting-on-graphics-hardware.md)
This method is a multi-pass hardware rendering technique for regular voxel grids that performs parallel ray casting and integration using fragment programs, addressing the high computational load and fragment processing overhead of texture-based volume rendering. Unlike texture-based volume rendering which emphasizes boundaries and selects material values, this method combines dynamic sampling and hardware acceleration to handle the full volume integral. It exploits the intrinsic parallelism and efficient communication via a stream model on programmable graphics hardware. It relies on the Pixel Shader 2.0 API (DirectX9-level hardware) and features such as per-fragment texture fetches, texture render targets, and depth replace.

### [GPU-based Tiled Ray Casting with Depth Peeling](9631-gpu-based-tiled-ray-casting-with-depth-peeling.md)
This method is a hardware-accelerated ray casting algorithm for volume rendering of time-varying scalar fields on unstructured tetrahedral meshes. It solves the problem of rendering non-convex meshes on GPUs by combining screen tiling for performance with depth peeling to correctly handle ray re-entry into the mesh without convexification. It stores all mesh data in 2D textures (F32x4 format) to optimize GPU memory access and avoid 3D texture limitations.

### [Hardware-assisted Volume Deformation](9864-hardware-assisted-volume-deformation.md)
Hardware-assisted volume deformation renders deformed volumes by integrating the deformation process directly into the rendering pipeline, rather than pre-computing the deformed volume data. It solves the performance bottleneck of 3D resampling required for non-linear geometric transformations, enabling interactive visualization of dynamic deformations. Unlike methods that pre-compute the deformed volume (e.g., [LGL95]), this approach allows for dynamic deformations at interactive rates because the deformation is computed per-pixel in the fragment shader. It uses an inverse deformation function $u = d^{-1}$ to map deformed positions to undeformed texture coordinates.

### [Volume Rendering in 3D Slicer](10540-volume-rendering-in-3d-slicer.md)
Volume rendering in 3D Slicer is a visualization technique for displaying image volumes as 3D objects directly without requiring segmentation. It is accomplished by specifying color and opacity for each voxel based on its image intensity. Unlike [Direct Volume Rendering](1184-direct-volume-rendering.md) which may imply general algorithms, this implementation specifically refers to the VTK-based rendering pipeline integrated into the 3D Slicer medical imaging platform, offering both CPU and GPU-accelerated backends. It sets itself apart by providing a user-friendly interface for transfer function tuning via presets and control points, and by supporting multi-volume rendering and interactive masking.

### [GPU Based Single-Pass Raycasting](10854-gpu-based-single-pass-raycasting.md)
GPU Based Single-Pass Raycasting is a volume rendering technique where the volume is traversed along a single ray per pixel, implemented within the Volume Rendering Component framework. It solves the limitations of polygonal-based methods (which are limited in expressive power) and slicing techniques (which can lead to artifacts) by providing high-quality visual results. It is distinguished from its siblings by its implementation as a single-pass fragment shader execution on modern graphics hardware. It builds on [Hardware-Accelerated and GPU Implementations](9525-hardware-accelerated-and-gpu-implementations.md) and implements the emission-absorption optical model defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G].

### [GPU Implementation Architecture](11245-gpu-implementation-architecture.md)
This article describes two architectural approaches for GPU-accelerated volume rendering: a C++ inheritance-based IO resource management framework for CUDA renderers, and a GLSL-based fragment shader pipeline for spherical harmonic (SH) light transport. The first approach solves the problem of managing heterogeneous input/output resources across a class hierarchy of renderers, ensuring consistency through a non-virtual reset mechanism. The second approach solves the problem of computing complex light-material interactions by performing ray marching in a fragment shader while storing SH coefficients in 3D texture volumes, leveraging Framebuffer Objects (FBOs) and Multiple Render Targets (MRTs).

### [CUDA GPU Implementation](13016-cuda-gpu-implementation.md)
The CUDA GPU Implementation is a direct volume ray casting method that offloads the per-ray sampling, classification, and compositing loop to the NVIDIA CUDA architecture, mirroring the semantic behavior of a reference CPU marcher while leveraging hardware acceleration for real-time performance. It sets itself apart from CPU-based ray casting by utilizing the GPU's parallel thread architecture to significantly reduce computational complexity for intersection calculation, resampling, and compositing, and differs from generic hardware-accelerated approaches by explicitly decoupling ray traversal logic from the volume data structure to allow for adaptive algorithms and custom spatial indices.

### [Bricked Single-Pass Ray-Casting](13225-bricked-single-pass-ray-casting.md)
Bricked single-pass ray-casting is a hardware-accelerated technique for rendering volumetric datasets that exceed the capacity of GPU video memory. It solves the out-of-core rendering problem by storing a dynamic working set of volume bricks in a large brick cache texture and performing ray-marching in a single fragment shader pass. Unlike multi-pass approaches that render each brick separately, this method translates virtual volume coordinates to physical cache coordinates on-the-fly, enabling efficient rendering of large datasets while maintaining the visual quality of direct ray-casting.

### [Volume Fragment Shader (Direct Ray Marching)](14041-volume-fragment-shader-direct-ray-marching.md)
This method implements direct volume ray casting entirely within a GPU fragment shader, computing per-pixel ray parameters from camera matrices and executing the emission-absorption compositing loop directly in the fragment shader. It is distinguished from sibling methods by its reliance on hardware-accelerated texture sampling for trilinear interpolation and its specific handling of mask-based context visualization (ghosting) and intensity normalization within the shader logic itself.

### [Multithreaded Volume Rendering Pipeline](16598-multithreaded-volume-rendering-pipeline.md)
The Multithreaded Volume Rendering Pipeline is a hardware optimization technique designed to overcome data hazards in pipelined volume rendering architectures. It solves the problem where subsequent sample point addresses depend on the distance value of the current sample point, which causes pipeline stalls due to memory read delays. By processing multiple rays (threads) in a round-robin order, it maintains high pipeline utilization where sequential processing would drop below 10%.

### [WebGL/WebGPU Browser Implementations](17873-webgl-webgpu-browser-implementations.md)
This family implements direct volume ray casting within web browsers using WebGL or WebGPU APIs, solving the problem of rendering volumetric data without plugins by adapting GPU-accelerated ray marching to browser-specific constraints like the lack of 3D texture support in WebGL 1.0 or WebGPU's memory alignment rules [G]. It differs from desktop GPU implementations by prioritizing web standard compatibility and handling browser-specific data encoding workarounds, such as packing depth into RGBA channels or using 2D texture atlases [G].

### [OpenMP Parallelization](18350-openmp-parallelization.md)
This method uses OpenMP to parallelize the computation of rays intersecting a single data brick, complementing MPI domain decomposition which splits the dataset across processes. It distributes the workload of rays within a brick across multiple threads on a shared-memory node.

### [Multi-pass GPU Ray-casting](20755-multi-pass-gpu-ray-casting.md)
Multi-pass GPU ray-casting decomposes the volume rendering pipeline into distinct rendering passes to decouple ray intersection calculation from the final compositing step. Unlike single-pass approaches that compute all ray parameters within a single fragment shader invocation, this method uses intermediate textures to store geometric ray data (entry and exit positions) before performing the final ray-marching compositing.

### [GPU Volume Ray Casting](20858-gpu-volume-ray-casting.md)
GPU Volume Ray Casting is a hardware-accelerated volume rendering technique implemented in VTK as `vtkGPUVolumeRayCastMapper`. It is the default recommended method for computers with sufficient graphics capabilities, offering significantly faster rendering than CPU-based alternatives. It supports surface smoothing to remove staircase artifacts.

### [CUDA-OpenGL Interop Pipeline](21501-cuda-opengl-interop-pipeline.md)
The CUDA-OpenGL Interop Pipeline executes volume ray-casting computations in CUDA kernels while utilizing OpenGL for display and interaction. It solves CPU-GPU transfer latency by mapping OpenGL resources directly into CUDA address space, allowing the CUDA kernel to write final pixel colors directly to a pixel unpack buffer. This approach bypasses intermediate CPU-side accumulation, differing from pure OpenGL fragment shader implementations by offloading the heavy ray-marching loop to CUDA [G].

### Brick Boundary Clamping
A technique to clamp the last ray sample position to the volume or brick extents to prevent artifacts like holes in isosurfaces caused by tri-linear interpolation at brick boundaries [S2]. It clips each ray against the boundaries of the volume/brick using a method similar to Sutherland-Hodgman polygon clipping to find the intersection with the back face, repeated for the y- and z-axes [S2]. Using one voxel overlap between bricks and correct last sampling points is insufficient when using pre-integration because different sampling distances occur; this is overcome by using incremental pre-integration tables as presented by Weiler et al. [WKME03] [S2].

### Multi-GPU Volume Rendering
A strategy to increase model capacity with multiple GPUs by partitioning 3D space into non-overlapping tiles, where each GPU owns a single tile's NeRF [S3]. Rendering and training avoid blending by ensuring sample intervals do not extend beyond tile boundaries [S3]. Ray samples are distributed among GPUs based on the bounding box of the tiles, and sample attributes (color and density) are queried on each respective GPU [S3]. Volume rendering is performed through a global gather operation, consolidating information across all GPUs onto a single GPU to compute the final pixel color [S3]. During training, each GPU performs a global gather to obtain color and density from all other GPUs, computes the loss locally, and back-propagates gradients to its own parameters without gradient communication [S3]. This requires synchronizing $O(SK^2)$ data across GPUs, where $K$ is the number of GPUs and $S$ is the average number of samples per-ray per-GPU [S3].

### Plane Composing with Hardware Acceleration
A method that sends volume planes one by one as transparent textures to the AGP (Accelerated Graphics Port) using graphic accelerators, composing them back to front [S4, unofficial].

### VOGUE
A VLSI-based volume rendering architecture supporting image-order ray casting with programmable gradient computation and Phong shading [S5]. It supports three rendering modes based on its gradient computation kernel (8, 32, and 56 voxels) [S5]. Voxels are re-fetched on average 8, 32, and 56 times respectively to compute gradients and shading [S5]. The sample processing efficiency ($P_s$) is 0.075 for mode 1, 0.01875 for mode 2, and 0.01071 for mode 3 [S5]. The algorithmic speedup factor is assumed to be 3 due to early ray termination [S5]. Peak performance is ~6 SPPS per module in the fastest rendering mode [S5]. In large multi-module configurations, per-module sample processing efficiency decreases due to network overhead [S5].

### Volume Ray Casting with Surface Overlay
A method to visualize 3D voxel volume data overlaid on a 3D architectural surface model by casting rays from the viewpoint through the volume and surface, using hardware-accelerated GLSL shaders on the graphics card [S6]. For each pixel, a ray is cast from the viewer's viewpoint through the volume data set [S6]. A depth buffer (z-buffer) for the 3D surface model is computed from the given camera perspective using an off-screen visualization [S6]. For every pixel, it is determined if the ray intersects the front-most surface of the 3D building model using the depth buffer [S6]. If the ray intersects the surface, the ray casting process for the volume data behind that surface is aborted [S6]. Volume data values are accumulated or computed along the ray up to the intersection point or through the volume, depending on the selected shader method [S6]. A transfer function is applied to the computed volume data values to determine the final pixel color [S6]. The step width of the ray-casting algorithm is set globally [S6]. Unlike standard volume rendering, this method integrates a 3D surface model boundary to limit ray casting, allowing overlay of volume data on architectural models [S6].

### Hardware-Accelerated AMR Preview
An interactive, hardware-accelerated volume rendering approach to generate previews of AMR data [S7, unofficial]. It uses data duplicated in coarser hierarchy levels as a less accurate approximation for data in finer levels [S7, unofficial]. It uses a k-d-tree-like structure to partition an AMR hierarchy into blocks of homogeneous resolution and renders blocks in back-to-front order [S7, unofficial]. Traversal depth into individual patches is chosen based on view-dependent criteria (e.g., number of pixels covered by a voxel) and measured rendering time to achieve interactive rates [S7, unofficial].

### Hybrid CPU/GPU Representation
A dual-processor architecture where the CPU maintains/adjusts the octree and handles flexible blending modes, while the GPU renders the volume [S8, unofficial]. CPU octrees are synchronized with GPU octrees in a deferred fashion to maintain high interactive rates [S8, unofficial]. The target rendering performance is Stereo, 1680x1512 resolution per eye, 90 FPS [S8, unofficial].

### VERVE
A compact volume rendering accelerator developed at the University of Tübingen, implementing the conventional volume rendering ray casting pipeline [S9, unofficial].

## Background
Hardware-accelerated volume rendering emerged with the advent of programmable graphics pipelines (e.g., Pixel Shader 2.0) in the early 2000s, allowing complex ray marching loops to be executed in fragment shaders [G]. Early implementations focused on regular voxel grids and 3D texture lookups [S1]. The field has since expanded to include CUDA-based compute shaders for greater flexibility, multi-GPU strategies for large datasets [S3], and web-based implementations using WebGL/WebGPU [G]. Architectures like VOGUE and VERVE explored dedicated hardware/VLSI solutions for real-time ray casting [S5][S9, unofficial].

## Sources
[S1] High Resolution Medical 3D Data Sets on Mobile Devices and WebGL, https://doi.org/10.2312/localchapterevents/ceig/ceig12/021-029, fetched 2026-10-26
[S2] Optimized volume raycasting for graphics-hardware-based cluster systems, https://doi.org/10.2312/EGPGV/EGPGV06/059-066, fetched 2026-10-27
[S3] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
[S4] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
[S5] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S6] Volume Rendering in Architecture: Overlapping and combining 3d voxel volume data with 3d building models, https://doi.org/10.52842/conf.ecaade.2012.1.719, fetched 2026-10-26
[S7] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S8] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
[S9] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
