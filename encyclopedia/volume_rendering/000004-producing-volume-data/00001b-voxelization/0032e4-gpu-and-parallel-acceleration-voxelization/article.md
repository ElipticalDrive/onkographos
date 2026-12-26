# GPU and Parallel Acceleration Voxelization


## Overview
This family encompasses methods that accelerate the conversion of continuous geometric primitives or procedural data into discrete 3D voxel grids by leveraging parallel processing architectures, primarily GPUs via rasterization pipelines and compute shaders, and CPUs via multi-threading [S1, unofficial][S2, unofficial][S3, unofficial][S4][S5, unofficial]. It solves the performance bottleneck of naive voxelization by distributing workload across multiple processing units, utilizing techniques such as atomic operations, MSAA rasterization, and thread pools [S1, unofficial][S2, unofficial][S3, unofficial][S4][S5, unofficial]. It sets itself apart from sequential methods by executing primitive processing concurrently, and from sparse/hierarchical methods by typically operating directly on dense or semi-dense grid occupancy [S1, unofficial][S2, unofficial][S3, unofficial].

## Shared principles
All methods in this family share the following mechanisms [G]:
1. **Parallel Primitive Dispatch**: Geometric primitives (triangles, points, segments) are distributed across processing units (CUDA thread blocks, CPU threads, or GPU rasterization pipelines). Each unit is responsible for processing one or more primitives and updating the voxel grid [G].
2. **Atomic Operations**: Multiple processing units may attempt to update the same voxel (e.g., when multiple triangles overlap a voxel). Atomic operations (e.g., `atomicOr`, `atomicAdd`, `atomicCompSwap`) are used to ensure thread-safe updates to the shared voxel grid memory [G].
3. **Grid Coordinate Mapping**: Continuous coordinates are mapped to discrete grid indices using floor/ceil operations based on the voxel size and grid origin [G].
4. **Bounding Volume Culling**: To minimize unnecessary intersection tests, each primitive is associated with a bounding volume (AABB) [G].
5. **Memory Coalescing**: Data structures (vertex buffers, index buffers) are organized to allow coalesced memory accesses by threads within a warp, maximizing memory bandwidth utilization [G].

## Subtopics

### [Per-Pixel Linked List Voxelization](1187-per-pixel-linked-list-voxelization.md)
Uses GPU rasterization to build linked lists of fragment depths per pixel, preserving individual fragment instances rather than averaging them. Choose when depth-ordering is required for accurate solid voxelization or shadow casting.

### [Atomic Color Averaging in Voxelization](3529-atomic-color-averaging-in-voxelization.md)
Uses atomic compare-and-swap operations to incrementally compute a running average of fragment colors into a single voxel, solving write-ordering artifacts. Choose for dynamic revoxelization where color averaging is acceptable and flickering must be avoided.

### [Parallel CPU Voxelization](7135-parallel-cpu-voxelization.md)
Multi-threaded CPU-based voxelization using `ThreadPoolExecutor` to distribute workload across cores, avoiding CUDA compilation overhead. Choose when CUDA devices are unavailable, incompatible, or when the model is too small to justify GPU overhead.

### [MSAA Voxelization](7412-msaa-voxelization.md)
Approximates conservative rasterization by leveraging Multi-Sampling Anti-Aliasing (MSAA) hardware to determine primitive coverage, avoiding explicit edge expansion in the Geometry Shader. Choose for fast, hardware-accelerated solid voxelization where explicit edge expansion is too costly.

### [GPU-based Voxel Query via Conditional Histogram Computation](10393-gpu-based-voxel-query-via-conditional-histogram-computation.md)
Accelerates multivariate voxel queries by computing joint conditional histograms via GPU volume traversal, avoiding the overhead of spatial hierarchy structures for data with uniformly high variance. Choose for statistical querying of multivariate volumes where spatial hierarchies are inefficient.

### [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md)
CUDA-accelerated methods operating directly on 3D grid occupancy using per-triangle column crossings and prefix XOR operations for occupancy tracking, rather than sparse hash structures. Choose for high-performance, custom CUDA implementations requiring fine-grained control over thread blocks and atomic occupancy tracking.

### Low-Detail Obstacle Voxelization
- **Definition**: Using simplified meshes for obstacles to allow voxelization at every frame with little performance cost [S1, unofficial].
- **Parameter**: Mesh LOD: Use a low level of detail mesh for each obstacle [S1, unofficial].

### Voxelization Engine Workload Distribution
- **Definition**: A pipeline architecture distributing voxelization tasks between CPU and GPU to handle ROI computation, classification, and rasterization efficiently [S2, unofficial].
- **Step**: CPU: Compute Region of Interest (ROI) by updating index buffer dynamically [S2, unofficial]. Perform normal-based classification and bucket sorting for polygonal models [S2, unofficial]. Transfer updated data through AGP port [S2, unofficial]. GPU: Rasterize classified primitives in streaming mode [S2, unofficial]. Encode and store results as 2D textures in three directional sheet buffers [S2, unofficial]. Create proxy rectangles to texture map patches for rendering/access [S2, unofficial].

### Crack-Free Voxelization via Axis Swizzling
- **Definition**: A technique to fix 'cracks' (holes/slots) in voxelization caused by steep primitive slopes relative to the view direction [S3, unofficial].
- **Step**: In the Geometry Shader (GS), per primitive, select the projection direction from the X, Y, and Z axes according to the face normal [S3, unofficial]. Swizzle the X, Y, and Z components of the vertex positions in the Geometry Shader to change the projection direction [S3, unofficial]. This allows rendering from 3 directions without 3 separate render passes [S3, unofficial].
- **Formula**: Crack Condition: If $|ddx(depth)| > 1.0$ or $|ddy(depth)| > 1.0$, cracks occur perpendicular to the depth direction. Calculated in the pixel shader [S3, unofficial].

### VFIVE Parallelization
- **Definition**: Parallelization of VFIVE using OpenMP to accelerate calculations and handle large-scale data within acceptable time [S4].

### Voxelization with AABB Clipping and Directional Packing
- **Definition**: Accelerates voxelization using an AABB clipping mechanism and computes lighting during the voxelization pass, packing light direction components into voxel render targets for later normalization [S5, unofficial].
- **Step**: 1. Use AABB mechanism to cull geometry during voxelization [S5, unofficial]. 2. Compute direction weights for light contributions [S5, unofficial]. 3. If `direction_weights.x > 0`, pack base color and opacity into a `vec4` [S5, unofficial]. 4. Perform lighting calculations inside the voxelizer [S5, unofficial]. 5. Pack light direction components into voxel render targets using `imageAtomicAdd` with scaling factor 1024 [S5, unofficial].
- **Layout**: Voxel target layout for light direction: `ivec3(writecoords + ivec3(face_offsets.x, 0, voxelgiResolution.x * 12))` stores `uint(light_direction.r * 1024)`, `*13` stores `G`, `*14` stores `B`, `*15` stores `uint(1)` [S5, unofficial].
- **Code**: `imageAtomicAdd(voxels, ivec3(writecoords + ivec3(face_offsets.x, 0, voxelgiResolution.x * 12)), uint(light_direction.r * 1024));` [S5, unofficial].
- **Pitfall**: Without writing the directional light components to the voxel targets, normalization in `voxels_temporal` fails, producing messy results [S5, unofficial].

## Background
Early voxelization relied on CPU processing, which proved insufficient for dynamic scenes and complex models [S2, unofficial]. GPU acceleration was adopted to handle real-time requirements, initially leveraging rasterization pipelines and later compute shaders [S1, unofficial][S3, unofficial][S4]. Key developments include using MSAA to approximate conservative rasterization for solid voxelization [S1, unofficial], atomic compare-and-swap operations to resolve write-ordering conflicts during color averaging [S2, unofficial], and axis-swizzling in Geometry Shaders to prevent cracks caused by steep depth gradients [S3, unofficial]. Hybrid architectures emerged to distribute workloads, with CPUs handling Region of Interest (ROI) computation and classification while GPUs perform streaming rasterization [S2, unofficial]. Modern techniques also integrate lighting calculations directly into the voxelization pass, packing directional light components into render targets for subsequent normalization [S5, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S3] https://developer.nvidia.com/content/basics-gpu-voxelization, fetched 2026-10-28 (unofficial)
[S4] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S5] Fix voxel GI/AO cone tracing, https://github.com/armory3d/armory/pull/3343, fetched 2026-10-26 (unofficial)
