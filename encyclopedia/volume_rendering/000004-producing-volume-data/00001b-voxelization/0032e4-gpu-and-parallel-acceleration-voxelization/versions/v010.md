# GPU and Parallel Acceleration Voxelization


## Overview
This family encompasses methods that accelerate the conversion of continuous geometric primitives (meshes, points) into discrete 3D voxel grids by leveraging parallel hardware architectures, primarily GPUs via CUDA/OpenGL/DirectX, and multi-threaded CPUs [G]. It solves the performance bottleneck of sequential CPU-based voxelization, enabling real-time or near-real-time processing for dynamic scenes and large-scale data [G]. What sets this family apart from its siblings is the explicit exploitation of massive parallelism (thread-level or SIMD) to handle the embarrassingly parallel nature of rasterization or spatial partitioning, often utilizing hardware-specific features like MSAA, atomics, or compute shaders to resolve write conflicts and manage memory [G].

## Shared principles

## Subtopics

### [Per-Pixel Linked List Voxelization](1187-per-pixel-linked-list-voxelization.md)
Preserves individual fragment instances in depth-sorted linked lists per pixel using SSBOs and atomics, chosen when exact fragment ordering is required for subsequent ray marching or sorting.

### [Atomic Color Averaging in Voxelization](3529-atomic-color-averaging-in-voxelization.md)
Composites multiple fragment colors into a single voxel using atomic compare-and-swap and incremental averaging, chosen for dynamic revoxelization where write-order independence and time-coherence are critical.

### [Parallel CPU Voxelization](7135-parallel-cpu-voxelization.md)
Distributes voxelization workload across CPU cores using thread pools, chosen as a fallback when CUDA is unavailable or for small models where GPU overhead is unjustified.

### [MSAA Voxelization](7412-msaa-voxelization.md)
Approximates conservative rasterization using hardware MSAA to determine primitive coverage, chosen to avoid the computational overhead of explicit edge expansion in geometry shaders.

### [GPU-based Voxel Query via Conditional Histogram Computation](10393-gpu-based-voxel-query-via-conditional-histogram-computation.md)
Accelerates multivariate voxel queries by computing joint conditional histograms via GPU traversal, chosen for data with uniformly high variance where spatial hierarchies are inefficient.

### [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md)
Converts primitives to voxels using NVIDIA CUDA parallelism, chosen for foundational real-time performance on NVIDIA hardware, often based on Schwarz and Seidel's method.

### Low-Detail Obstacle Voxelization
- **Definition**: Using simplified meshes for obstacles to allow voxelization at every frame with little performance cost [S1, unofficial].
- **Parameter**: Mesh LOD: Use a low level of detail mesh for each obstacle [S1, unofficial].

### Voxelization Engine Workload Distribution
- **Definition**: A pipeline architecture distributing voxelization tasks between CPU and GPU to handle ROI computation, classification, and rasterization efficiently [S2, unofficial].
- **Step**: CPU: Compute Region of Interest (ROI) by updating index buffer dynamically. Perform normal-based classification and bucket sorting for polygonal models [S2, unofficial]. Transfer updated data through AGP port. GPU: Rasterize classified primitives in streaming mode. Encode and store results as 2D textures in three directional sheet buffers [S2, unofficial]. Create proxy rectangles to texture map patches for rendering/access [S2, unofficial].

### Crack-Free Voxelization via Axis Swizzling
- **Definition**: A technique to fix 'cracks' (holes/slots) in voxelization caused by steep primitive slopes relative to the view direction [S3, unofficial]. It selects the projection direction (X, Y, or Z axis) based on the face normal to present the largest face area, avoiding high depth gradients [S3, unofficial].
- **Step**: In the Geometry Shader (GS), per primitive, select the projection direction from the X, Y, and Z axes according to the face normal [S3, unofficial]. Swizzle the X, Y, and Z components of the vertex positions in the Geometry Shader to change the projection direction [S3, unofficial]. This allows rendering from 3 directions without 3 separate render passes [S3, unofficial]. In the Pixel Shader, restore the coordinate components according to the information passed from the Geometry Shader [S3, unofficial].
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
GPU-based voxelization has evolved from simple rasterization techniques to complex parallel pipelines leveraging hardware-specific features [G]. Early implementations relied on standard rasterization with post-processing, while modern approaches utilize compute shaders, atomics, and specialized hardware features like MSAA for conservative rasterization approximation [G]. The field is driven by the need for real-time applications such as fluid simulation, global illumination (Voxel GI), and dynamic scene analysis [G]. Key developments include the integration of workload distribution between CPU and GPU [S2, unofficial], the use of axis swizzling to prevent artifacts [S3, unofficial], and the parallelization of visualization tools like VFIVE [S4].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S3] https://developer.nvidia.com/content/basics-gpu-voxelization, fetched 2026-10-28 (unofficial)
[S4] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S5] Fix voxel GI/AO cone tracing, https://github.com/armory3d/armory/pull/3343, fetched 2026-10-26 (unofficial)
