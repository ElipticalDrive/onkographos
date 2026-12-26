# GPU-based Voxelization (CUDA)
## Overview
This family covers CUDA-accelerated methods for converting continuous geometric primitives or procedural shapes into discrete 3D voxel grids [S1][S3, unofficial]. It sets itself apart from [Per-Pixel Linked List Voxelization](1187-per-pixel-linked-list-voxelization.md) by operating directly on 3D grid occupancy, and from [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md) by utilizing per-triangle column crossings and prefix XOR operations for occupancy tracking rather than sparse hash structures [S3, unofficial].
## Shared principles
All methods in this family share the following mechanisms:
1. **Parallel Primitive Dispatch:** Geometric primitives (triangles, points, segments) are distributed across CUDA thread blocks. Each thread or block is responsible for processing one or more primitives and updating the voxel grid [G].
2. **Atomic Operations:** Multiple threads may attempt to update the same voxel (e.g., when multiple triangles overlap a voxel). Atomic operations (e.g., `atomicOr`, `atomicAdd`) are used to ensure thread-safe updates to the shared voxel grid memory [G].
3. **Grid Coordinate Mapping:** Continuous coordinates are mapped to discrete grid indices using floor/ceil operations based on the voxel size and grid origin [G].
4. **Bounding Volume Culling:** To minimize unnecessary intersection tests, each primitive is associated with a bounding volume (AABB) [G].
5. **Memory Coalescing:** Data structures (vertex buffers, index buffers) are organized to allow coalesced memory accesses by threads within a warp, maximizing memory bandwidth utilization [G].
## Subtopics

### [Vessel Voxelizer](2321-vessel-voxelizer.md)
A specialized CUDA method for converting vascular structures (line segments with radii) into fuzzy voxel volumes. It differs from general mesh voxelizers by using supersampling within voxels to calculate the fill fraction of the vessel, rather than binary occupancy. Choose this when dealing with tubular geometry where partial volume effects are critical.

### [Flexible Dual Grid Mesh Voxelization](2640-flexible-dual-grid-mesh-voxelization.md)
Determines active sparse voxels intersected by a triangle mesh and solves a Quadratic Error Function (QEF) to compute dual vertex positions. It serves as the foundational occupancy and geometry reconstruction stage for the O-Voxel representation. Choose this when dual-grid reconstruction is required for high-fidelity surface representation.

### [CUDA Voxelizer GPU Voxelization](6757-cuda-voxelizer-gpu-voxelization.md)
A rasterization-based method for converting polygon meshes into voxel grids, supporting both surface and solid voxelization. It implements the approach by Schwarz and Seidel, optimized for high throughput using CUDA atomic operations and persistent threads. It differs from [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md) by using a dense, bit-packed 3D grid rather than a sparse hash structure. Choose this for high-performance surface or solid voxelization of triangle meshes.

### [GPU Evaluation and Occupancy Assembly](19172-gpu-evaluation-and-occupancy-assembly.md)
Performs GPU-accelerated voxelization by evaluating geometric primitives against a target grid and assembling occupancy data. It serves as the computational core for [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md), translating continuous scene data into discrete voxel flags [G]. It differs from siblings like [Vessel Voxelizer](2321-vessel-voxelizer.md) by focusing on raw parallel evaluation and assembly rather than specific topological representations [G].

### [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md)
A SYCL implementation of the NVIDIA BEVFusion PointPillars lidar voxelization operator that uses open-addressing hash tables for sparse voxel storage. It solves the memory overflow problem of dense voxelization on fine-grained grids by allocating memory proportional to the number of points rather than the grid volume. Unlike its CUDA parent [GPU-based Voxelization (CUDA)], this method is optimized for Intel Arc GPUs using relaxed atomics and register accumulation, achieving 3.5–3.8× speedup over the baseline while maintaining half-precision accuracy.

### [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md)
Constructs a Sparse Voxel Octree (SVO) from surface voxels using a bottom-up approach. It groups adjacent surface voxels into parent nodes based on Morton code adjacency. Unlike top-down methods that recursively subdivide empty space, this approach starts with the leaf voxels and merges them into higher-level nodes, making it suitable for GPU-based parallel pipelines where voxelization is already complete.

### [Conservative Swept Volume Boundary Approximation](24107-conservative-swept-volume-boundary-approximation.md)
Computes a conservative voxelization of a swept volume by rendering an offset geometry to six depth buffers, ensuring the resulting voxels contain the true swept volume and account for rasterization non-conservativeness. It differs from standard rasterization-based voxelization by explicitly rendering the Minkowski sum offset of the generator mesh, thereby guaranteeing that concavities hidden from the six principal viewing directions are still captured within the voxel bounds.

### Scene Unification
- [S1] A process to convert a scene consisting of a voxel grid and a list of procedural shapes into a single unified voxel grid to improve rendering performance and integrate copied parts.
- Execute a CUDA kernel that runs `querySDF` for each voxel, storing retrieved distances in a new voxel grid [S1].
- Clear the list of shapes and replace the old voxel grid with the new unified one [S1].

### Precalculated Temporal Weights
- [S2] An optimization that reduces computational complexity by precalculating temporal weights once per epoch per A-scan instead of recalculating them for every neighbor of every voxel.
- Recognize that voxels of each A-scan share the same temporal weight in each specific timestamp [S2].
- Precalculate temporal weights using a light CUDA kernel [S2].
- Reuse the precalculated weights for every voxel in each A-scan before launching the processing for each timestamp [S2].
- Calculation complexity reduces from $300 * 300 * 4096 * 27$ temporal weights to $300 * 300$ temporal weights [S2].
- Processing time of 382.93 ms (2.6 volumes per second) [S2].
- Achieves a 1.59× speedup over the naive version [S2].

### TSMC ARAP Volume Tracking (CUDA Backend)
- [S3, unofficial] Optional CUDA backend that accelerates volume voxelization, point assignment, and tracking statistics for dynamic 4D geometry data.
- Enable via `<mode>process cuda</mode>` [S3, unofficial]. Routes voxelization and nearest-cell assignment to `Native/libarapcuda.so` [S3, unofficial]. Grid remains on GPU per frame. Managed code runs unchanged when flag is absent [S3, unofficial].
- `CMAKE_CUDA_ARCHITECTURES` defaults to 89 (sm_89/RTX 4090); can be overridden at build time [S3, unofficial].
- `if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES) set(CMAKE_CUDA_ARCHITECTURES 89) # RTX 4090 endif()` [S3, unofficial].
- Fails on GPUs with compute capability < sm_89 unless `CMAKE_CUDA_ARCHITECTURES` is widened [S3, unofficial]. Non-finite assignment inputs trigger unhandled device errors [S3, unofficial].
- 260.8 s → 14.9 s wall time for 10 frames, 2000 points, 512 grid on RTX 4090 [S3, unofficial].

## Background
The techniques in this family are documented in recent research on SDF unification [S1], real-time OCT reconstruction [S2], and dynamic 4D geometry tracking [S3, unofficial]. Not given in the sources.

## Sources
[S1] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
[S2] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
[S3] Add optional CUDA backend to TSMC ARAP volume tracking, https://github.com/open4dfoundation/Open4D/pull/66, fetched 2026-10-26 (unofficial)
