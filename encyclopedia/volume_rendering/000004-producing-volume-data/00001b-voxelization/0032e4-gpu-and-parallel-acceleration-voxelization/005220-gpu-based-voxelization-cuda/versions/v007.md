# GPU-based Voxelization (CUDA)


## Overview
GPU-based Voxelization (CUDA) converts continuous geometric primitives into discrete 3D voxel grids by leveraging the massive parallelism of NVIDIA CUDA architectures [G]. It solves the performance bottleneck of CPU-based voxelization by processing primitives concurrently, using atomic operations or parallel accumulation to resolve overlaps in voxel grids [G]. It is distinguished from its siblings by its foundational use of parallel rasterization techniques (specifically Schwarz and Seidel's method) optimized for real-time performance on GPU hardware, whereas alternatives like [Per-Pixel Linked List Voxelization](1187-per-pixel-linked-list-voxelization.md) focus on specific data structures or [MSAA Voxelization](7412-msaa-voxelization.md) focuses on anti-aliasing artifacts [G].

## Shared principles
See [Voxelization](12-voxelization.md) for shared principles [G].

## Subtopics

### [Vessel Voxelizer](2321-vessel-voxelizer.md)
A CUDA-accelerated method for converting vascular line segments into fuzzy voxel volumes using deterministic grid supersampling. It is chosen for soft-tissue rendering where volumetric density is more critical than sharp boundaries.

### [Flexible Dual Grid Mesh Voxelization](2640-flexible-dual-grid-mesh-voxelization.md)
Determines active sparse voxels and solves an enhanced Quadratic Error Function (QEF) for dual vertex positions. It serves as the foundation for geometry reconstruction and volumetric surface properties.

### [CUDA Voxelizer GPU Voxelization](6757-cuda-voxelizer-gpu-voxelization.md)
The core implementation of parallel rasterization for surface and solid voxelization using bit-packed grids and atomic operations. It is the standard dense/semi-dense approach for real-time mesh voxelization.

### [GPU Evaluation and Occupancy Assembly](19172-gpu-evaluation-and-occupancy-assembly.md)
The general computational engine for evaluating geometric primitives against a voxel grid and assembling occupancy flags. It provides the kernel logic for general parallel evaluation.

### [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md)
Uses a hash table for open addressing to map sparse 3D points to voxels, solving memory overflow issues in high-resolution settings. It is chosen when dense grids exceed available VRAM.

### [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md)
Constructs a Sparse Voxel Octree (SVO) from surface voxels using a bottom-up approach on the GPU. It is chosen for hierarchical spatial representations.

### [Conservative Swept Volume Boundary Approximation](24107-conservative-swept-volume-boundary-approximation.md)
Computes conservative voxelization of swept volumes by rendering offset geometry to depth buffers. It is chosen for clearance and distance checks requiring watertight, conservative boundaries.

### Scene Unification
A process to convert a scene consisting of a voxel grid and a list of procedural shapes into a single unified voxel grid to improve rendering performance and integrate copied parts [S1]. It executes a CUDA kernel that runs `querySDF` for each voxel, storing retrieved distances in a new voxel grid [S1]. After execution, it clears the list of shapes and replaces the old voxel grid with the new unified one [S1].

### Precalculated Temporal Weights
An optimization that reduces computational complexity by precalculating temporal weights once per epoch per A-scan instead of recalculating them for every neighbor of every voxel [S2]. It recognizes that voxels of each A-scan share the same temporal weight in each specific timestamp [S2]. Temporal weights are precalculated using a light CUDA kernel and reused for every voxel in each A-scan before launching the processing for each timestamp [S2]. Calculation complexity reduces from $300 \times 300 \times 4096 \times 27$ temporal weights to $300 \times 300$ temporal weights [S2]. Processing time is 382.93 ms (2.6 volumes per second), achieving a 1.59× speedup over the naive version [S2].

### TSMC ARAP Volume Tracking (CUDA Backend)
Optional CUDA backend that accelerates volume voxelization, point assignment, and tracking statistics for dynamic 4D geometry data [S3, unofficial]. It is enabled via `<mode>process cuda</mode>` and routes voxelization and nearest-cell assignment to `Native/libarapcuda.so` [S3, unofficial]. The grid remains on GPU per frame, and managed code runs unchanged when the flag is absent [S3, unofficial]. `CMAKE_CUDA_ARCHITECTURES` defaults to 89 (sm_89/RTX 4090) and can be overridden at build time [S3, unofficial]. The build configuration uses `if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES) set(CMAKE_CUDA_ARCHITECTURES 89) # RTX 4090 endif()` [S3, unofficial]. It fails on GPUs with compute capability < sm_89 unless `CMAKE_CUDA_ARCHITECTURES` is widened, and non-finite assignment inputs trigger unhandled device errors [S3, unofficial]. There is no automatic CPU fallback [S3, unofficial]. It achieves 260.8 s → 14.9 s wall time for 10 frames, 2000 points, 512 grid on RTX 4090 [S3, unofficial].

## Background
The method originates from the work of Schwarz and Seidel, who described parallel rasterization techniques for voxelization [G]. It was implemented using Python and C++ together with CUDA kernels for hardware acceleration in systems dealing with SDF creation from RGB-D data (TSDF fusion and JFA) [S1]. The approach leverages CUDA parallelism to process primitives concurrently, using atomic operations or parallel accumulation to resolve overlaps in voxel grids [G]. It is distinct from sparse construction methods like [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md) by producing a dense or semi-dense grid directly [G].

## Sources
[S1] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
[S2] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
[S3] Add optional CUDA backend to TSMC ARAP volume tracking, https://github.com/open4dfoundation/Open4D/pull/66, fetched 2026-10-26 (unofficial)
