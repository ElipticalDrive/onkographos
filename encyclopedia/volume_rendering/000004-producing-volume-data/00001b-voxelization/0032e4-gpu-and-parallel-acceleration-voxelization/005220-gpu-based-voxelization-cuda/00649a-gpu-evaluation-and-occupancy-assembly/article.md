# GPU Evaluation and Occupancy Assembly

Also called: CUDA Voxelization Kernel

## Overview
This method performs the core GPU-side computation for voxelizing 3D data by evaluating geometric primitives against a voxel grid and assembling the resulting occupancy flags [S1, unofficial]. It serves as the computational engine for GPU-based voxelization, translating continuous scene representations into discrete voxel grids [G]. Unlike sibling methods that handle specific data structures or specialized inputs, this kernel focuses on the general parallel evaluation and assembly pipeline [G]. It builds on [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md) by providing the specific kernel logic for occupancy determination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of geometric primitives (e.g., triangles, splats), camera parameters (if view-dependent), and voxel grid dimensions ($N_x, N_y, N_z$) and resolution ($\Delta$) [G].
*   **Outputs:** A 3D occupancy grid (or sparse representation) indicating which voxels are occupied [G].

**Data Structures:**
*   **Voxel Grid:** A 3D array or hash map mapping $(i, j, k)$ indices to boolean or integer occupancy values [G].
*   **Primitive Buffer:** Device-accessible memory containing primitive data (vertices, attributes) [G].

**Steps:**
1.  **Dispatch:** Launch a CUDA kernel where each thread block or thread is responsible for evaluating one or more voxels or primitives [G].
2.  **Evaluation:** For each assigned voxel, determine if it intersects with any input primitive [G]. This involves transforming the voxel center or bounds into the primitive's local space and performing intersection tests [G].
3.  **Assembly:** Write the occupancy result to the output grid [G]. If using a sparse structure, compute the hash key and write to the hash table [G].
4.  **Synchronization:** Ensure all writes are complete before the grid is accessed by subsequent stages [G].

**Formulas:**
*   Voxel index to world position: $P_{world} = P_{center} + \Delta \cdot (i, j, k)$, where $P_{center}$ is the grid origin, $\Delta$ is the voxel size, and $(i, j, k)$ are integer grid indices [G].
*   Occupancy flag: $O_{ijk} = 1 \text{ if } \exists \text{ primitive } p \text{ s.t. } \text{intersect}(voxel_{ijk}, p), \text{ else } 0$ [G].

**Parameters:**
*   **Block Size:** Typically 256 or 512 threads per block, depending on occupancy requirements [G].
*   **Grid Resolution:** Determined by scene bounds and desired detail [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point inaccuracies in intersection tests can lead to holes or artifacts. Use robust geometric predicates if possible [G].
*   **Boundaries:** Voxels on the grid boundary must be handled correctly to avoid out-of-bounds memory access [G].
*   **Degenerate Input:** Empty primitives or zero-volume voxels should be skipped or handled gracefully [G].
*   **Memory Management:** Using raw `cudaMalloc` instead of memory pools leads to inefficient VRAM usage and fragmentation; on a 5M scene, VRAM sits at 1.75 GB after model reset and peaks at 2.25 GB [S1, unofficial].
*   **Data Transfer Overhead:** Copying data to the host for processing negates GPU benefits; for example, copying four tensors to the host (220 MB for 5M splats) to redo sigmoid, exp, and quaternion→axes in a TBB loop that SplatData already does on the GPU [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_occupancy_kernel(voxel_centers, occupancy_grid, primitives):
    """
    Simulates a CUDA kernel where each thread processes one voxel index.
    voxel_centers: list of (x, y, z) tuples for each voxel center.
    occupancy_grid: list of integers (0 or 1) initialized to 0.
    primitives: list of primitive objects with .type, .center, .radius, etc.
    """
    for idx in range(len(voxel_centers)):
        center = voxel_centers[idx]
        occupied = False
        
        # Evaluate each primitive against the voxel
        for prim in primitives:
            if intersect_primitive_voxel(prim, center):
                occupied = True
                break  # Optimization: stop if already occupied
        
        if occupied:
            occupancy_grid[idx] = 1

def intersect_primitive_voxel(prim, center):
    """Example intersection test for a sphere primitive."""
    if prim.type == "SPHERE":
        dx = center[0] - prim.center[0]
        dy = center[1] - prim.center[1]
        dz = center[2] - prim.center[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        return dist_sq <= prim.radius * prim.radius
    # Other primitive types handled similarly [G]
    return False
```

## Subtopics

### [GPU-Based Voxel Carving with Systematic Occlusion Handling](21365-gpu-based-voxel-carving-with-systematic-occlusion-handling.md)
Computes minimal visual hulls with occlusion awareness by integrating depth-based occlusion maps into the silhouette projection process. Choose when static occlusions are present.

## Operating characteristics
*   **Time Complexity:** $O(V \cdot P)$ for dense grids, where $V$ is voxels and $P$ is primitives [G]. Optimized implementations use spatial acceleration structures to reduce this [G].
*   **Memory Complexity:** $O(V)$ for dense grids, or $O(O)$ for sparse grids, where $O$ is occupied voxels [G].
*   **Performance:** Highly parallelizable. Performance scales with GPU compute power and memory bandwidth [G].
*   **Strengths:** Fast, scalable, leverages GPU parallelism [G].
*   **Limitations:** Memory usage can be high for dense grids. Precision issues may arise [G].
*   **When to Use:** Real-time voxelization, large-scale scenes [G].
*   **When Not to Use:** Extremely sparse scenes where CPU-based methods might be more efficient due to overhead [G].

**Pitfalls from Sources:**
*   Memory management: Using raw `cudaMalloc` instead of memory pools can lead to inefficient VRAM usage and fragmentation [S1, unofficial].
*   Data transfer overhead: Copying data to the host for processing (e.g., sorting, attribute computation) negates GPU benefits [S1, unofficial].

## Background
This method is a fundamental component of GPU-accelerated volume rendering and collision detection pipelines, particularly those using CUDA [S1, unofficial]. It enables the efficient conversion of continuous geometric data into discrete voxel representations suitable for ray marching or other volume rendering techniques [G].

## Sources
[S1] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
