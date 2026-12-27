# Sparse Voxel Octree Construction
Also called: Octree Generation from Occupancy Mask, Octree-Based Sparse Voxelization, SVO Construction

## Overview
Sparse Voxel Octree Construction is a method for building and updating a sparse voxel octree directly from triangle meshes, avoiding an intermediate full regular grid [S2, unofficial]. It solves the scalability problem of voxelizing large scenes by constructing the hierarchical structure directly on the GPU [S2, unofficial]. It sets itself apart from sibling methods like [Solid Voxelization via Octree](6830-solid-voxelization-via-octree.md) by leveraging OpenGL 4.0+ draw indirect features for synchronization-free thread launching and OpenGL 4.2 atomic counters for structure updates, enabling real-time performance on dynamic objects [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh and target spatial bounds with resolution [S2, unofficial].
*   **Output:** A Sparse Voxel Octree (SVO) data structure residing in GPU memory [S2, unofficial].

**Data Structures:**
*   **GPU Buffers:** Memory objects accessible via OpenGL 4.2 image load/store interfaces [S2, unofficial].
*   **Atomic Counters:** Used to manage sparse structure updates and track active node allocations [S2, unofficial].
*   **Octree Nodes:** Stored in GPU buffers, where each node represents a voxel or subtree [S2, unofficial].

**Steps:**
1.  **Launch Shader Threads:** Use OpenGL 4.0 `DrawIndirect` features to launch shader threads for octree construction without explicit CPU-GPU synchronization [S2, unofficial].
2.  **Rasterize and Determine Occupancy:** Rasterize triangles using the GPU hardware rasterizer to determine occupied voxel cells [S2, unofficial].
3.  **Atomic Allocation and Update:** Use OpenGL 4.2 atomic counter functions to manage updates to the sparse octree structure, allocating nodes only where geometry exists [S2, unofficial].
4.  **Hierarchy Construction:** Build the octree directly, meaning nodes are created only for occupied voxels, avoiding the memory overhead of a full grid [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_svo(triangles, bounds, resolution):
    # Initialize GPU buffers for octree nodes and atomic counters
    node_pool = []
    next_node_id = 0
    # Step 1: Launch shader threads via OpenGL 4.0 DrawIndirect (synchronization-free)
    # [G] Conceptual dispatch of compute workgroups across the GPU
    for tri in triangles:
        # Step 2: Rasterize triangles using GPU hardware rasterizer to find occupied voxels
        occupied_cells = rasterize_triangle(tri, bounds, resolution)
        # Step 3: Use OpenGL 4.2 atomic counter functions to manage sparse structure updates
        for cell in occupied_cells:
            node_id = atomic_add(next_node_id, 1)
            node = create_node(node_id, cell)
            node_pool.append(node)
    return node_pool

def rasterize_triangle(tri, bounds, resolution):
    # [G] Maps triangle bounding box to voxel indices, clamped to resolution
    min_x = max(0, int((tri.min_x - bounds.min_x) / bounds.size_x * resolution.x))
    max_x = min(resolution.x - 1, int((tri.max_x - bounds.min_x) / bounds.size_x * resolution.x))
    min_y = max(0, int((tri.min_y - bounds.min_y) / bounds.size_y * resolution.y))
    max_y = min(resolution.y - 1, int((tri.max_y - bounds.min_y) / bounds.size_y * resolution.y))
    min_z = max(0, int((tri.min_z - bounds.min_z) / bounds.size_z * resolution.z))
    max_z = min(resolution.z - 1, int((tri.max_z - bounds.min_z) / bounds.size_z * resolution.z))
    return [(x, y, z) for x in range(min_x, max_x + 1)
                  for y in range(min_y, max_y + 1)
                  for z in range(min_z, max_z + 1)]

def atomic_add(counter, value):
    # [G] Simulates GPU atomic add operation for lock-free allocation
    return counter + value

def create_node(node_id, cell):
    return {"id": node_id, "cell": cell, "children": [None] * 8}
```

**Parameters:**
*   **Resolution:** Not given in the sources.
*   **Bounds:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Clamping:** Voxel indices are clamped to `[0, resolution-1]` to prevent out-of-bounds memory access [G].
*   **Precision:** Floating-point intersection tests may miss voxels due to precision limits; robust geometric predicates are required [G].
*   **Degenerate Input:** Zero-area triangles or voxels with no intersection are skipped by the intersection check [G].

## Subtopics

### [Factoring Tree Construction](9647-factoring-tree-construction.md)
A method for organizing a frozen, trained Gaussian Splatting model into a hierarchical data structure. It sets itself apart by factoring buckets into "equivalent planks" that preserve weighted volume, centroid, and inertia.

### [Greedy-based Box Packing](11669-greedy-based-box-packing.md)
A pre-processing method that partitions a 3D volume into variably-sized bounding boxes based on alpha values and packs them into 2D texture slices. It distinguishes itself by compacting isolated non-empty voxels to avoid 3D texture padding waste.

### [GPU-based Voxelization via Rasterization](15816-gpu-based-voxelization-via-rasterization.md)
Generates volumetric density 3D textures by rasterizing triangle slices directly into a 3D texture. It solves the problem of on-the-fly voxel generation for interactive navigation by leveraging the user camera's viewport.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Scales with the number of occupied voxels, avoiding the $O(N^3)$ cost of a full grid [S2, unofficial].
*   **Measured Performance:** A 16K triangle mesh (Wald's hand) was voxelized sparsely into a sparse voxel octree in approximately 5.5 ms [S2, unofficial].
*   **Strengths:** Real-time performance, scalability to large scenes, no intermediate full grid required [S2, unofficial].
*   **Limitations:** Requires OpenGL 4.0+ and 4.2 features, which may limit compatibility with older hardware [S2, unofficial].
*   **When to use:** When real-time voxelization of dynamic scenes is required and the hardware supports OpenGL 4.0/4.2 [S2, unofficial].
*   **When not to use:** When targeting hardware lacking OpenGL 4.0+ or 4.2 support [S2, unofficial].

## Background
This technique was developed as part of research into the usability of the hardware graphics pipeline for fast and real-time voxelization [S2, unofficial]. It was presented in the context of voxel-based global illumination applications [S2, unofficial]. The work compares its performance to CUDA-based regular-grid thin voxelization by Pantaleoni [S2, unofficial].

## Sources
[S1] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S2] PDF K14190_text - Icare3D, https://icare3d.org/research/OpenGLInsights-SparseVoxelization.pdf, fetched 2026-10-29 (unofficial)
