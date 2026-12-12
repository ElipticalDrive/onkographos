# Multi-resolution grids

Also called: Hierarchical Grid Traversal > Multi-level Grid Structures > Multi-resolution grids, Hierarchical voxel grids, JW89, Jevans and Wyvill method, Jevans and Wyvill's approach

## Overview
Multi-resolution grids (also known as recursive grids or hierarchical voxel grids) are a hierarchical acceleration structure for ray tracing that recursively subdivides uniform grids based on object density [S1, unofficial][S2][S3, unofficial]. Unlike sibling methods such as the Hierarchy of Uniform Grids (HUG) where voxels may overlap and require mailbox checks, multi-resolution grids ensure that nested grids along a ray path are disjoint, allowing each to be tested exactly once [S1, unofficial]. This top-down approach efficiently handles scenes containing both large, regularly distributed objects and small, dense clusters [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of geometric primitives and a global bounding box defining the scene extent [G].
*   **Output:** A hierarchical grid structure rooted at a Level 0 uniform grid, where internal nodes point to finer sub-grids and leaf nodes contain lists of primitives [S2].

**Data Structures:**
The structure uses two voxel types [S2]:
1.  **Leaf Voxel:** Contains a list of primitives that intersect the voxel volume [S2].
2.  **Internal Voxel:** Maintains a pointer to a child sub-grid (Level $L+1$) [S2]. Non-empty internal voxels are stored in a hash table to enable efficient indexing at deep recursion levels [S2].

**Build Algorithm (Top-Down):**
The construction begins with all primitives inserted into a single root voxel [S2]. The algorithm recursively subdivides voxels that exceed a primitive count threshold [S1, unofficial].

1.  **Initialization:** Start with a single root voxel containing all primitives [S2].
2.  **Recursive Subdivision:** For each voxel in the current level:
    *   Check if the number of primitives in the voxel exceeds a threshold $T_{thresh}$ [S1, unofficial].
    *   Check if the current depth is less than the maximum allowed depth $D_{max}$ [S1, unofficial][S2].
    *   If both conditions are met, convert the current voxel to an **Internal Voxel** [S2].
    *   Create a new child sub-grid (Level $L+1$) with a specified resolution (e.g., $2 \times 2 \times 2$ for octree-like, or a fixed constant size) [S2][S3, unofficial].
    *   Assign the primitives from the parent voxel into the voxels of the new child sub-grid [S2].
    *   Recursively apply this process to the voxels of the new child sub-grid [S1, unofficial].
3.  **Termination:** Subdivision stops when a voxel contains fewer than $T_{thresh}$ primitives or the maximum depth $D_{max}$ is reached [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VoxelLeaf:
    def __init__(self, primitives):
        self.primitives = primitives

class VoxelInternal:
    def __init__(self, child_grid):
        self.child_grid = child_grid

def build_multi_resolution_grid(primitives, bbox_min, bbox_max, level=0, max_depth=3, threshold=5, grid_res=2):
    # 1. Check termination conditions
    if level >= max_depth or len(primitives) <= threshold:
        return VoxelLeaf(primitives)
        
    # 2. Create child grid and assign primitives
    grid = [[[[[] for _ in range(grid_res)] for _ in range(grid_res)] for _ in range(grid_res)] for _ in range(grid_res)]
    for prim in primitives:
        # Compute intersected voxel indices using primitive bounds and grid resolution
        min_i = max(0, int((prim.min_x - bbox_min[0]) / (bbox_max[0] - bbox_min[0]) * grid_res))
        max_i = min(grid_res - 1, int((prim.max_x - bbox_min[0]) / (bbox_max[0] - bbox_min[0]) * grid_res))
        min_j = max(0, int((prim.min_y - bbox_min[1]) / (bbox_max[1] - bbox_min[1]) * grid_res))
        max_j = min(grid_res - 1, int((prim.max_y - bbox_min[1]) / (bbox_max[1] - bbox_min[1]) * grid_res))
        min_k = max(0, int((prim.min_z - bbox_min[2]) / (bbox_max[2] - bbox_min[2]) * grid_res))
        max_k = min(grid_res - 1, int((prim.max_z - bbox_min[2]) / (bbox_max[2] - bbox_min[2]) * grid_res))
        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                for k in range(min_k, max_k + 1):
                    grid[i][j][k].append(prim)
                    
    voxels = {} # Hash table for non-empty internal voxels [S2]
    
    # 3. Recurse on child voxels
    for i in range(grid_res):
        for j in range(grid_res):
            for k in range(grid_res):
                prim_list = grid[i][j][k]
                if not prim_list:
                    continue # Skip empty space [G]
                    
                child_min = [bbox_min[d] + (bbox_max[d] - bbox_min[d]) * i / grid_res for d in range(3)]
                child_max = [bbox_min[d] + (bbox_max[d] - bbox_min[d]) * (i + 1) / grid_res for d in range(3)]
                child_grid = build_multi_resolution_grid(
                    primitives=prim_list,
                    bbox_min=child_min,
                    bbox_max=child_max,
                    level=level + 1,
                    max_depth=max_depth,
                    threshold=threshold,
                    grid_res=grid_res
                )
                voxels[(i, j, k)] = child_grid
                
    return VoxelInternal(voxels)
```

**Parameters:**
*   **Maximum Depth ($D_{max}$):** Typically 2 or 3 [S1, unofficial].
*   **Threshold ($T_{thresh}$):** Maximum number of primitives per voxel before subdivision. Tailored to scene density [S2].
*   **Grid Resolution:** Can be fixed (e.g., $2 \times 2 \times 2$ octree-like) or variable/adaptive [S2][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Indexing Strategy:** Deep levels of recursion are only feasible with an efficient indexing strategy, such as the hash table used by Jevans and Wyvill, to avoid excessive memory overhead and access latency [S2][S3, unofficial].
*   **Non-Overlapping:** Unlike HUG, voxels in this structure do not overlap [S1, unofficial]. This simplifies traversal but requires careful primitive distribution during the build phase [G].

## Operating characteristics
*   **Time Complexity:** Build time depends on primitive distribution and hash table operations [S2]. Traversal time is proportional to the number of leaf voxels intersected by the ray [G].
*   **Memory Complexity:** Depends on the hash table overhead for internal nodes and the storage of primitive lists in leaves [S2].
*   **Strengths:** Efficient for scenes with mixed scales (large regular objects and small dense clusters) [S2]. Disjoint voxels simplify traversal logic (no mailbox checks) [S1, unofficial].
*   **Limitations:** Build cost can be high due to recursive subdivision of primitives. Deep recursion requires careful memory management (hash tables) [S2].
*   **When to use:** CPU-based ray tracing where scene complexity varies significantly across space [S3, unofficial]. Less suitable for GPUs due to branching and memory access patterns associated with hash tables and deep recursion [S3, unofficial].

## Background
The method was proposed by Jevans and Wyvill in 1989 [JW89] as a recursive hierarchical subdivision algorithm that integrates regular and adaptive spatial subdivision methods [S2]. It was designed to efficiently ray trace images consisting of both large, regularly distributed objects and small, dense objects [S2]. The approach is often referred to as the "recursive grid" in comparative studies [S1, unofficial].

## Sources
[S1] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
[S2] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S3] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
