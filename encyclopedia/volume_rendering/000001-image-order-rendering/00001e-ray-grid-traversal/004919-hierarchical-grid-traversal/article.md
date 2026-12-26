# Hierarchical Grid Traversal

Also called: Hierarchical Grid Intersection, Ray-Mipmap Traversal

## Overview
Hierarchical Grid Traversal accelerates ray-grid traversal by stepping through a multi-resolution grid hierarchy (mipmap) rather than visiting every fine-grained voxel [S1, unofficial][S2, unofficial]. It solves the performance bottleneck of sparse or large volumes by skipping empty regions at coarse levels and refining only where the ray intersects active nodes [S1, unofficial][S2, unofficial]. Unlike [Uniform Grid Traversal](9652-uniform-grid-traversal.md) which visits every cell, or [Octree and Tree Traversal](4134-octree-and-tree-traversal.md) which uses explicit tree pointers, this method typically relies on precomputed lookup tables or hierarchical DDA (HDDA) to map coarse indices to fine children, enabling efficient empty-space skipping and adaptive resolution [S1, unofficial][S2, unofficial].

## How it works
The method advances a ray through a hierarchy of uniform grids, starting from the root (coarsest level) and descending to the finest level [S1, unofficial][S2, unofficial]. It uses a Hierarchical Digital Differential Analyzer (HDDA) to determine the next node boundary in the HDDA-based variant, and lookup tables to identify child voxels in the table-based variant [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Ray defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and near/far bounds $t_{min}, t_{max}$ [G].
    *   Hierarchy: A set of levels $L=0 \dots N$, where level 0 is the root [S1, unofficial][S2, unofficial].
    *   Lookup Tables: `tables_list`, where `tables_list[level]` maps parent voxel indices to child voxel indices and coordinates [S1, unofficial].
*   **Outputs:**
    *   List of touched voxel indices at the maximum level (leaf level) [S1, unofficial].
    *   Or, a sequence of spans $(t_{entry}, t_{exit})$ and node pointers for volume integration [S2, unofficial].

### Data Structures
1.  **Lookup Table (`tables_list`):**
    *   A list of 2D arrays, one per level [S1, unofficial].
    *   Shape: `[num_coarse_voxels, 11]` [S1, unofficial].
    *   Columns 0-7: Indices of the 8 child voxels in the next finer level. Value `-1` indicates an empty child [S1, unofficial].
    *   Columns 8-10: The 3D grid coordinates $(x, y, z)$ of the coarse voxel [S1, unofficial].
2.  **HDDA State (Class `TreeMarcher`):**
    *   `mAcc`: Reference to the acceleration structure [S2, unofficial].
    *   `mRay`: The ray being traversed [S2, unofficial].
    *   `mHdda`: Hierarchical DDA helper class managing boundary distances [S2, unofficial].
    *   `mT0`: Current entry time into the current node [S2, unofficial].
    *   `mTmax`: Global exit time (far plane) [S2, unofficial].

### Numbered Steps

#### 1. Initialization
1.  Clip the ray to the root bounding box. If no intersection, terminate [S2, unofficial].
2.  Set epsilon $E = 10^{-6}$ to avoid precision issues at boundaries [S2, unofficial].
3.  Set initial time $t_0 = t_{min} + E$ and $t_1 = t_{max} - E$ [S2, unofficial].
4.  If $t_0 > t_1$, terminate [S2, unofficial].
5.  Compute the initial voxel index at $t_0$: $\mathbf{ijk} = \lfloor \mathbf{o} + t_0 \mathbf{d} \rfloor$ [S2, unofficial].
6.  Initialize HDDA with ray, $t_0$, $t_1$, and the dimension of the current node [S2, unofficial].
7.  Set $mT_0 = t_0$ if the current node is a leaf (or meets a size criterion), else $-1$ [S2, unofficial].
8.  Set $mT_{max} = t_1$ [S2, unofficial].

#### 2. Traversal Loop (HDDA-based)
Iterate while the ray remains within bounds and valid nodes exist [S2, unofficial]:
1.  Set $t_0 = mT_0$ [S2, unofficial].
2.  Get the current node from the acceleration structure [S2, unofficial].
3.  Step the HDDA: `hddaIsValid = mHdda.step()` [S2, unofficial].
4.  Predict the next voxel index at $t_{next} = t_{current} + \Delta$, where $\Delta = 0.01$ [S2, unofficial].
5.  Get the dimension of the node at the predicted position [S2, unofficial].
6.  Update HDDA state with the new node dimension [S2, unofficial].
7.  If $t_0 \ge 0$:
    *   Set $t_{exit} = \min(mT_{max}, mHdda.time())$ [S2, unofficial].
    *   If $t_0 \ge t_{exit}$ or the current node is null, continue to next iteration [S2, unofficial].
    *   Record the span $[t_0, t_{exit}]$ and the current node [S2, unofficial].
    *   Set $mT_0 = t_{exit}$ if the next node is finer than the leaf size, else $-1$ [S2, unofficial].
8.  If the loop completes without finding a leaf, terminate [S2, unofficial].

#### 3. Traversal Loop (Table-based / Mipmap Intersection)
This variant iterates level-by-level using precomputed tables [S1, unofficial]:
1.  Initialize `cube_touched_idx` with `[0]` (root index) and `new_list` as empty [S1, unofficial].
2.  For each level $l$ from $0$ to $max\_level$:
    a.  Retrieve `table = tables_list[l]` [S1, unofficial].
    b.  For each voxel index $i$ in `cube_touched_idx`:
        i.  Get voxel origin $\mathbf{o}_v$ and end $\mathbf{e}_v$ from `table[i, -3:]` and `cube_size` [S1, unofficial].
        ii. Compute ray-AABB intersection: $(t_n, t_f) = \text{intersect\_ray\_aabb}(\mathbf{o}, \mathbf{d}, \mathbf{o}_v, \mathbf{e}_v)$ [S1, unofficial].
        iii. If $t_n \le t_f$ (intersection exists):
            *   If $l == max\_level$: Add `table[i, -3:]` (coordinates) to `cube_ori_list` [S1, unofficial].
            *   Else: Extract child indices from `table[i, :8]`. Filter out `-1` values. Add valid indices to `new_list` [S1, unofficial].
    c.  Set `cube_touched_idx = new_list` and clear `new_list` [S1, unofficial].
3.  Return `cube_ori_list` [S1, unofficial].

### Formulas
*   **Ray-AABB Intersection:** Standard slab method. For axis $k$, $t_{min,k} = \frac{b_{min,k} - o_k}{d_k}$, $t_{max,k} = \frac{b_{max,k} - o_k}{d_k}$. $t_n = \max_k(t_{min,k})$, $t_f = \min_k(t_{max,k})$ [S1, unofficial].
*   **Voxel Size:** $v_l = \frac{256}{2^l}$ for a base resolution of 256 units at level 0 [S1, unofficial].
*   **HDDA Step:** Advances $t$ to the next grid boundary in the hierarchy [S2, unofficial].

### Parameters
*   `max_level`: Maximum depth of the mipmap hierarchy [S1, unofficial].
*   `Eps`: Precision epsilon, typically $10^{-6}$ [S2, unofficial].
*   `Delta`: Prediction step for HDDA, typically $0.01$ [S2, unofficial].

### Edge Cases and Pitfalls
*   **Precision Clipping:** If `Delta` is too large, the ray may clip corners of nodes. If too small, floating-point rounding errors may cause failure when far from the grid origin [S2, unofficial].
*   **Tiny Intersections:** Tweaking `Eps` may clip tiny corner intersections [S2, unofficial].
*   **Empty Rays:** Zero-length rays in world space must be handled by returning an empty result (distance squared $< 10^{-6}$) [S3, unofficial].
*   **Vectorization:** In vectorized implementations, non-intersecting rays must be masked out explicitly using `tn <= tf` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def intersect_ray_aabb(ray_o, ray_d, box_min, box_max):
    """Standard slab method for ray-AABB intersection."""
    inv_dir = [1.0 / ray_d[i] if ray_d[i] != 0 else float('inf') for i in range(3)]
    t1 = [(box_min[i] - ray_o[i]) * inv_dir[i] for i in range(3)]
    t2 = [(box_max[i] - ray_o[i]) * inv_dir[i] for i in range(3)]
    t_min = [max(t1[i], t2[i]) for i in range(3)]
    t_max = [min(t1[i], t2[i]) for i in range(3)]
    tn = max(t_min)
    tf = min(t_max)
    if tn > tf or math.isnan(tn) or math.isnan(tf):
        return None
    return tn, tf

def hierarchical_grid_traversal_table_based(ray_origin, ray_direction, tables_list, max_level, cube_size_func):
    """Traverses a hierarchical grid using lookup tables [S1, unofficial]."""
    cube_touched_idx = [0]
    cube_ori_list = []
    for level in range(max_level + 1):
        table = tables_list[level]
        current_cube_size = cube_size_func(level)
        new_list = []
        for i in cube_touched_idx:
            voxel_coords = table[i][-3:]
            voxel_origin = [voxel_coords[j] * current_cube_size for j in range(3)]
            voxel_end = [voxel_origin[j] + current_cube_size for j in range(3)]
            result = intersect_ray_aabb(ray_origin, ray_direction, voxel_origin, voxel_end)
            if result is not None:
                tn, tf = result
                if tn <= tf:
                    if level == max_level:
                        cube_ori_list.append(voxel_coords)
                    else:
                        children = table[i][:8]
                        valid_children = [c for c in children if c != -1]
                        new_list.extend(valid_children)
        cube_touched_idx = new_list
        if not cube_touched_idx:
            break
    return cube_ori_list

def hierarchical_grid_traversal_hdda(mAcc, ray_origin, ray_direction, t_min, t_max):
    """HDDA-based traversal as described in HNanoSolver [S2, unofficial]."""
    Eps = 1e-6
    t0 = t_min + Eps
    t1 = t_max - Eps
    if t0 > t1:
        return []
    ijk = [int(math.floor(ray_origin[i] + t0 * ray_direction[i])) for i in range(3)]
    dim = mAcc.get_dim(ijk, ray_direction)
    # Initialize HDDA state (source does not specify internal algorithm) [G]
    hdda_t = t0
    hdda_dt = [1.0 / abs(ray_direction[i]) if ray_direction[i] != 0 else float('inf') for i in range(3)]
    hdda_tmax = [float('inf')] * 3
    for i in range(3):
        if ray_direction[i] != 0:
            boundary = (ijk[i] + (1 if ray_direction[i] > 0 else 0))
            hdda_tmax[i] = (boundary - (ray_origin[i] + t0 * ray_direction[i])) / ray_direction[i]
        else:
            hdda_tmax[i] = float('inf')
    spans = []
    mT0 = t0 if dim <= 1 else -1
    mTmax = t1
    while True:
        t0 = mT0
        current_node = mAcc.get_node()
        min_idx = hdda_tmax.index(min(hdda_tmax))
        hdda_t += hdda_tmax[min_idx]
        hdda_tmax[min_idx] += hdda_dt[min_idx]
        Delta = 0.01
        next_ijk = [int(math.floor(ray_origin[i] + hdda_t * ray_direction[i])) for i in range(3)]
        next_dim = mAcc.get_dim(next_ijk, ray_direction)
        if t0 >= 0:
            t_exit = min(mTmax, hdda_t)
            if t0 >= t_exit or current_node is None:
                continue
            spans.append((current_node, t0, t_exit))
            if next_dim <= 1:
                mT0 = hdda_t
            else:
                mT0 = -1
        else:
            pass
    return spans
```

## Subtopics

### [Hierarchical Trilinear Ray Casting](851-hierarchical-trilinear-ray-casting.md)
A technique that uses a multi-dimensional hierarchy (mdh) to adaptively choose resolution levels for trilinear interpolation. It differs from standard hierarchical traversal by using least-squares trilinear coefficients to approximate homogeneous regions, allowing skips based on user-defined error tolerance rather than just occupancy. Choose it when image quality must be preserved in smooth areas while skipping fine sampling.

### [KD-Tree Partitioned Volume Rendering](1966-kd-tree-partitioned-volume-rendering.md)
Partitions volume into sub-volumes managed by a kd-tree to cull against opacity maps. Unlike hierarchical grids which use fixed subdivision, this method uses spatial partitioning based on transfer function properties to avoid computing scalar values for invisible regions. Choose it when transfer functions create highly non-uniform visibility.

### [Hierarchical Voxel Traversal](2204-hierarchical-voxel-traversal.md)
A recursive algorithm for nested voxel structures (chunks/subvoxels). It transforms rays into local subvoxel space upon entry, distinguishing it from flat hierarchical grids by handling arbitrary nesting depths and precise intersections within detail voxels. Choose it for chunk-based game engines or nested LOD data.

### [XBrickMap](3116-xbrickmap.md)
A 3-level hierarchical traversal using $4^3$ occupancy bitmasks for skipping. It uses compacted bitmasks and left-packing of empty bricks for random access, differing from general hierarchical grids by its specific bitmask-based skipping and support for in-place edits. Choose it for highly dynamic, frequently edited voxel worlds.

### [First Active Voxel Detection](4196-first-active-voxel-detection.md)
Determines the first active voxel in a hierarchical grid using HDDA. It provides a binary validity test to skip stale/unloaded bricks, focusing on early termination rather than full traversal for sampling. Choose it for sparse or streaming volumes where only the first hit matters.

### [Hierarchical and Block-Based Data Structures](4392-hierarchical-and-block-based-data-structures.md)
Combines uniform grids with hierarchical subdivision to balance memory and speed [G]. Unlike pure trees, it maintains cache-friendly access for dense data while skipping empty regions [G]. Choose it as a general-purpose compromise for mixed-density scenes.

### [Hierarchical DDA with Super-brick Skipping](5197-hierarchical-dda-with-super-brick-skipping.md)
Uses a two-level hierarchy (super-bricks/bricks) to skip empty space while maintaining pixel-identical output to fine DDA. It uses AABBs for early termination and verifies emptiness at coarse granularity. Choose it when exact DDA results are required but coarse skipping is needed for performance.

### [Octree-based traversal](5348-octree-based-traversal.md)
Recursively navigates 2x2x2 subdivisions to skip empty regions [G]. Distinguishes itself from hierarchical grids by explicitly building a sparse tree structure rather than using fixed-level mipmap grids [G]. Choose it for highly irregular or sparse data where fixed mipmap levels waste memory.

### [Empty Space Skipping via Data Structures](5619-empty-space-skipping-via-data-structures.md)
Uses pre-computed structures (octrees, occupancy grids) to bypass inactive regions [G]. Differs from analytical methods by relying on explicit spatial acceleration structures [G]. Choose it when offline preprocessing is acceptable and scene geometry is static.

### [Multi-level Grid Structures](6354-multi-level-grid-structures.md)
Organizes space into uniform grids of varying resolutions [G]. Differs from sibling methods by using recursive, density-driven subdivision [G]. Choose it for scenes with natural multi-scale density variations.

### [VIPER Ray-Traversal and Surface Intersection Algorithm](6590-viper-ray-traversal-and-surface-intersection-algorithm.md)
Optimized for aerodynamic flow fields with $O(p \cdot r)$ efficiency. Renders colored surfaces or vector displays. Choose it for scientific visualization of flow fields.

### [Quadtree Raycasting](8208-quadtree-raycasting.md)
Recursive intersection with 2D quadtrees, handling direction flipping via masks. Choose it for 2D volumetric or slice-based rendering.

### [Hierarchical Data Structure Traversal](11418-hierarchical-data-structure-traversal.md)
Parallel ray-casting for unstructured data using HDS for cell connectivity. Choose it for unstructured meshes requiring parallel execution.

### [Ray Grid Traversal with Adaptive Step Sizing](12497-ray-grid-traversal-with-adaptive-step-sizing.md)
Decouples grid traversal from sample generation, allowing variable step sizes based on distance. Choose it when adaptive sampling improves quality without increasing traversal cost.

### Mipmap Table Construction
Constructs lookup tables mapping coarse voxels to fine children [S1, unofficial]. Steps include identifying occupied voxels, extracting 8 sub-grid regions, filtering by coarse mask, and populating the table with child indices and coordinates [S1, unofficial].

### World-Space Voxel Raycast with Transform
Transforms rays to local voxel space, performs raycast, and transforms results back [S3, unofficial]. Handles zero-length rays and normal transformation [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N_{visited})$ where $N_{visited}$ is the number of active voxels/touched nodes. Significantly faster than $O(N_{total})$ for sparse volumes [S1, unofficial].
*   **Memory Complexity:** $O(N_{coarse} + N_{fine})$ for the hierarchy plus $O(N_{coarse})$ for lookup tables [S1, unofficial].
*   **Performance:** Depends heavily on sparsity. For dense volumes, overhead of hierarchy may negate benefits [G]. Measured performance scales linearly with visited nodes on modern GPUs [S1, unofficial].
*   **Strengths:** Efficient empty-space skipping, adaptive resolution, cache-friendly table access [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires precomputation of hierarchy/tables [S1, unofficial]. Precision issues at boundaries require careful epsilon tuning [S2, unofficial].
*   **When to use:** Sparse or large volumes where coarse skipping yields high speedups.
*   **When not to use:** Dense, fully occupied volumes where traversal overhead dominates, or when dynamic updates prevent table rebuilding.

## Background
Hierarchical grid traversal is a standard technique in volume rendering acceleration, often implemented in libraries like NanoVDB [S2, unofficial]. Variants handling world-space transforms are found in engines like Godot Voxel [S3, unofficial]. It builds on the concept of mipmap pyramids for spatial data [S1, unofficial].

## Sources
[S1] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S2] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S3] Zylann/godot_voxel, https://github.com/Zylann/godot_voxel, fetched 2026-10-26 (unofficial)
