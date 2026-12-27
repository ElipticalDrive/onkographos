# Hybrid Grids


## Overview
Hybrid Grids is a ray-traversal acceleration strategy for sparse volume rendering that combines a shallow k-d tree for coarse traversal with a global uniform grid of macro cells for fine-grained empty space skipping [S1, unofficial]. It addresses the trade-off between the high construction cost of deep k-d trees and the limited empty-space skipping granularity of shallow trees [S1, unofficial]. Unlike the standard outer-loop approach (which renders blocks via separate shader calls) or pure deep k-d trees, Hybrid Grids performs full ray traversal to a leaf node and then uses the global grid to skip empty regions within that leaf, offering better rendering performance for large datasets or volumes with internal empty holes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse volume data; k-d tree construction parameters (initially using $32^3$ macro cells) [S1, unofficial].
*   **Output:** A hybrid data structure consisting of a shallow k-d tree and a global uniform grid; rendered image [S1, unofficial].

**Data Structures:**
1.  **Shallow k-d Tree:** Built using Spatial Volume Traversal (SVT) nodes [S1, unofficial]. Each SVT acts as a macro cell storing occupancy information for its volumetric region [S1, unofficial]. The tree is kept shallow to minimize construction time [S1, unofficial].
2.  **Global Grid:** A uniform grid derived from the SVT occupancy data [S1, unofficial]. It is resampled to a fixed macro cell size of $16^3$ [S1, unofficial]. Construction overhead is negligible as it derives directly from SVT data with no recognizable storage overhead [S1, unofficial].

**Steps:**
1.  **Construction:**
    1.  Build a shallow k-d tree using the standard SVT algorithm with an initial macro cell size of $32^3$ [S1, unofficial].
    2.  Derive a global uniform grid from the SVT occupancy data [S1, unofficial].
    3.  Resample the grid to a macro cell size of $16^3$ using constant-time operations on the SVTs [S1, unofficial].
2.  **Ray Traversal (Per Ray):**
    1.  Initialize ray parameters $(origin, direction, t_{min}, t_{max})$ [G].
    2.  Traverse the shallow k-d tree until a leaf node is found [S1, unofficial].
    3.  Inside the leaf, use the global grid to skip empty space with finer granularity [S1, unofficial].

**Formulas:**
*   Grid step per axis: $\Delta c_i = \frac{d_i}{s}$, where $d_i$ is the ray direction component and $s$ is the macro cell size [S1, unofficial].
*   Time to cross one cell: $\Delta t = \max_i \left( \frac{s}{|d_i|} \right)$ [S1, unofficial].
*   Current cell index: $c_i = \left\lfloor \frac{o_i + t \cdot d_i - g_i}{s} \right\rfloor$, where $o_i$ is ray origin, $g_i$ is grid origin, and $t$ is current distance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_grid_traverse(ray_origin, ray_direction, t_min, t_max, kdtree, global_grid, grid_origin, grid_cell_size):
    # 1. Traverse shallow k-d tree to leaf
    node = kdtree.root
    while not node.is_leaf:
        split_val = node.split
        axis = node.axis
        t_split = (split_val - ray_origin[axis]) / ray_direction[axis]
        if ray_direction[axis] > 0:
            node = node.right if t_split < t_min else (node.left if ray_origin[axis] < split_val else node.right)
        else:
            node = node.left if t_split < t_min else (node.right if ray_origin[axis] < split_val else node.left)

    # 2. Compute intersection with leaf bounds
    leaf_min = node.bounds.min
    leaf_max = node.bounds.max
    t_entry = t_min
    t_exit = t_max
    for i in range(3):
        if ray_direction[i] != 0:
            t1 = (leaf_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (leaf_max[i] - ray_origin[i]) / ray_direction[i]
            t_entry = max(t_entry, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
    if t_entry >= t_exit:
        return None

    # 3. Grid traversal inside leaf for finer empty-space skipping
    cell_size = grid_cell_size
    t_delta = [abs(cell_size / ray_direction[i]) if ray_direction[i] != 0 else float('inf') for i in range(3)]
    t_max_delta = max(t_delta)
    current_cell = [(ray_origin[i] + t_entry * ray_direction[i] - grid_origin[i]) / cell_size for i in range(3)]
    t = t_entry

    while t < t_exit:
        if not global_grid.is_empty(current_cell):
            return t
        t += t_max_delta
        current_cell = [current_cell[i] + ray_direction[i] / cell_size for i in range(3)]
    return None
```

**Parameters:**
*   **Global Grid Macro Cell Size:** $16^3$ [S1, unofficial]. This was found to outperform the original $32^3$ size used in k-d tree construction [S1, unofficial].
*   **k-d Tree Depth:** Shallow (number of leaves is small) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The transition from k-d tree traversal to grid-based skipping must handle boundary cases where the ray exits a k-d tree node exactly at a grid cell boundary [G].
*   **Zero Direction Components:** Grid traversal must handle rays parallel to grid axes by skipping those dimensions or using a large delta to prevent division by zero [G].
*   **Memory:** The global grid adds no recognizable storage overhead as it derives directly from SVT data [S1, unofficial].

## Subtopics

### [Core Space Renderer](21087-core-space-renderer.md)
A hierarchical method for biological compartments using a coarse uniform core grid for culling and fine structures for molecular data. It differs by focusing on proxy geometry unions of prisms rather than sparse volume data.

## Operating characteristics
*   **Time Complexity:** Construction is the same as shallow k-d trees [S1, unofficial]. Rendering outperforms the outer-loop approach when using relatively deep trees [S1, unofficial].
*   **Memory Complexity:** No recognizable storage overhead, as the global grid is derived directly from SVT data [S1, unofficial].
*   **Performance:** Benchmarked on an NVIDIA Titan V with 12 GB GDDR memory [S1, unofficial].
*   **Strengths:** Effective for large datasets (near texture memory limits) and volumes with internal empty spaces [S1, unofficial].
*   **Limitations:** Construction time is identical to shallow k-d trees, but rendering may not outperform outer-loop approaches for shallow trees [S1, unofficial].

## Background
The method was proposed in [ZML19] (cited in [S1, unofficial]) as an alternative to the outer-loop block rendering approach and deep k-d trees [S1, unofficial]. It was implemented in the Virvo volume rendering library [SWWL01] and tested using the Visionaray library [ZWL17] [S1, unofficial]. The test system used an Intel Xeon Gold 5122 CPU and NVIDIA Titan V GPU [S1, unofficial].

## Sources
[S1] Comparing Hierarchical Data Structures for Sparse Volume Rendering with Empty Space Skipping, https://doi.org/10.36227/techrxiv.11416422.v1, fetched 2026-10-24 (unofficial)
