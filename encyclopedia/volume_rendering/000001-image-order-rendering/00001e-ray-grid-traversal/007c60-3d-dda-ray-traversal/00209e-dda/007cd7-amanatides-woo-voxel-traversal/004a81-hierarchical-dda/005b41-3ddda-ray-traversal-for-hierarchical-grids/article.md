# 3DDDA Ray Traversal for Hierarchical Grids
Also called: 3DDDA for Hierarchical Grids
## Overview
This method performs ray traversal on hierarchical grid structures by combining a top-level grid traversal with 3DDDA (3D Digital Differential Analyzer) steps at each level [S1, unofficial]. It solves the problem of efficiently skipping empty space in sparse volumetric data or hierarchical scene representations [S1, unofficial]. It differs from its parent [Hierarchical DDA](12757-hierarchical-dda.md) by explicitly utilizing the 3DDDA algorithm for stepping through voxels within a grid instance, and from its sibling [Hierarchical DDA with Chunk Stepping](8591-hierarchical-dda-with-chunk-stepping.md) by relying on standard 3DDDA logic rather than chunk-based optimization [G].
## How it works
**Inputs:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a hierarchical grid structure where each node contains a list of children or primitives [S1, unofficial].
**Outputs:** Intersection status and distance, or null if no intersection is found within the grid's bounds [S1, unofficial].

**Data Structures:**
*   **Grid Node:** Contains a bounding box, a list of child nodes (or primitives), a flag indicating if the node has been tested, and a uniform cell size for the current hierarchy level [S1, unofficial][G].
*   **3DDDA State:** For each grid instance, precomputed constants including step directions, initial t-values $t_{\max_x}, t_{\max_y}, t_{\max_z}$ to the first grid plane crossing, and t-steps $\Delta t_x, \Delta t_y, \Delta t_z$ between consecutive planes [G].

**Algorithm Steps:**
1.  **Cache Check:** If the current grid node has already been tested for this ray, return the known result [S1, unofficial].
2.  **Initialization:** Prepare the 3DDDA constants for the current grid instance based on the ray parameters and the grid's bounding box [S1, unofficial].
3.  **Child Intersection Test:** Within the current voxel (defined by the 3DDDA position), test all children or primitives contained in the node's list for intersection. If an intersection exists and lies within the current voxel's bounds, return the intersection [S1, unofficial].
4.  **Step Forward:** If no intersection is found in the current voxel, proceed to the next voxel along the ray path using the 3DDDA algorithm [S1, unofficial].
5.  **Termination:** If there is no next voxel in the current grid (ray has exited the grid bounds), return no intersection. Otherwise, return to Step 3 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_hierarchical_grid(ray_origin, ray_dir, grid_node):
    # Step 1: Cache check
    if grid_node.tested:
        return grid_node.result

    # Step 2: Initialize 3DDDA constants
    min_x, max_x, min_y, max_y, min_z, max_z = grid_node.bbox
    cell_size = grid_node.cell_size

    # Determine step directions
    step_x = 1 if ray_dir.x > 0 else -1
    step_y = 1 if ray_dir.y > 0 else -1
    step_z = 1 if ray_dir.z > 0 else -1

    # Initial t_max: distance to the first grid plane crossing
    if ray_dir.x != 0:
        t_max_x = (min_x if step_x > 0 else max_x - cell_size - ray_origin.x) / ray_dir.x
    else:
        t_max_x = float('inf')

    if ray_dir.y != 0:
        t_max_y = (min_y if step_y > 0 else max_y - cell_size - ray_origin.y) / ray_dir.y
    else:
        t_max_y = float('inf')

    if ray_dir.z != 0:
        t_max_z = (min_z if step_z > 0 else max_z - cell_size - ray_origin.z) / ray_dir.z
    else:
        t_max_z = float('inf')

    # T-steps between grid planes
    step_t_x = cell_size / abs(ray_dir.x) if ray_dir.x != 0 else float('inf')
    step_t_y = cell_size / abs(ray_dir.y) if ray_dir.y != 0 else float('inf')
    step_t_z = cell_size / abs(ray_dir.z) if ray_dir.z != 0 else float('inf')

    # Current voxel indices
    vox_x = int((ray_origin.x - min_x) / cell_size)
    vox_y = int((ray_origin.y - min_y) / cell_size)
    vox_z = int((ray_origin.z - min_z) / cell_size)

    # Precompute voxel bounds
    vox_min_x = int(min_x / cell_size)
    vox_max_x = int(max_x / cell_size)
    vox_min_y = int(min_y / cell_size)
    vox_max_y = int(max_y / cell_size)
    vox_min_z = int(min_z / cell_size)
    vox_max_z = int(max_z / cell_size)

    while True:
        # Step 3: Test children in current voxel
        for child in grid_node.children:
            hit_dist = test_child_intersection(child, ray_origin, ray_dir)
            if hit_dist is not None:
                grid_node.tested = True
                grid_node.result = hit_dist
                return hit_dist

        # Step 4: Step to next voxel
        if t_max_x < t_max_y and t_max_x < t_max_z:
            vox_x += step_x
            t_max_x += step_t_x
        elif t_max_y < t_max_x and t_max_y < t_max_z:
            vox_y += step_y
            t_max_y += step_t_y
        else:
            vox_z += step_z
            t_max_z += step_t_z

        # Step 5: Check bounds
        if not (vox_min_x <= vox_x < vox_max_x and
                vox_min_y <= vox_y < vox_max_y and
                vox_min_z <= vox_z < vox_max_z):
            grid_node.tested = True
            grid_node.result = None
            return None

def test_child_intersection(child, origin, direction):
    # Standard ray-AABB intersection test
    inv_dir = 1.0 / direction
    t_min = (child.bbox.min - origin) * inv_dir
    t_max = (child.bbox.max - origin) * inv_dir
    t_enter = max(min(t_min), min(t_max))
    t_exit = min(max(t_min), max(t_max))
    if t_enter > t_exit or t_exit < 0:
        return None
    return t_enter
```

**Edge Cases:**
*   **Superfluous Tests:** Comparing only object bounding boxes to grid cells can result in objects being added to cells they do not actually overlap, causing unnecessary intersection tests [S1, unofficial]. Pruning by testing primitives against cells can reduce this but may not significantly improve performance for SPD scenes [S1, unofficial].
*   **Precision:** Standard 3DDDA precision issues may arise near voxel boundaries; careful handling of floating-point comparisons is required [G].
*   **Zero Direction Components:** Rays aligned with grid axes must be handled by setting corresponding $t_{\max}$ and $\Delta t$ values to infinity to prevent division by zero and infinite loops [G].

## Subtopics

### [Octree Traversal (Horizontal and Vertical)](23192-octree-traversal-horizontal-and-vertical.md)
This method defines the traversal logic for hierarchical octree structures using the 3DDDA ray representation. It solves the problem of efficiently navigating a sparse, multi-resolution volume representation by distinguishing between movement within a single node (horizontal traversal) and movement between nodes of different levels (vertical traversal). It sets itself apart from simple cell decomposition by introducing vertical descent and ascent mechanisms that utilize 3DDDA state variables, while reusing the horizontal traversal logic unchanged.

## Operating characteristics
*   **Complexity:** Depends on the sparsity of the grid and the depth of the hierarchy. In the worst case (fully occupied), it degrades to linear traversal [G].
*   **Performance:** Pruning bounding box tests against cells can improve performance by at most 10% for SPD scenes [S1, unofficial].
*   **Strengths:** Efficiently skips empty space using hierarchical structure and 3DDDA stepping [S1, unofficial].
*   **Limitations:** Bounding box overlap can lead to redundant intersection tests if not pruned [S1, unofficial].

## Background
This method is described in the context of ray tracing for hierarchical grids, where the traversal logic is similar across approaches but differs in how the hierarchy is structured (e.g., BVH vs. grid) [S1, unofficial]. The specific 3DDDA steps for hierarchical grids are outlined in early real-time rendering news discussions [S1, unofficial].

## Sources
[S1] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
