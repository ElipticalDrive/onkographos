# Multi-resolution grids

Also called: Hierarchical Grid Traversal > Multi-level Grid Structures > Multi-resolution grids, Hierarchical voxel grids, JW89, Jevans and Wyvill method, Jevans and Wyvill's approach

## Overview
Multi-resolution grids (also known as recursive grids) are a hierarchical spatial acceleration structure for ray tracing that recursively subdivides uniform grids based on object density [S1, unofficial][S2][S3, unofficial]. Unlike HUG or adaptive grids where voxels may overlap requiring mailbox checks, multi-resolution grids ensure disjoint volumes, meaning a ray intersects each nested grid level exactly once [S1, unofficial]. This approach efficiently handles scenes with both large, regularly distributed objects and small, dense clusters by integrating regular uniform grids with adaptive subdivision [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of geometric primitives (e.g., triangles) and a scene bounding box.
*   **Output:** A hierarchical grid structure (root node) and a traversal algorithm capable of navigating the hierarchy.

**Data Structures:**
The structure consists of a tree of nodes [G]. Each node represents a voxel in a uniform grid [G].
*   **Voxel Type:** There are two kinds of voxel [S2]:
    1.  **Leaf Voxel:** Contains a direct list of objects (primitives) intersecting this voxel [S2].
    2.  **Internal Voxel:** Maintains a subdivision grid (pointers to child nodes) [S2].
*   **Indexing:** A hash table is used to maintain each non-empty internal voxel, which is necessary to support deep levels of recursion [S2][S3, unofficial].

**Build Algorithm:**
The build process is top-down [S2].
1.  **Initialization:** Insert all primitives into a single root voxel [S2].
2.  **Recursive Subdivision:** For each voxel:
    a.  Count the number of primitives assigned to it [G].
    b.  If the count is smaller than a threshold $T_{obj}$ OR the current depth exceeds a maximum depth $D_{max}$, terminate subdivision for this branch (it becomes a leaf) [S1, unofficial][S2].
    c.  Otherwise, create a new uniform grid subdivision for this voxel [G].
    d.  Assign primitives to all child voxels where they belong [S1, unofficial].
    e.  Recursively apply steps 2a-2d to each non-empty child voxel [G].

**Build Methods:**
Several strategies control the subdivision [S2][S3, unofficial]:
*   **Octree-like:** Set the size of the voxel grid to $2 \times 2 \times 2$ (8 children) [S2][S3, unofficial].
*   **Max Depth:** Limit the recursion to a maximum depth $D_{max}$ (typically 2 or 3) [S1, unofficial][S2].
*   **Fixed Resolution:** Fix the resolution of voxel subgrids to a constant value regardless of depth [S2][S3, unofficial].
*   **Variable Resolution:** Allow adaptive voxel resolution [S2].

**Parameters:**
*   $T_{obj}$: Threshold for maximum number of polygons per voxel [S2].
*   $D_{max}$: Maximum depth of the subdivision tree. Typically 2 or 3 [S1, unofficial].
*   Grid Resolution: Can be fixed (e.g., $2^3$) or variable [S2][S3, unofficial].
*   Parameters controlling the coarseness of the voxel grid, depth of adaptive subdivision trees, and maximum number of polygons per voxel are tailored [S2].

**Traversal Algorithm:**
1.  Start with the ray and the root node [G].
2.  Traverse the current uniform grid using standard DDA (Digital Differential Analyzer) [G].
3.  If a ray exits a leaf voxel, test for intersection with the primitives stored in that leaf [G].
4.  If a ray enters an internal voxel, descend into the child grid corresponding to that voxel [G].
5.  Since voxels are disjoint, no mailbox checks are required [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersects_primitive_bbox(p, bbox_min, bbox_max):
    """Standard AABB-primitive intersection test [G]."""
    return p.min.x < bbox_max.x and p.max.x > bbox_min.x and \
           p.min.y < bbox_max.y and p.max.y > bbox_min.y and \
           p.min.z < bbox_max.z and p.max.z > bbox_min.z

def get_voxel_index(p, bbox_min, step, grid_size):
    """Maps primitive center to integer child index [G]."""
    center = (p.min + p.max) / 2.0
    idx = [(center[i] - bbox_min[i]) / step[i] for i in range(3)]
    return tuple(int(i) for i in idx)

def build_recursive_grid(primitives, bbox_min, bbox_max, depth, max_depth, threshold, grid_size):
    active = [p for p in primitives if intersects_primitive_bbox(p, bbox_min, bbox_max)]
    if len(active) <= threshold or depth >= max_depth:
        return {'is_leaf': True, 'primitives': active}
    
    step = [(bbox_max[i] - bbox_min[i]) / grid_size for i in range(3)]
    children = {}  # Hash table for non-empty internal voxels [S2]
    
    for p in active:
        idx = get_voxel_index(p, bbox_min, step, grid_size)
        if idx not in children:
            c_min = [bbox_min[i] + idx[i] * step[i] for i in range(3)]
            c_max = [c_min[i] + step[i] for i in range(3)]
            children[idx] = build_recursive_grid(active, c_min, c_max, depth + 1, max_depth, threshold, grid_size)
    return {'is_leaf': False, 'children': children}

def dda_find_next(ray, bbox_min, bbox_max, step, grid_size):
    """Standard DDA returns next occupied child index or None [G]."""
    # Simplified DDA stepping through uniform grid cells
    t_max = [((bbox_min[i] if ray.dir[i] < 0 else bbox_max[i]) - ray.origin[i]) / ray.dir[i] for i in range(3)]
    t_delta = [step[i] / abs(ray.dir[i]) for i in range(3)]
    step_dir = [1 if ray.dir[i] > 0 else -1 for i in range(3)]
    current_idx = [0, 0, 0]
    while True:
        if current_idx in children:
            return current_idx
        min_t = min(t_max)
        if min_t > ray.max_t:
            return None
        for i in range(3):
            if t_max[i] == min_t:
                current_idx[i] += step_dir[i]
                t_max[i] += t_delta[i]
                if current_idx[i] < 0 or current_idx[i] >= grid_size:
                    return None

def test_intersections(ray, primitives):
    """Standard ray-primitive intersection test [G]."""
    return min((p.intersect(ray) for p in primitives), default=float('inf'))

def traverse_ray(ray, node, bbox_min, bbox_max, grid_size):
    if node['is_leaf']:
        return test_intersections(ray, node['primitives'])
    
    step = [(bbox_max[i] - bbox_min[i]) / grid_size for i in range(3)]
    next_idx = dda_find_next(ray, bbox_min, bbox_max, step, grid_size)
    if next_idx is None:
        return None
        
    child = node['children'].get(next_idx)
    if child is None:
        # Skip empty cell and continue DDA
        c_min = [bbox_min[i] + next_idx[i] * step[i] for i in range(3)]
        c_max = [c_min[i] + step[i] for i in range(3)]
        return traverse_ray(ray, node, c_min, c_max, grid_size)
        
    c_min = [bbox_min[i] + next_idx[i] * step[i] for i in range(3)]
    c_max = [c_min[i] + step[i] for i in range(3)]
    return traverse_ray(ray, child, c_min, c_max, grid_size)
```

## Operating characteristics
*   **Time Complexity:** Build time depends on the number of primitives and the depth of recursion [S2]. The hash table lookup adds overhead but allows deep recursion [S2]. Traversal time is proportional to the number of grid levels and primitives per leaf [G].
*   **Memory Complexity:** Memory usage is determined by the number of internal nodes and the hash table overhead [S2].
*   **Performance:** Efficient for scenes with mixed scales (large regular objects and small dense clusters) [S2].
*   **Strengths:** Disjoint voxels eliminate mailbox checks [S1, unofficial]. Hash tables enable deep recursion [S2].
*   **Limitations:** Hash table overhead can be significant. Build cost is higher than bottom-up strategies [S2]. Traversal is less suitable for GPUs due to branching and memory access patterns [S3, unofficial].

## Background
The method was proposed by Jevans and Wyvill in 1989 [S2][S3, unofficial]. It integrates regular uniform grids with adaptive spatial subdivision [S2]. It is distinct from Hierarchy of Uniform Grids (HUG) and adaptive grids because it avoids overlapping voxels [S1, unofficial].

## Sources
[S1] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
[S2] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S3] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
