# Hierarchical Ray Marching with VDB

Also called: Hierarchical Ray Marching Acceleration, Multilevel Bounding Volume Ray Marching, VDB Ray Leap

## Overview
Hierarchical Ray Marching with VDB uses the VDB tree structure as a multilevel bounding volume acceleration structure for ray marching [S1, unofficial]. It allows rays to leap over large empty or constant regions by recursively intersecting with nodes at any tree level, overcoming the limitations of narrow-band structures (limited to narrow band width) and tiled grids (limited to single tile sizes) [S1, unofficial]. It builds on [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md) by leveraging the specific hierarchical topology of VDB [G].

## How it works
**Inputs:** A ray (origin, direction), a VDB tree structure containing signed distance fields or scalar values [G].
**Outputs:** Intersection points, traversal steps, or integrated values along the ray [G].

**Data Structures:**
The VDB tree is a hierarchical structure where nodes exist at multiple levels [S1, unofficial]. Each node represents a bounding volume in space [S1, unofficial]. The structure supports recursive intersection tests [S1, unofficial].

**Steps:**
1. Start with the ray and the root node of the VDB tree [G].
2. Recursively intersect the ray against nodes at any level of the VDB tree to determine traversal steps [S1, unofficial].
3. If a node is intersected, descend into its children or process the node's data (e.g., leap over empty regions) [S1, unofficial].
4. If a node is not intersected, skip it entirely [G].
5. Continue until the ray exits the tree or reaches a termination condition [G].

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_ray_march_vdb(ray_origin, ray_direction, node):
    # Compute intersection intervals with the node's bounding box
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if ray_direction[i] == 0.0:
            if ray_origin[i] < node.bbox_min[i] or ray_origin[i] > node.bbox_max[i]:
                return [] # Ray parallel to slab and outside
            continue
        t1 = (node.bbox_min[i] - ray_origin[i]) / ray_direction[i]
        t2 = (node.bbox_max[i] - ray_origin[i]) / ray_direction[i]
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
    if t_min > t_max:
        return [] # No intersection

    if node.is_leaf():
        # Perform standard voxel-level ray marching or return intersection [G]
        return []

    steps = []
    for child in node.children:
        steps.extend(hierarchical_ray_march_vdb(ray_origin, ray_direction, child))
    return steps
```

## Subtopics

### [PlenVDB Rendering](24473-plenvdb-rendering.md)
PlenVDB is a rendering method that exploits scene sparsity via a VDB structure to reduce unnecessary computation compared to dense point sampling in DVGO. It differs from PlenOctrees by using trilinear interpolation for higher quality, and from Plenoxels by using a sparse data structure rather than a dense grid.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Strengths: Allows leaps across multiple levels of hierarchy, improving performance in empty or constant regions [S1, unofficial]. Limitations: Not given in the sources.

**When to Use:**
Use when rendering sparse volumetric data represented by VDB structures, especially when there are large empty or constant regions [S1, unofficial].

## Background
The concept is described in "VDB: High-Resolution Sparse Volumes with Dynamic Topology" [S1, unofficial]. The hierarchical tree structure of VDB acts as a multilevel bounding volume acceleration structure for ray marching [S1, unofficial]. This allows for more efficient traversal compared to narrow-band level set data structures (DT-Grid) or tiled grids (DB-Grid) [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
