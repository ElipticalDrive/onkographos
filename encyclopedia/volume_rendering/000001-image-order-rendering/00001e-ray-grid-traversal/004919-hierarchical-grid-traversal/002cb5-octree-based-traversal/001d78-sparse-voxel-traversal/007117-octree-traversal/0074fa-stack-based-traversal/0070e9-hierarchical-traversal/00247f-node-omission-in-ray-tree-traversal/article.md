# Node Omission in Ray-Tree Traversal

Also called: Omisión de nodos no intersecables, Pruning non-intersectable nodes, Ray Intersection with Occluded Normal Nodes

## Overview
Node Omission is an optimization for hierarchical ray-tree traversal that prevents adding child nodes to the traversal stack if it is mathematically certain they will not intersect the current ray [S1, unofficial]. By filtering out non-intersectable nodes before the stack push operation, it reduces the total number of intersection tests performed [S1, unofficial]. This method complements sorting-based optimizations by focusing on spatial culling rather than traversal order [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A ray $r$ (origin $O$, direction $D$), a parent node $n$ with an axis-aligned bounding box $B_n$, and an initial list of child node indices $l$ (typically pre-sorted by traversal order) [S1, unofficial].
- **Output**: A filtered list of child node indices that are guaranteed to intersect the ray [S1, unofficial].

**Data Structures**
- **Ray**: Defined by origin $O$ and direction $D$ [S1, unofficial].
- **Node Box**: An Axis-Aligned Bounding Box (AABB) defined by minimum and maximum extents in world space [S2, unofficial].
- **Intersection Factors**: Pre-computed $t$-values representing where the ray enters and exits the node's bounding box along each axis [S1, unofficial].

**Step-by-Step Method**

1.  **Calculate Intersection Factors**: Compute the entry and exit $t$-values for the ray against the parent node's bounding box $B_n$ along the X, Y, and Z axes [S1, unofficial].
    - Let $(tx_0, ty_0, tz_0)$ be the entry factors [S1, unofficial].
    - Let $(tx_1, ty_1, tz_1)$ be the exit factors [S1, unofficial].
    - These are calculated using the standard slab method for ray-AABB intersection [S1, unofficial].

2.  **Calculate Midpoints**: Compute the midpoint $t$-values for each axis, which represent the boundary between the "near" and "far" halves of the node along that axis [S1, unofficial].
    $$tx_m = (tx_0 + tx_1) \times 0.5$$
    $$ty_m = (ty_0 + ty_1) \times 0.5$$
    $$tz_m = (tz_0 + tz_1) \times 0.5$$

3.  **Calculate Global Bounds**: Determine the overall entry ($t_{min}$) and exit ($t_{max}$) points of the ray's intersection with the node [S1, unofficial].
    $$t_{min} = \max(tx_0, ty_0, tz_0)$$
    $$t_{max} = \min(tx_1, ty_1, tz_1)$$
    - If $t_{min} > t_{max}$, the ray misses the node entirely, so no children are traversed [G].

4.  **Prune Children Based on Axis Midpoints**: Iterate through the list of child nodes $l$ and mark indices as invalid (e.g., set to $-1$) if the ray's intersection interval does not overlap with the child's spatial region defined by the midpoint [S1, unofficial]. The children are indexed 1-8 according to the octree's child ordering convention [S1, unofficial].
    - **X-Axis Pruning**:
        - If $tx_m < t_{min}$: The ray enters the node after the X-midpoint [S1, unofficial]. Children in the "far" X-half (indices $\{5, 6, 7, 8\}$) cannot be intersected [S1, unofficial]. Mark these indices as invalid [S1, unofficial].
        - If $tx_m > t_{max}$: The ray exits the node before the X-midpoint [S1, unofficial]. Children in the "near" X-half (indices $\{1, 2, 3, 4\}$) cannot be intersected [S1, unofficial]. Mark these indices as invalid [S1, unofficial].
    - **Y-Axis Pruning**:
        - If $ty_m < t_{min}$: The ray enters after the Y-midpoint [S1, unofficial]. Mark indices $\{3, 4, 7, 8\}$ as invalid [S1, unofficial].
        - If $ty_m > t_{max}$: The ray exits before the Y-midpoint [S1, unofficial]. Mark indices $\{1, 2, 5, 6\}$ as invalid [S1, unofficial].
    - **Z-Axis Pruning**:
        - If $tz_m < t_{min}$: The ray enters after the Z-midpoint [S1, unofficial]. Mark indices $\{2, 4, 6, 8\}$ as invalid [S1, unofficial].
        - If $tz_m > t_{max}$: The ray exits before the Z-midpoint [S1, unofficial]. Mark indices $\{1, 3, 5, 7\}$ as invalid [S1, unofficial].

5.  **Filter and Return**: Remove all invalid entries (e.g., $-1$) from the list $l$ and return the remaining valid child indices [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def node_omission(ray_origin, ray_direction, node_bbox_min, node_bbox_max):
    """
    Filters child node indices based on ray-node intersection.
    Assumes children are indexed 1-8.
    Returns a list of valid child indices.
    """
    # 1. Calculate intersection factors (slab method)
    inv_dir = [1.0 / d if d != 0.0 else float('inf') for d in ray_direction]
    
    tx0 = (node_bbox_min[0] - ray_origin[0]) * inv_dir[0]
    ty0 = (node_bbox_min[1] - ray_origin[1]) * inv_dir[1]
    tz0 = (node_bbox_min[2] - ray_origin[2]) * inv_dir[2]
    
    tx1 = (node_bbox_max[0] - ray_origin[0]) * inv_dir[0]
    ty1 = (node_bbox_max[1] - ray_origin[1]) * inv_dir[1]
    tz1 = (node_bbox_max[2] - ray_origin[2]) * inv_dir[2]
    
    # 2. Calculate midpoints
    txm = (tx0 + tx1) * 0.5
    tym = (ty0 + ty1) * 0.5
    tzm = (tz0 + tz1) * 0.5
    
    # 3. Calculate global bounds
    t_min = max(tx0, ty0, tz0)
    t_max = min(tx1, ty1, tz1)
    
    # Early exit if ray misses node entirely [G]
    if t_min > t_max:
        return []
        
    # Initialize list of all children [1, 2, 3, 4, 5, 6, 7, 8]
    l = [1, 2, 3, 4, 5, 6, 7, 8]
    
    # 4. Prune based on X-axis
    if txm < t_min:
        for idx in [5, 6, 7, 8]:
            l[idx - 1] = -1
    if txm > t_max:
        for idx in [1, 2, 3, 4]:
            l[idx - 1] = -1
            
    # 5. Prune based on Y-axis
    if tym < t_min:
        for idx in [3, 4, 7, 8]:
            l[idx - 1] = -1
    if tym > t_max:
        for idx in [1, 2, 5, 6]:
            l[idx - 1] = -1
            
    # 6. Prune based on Z-axis
    if tzm < t_min:
        for idx in [2, 4, 6, 8]:
            l[idx - 1] = -1
    if tzm > t_max:
        for idx in [1, 3, 5, 7]:
            l[idx - 1] = -1
            
    # 7. Return filtered list
    return [x for x in l if x != -1]
```

**Parameters**
- $tx_m, ty_m, tz_m$: Midpoint factors separating children of a node [S1, unofficial].
- $t_{min}$: The entry point of the intersection between the ray and the node [S1, unofficial].
- $t_{max}$: The exit point of the intersection between the ray and the node [S1, unofficial].

**Edge Cases and Pitfalls**
- **Ray-Node Non-Intersection**: If $t_{min} > t_{max}$, the ray misses the node entirely, requiring an early exit to avoid unnecessary pruning logic [G].
- **Indexing Consistency**: The specific child indices (1-8) used in the pruning sets must match the octree's child ordering convention [S1, unofficial].
- **Precision**: Floating-point precision errors in $t$-value calculations can lead to incorrect pruning if $tx_m$ is very close to $t_{min}$ or $t_{max}$, requiring epsilon comparisons [G].

## Operating characteristics
**Time and Memory Complexity**
- The pruning step executes in $O(1)$ time relative to the number of children, as an octree node has a constant 8 children [S1, unofficial].
- It reduces the number of subsequent intersection tests and stack push operations [S1, unofficial].

**Measured Performance**
- In the tested scene, adding this optimization alongside sorting increased FPS from ~16 (Sorting only) to ~30 (Sorting and Evasion) [S1, unofficial].
- The peak number of intersection tests decreased from ~150 (Sorting only) to ~85 (Sorting and Evasion) [S1, unofficial].
- The baseline "Simple" traversal case recorded ~13 FPS and ~170 peak tests [S1, unofficial].

**Strengths and Limitations**
- **Strengths**: Significantly reduces the number of intersection tests by eliminating unnecessary stack pushes [S1, unofficial].
- **Limitations**: Requires pre-computation of $t$-values and midpoints, and its effectiveness depends on the ray's path relative to the node's geometry [S1, unofficial].

## Background
This optimization is described in the context of Sparse Voxel Octree (SVO) rendering and navigation data traversal [S1, unofficial]. It is part of a series of optimizations including sorting and evasion techniques to improve ray-tracing performance in hierarchical structures [S1, unofficial]. The method is attributed to research on compression and efficiency of SVOs in global illumination calculations [S1, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] darbycostello/Nav3D, https://github.com/darbycostello/Nav3D, fetched 2026-10-26 (unofficial)
