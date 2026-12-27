# SVDAG Raycasting

Also called: isSolidAtPointSVDAG, raycastSVDAG

## Overview
SVDAG Raycasting casts rays against a Sparse Voxel Dual-Attribute Grid (SVDAG) to locate the first solid leaf node along the ray [S1, unofficial]. It uses a stack-based front-to-back traversal and finite-difference normal estimation to render the surface without explicit mesh generation [S1, unofficial].

## How it works

### Inputs and Outputs
- **Input**: An `SVDAG` data structure containing the hierarchical grid, a `Ray` defined by an origin `O` and direction `D`, and the ray's near/far clipping planes `t_min` and `t_max` [S1, unofficial].
- **Output**: A hit record containing the intersection point `P`, the surface normal `N`, and the distance `t` along the ray, or a failure status if the ray misses the solid volume [S1, unofficial].

### Data Structures
The SVDAG is stored as a set of levels, where each level is a vector of nodes [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct SVDAGNode {
    uint8_t childMask;          // Bitmask of 8 children. Bit k is set if child k exists.
    std::vector<uint32_t> children; // Indices to child nodes in the next level's vector.
};

struct SVDAG {
    std::vector<std::vector<SVDAGNode>> levels; // levels[d] contains nodes at depth d.
    std::vector<uint32_t> nodeCount;            // Number of nodes per level.
    int maxDepth;                               // Maximum depth of the tree.
    AABB bounds;                                // Axis-aligned bounding box of the entire volume.
    uint32_t rootIndex;                         // Index of the root node in levels[0].
};
```
The child index `k` (0-7) corresponds to the 3D coordinate `(cx, cy, cz)` where `k = cx | (cy << 1) | (cz << 2)` [S1, unofficial].

### Algorithm Steps
1. **Ray-Volume Intersection**: Calculate the intersection of the ray with the `SVDAG.bounds`. If the ray does not intersect the bounding box, return miss [S1, unofficial]. Otherwise, compute the entry `t0` and exit `t1` points [S1, unofficial]. Clamp `t0` to `max(t_min, t0)` [S1, unofficial]. If `t0 > t_max`, return miss [S1, unofficial].
2. **Initialization**: Initialize a stack `NodeStack` [S1, unofficial]. Push the root node onto the stack with its index `dag.rootIndex`, level `0`, the ray segment bounds `t0, t1`, and the node's spatial bounds `min, max` [S1, unofficial].
3. **Traversal Loop**: While `NodeStack` is not empty:
    - Pop the node with the smallest `t0` (closest to the camera) from the stack [S1, unofficial].
    - **Boundary Check**: If `nodeIdx` is out of bounds for `dag.levels[level]`, skip to the next iteration [S1, unofficial].
    - **Leaf Check**: If `level == dag.maxDepth`:
        - Retrieve the node `N = dag.levels[level][nodeIdx]` [S1, unofficial].
        - If `N.childMask != 0` (indicating the leaf voxel is solid), calculate the intersection point `P = O + t0 * D` [S1, unofficial]. Record the hit and return [S1, unofficial].
        - Otherwise, continue to the next stack element [S1, unofficial].
    - **Internal Node Expansion**:
        - Retrieve `N = dag.levels[level][nodeIdx]` [S1, unofficial].
        - Calculate the spatial bounds of the current node's children by halving the current node's extent along each axis [S1, unofficial].
        - For each child slot `s` from 0 to 7:
            - If `N.childMask & (1 << s)` is false, skip this child [S1, unofficial].
            - Determine the spatial bounds of this child voxel [S1, unofficial].
            - Intersect the ray with this child's bounds. If the ray intersects the child's bounds within the current `t0` and `t1` range, calculate the new `t0_child` and `t1_child` [S1, unofficial].
            - Calculate the child's index in `N.children` by counting set bits in `N.childMask` for slots less than `s` [S1, unofficial].
            - Push `(N.children[childIdx], level + 1, t0_child, t1_child, child_min, child_max)` onto `NodeStack` [S1, unofficial].
4. **Completion**: If the stack is exhausted without finding a solid leaf, return miss [S1, unofficial].

### Normal Estimation
To render the surface, a normal vector is required [S1, unofficial]. The source provides a finite-difference method `estimateNormalSVDAG` [S1, unofficial]:
1. Calculate the size of the bounding box: `size = dag.bounds.max - dag.bounds.min` [S1, unofficial].
2. Calculate the epsilon step size: `eps = (max(size.x, size.y, size.z) / (1 << dag.maxDepth)) * 0.5` [S1, unofficial].
3. Sample the solidity at six points around the intersection point `P` using `isSolidAtPointSVDAG` [S1, unofficial]:
    - `solid_plus_x = isSolidAtPointSVDAG(dag, P + Vec3(eps, 0, 0))`
    - `solid_minus_x = isSolidAtPointSVDAG(dag, P - Vec3(eps, 0, 0))`
    - `solid_plus_y = isSolidAtPointSVDAG(dag, P + Vec3(0, eps, 0))`
    - `solid_minus_y = isSolidAtPointSVDAG(dag, P - Vec3(0, eps, 0))`
    - `solid_plus_z = isSolidAtPointSVDAG(dag, P + Vec3(0, 0, eps))`
    - `solid_minus_z = isSolidAtPointSVDAG(dag, P - Vec3(0, 0, eps))`
4. Compute gradient components:
    - `dx = (solid_plus_x ? 1.0 : 0.0) - (solid_minus_x ? 1.0 : 0.0)`
    - `dy = (solid_plus_y ? 1.0 : 0.0) - (solid_minus_y ? 1.0 : 0.0)`
    - `dz = (solid_plus_z ? 1.0 : 0.0) - (solid_minus_z ? 1.0 : 0.0)`
5. Form gradient `grad = Vec3(dx, dy, dz)` [S1, unofficial].
6. If `length(grad) > 1e-6`, return `normalize(grad)` [S1, unofficial]. Else, return `Vec3(0, 1, 0)` [G] (default fallback).

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_svdag(dag, ray):
    # Helper: Ray-AABB intersection (slab method)
    def intersect_ray_aabb(ray, min_b, max_b):
        t_min = (min_b.x - ray.origin.x) / ray.direction.x if ray.direction.x != 0 else float('-inf')
        t_max = (max_b.x - ray.origin.x) / ray.direction.x if ray.direction.x != 0 else float('inf')
        if t_min > t_max: t_min, t_max = t_max, t_min
        
        ty_min = (min_b.y - ray.origin.y) / ray.direction.y if ray.direction.y != 0 else float('-inf')
        ty_max = (max_b.y - ray.origin.y) / ray.direction.y if ray.direction.y != 0 else float('inf')
        if ty_min > ty_max: ty_min, ty_max = ty_max, ty_min
        
        if t_min > ty_max or ty_min > t_max: return None, None
        t_min = max(t_min, ty_min)
        t_max = min(t_max, ty_max)
        
        tz_min = (min_b.z - ray.origin.z) / ray.direction.z if ray.direction.z != 0 else float('-inf')
        tz_max = (max_b.z - ray.origin.z) / ray.direction.z if ray.direction.z != 0 else float('inf')
        if tz_min > tz_max: tz_min, tz_max = tz_max, tz_min
        
        if t_min > tz_max or tz_min > t_max: return None, None
        t_min = max(t_min, tz_min)
        t_max = min(t_max, tz_max)
        return t_min, t_max

    # Helper: Point solidity test
    def isSolidAtPointSVDAG(dag, p):
        ix, iy, iz = int((p.x - dag.bounds.min.x) / (dag.bounds.max.x - dag.bounds.min.x) * (1 << dag.maxDepth)), \
                     int((p.y - dag.bounds.min.y) / (dag.bounds.max.y - dag.bounds.min.y) * (1 << dag.maxDepth)), \
                     int((p.z - dag.bounds.min.z) / (dag.bounds.max.z - dag.bounds.min.z) * (1 << dag.maxDepth))
        nodeIdx = dag.rootIndex
        for level in range(dag.maxDepth):
            if level >= len(dag.levels) or nodeIdx >= len(dag.levels[level]): return False
            node = dag.levels[level][nodeIdx]
            bit = 1 << (dag.maxDepth - 1 - level)
            cx = 1 if (ix & bit) else 0
            cy = 1 if (iy & bit) else 0
            cz = 1 if (iz & bit) else 0
            slot = cx | (cy << 1) | (cz << 2)
            if not (node.childMask & (1 << slot)): return False
            childIdx = 0
            for s in range(slot):
                if node.childMask & (1 << s): childIdx += 1
            if childIdx >= len(node.children): return False
            nodeIdx = node.children[childIdx]
        return False

    # Helper: Normal estimation
    def estimateNormalSVDAG(dag, p):
        size = dag.bounds.max - dag.bounds.min
        max_size = max(size.x, max(size.y, size.z))
        eps = (max_size / (1 << dag.maxDepth)) * 0.5
        dx = (1.0 if isSolidAtPointSVDAG(dag, p + Vec3(eps, 0, 0)) else 0.0) - (1.0 if isSolidAtPointSVDAG(dag, p - Vec3(eps, 0, 0)) else 0.0)
        dy = (1.0 if isSolidAtPointSVDAG(dag, p + Vec3(0, eps, 0)) else 0.0) - (1.0 if isSolidAtPointSVDAG(dag, p - Vec3(0, eps, 0)) else 0.0)
        dz = (1.0 if isSolidAtPointSVDAG(dag, p + Vec3(0, 0, eps)) else 0.0) - (1.0 if isSolidAtPointSVDAG(dag, p - Vec3(0, 0, eps)) else 0.0)
        grad = Vec3(dx, dy, dz)
        length = (grad.x**2 + grad.y**2 + grad.z**2)**0.5
        if length > 1e-6:
            return Vec3(grad.x/length, grad.y/length, grad.z/length)
        return Vec3(0, 1, 0)

    # 1. Intersect ray with global bounds
    t0, t1 = intersect_ray_aabb(ray, dag.bounds.min, dag.bounds.max)
    if t0 is None: return None
    t0 = max(t0, ray.t_min)
    if t0 > ray.t_max: return None

    # Stack: (node_idx, level, t0, t1, node_min, node_max)
    stack = [(dag.rootIndex, 0, t0, t1, dag.bounds.min, dag.bounds.max)]
    
    while stack:
        stack.sort(key=lambda x: x[2])
        node_idx, level, seg_t0, seg_t1, n_min, n_max = stack.pop(0)
        
        if level >= len(dag.levels) or node_idx >= len(dag.levels[level]):
            continue
            
        node = dag.levels[level][node_idx]
        
        if level == dag.maxDepth:
            if node.childMask != 0:
                point = ray.origin + ray.direction * seg_t0
                normal = estimateNormalSVDAG(dag, point)
                return {"point": point, "normal": normal, "t": seg_t0}
            continue
            
        # Compute child bounds by halving current extent
        dx = (n_max.x - n_min.x) / 2.0
        dy = (n_max.y - n_min.y) / 2.0
        dz = (n_max.z - n_min.z) / 2.0
        
        for slot in range(8):
            if not (node.childMask & (1 << slot)): continue
            
            cx = slot & 1
            cy = (slot >> 1) & 1
            cz = (slot >> 2) & 1
            
            c_min = Vec3(n_min.x + cx * dx, n_min.y + cy * dy, n_min.z + cz * dz)
            c_max = Vec3(c_min.x + dx, c_min.y + dy, c_min.z + dz)
            
            c_t0, c_t1 = intersect_ray_aabb(ray, c_min, c_max)
            if c_t0 is not None:
                push_t0 = max(c_t0, seg_t0)
                push_t1 = min(c_t1, seg_t1)
                if push_t0 < push_t1:
                    child_vec_idx = 0
                    for s in range(slot):
                        if node.childMask & (1 << s): child_vec_idx += 1
                    if child_vec_idx < len(node.children):
                        stack.append((node.children[child_vec_idx], level + 1, push_t0, push_t1, c_min, c_max))
    return None
```

### Parameters and Edge Cases
- **Epsilon**: The normal estimation epsilon is derived from the voxel size at the maximum depth: `eps = (max(size.x, size.y, size.z) / (1 << dag.maxDepth)) * 0.5` [S1, unofficial]. If the ray hits a boundary exactly, the finite difference might sample two solid or two empty voxels if the step is too small or aligned poorly [G]. The `1e-6` threshold handles zero-length gradients [S1, unofficial].
- **Stack Sorting**: To ensure correct front-to-back rendering (and early termination), the stack must be processed in order of increasing `t0` [S1, unofficial]. A simple list sort is used in the pseudocode; for performance, a min-heap is recommended [G].
- **Child Indexing**: The mapping from child slot (0-7) to the index in `node.children` vector is not direct. It requires counting the number of set bits in `childMask` for slots less than the current slot [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Efficient handling of sparse data via bitmask child checks. No need for explicit mesh generation. Simple implementation [S1, unofficial].
- **Limitations**: Normal estimation is approximate and computationally expensive (6 point queries per hit). The traversal order depends on stack management; incorrect sorting leads to incorrect shading or missed hits [S1, unofficial].
- **When to use**: Ideal for visualizing sparse volumetric data where explicit meshing is prohibitive [S1, unofficial].
- **When not to use**: For dense volumes, a standard 3D texture lookup or ray marching may be faster [G]. For high-precision normals, this method is insufficient [G].

## Background
The SVDAG (Sparse Voxel Dual-Attribute Grid) is a hierarchical data structure used for representing 3D geometry [S1, unofficial]. The raycasting method described here is implemented in the `svo-compression` repository [S1, unofficial]. It is part of a family of SVO (Sparse Voxel Octree) variants designed for efficient compression and rendering [S1, unofficial]. The specific implementation uses a dual-attribute approach where nodes store both geometry information and potentially other attributes, though the raycasting logic focuses on the geometry (solidity) aspect [S1, unofficial]. The method relies on the `isSolidAtPointSVDAG` function, which traverses the tree from root to leaf to determine if a point is inside the solid region [S1, unofficial].

## Sources
[S1] GitHub - 4To4ka/svo-compression: Simple SVDAG and TSVDAG SVO ..., https://github.com/4To4ka/svo-compression, fetched 2026-11-16 (unofficial)
