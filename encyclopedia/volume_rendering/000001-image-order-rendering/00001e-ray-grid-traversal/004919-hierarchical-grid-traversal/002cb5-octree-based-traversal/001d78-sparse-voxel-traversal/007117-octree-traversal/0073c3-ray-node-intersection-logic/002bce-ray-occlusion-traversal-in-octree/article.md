# Ray-Occlusion Traversal in Octree

Also called: Arvo's approach, HERO algorithm, Octree Traversal Algorithm, Ray-Octree Traversal

## Overview
Ray-Occlusion Traversal is a top-down recursive algorithm for accelerating ray tracing by traversing an octree from the root to leaf nodes, intersecting the ray with axis-aligned bounding boxes (AABBs) of nodes to limit intersection tests to relevant objects [S2, unofficial][S6][S7, unofficial]. It solves the problem of efficiently finding the first material leaf or surface hit by a ray in a sparse volumetric or geometric scene, handling shadow rays and visibility checks by pruning empty space [S1, S2, unofficial]. It differs from its siblings by explicitly computing the traversal order of children at each node using bitmask logic (VMASK, CHILDMASK) and maintaining state on a stack to resume traversal, rather than relying on neighbor-finding or bottom-up approaches [S1, S2, unofficial]. Unlike [Sparse Ray-Octree Intersection (DECIDE)](3006-sparse-ray-octree-intersection-decide.md) which may use sorted lists or different culling, this method often generates an unsorted list of leaves or stops at the first hit, trading sorting overhead for simpler recursive descent [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the normalized direction vector [S2, unofficial]; an octree structure stored in a flat array or buffer [S1, unofficial][S3]; the root node index [S1, unofficial].
- **Output:** A boolean indicating intersection [S6][S7, unofficial], or a list of intersected leaf nodes [S2, unofficial], or the first material hit position/color [S1, unofficial].

**Data Structures:**
- **OctreeNode:** Contains 8 integer child pointers (`p0` through `p7`) [S1, unofficial]. Indices $\ge 0$ point to child nodes in the `octreeArray`; indices $< 0$ (specifically $-1$) indicate no child or leaf status [S1, unofficial].
- **Octree Storage:** A flat vector `octreeArray` of `OctreeNode` structs [S1, unofficial]. Nodes are stored in reverse depth order (deepest layers first) [S1, unofficial]. Pointers are adjusted by `pointerOffset` to be relative to the start of the flat array [S1, unofficial].
- **Node Bounds:** An axis-aligned node $q$ is defined by its minimum and maximum extents: upper left corner $(x_0, y_0)$ and lower right corner $(x_1, y_1)$ [S2, unofficial]. Formally, the set of points where $x_0(q) \le x < x_1(q)$ and $y_0(q) \le y < y_1(q)$ [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    -   Compute initial $t_{min}$ and $t_{max}$ values for the ray against the root node's AABB [S2, unofficial].
    -   For each axis $a \in \{x, y, z\}$, calculate intersection distances:
        $$ t_{a0}(q,r) = \frac{a_0(q) - o.a}{d.a} $$
        $$ t_{a1}(q,r) = \frac{a_1(q) - o.a}{d.a} $$
        [S2, unofficial].
    -   Handle negative ray directions or zero components: If $d.a = 0$, store $t_{a0} = t_{a1} = 0$ to exclude that axis from the interval unless no positive intersection occurs [S2, unofficial]. Replace negative $t$ values with zero to ensure only positive intersections are considered [S2, unofficial].
    -   Calculate $t_{min} = \max(t_{x0}, t_{y0}, t_{z0})$ and $t_{max} = \min(t_{x1}, t_{y1}, t_{z1})$ [S2, unofficial].
    -   If $t_{min} \ge t_{max}$, the ray misses the node; return false or empty list [S2, unofficial].

2.  **Node Intersection Test:**
    -   If the current node is a leaf (e.g., `NT_LEAF` or `bbox_r == 2.0f`):
        -   If it is a material leaf (indicated by `subNodeValue < -1`), compute the shadow factor (multiplied by 0.3) and determine the ray color [S1, unofficial].
        -   If it is an empty leaf (`subNodeValue == -1`), return false or continue [S1, S7, unofficial].
    -   If the current node is internal (`NT_INTERNAL`):
        -   Check if the ray intersects the node's world AABB. If not, return false [S6].
        -   Calculate midplane $t$-values: $t_{xM} = 0.5 * (t_{x0} + t_{x1})$, $t_{yM} = 0.5 * (t_{y0} + t_{y1})$, $t_{zM} = 0.5 * (t_{z0} + t_{z1})$ [S2, unofficial].
        -   Determine the entry octant index $k \in \{0, \dots, 7\}$ based on the ray's position relative to the node's center [G]. This is computed by comparing parametric $t$-values at the node center or using bitwise operations on voxel coordinates [G].

3.  **Recursive Descent:**
    -   Iterate through the 8 children in the determined order [S2, unofficial]. The standard ordering is: 0) Lower Near Left, 1) Lower Far Left, 2) Upper Near Left, 3) Upper Far Left, 4) Lower Near Right, 5) Lower Far Right, 6) Upper Near Right, 7) Upper Far Right [S2, unofficial].
    -   For each child $i$:
        -   Recursively call the traversal function for child $i$ with updated $t$-spans $[t_{min}, t_{max}]$ clipped to the child's bounds [S5, unofficial][S6].
        -   If the recursive call returns a hit, propagate the hit up and return [S6][S7, unofficial].
    -   If no child intersects, return false [S6].

4.  **Shadow Ray Handling:**
    -   For shadow rays, if a hit is found, compute the shadow factor (e.g., multiply by 0.3) [S1, unofficial].
    -   If the ray origin is outside the root node bounding box, calculate intersection distances with the 6 faces and validate collision points by checking if they lie within the root voxel bounds, adding a small epsilon offset to avoid self-intersection [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_octree_traverse(ray_origin, ray_dir, node_index, t_min, t_max, octree_array, max_depth, depth, max_traversals):
    """
    Iteratively traverses an octree to find the first ray intersection.
    Implements state tracking per [S1, unofficial] and slab intersection per [S2, unofficial].
    """
    # State arrays for iterative descent [S1, unofficial]
    cur_depth = 0
    node_indices = [node_index]
    parent_voxels = [ray_origin]
    cur_voxel = [0, 0, 0]
    voxel_size = 1.0
    traversals = 0
    
    while traversals < max_traversals and cur_depth < max_depth:
        traversals += 1
        node = octree_array[node_indices[cur_depth]]
        
        # Leaf detection per [S1, unofficial]
        sub_node_value = node.p0  # Simplified access; actual uses specific field
        if sub_node_value < -1:
            # Material leaf hit
            hit_pos = ray_origin + ray_dir * t_min
            # Apply epsilon to avoid self-intersection [S1, unofficial]
            hit_pos += 0.001 * ray_dir
            return hit_pos, sub_node_value
        elif sub_node_value == -1:
            # Empty leaf, break descent to advance ray
            break
            
        # Internal node: compute t-intervals for current bounds [S2, unofficial]
        t_node_min = [0.0, 0.0, 0.0]
        t_node_max = [0.0, 0.0, 0.0]
        for i in range(3):
            if ray_dir[i] == 0:
                t_node_min[i] = t_min
                t_node_max[i] = t_max
            else:
                t0 = (node.min[i] - ray_origin[i]) / ray_dir[i]
                t1 = (node.max[i] - ray_origin[i]) / ray_dir[i]
                if t0 > t1:
                    t0, t1 = t1, t0
                t_node_min[i] = max(t0, t_min)
                t_node_max[i] = min(t1, t_max)
                
        if max(t_node_min) >= min(t_node_max):
            return None  # Miss current node
            
        # Compute midplanes and determine child index [S2, unofficial]
        mid = [0.5 * (node.min[i] + node.max[i]) for i in range(3)]
        t_mid = [(mid[i] - ray_origin[i]) / ray_dir[i] if ray_dir[i] != 0 else 0.0 for i in range(3)]
        
        # Determine child index based on ray position relative to center [G]
        child_idx = 0
        for i in range(3):
            if ray_origin[i] + t_node_min[i] * ray_dir[i] >= mid[i]:
                child_idx |= (1 << i)
                
        # Update t-span for selected child
        child_t_min = [0.0, 0.0, 0.0]
        child_t_max = [0.0, 0.0, 0.0]
        for i in range(3):
            if ray_dir[i] == 0:
                child_t_min[i] = t_node_min[i]
                child_t_max[i] = t_node_max[i]
            else:
                if child_idx & (1 << i):
                    child_t_min[i] = max(t_mid[i], t_node_min[i])
                    child_t_max[i] = t_node_max[i]
                else:
                    child_t_min[i] = t_node_min[i]
                    child_t_max[i] = min(t_mid[i], t_node_max[i])
                    
        c_min = max(child_t_min)
        c_max = min(child_t_max)
        
        if c_min >= c_max:
            return None
            
        # Advance state [S1, unofficial]
        child_node_idx = node.children[child_idx]
        if child_node_idx < 0:
            return None  # Child does not exist
            
        node_indices.append(child_node_idx)
        cur_depth += 1
        t_min = c_min
        t_max = c_max
        # Update voxel/size tracking per [S1, unofficial] would go here
        # For brevity, we continue loop with updated t-span
        
    return None  # Max depth or max traversals reached without hit
```

**Parameters:**
- `MAX_TRAVERSALS`: Maximum number of outer loop iterations for shadow ray traversal, set to 300 [S1, unofficial].
- `MAX_DEPTH`: Maximum octree depth, set to 100 [S1, unofficial].
- `INF`: A large constant value representing infinity, used to discard invalid ray-plane intersections [S1, unofficial].
- `epsilon`: Small offsets added to position to avoid precision errors. Value: `0.01` for ray origin updates, `0.001` for shadow ray collision checks [S1, unofficial].
- `shadow attenuation`: Multiplier applied when a shadow ray hits an object. Value: `0.3` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Direction:** If a direction component is 0, `getDelta` returns `INF` [S1, unofficial]. The algorithm must handle axis-aligned rays by storing $t$-values for that axis as zero, excluding them from the interval unless no positive intersection occurs [S2, unofficial].
- **Vertex Intersection:** If $t_{min} = t_{max}$, it indicates intersection at a single point (vertex). This is considered a rare coincidental problem and is generally ignored [S2, unofficial].
- **Infinite Loop Prevention:** A counter `j` inside the descent loop checks `if (j++ > MAX_DEPTH)` and returns black color `vec3(0,0,0)` to fix framerate drops in large octrees [S1, unofficial].
- **Precision Errors:** Add a small epsilon offset (`0.001 * dir`) to collision points to avoid self-intersection or boundary precision errors before checking containment [S1, unofficial].

## Subtopics

### [Hero-like Octree Traversal](5492-hero-like-octree-traversal.md)
Hero-like Octree Traversal is a depth-first search algorithm for ray-tracing octrees that determines the order in which child voxels are penetrated by a ray using a 2x2x2 voxel test. It generates child addresses via arithmetic and logical operations, allowing the traversal to skip hidden objects by yielding the first terminal voxel hit. It differs from its siblings by explicitly computing the traversal order of children at each node using bitmask logic (VMASK, CHILDMASK) and maintaining state on a stack to resume traversal, rather than relying on neighbor-finding or bottom-up approaches.

### [Bottom-up Neighbor-Finding Ray Traversal](5610-bottom-up-neighbor-finding-ray-traversal.md)
Bottom-up neighbor-finding ray traversal is a method for intersecting rays with an octree-represented scene by determining the sequence of cells the ray passes through via neighbor lookups rather than hierarchical descent. It solves the problem of efficiently stepping from one relevant cell to the next along a ray path, avoiding the overhead of restarting traversal from the root for each step. Unlike top-down methods that descend from the root for every step, this approach starts at the first intersected cell and moves through the tree structure to find the subsequent cell, trading implementation complexity for traversal speed depending on scene density.

### [Octree-based Raycasting](5707-octree-based-raycasting.md)
Octree-based raycasting is a technique for rendering sparse volumetric data or geometric primitives by casting rays from a camera through screen pixels and traversing an octree structure to skip empty space. It accelerates rendering by avoiding intersection tests with non-existent voxels, reducing traversal complexity compared to brute-force methods. Performance scales well with larger amounts of data.

### Octree Traversal via Voxel Grid
A method to traverse an octree by mapping ray origin/direction to chunk coordinates and checking if the ray stays within the current chunk bounds, using a loop condition based on distance from center [S1, unofficial]. It defines voxel center, computes current voxel position, and loops while the squared distance from center to ray origin is greater than squared distance from center to ray end [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Proportional to the number of occupied nodes visited, which is significantly less than the total number of voxels in sparse scenes [S2, unofficial][S3]. In the worst case (dense scene), it approaches linear time in the number of nodes.
- **Memory Complexity:** Depends on the octree storage. Flat array storage with reverse depth order requires $O(N)$ space where $N$ is the number of nodes [S1, unofficial].
- **Measured Performance:** Implementation in Vulkan compute shaders shows slight performance improvements with a low-resolution depth pass optimization [S1, unofficial]. Performance scales with octree depth; deeper trees benefit more from hierarchical traversal [S2, unofficial].
- **Strengths:** Efficiently skips empty space; adapts to data sparsity; simple recursive implementation [S3].
- **Limitations:** Recursive overhead can be significant for very deep trees; unsorted leaf lists may require post-processing [S2, unofficial]; vertex intersections are ignored [S2, unofficial].
- **When to Use:** Implemented in most Monte Carlo radiative transfer codes that operate on octree grids [S3].
- **When Not to Use:** Dense uniform grids where linear traversal might be faster due to cache locality; scenes requiring sorted leaf lists for specific shading models [S2, unofficial].

## Background
Originating from early ray tracing literature, this method is attributed to Arvo's approach described in the first issue of Ray Tracing News [S2, unofficial]. The HERO algorithm by Agate is a closely related top-down recursive approach [S2, unofficial]. It is implemented in most Monte Carlo radiative transfer codes that operate on octree grids [S3].

## Sources
[S1] sebbooth/vkEngine, https://github.com/sebbooth/vkEngine, fetched 2026-10-24 (unofficial)
[S2] Recursive Octree traversal, https://chiranjivi.tripod.com/octrav.html, fetched 2026-10-24 (unofficial)
[S3] Using hierarchical octrees in Monte Carlo radiative transfer simulations, https://doi.org/10.1051/0004-6361/201220854, fetched 2026-10-24
[S4] Lancer de rayons dans un octree., https://hal.science/hal-01281450v2, fetched 2026-10-25 (unofficial)
[S5] PPT - Ray Tracing 2: Acceleration PowerPoint Presentation, free ..., https://www.slideserve.com/chaim/ray-tracing-2-acceleration, fetched 2026-10-26 (unofficial)
[S6] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S7] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
