# Sparse Voxel Traversal

Also called: Ray Casting Rendering, Sparse Voxel Octree (SVO) Ray Intersection, Voxel Tree Raycasting

## Overview
Sparse Voxel Traversal is a hierarchical ray-intersection method that accelerates volume rendering and isosurface detection by traversing a Sparse Voxel Octree (SVO) or similar tree structure, skipping empty regions to reduce sampling cost [S2, unofficial][S3, unofficial][S7]. It solves the problem of inefficiently traversing large, sparse volumetric datasets where most voxels do not contribute to the final image [S2, unofficial][S3, unofficial]. It is distinguished from fixed-resolution grids by its dynamic, depth-adaptive tree structure that stores only non-empty octants, enabling efficient empty space skipping [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical voxel tree (e.g., SVO) where nodes are classified as `Empty`, `Branch`, or `Leaf` [G]; a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S2, unofficial]; optional bounding box or dilation count [S1].
*   **Output:** Intersection times ($t_0, t_1$) or specific leaf node data/callback results [S1][S2, unofficial].

**Data Structures:**
*   **Tree Nodes:** Each node contains a type identifier (`Empty`, `Branch`, `Leaf`) and, for branches, pointers to 8 children [G].
*   **VoxelBounds:** A structure tracking the spatial extent of the current node. Fields include integer coordinates $(x, y, z)$ representing multiples of a base unit, and a logarithmic size field $lg\_size$ [S2, unofficial]. The world size is $2^{lg\_size}$ if $lg\_size \ge 0$, else $1.0/2^{-lg\_size}$ [S2, unofficial].
*   **Entry/Exit:** Structures tracking the side of entry/exit and Time of Intersection (TOI) to manage traversal state [S2, unofficial].

**Steps:**

1.  **Initialization:**
    *   Construct the intersector with the grid and optional dilation count (to account for interpolation kernels) [S1].
    *   Set the ray in index space (`setIndexRay`) or world space (`setWorldRay`) [S1]. If the ray misses the grid's bounding box, return false [S1].
    *   Initialize traversal state: `entry = None`, `coords = [0, 0, 0]` (or root bounds) [S2, unofficial].

2.  **Traversal Loop (Recursive or Iterative):**
    For the current node at `coords`:
    *   **Case A: Empty Node**
        *   Do not process data. Proceed directly to exit calculation [S2, unofficial].
    *   **Case B: Leaf Node**
        *   Invoke a callback/action function with the leaf's bounds and data [S2, unofficial].
        *   If the callback returns a result (e.g., intersection hit), return it immediately [S2, unofficial].
        *   Otherwise, proceed to exit calculation [S2, unofficial].
    *   **Case C: Branch Node**
        *   Compute the node's midpoint in world/index space:
            $$ \mathbf{mid} = \left[ (x + 0.5) \cdot s, (y + 0.5) \cdot s, (z + 0.5) \cdot s \right] $$
            where $s$ is the voxel size derived from $lg\_size$ [S2, unofficial].
        *   Calculate the ray's position at the current entry time $t_{entry}$ (0.0 if no entry):
            $$ \mathbf{p} = \mathbf{o} + t_{entry} \cdot \mathbf{d} $$
        *   Determine the child index $\mathbf{c} = [c_x, c_y, c_z]$ where $c_i = 1$ if $\mathbf{p}_i \ge mid_i$, else $0$ [S2, unofficial].
        *   Update bounds for the child: shift coordinates, decrement $lg\_size$, and add child offset [S2, unofficial].
        *   Recursively call traversal on the selected child [S2, unofficial].
        *   If the child returns an `Exit` error, backtrack:
            *   Identify the exit dimension $dim = exit.side \% 3$ [S2, unofficial].
            *   If $d_{dim} < 0$: if current coordinate $c_{dim} == 0$, return exit (exited tree); else set $c_{dim} = 0$ [S2, unofficial].
            *   If $d_{dim} \ge 0$: if current coordinate $c_{dim} == 1$, return exit; else set $c_{dim} = 1$ [S2, unofficial].
            *   Update `entry` using `Entry::from_exit(exit)` [S2, unofficial].
            *   Continue loop with new `coords` and `entry` [S2, unofficial].

3.  **Exit Calculation:**
    *   Define the 6 bounding planes of the current node: sides $0..2$ are min bounds $(x,y,z)$, sides $3..5$ are max bounds $(x+1, y+1, z+1)$ [S2, unofficial].
    *   For each side $s$, compute the potential Time of Intersection (TOI):
        $$ t_{exit} = \frac{B_s - o_{dim}}{d_{dim}} $$
        where $B_s$ is the bound value scaled by voxel size, $o_{dim}$ is the ray origin component, and $dim = s \% 3$ [S2, unofficial].
    *   If $d_{dim} == 0.0$, the ray is parallel to the plane; ignore this side [S2, unofficial].
    *   Validate $t_{exit}$:
        *   If `entry` is `None`, accept if $t_{exit} \ge 0.0$ [S2, unofficial].
        *   If `entry` is `Some`, accept if $t_{exit} \ge entry.toi$ [S2, unofficial].
    *   Among all valid exits, select the one with the minimum $t_{exit}$ [S2, unofficial].
    *   If `entry` is `Some`, exclude the side corresponding to the entry face (opposite side) from the minimum selection [S2, unofficial].
    *   Return `Err(Exit)` with the selected side and TOI [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cast_ray(node, origin, direction, entry, coords, make_bounds):
    """
    Recursively traverse the voxel tree.
    node: TreeBody (Empty, Leaf, or Branch)
    origin: [f32, f32, f32]
    direction: [f32, f32, f32]
    entry: Optional[Entry]
    coords: [usize, usize, usize]
    make_bounds: function returning VoxelBounds from coords
    """
    bounds = make_bounds(coords)
    
    if node is Empty:
        pass # Fall through to exit calculation
    elif node is Leaf:
        result = act(bounds, node.data)
        if result is not None:
            return Ok(result)
        # Fall through to exit calculation
    elif node is Branch:
        # Compute midpoint
        size = bounds.size()
        mid = [
            (bounds.x + 0.5) * size,
            (bounds.y + 0.5) * size,
            (bounds.z + 0.5) * size
        ]
        
        # Entry time
        t_entry = entry.toi if entry else 0.0
        
        # Intersection point with entry plane (or origin if no entry)
        intersect = [
            origin[0] + t_entry * direction[0],
            origin[1] + t_entry * direction[1],
            origin[2] + t_entry * direction[2]
        ]
        
        # Determine child coordinates
        new_coords = [
            1 if intersect[0] >= mid[0] else 0,
            1 if intersect[1] >= mid[1] else 0,
            1 if intersect[2] >= mid[2] else 0
        ]
        
        # Recursive call
        child_node = node.get_child(new_coords[0], new_coords[1], new_coords[2])
        res = cast_ray(child_node, origin, direction, entry, new_coords, make_bounds)
        
        if res is Ok:
            return res
        
        # Handle Exit
        exit = res.err()
        dim = exit.side % 3
        
        if direction[dim] < 0.0:
            if coords[dim] == 0:
                return Err(exit)
            coords[dim] = 0
        else:
            if coords[dim] == 1:
                return Err(exit)
            coords[dim] = 1
            
        entry = Entry.from_exit(exit)
        
        # Continue loop with updated coords and entry
        # (In a loop-based implementation, update state and continue)
        # For this recursive structure, we would typically loop or re-call
        # with updated state. Here we simulate the loop behavior by
        # re-evaluating the current node with updated entry/coords if needed,
        # but the standard implementation uses a loop for backtracking.
        
        # Simplified loop structure for backtracking:
        current_coords = coords
        current_entry = entry
        
        while True:
            current_bounds = make_bounds(current_coords)
            # ... (Check node type again) ...
            # If Branch, compute mid, intersect, new_coords
            # Recurse. If Exit, update current_coords and current_entry.
            # If Leaf/Empty, calc exit.
            pass 

    # Exit Calculation
    sides = [
        bounds.x, bounds.y, bounds.z,
        bounds.x + 1, bounds.y + 1, bounds.z + 1
    ]
    
    valid_exits = []
    for s, bound_val in enumerate(sides):
        dim = s % 3
        bound_world = bound_val * bounds.size()
        
        if direction[dim] == 0.0:
            continue
            
        toi = (bound_world - origin[dim]) / direction[dim]
        
        # Validation
        if entry is None:
            if toi >= 0.0:
                valid_exits.append((s, toi))
        else:
            if toi >= entry.toi:
                valid_exits.append((s, toi))
                
    if not valid_exits:
        # Should not happen if ray is inside
        return Err(Exit(side=0, toi=0.0)) # Placeholder
        
    # Find min TOI
    min_exit = min(valid_exits, key=lambda x: x[1])
    
    # Exclude entry side if entry exists
    if entry is not None:
        # Entry side is opposite to exit side
        # If we are calculating exit, we must ensure we don't pick the entry face
        # The logic in S2 filters: "exclude the entry side (i != entry.side)"
        # However, entry.side refers to the side we ENTERED.
        # We want the MINIMUM TOI among all OTHER sides.
        
        # Re-filter to exclude entry side
        filtered_exits = [e for e in valid_exits if e[0] != entry.side]
        if filtered_exits:
            min_exit = min(filtered_exits, key=lambda x: x[1])
        else:
            # If only entry side was valid (ray exits back where it came from?),
            # this implies the ray is leaving the node immediately.
            # In S2, if entry is Some, it excludes entry side.
            # If no other exits, it might return the min of valid_exits?
            # S2 code: "exclude the entry side... before finding the minimum"
            # If filtered is empty, it implies we are exiting via entry?
            # Usually, if ray is inside, it must exit another side.
            pass

    return Err(Exit(side=min_exit[0], toi=min_exit[1]))
```

**Parameters:**
*   `dilationCount` (int, default 0): Number of voxel dilations on a boolean copy of the grid to account for interpolation kernel sizes [S1].
*   `NodeLevel` (int): The tree node level at which traversal stops and hit times are resolved (e.g., Leaf) [S1].
*   `origin` (float[3]): Ray origin in world coordinates [S2, unofficial].
*   `direction` (float[3]): Ray direction vector [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `direction[dim] == 0.0`, the TOI calculation is skipped for that side [S2, unofficial].
*   **Thread Safety:** The intersector class contains a `ValueAccessor` that is not thread-safe. A separate instance must be created per thread (using copy constructor) to amortize bounding box computation overhead [S1].
*   **Index vs World Space:** Hit times $t_0, t_1$ are computed in index space. Client code must use `getIndexPos` or `getWorldPos` to convert to world coordinates [S1].
*   **Precision:** At high subdivision levels, floating-point precision errors can cause traversal mismatches. Robust implementations may use interval arithmetic with correct rounding modes [S7].

## Subtopics

### [Octree Traversal](1587-octree-traversal.md)
Octree Traversal is a hierarchical spatial partitioning method that accelerates ray intersection tests in volumetric rendering by recursively subdividing 3D space into eight equal blocks, skipping empty regions to reduce sampling cost. It solves the problem of inefficiently traversing large, sparse volumetric datasets where most voxels do not contribute to the final image. It is distinguished from fixed-resolution grids by its dynamic, depth-adaptive tree structure that stores only non-empty octants, enabling efficient empty space skipping.

### [Voxel Pruning](1693-voxel-pruning.md)
Voxel Pruning is a technique to reduce model size and memory usage in volume rendering by omitting voxels with low importance scores, based on the observation that a small percentage of voxels contribute the majority of rendering importance. It solves the problem of redundant storage and computation in dense volumetric representations (such as Neural Radiance Fields or explicit grids) where many voxels contain little to no scene content or contribute negligibly to the final image. What sets it apart from sibling methods like [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) is that pruning is typically a preprocessing or training-phase optimization that modifies the data structure itself, whereas traversal methods optimize the access pattern during rendering [G]. It differs from [Importance-Driven Volume Rendering](7632-importance-driven-volume-rendering.md) by removing data rather than dynamically adjusting opacity during ray marching [G].

### [Voxel Grid Raycasting](2218-voxel-grid-raycasting.md)
Voxel Grid Raycasting is a rendering technique that stores scene geometry in a 3D voxel grid and traces rays through the grid by stepping from voxel to voxel to determine intersections and surface normals. It solves the problem of efficiently determining ray-voxel intersections without performing explicit geometric intersection tests against primitives. Unlike methods that expand storage to hold complete cell data or use hierarchical structures, this method relies on a uniform grid and a Digital Differential Analyzer (DDA) analog to traverse the volume. It is distinguished from general Volume Raycasting by its restriction to integer-valued voxel functions and discrete stepping, rather than continuous sampling and interpolation.

### [Cap Node Traversal](3003-cap-node-traversal.md)
Cap Node Traversal is a specialized ray traversal routine for "cap nodes" in sparse voxel octrees, which are leaf-like structures containing scalar data for a $2 \times 2 \times 2$ block of voxels. It solves the problem of efficiently retrieving voxel values and performing isosurface intersection without the overhead of recursive descent into child nodes. It differs from standard interior node traversal by replacing the isovalue range check and recursive child call with direct scalar retrieval and local neighbor finding.

### [Sparse Voxel Ray Marching with AABB Exit Planes](3252-sparse-voxel-ray-marching-with-aabb-exit-planes.md)
Sparse Voxel Ray Marching with AABB Exit Planes is a ray traversal algorithm for sparse voxel hierarchies that skips empty space by computing the exit plane of the current empty cell using precomputed Axis-Aligned Distance Fields (AADF). It differs from standard DDA [Voxel Grid Raycasting](2218-voxel-grid-raycasting.md) by avoiding per-voxel checks in empty regions, and from pure octree traversal [Octree Traversal](1587-octree-traversal.md) by using fixed-size hierarchical chunks (chunks, bricks, voxels) with texture-based occupancy masks and distance fields rather than dynamic node pointers.

### [Voxel Ray Traversal (AABB-optimized)](3255-voxel-ray-traversal-aabb-optimized.md)
An iterator that traverses a 3D voxel volume along a ray, returning hits for voxels contained within the volume. It uses an Axis-Aligned Bounding Box (AABB) test to quickly reject rays that do not intersect the volume before performing the voxel traversal. It builds on [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) by optimizing the entry phase with a bounding box check and using a standard DDA stepping algorithm for the interior [G].

### [Hierarchical Brick-Map DDA](4105-hierarchical-brick-map-dda.md)
Hierarchical Brick-Map DDA is a ray traversal technique that replaces dense voxel buffers with a sparse, hierarchical structure to skip empty regions in volumetric data. It operates by maintaining a top-level grid of cells (typically stride 8 voxels) that point to allocated "bricks" containing fine-grained voxel data; if a top-level cell is empty, the ray strides over the entire cell volume, descending only into occupied bricks for local DDA. This approach significantly reduces memory footprint and traversal time for sparse volumes, such as drone airspace which is >99% empty, compared to dense voxel storage or non-hierarchical sparse methods.

### [Sparse Point Cloud Tracer](13234-sparse-point-cloud-tracer.md)
The Sparse Point Cloud (SPC) Tracer is a ray-tracing method for rendering sparse point clouds by intersecting camera rays against cell centers within a structured grid hierarchy, returning the color of the nearest intersected cell without neural volume integration. It differs from its siblings, such as [Voxel Grid Raycasting](2218-voxel-grid-raycasting.md) which renders volumetric density, and [Cap Node Traversal](3003-cap-node-traversal.md) which handles hierarchical brick structures, by treating the SPC as a set of discrete, colored points located at grid cell centers, effectively performing a nearest-neighbor lookup in 3D space projected onto the image plane.

### [Multi-pass Sparse Voxel Octree Raycasting Pipeline with Hole Filling](21231-multi-pass-sparse-voxel-octree-raycasting-pipeline-with-hole.md)
This method is a multi-pass rendering pipeline that projects rays to screen space, performs coarse and fine raycasting on a Sparse Voxel Octree (SVO), detects unfilled pixels ("holes"), and iteratively fills them using a hole buffer and ID tracking system. It separates the initial raycast from a subsequent hole-detection and filling phase.

### Sparse Ray Marching for RTAO
A variant of sparse ray marching used for Ray Traced Ambient Occlusion. It marches from a surface point in a hemisphere direction, counting occlusions up to a radius limit [S6, unofficial]. It starts at the floor of the ray origin, checks voxel occupancy using `voxel_masks`, loads the voxel AADF to calculate the exit plane, and advances the ray position. It accumulates distance and stops if the distance exceeds `t_max` [S6, unofficial]. Unlike the main sparse ray march, this version does not use the hierarchical chunk/brick structure, only checking `voxel_masks` and `voxel_aadf` [S6, unofficial].

### Robust Interval Arithmetic Ray Traversal
A ray traversal method that uses interval arithmetic with correct rounding modes to guarantee that no octant is missed during traversal, solving precision errors that occur when subdivision levels approach floating-point limits [S7]. It performs traversal using interval arithmetic with correct rounding modes (using SSE2 instructions) to determine the order of sub-octants [S7]. It guarantees correctness for all cases with minimal performance impact, unlike Gargantini's method which only partially eliminates errors [S7]. Precision is 30 bits (NL=30), with octree level 9 (512^3 resolution) [S7].

### Hybrid Ray Tracing and Path Tracing
A hybrid rendering technique using the CGC data structure where cell rasterisation handles primary rays and path tracing handles secondary rays for global illumination [S8]. It uses pre-computed cluster bounds for hierarchical traversal, testing blocks, clusters, metacells, and individual voxals [S8]. Shadow and ambient occlusion rays fetch only metacell data, while additional bounces fetch grid cell data for normal computation [S8]. Primary rays can be traced or rasterised [S8]. Path tracing bounces: 3 [S8].

### K-D Voxel Traversal
Skips empty spaces by focusing only on space inside voxels, which stick to object surfaces [S9]. It locates voxels intersected with a querying ray using a top-down recursive procedure: start from the root node and recurse on sub-nodes, stopping recursion on non-intersected nodes [S9]. It queries within the associated voxel when reaching a pre-set node depth (or pre-set voxel size) [S9]. It exploits K-D voxels to perform all sub-procedures associated with rendering in a unified way, enabling natural, efficient, and deterministic rendering [S9]. It supports density-adaptive rendering natively without additional mechanisms, as K-D voxels naturally provide coarse-to-fine sampling [S9].

## Operating characteristics
*   **Time Complexity:** $O(\log N)$ for tree traversal in sparse volumes, where $N$ is the number of voxels, but effectively proportional to the number of occupied nodes intersected by the ray [S2, unofficial][S3, unofficial].
*   **Memory Complexity:** Proportional to the number of non-empty voxels and tree nodes, significantly less than dense grids for sparse data [S1].
*   **Performance:** Significantly reduces traversal time for sparse volumes (e.g., >99% empty) compared to dense voxel storage [S1].
*   **Strengths:** Efficient empty space skipping; adaptive resolution; suitable for large, sparse datasets [S2, unofficial][S3, unofficial].
*   **Limitations:** Overhead of tree traversal; potential precision issues at high depths without robust arithmetic [S7]; not thread-safe without instance duplication [S1].
*   **When to Use:** Sparse volumetric data, large scenes with significant empty space, interactive rendering requiring adaptive detail [S2, unofficial][S3, unofficial].
*   **When Not to Use:** Dense volumes where overhead of tree traversal outweighs benefits; highly uniform data [S2, unofficial].

## Background
Sparse Voxel Traversal originated from the need to efficiently render large volumetric datasets, such as those in medical imaging and scientific visualization, where traditional dense grid traversal is prohibitive [S3, unofficial]. The method leverages the Sparse Voxel Octree (SVO) data structure, which recursively subdivides space and discards empty regions [S2, unofficial]. It is widely used in modern volume rendering engines, including OpenVDB, for ray marching through density or generic volumes [S1]. The approach avoids the numerical inaccuracies and computational cost of geometric extraction (rasterizing voxel faces) by casting rays directly against the octree data [S3, unofficial].

## Sources
[S1] OpenVDB: VolumeRayIntersector< GridT, NodeLevel, RayT > Class Template ..., https://www.openvdb.org/documentation/doxygen/classopenvdb_1_1v13__1_1_1tools_1_1VolumeRayIntersector.html, fetched 2026-10-26
[S2] bfops/bit-svo, https://github.com/bfops/bit-svo, fetched 2026-10-26 (unofficial)
[S3] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
[S4] | Evolve, https://www.evolvebenchmark.com/blog-posts/intro-to-rendering-of-animated-volumetric-models-in-breda, fetched 2026-10-27 (unofficial)
[S5] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S6] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
[S7] Arbitrary 3D Resolution Discrete Ray Tracing of Implicit Surfaces, https://doi.org/10.1007/978-3-540-31965-8_38, fetched 2026-10-24
[S8] Clustered Grid Cell Data Structure for Isosurface Rendering, https://doi.org/10.24132/jwscg.2020.28.2, fetched 2026-10-26
[S9] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
