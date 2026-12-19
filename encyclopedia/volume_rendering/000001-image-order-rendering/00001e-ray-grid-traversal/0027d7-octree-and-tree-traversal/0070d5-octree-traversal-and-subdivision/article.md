# Octree Traversal and Subdivision
## Overview
Octree Traversal and Subdivision accelerates volume rendering and geometric processing by recursively partitioning 3D space into eight axis-aligned octants, allowing algorithms to skip empty regions and adapt resolution to data density or view requirements [G]. It sets itself apart from sibling methods like [kD-Tree Traversal](18039-kd-tree-traversal.md) by using fixed cubic subdivisions rather than arbitrary splitting planes, and from [Pointer Chasing BVH Traversal](19488-pointer-chasing-bvh-traversal.md) by offering a more regular memory access pattern that is often easier to parallelize on GPUs, albeit with potentially higher memory overhead for sparse data [G].

## Shared principles
All methods in this family share the core mechanism of hierarchical descent and ascent [G]. The traversal begins at the root of the octree and determines which of the eight children (octants) the ray intersects [G]. This is typically done by comparing the ray's position relative to the center of the current node's bounding box [G].

1.  **Child Selection:** For a node with center $\mathbf{c}$ and half-extent $s$, the ray position $\mathbf{p}$ determines the child index $k \in \{0, \dots, 7\}$:
    $$
    k = 4 \cdot \mathbb{I}(p_x \ge c_x) + 2 \cdot \mathbb{I}(p_y \ge c_y) + 1 \cdot \mathbb{I}(p_z \ge c_z)
    $$
    where $\mathbb{I}(\cdot)$ is the indicator function [G].

2.  **Empty Space Skipping:** If the selected child is marked as empty (or uniform), the traversal skips the subtree [G]. This is achieved by advancing the ray parameter $t$ to the exit of the current node or using neighbor pointers to jump to the next potentially occupied node [G].

3.  **Leaf Handling:** Upon reaching a leaf node, the method typically switches to a fixed-step traversal (like DDA) within the leaf's voxel grid to sample the volume data [G].

4.  **Backtracking:** Because octrees are sparse and irregular, traversal often requires backtracking to the parent node when a ray exits a subtree or encounters an empty branch [G]. This is implemented using an explicit stack (on GPU) or recursion (on CPU) [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(ray_origin, ray_direction, root_node, max_t):
    stack = [(root_node, 0.0)]
    while stack:
        node, t_entry = stack.pop()
        if t_entry >= max_t:
            continue
        p = ray_origin + ray_direction * t_entry
        c = node.center
        s = node.half_extent
        k = 4 * int(p.x >= c.x) + 2 * int(p.y >= c.y) + 1 * int(p.z >= c.z)
        if node.is_empty:
            inv_d = 1.0 / (ray_direction + vec3(1e-8))
            t_exit = min(
                max((c.x - s.x - ray_origin.x) * inv_d.x, (c.x + s.x - ray_origin.x) * inv_d.x),
                max((c.y - s.y - ray_origin.y) * inv_d.y, (c.y + s.y - ray_origin.y) * inv_d.y),
                max((c.z - s.z - ray_origin.z) * inv_d.z, (c.z + s.z - ray_origin.z) * inv_d.z)
            )
            if node.parent is not None:
                stack.append((node.parent, t_exit))
            continue
        if node.is_leaf:
            step = 2.0 * s / node.leaf_resolution
            t_step = max(step / abs(ray_direction.x), step / abs(ray_direction.y), step / abs(ray_direction.z))
            t = t_entry
            while t < max_t:
                sample_volume(ray_origin + ray_direction * t, node)
                t += t_step
            continue
        for i in range(7, -1, -1):
            child = node.children[i]
            if child is not None:
                b_min = vec3(c.x - s.x, c.y - s.y, c.z - s.z)
                b_max = vec3(c.x + s.x, c.y + s.y, c.z + s.z)
                if i & 4: b_min.x = c.x + s.x
                if i & 2: b_min.y = c.y + s.y
                if i & 1: b_min.z = c.z + s.z
                if not (i & 4): b_max.x = c.x - s.x
                if not (i & 2): b_max.y = c.y - s.y
                if not (i & 1): b_max.z = c.z - s.z
                inv_d = 1.0 / (ray_direction + vec3(1e-8))
                t_child = max((b_min - ray_origin) * inv_d)
                stack.append((child, max(t_entry, t_child)))

def sample_volume(pos, node):
    # Standard trilinear interpolation or direct lookup within node's voxel grid [G]
    return node.values[voxel_index(pos, node)]

def voxel_index(pos, node):
    # Maps world position to local voxel coordinates [G]
    return tuple(int((pos[i] - (node.center[i] - node.half_extent)) / (2.0 * node.half_extent / node.leaf_resolution)) for i in range(3))
```

## Subtopics

### [GPU Octree Volume Rasterization with Shadow Mapping](5209-gpu-octree-volume-rasterization-with-shadow-mapping.md)
Decouples branch-intensive traversal from raycasting by rasterizing proxy geometry to build per-pixel lists of penetrated bricks, then casting rays only inside tighter segments. Choose it when rendering large-scale data on GPUs requires decoupling traversal from shading to improve occupancy and enable shadow culling.

### [Tile-based Octree Traversal](6483-tile-based-octree-traversal.md)
Groups rays into image tiles and pre-computes per-tile node lists of intersecting octree nodes to improve cache coherence. Choose it for web-based rendering of large biomedical datasets where tile-level batching reduces redundant hierarchical descent.

### [Camera-Driven Octree Subdivision](7636-camera-driven-octree-subdivision.md)
Constructs a hierarchical partitioning structure by recursively subdividing nodes based on camera proximity and visibility thresholds rather than fixed geometric criteria. Choose it for multi-view NeRF training where regions near cameras require higher resolution.

### [Octree-based Isosurface and Geometry Extraction](15494-octree-based-isosurface-and-geometry-extraction.md)
Extracts manifold isosurfaces from sparse adaptive data by leveraging sparsity and specific topological constructions to guarantee watertight meshes [G]. Choose it when explicit geometric reconstruction is required instead of interval detection or standard dual contouring on adaptive grids [G].

### Sparse Occupancy Tree Operations
*   **Pitfall:** `occupiedCount()` walks the whole tree twice, taking about 1 second each at a scale of 0.01, and `validate()` runs three times on the final volume [S1, unofficial].

### Multi-Resolution Octree Rendering
*   **Definition:** Rendering large data using multi-resolution octree structures, often based on texture-slicing, to reduce aliasing artifacts from undersampling and improve rendering speed [S2].
*   **Steps:**
    1.  Select Level of Detail (LOD) or scale for bricks using one of the following methods: 1. Focus point oracle based on distance from brick center to user-defined focus point [S2]. 2. Estimating screen-space error [S2]. 3. Using a combined factor of data homogeneity and importance [S2]. 4. Using predicted visual significance of a brick [S2]. 5. Estimating projected screen space size of the corresponding voxel/brick [S2]. 6. Per-sample LOD selection for finer granularity [S2].
    2.  Refine data resolution using a 'greedy' approach: iteratively load the next higher-resolution brick until the desired resolution is reached [S2]. Alternatively, load the highest resolution directly, skipping intermediate resolutions [S2].
*   **Pitfall:** Interpolation between bricks of two different resolution levels must be handled correctly [S2].

### Unlimited Detail (UD) Traversal
*   **Definition:** A rendering technique for point cloud/voxel data that uses an object-order front-to-back octree traversal combined with a non-visible subtree rejection technique [S3, unofficial].
*   **Steps:**
    1.  Traverse the octree in object-order front-to-back [S3, unofficial].
    2.  Apply a non-visible subtree rejection technique during traversal, which differs from Meagher's original method and may combine R. Yagel's object-order raycasting with S. Teller's frustum casting [S3, unofficial].
    3.  Execute the traversal as a greedy algorithm, processing nodes sequentially without lookahead or parallel scheduling [S3, unofficial].
*   **Complexity:** Inherently non-parallel due to its greedy sequential nature; typically implemented on the CPU [S3, unofficial].
*   **Comparison:** Contrasted with image-order approaches like raycasting, which are deemed impractical except on parallel hardware [S3, unofficial].

## Background
The octree data structure was introduced by Meagher in the early 1980s for efficient geometric representation [S3, unofficial]. Early algorithms focused on object-order traversal for solid modeling, while image-order approaches like raycasting were considered impractical except on parallel hardware [S3, unofficial]. In the context of volume rendering, octrees are used for rendering large-scale datasets such as the Visible Human CT dataset, improving rendering speed [S2]. Modern implementations also address geometric extraction, ensuring manifold continuity in adaptive grids [G].

## Sources
[S1] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
[S2] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S3] Procedural World: Euclideon Geoverse 2013, https://procworld.blogspot.com/2013/05/euclideon-geoverse-2013.html, fetched 2026-10-30 (unofficial)
