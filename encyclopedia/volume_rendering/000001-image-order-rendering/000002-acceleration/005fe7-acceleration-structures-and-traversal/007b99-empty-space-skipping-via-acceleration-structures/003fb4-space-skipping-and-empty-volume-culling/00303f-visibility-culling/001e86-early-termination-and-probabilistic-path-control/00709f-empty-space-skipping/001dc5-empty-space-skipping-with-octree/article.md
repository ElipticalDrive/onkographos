# Empty Space Skipping with Octree

Also called: Octree-based Empty Space Skipping, Min-Max Octree Empty Space Skipping, Empty space leaping

## Overview
Empty Space Skipping with Octree is an acceleration technique for semi-transparent volume rendering that skips empty regions using an octree spatial data structure to reduce the number of reconstruction samples [S1, S2]. It differs from sibling methods like [Brick Classification and Empty Space Skipping](2830-brick-classification-and-empty-space-skipping.md) by storing conservative min/max scalar ranges at every node of a recursive tree, allowing rays to leap over intervals where the maximum value is below the opacity threshold [S2, S3]. Unlike [Octree Traversal with Min/Max Pruning](1739-octree-traversal-with-min-max-pruning.md) which focuses on finer resolution pruning for unclassified volumes, this method provides the foundational hierarchical traversal logic for culling entire empty blocks [S1, S3].

## How it works
**Inputs:**
*   Volume dataset $V$ with voxel values [G].
*   Transfer function $T(v)$ mapping voxel values to color and opacity [S1].
*   Ray $R(t) = O + tD$ for each pixel [G].
*   Precomputed Octree structure [S2].

**Outputs:**
*   Final pixel color and opacity [G].
*   Reduced number of ray marching steps [S1].

**Data Structures:**
The volume is recursively subdivided into an octree [S2]. Each node stores the minimum and maximum scalar values of its subtree [S2, S3].
*   **Node Layout:**
    *   `is_leaf`: Boolean.
    *   `min_val`: Scalar minimum of the region.
    *   `max_val`: Scalar maximum of the region.
    *   `children`: Array of 8 child nodes (if not leaf).
*   **Leaf Node Layout:**
    *   `min_val`, `max_val`: Conservative estimates of the min/max values in the leaf's region [S3].
    *   `data`: Pointer to the underlying voxel data or polynomial coefficients [S3, S5].
*   **Pre-classification Histograms (Optional but recommended for correctness):**
    *   To avoid false transparent/opaque classification in pre-classification scenarios, quantized binary histograms are used [S1].
    *   `histogram_v`: List of size $s$ (e.g., 255 for 8-bit voxels), quantized into buckets of size 32. Flags are set for every voxel value $v$ present in the brick [S1].
    *   `histogram_o`: Similar histogram for opacity values.
    *   A brick is classified as fully transparent only if all buckets in both histograms indicate transparency [S1].

**Algorithm Steps:**

1.  **Preprocessing (Octree Construction):**
    1.  Subdivide the volume recursively into an octree [S2].
    2.  For leaf nodes, estimate min/max values.
        *   If using B-splines, use the convex combination property of the basis functions [S3].
        *   If using polynomial pieces (e.g., Bezier-Bernstein), construct BB-forms for tetrahedral pieces and set the cell's min/max to the min/max of these coefficients [S5].
    3.  Propagate min/max values from leaves to the root [S3]. For each internal node, `node.min_val = min(children.min_val)` and `node.max_val = max(children.max_val)`.
    4.  (Optional) For pre-classification, build quantized binary histograms for voxel values and opacities for each brick/leaf to ensure conservative transparency checks [S1].

2.  **Ray Traversal (Empty Space Skipping):**
    1.  Start traversal at the root of the octree [S4, unofficial].
    2.  Intersect the ray with the current node's bounding box [G]. If no intersection, return empty.
    3.  Check if the node is empty:
        *   **Min/Max Check:** If `node.max_val < opacity_threshold` (or isovalue), the region is empty [S2]. Skip this entire branch. Update the ray's entry and exit points accordingly to leap over the empty segment [S2].
        *   **Histogram Check (Pre-classification):** If histograms indicate all values map to zero opacity, skip the branch [S1].
    4.  If the node is not empty:
        *   If it is a leaf, perform standard ray marching/sampling within this region [G].
        *   If it is an internal node, recursively traverse its 8 children [G].
    5.  Update ray entry/exit points as the ray leaps over empty segments [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(ray_origin, ray_direction, node, opacity_threshold, t_start, t_end):
    # 1. Intersect ray with node bounding box
    t_enter, t_exit = intersect_bounding_box(ray_origin, ray_direction, node.bbox)
    if t_exit < t_start or t_enter > t_end:
        return None

    # 2. Check for empty space using min/max values
    if node.max_val < opacity_threshold:
        t_start = max(t_start, t_exit)
        return None

    # 3. Leaf node: sample volume
    if node.is_leaf:
        return sample_volume_ray(ray_origin, ray_direction, node.data, opacity_threshold, t_start, t_end)

    # 4. Internal node: traverse children
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    for child in node.children:
        result = traverse_octree(ray_origin, ray_direction, child, opacity_threshold, t_start, t_end)
        if result is not None:
            accumulated_color = composite(accumulated_color, result)
            if accumulated_color[3] >= 0.99:
                break
    return accumulated_color

def sample_volume_ray(ray_origin, ray_direction, data, opacity_threshold, t_start, t_end, step_size):
    t_enter, t_exit = intersect_bounding_box(ray_origin, ray_direction, data.bbox)
    t = max(t_start, t_enter)
    color = [0.0, 0.0, 0.0, 0.0]
    
    while t < t_exit:
        pos = ray_origin + ray_direction * t
        v = sample_voxel(data, pos)
        c, a = transfer_function(v)
        if a > 0.0:
            color = composite(color, [c, a])
            if color[3] >= 0.99:
                break
        t += step_size
    return color

def intersect_bounding_box(origin, direction, bbox):
    # Standard slab intersection with axis-aligned bounding box
    t_enter = -float('inf')
    t_exit = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return 0.0, 0.0
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            t_enter = max(t_enter, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
    return t_enter, t_exit

def composite(accum, new):
    # Standard front-to-back compositing
    alpha_out = accum[3] + new[3] * (1.0 - accum[3])
    if alpha_out <= 0.0:
        return accum
    color_out = [
        accum[0] + new[0] * new[3] * (1.0 - accum[3]),
        accum[1] + new[1] * new[3] * (1.0 - accum[3]),
        accum[2] + new[2] * new[3] * (1.0 - accum[3])
    ]
    return color_out + [alpha_out]

def sample_voxel(data, pos):
    # Trilinear interpolation of voxel values
    ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
    fx, fy, fz = pos[0] - ix, pos[1] - iy, pos[2] - iz
    v000 = data[ix, iy, iz]
    v100 = data[ix+1, iy, iz]
    v010 = data[ix, iy+1, iz]
    v110 = data[ix+1, iy+1, iz]
    v001 = data[ix, iy, iz+1]
    v101 = data[ix+1, iy, iz+1]
    v011 = data[ix, iy+1, iz+1]
    v111 = data[ix+1, iy+1, iz+1]
    c00 = lerp(v000, v100, fx)
    c10 = lerp(v010, v110, fx)
    c01 = lerp(v001, v101, fx)
    c11 = lerp(v011, v111, fx)
    c0 = lerp(c00, c10, fy)
    c1 = lerp(c01, c11, fy)
    return lerp(c0, c1, fz)

def lerp(a, b, t):
    return a + t * (b - a)

def transfer_function(v):
    # Standard transfer function lookup returning color and opacity
    return [0.0, 0.0, 0.0], 0.0 # Implementation depends on specific TF [G]
```

**Parameters:**
*   `opacity_threshold`: The minimum opacity value required to consider a region non-empty [S2].
*   `bucket_size`: Size of quantized histogram buckets [S1].
*   `b`: Trade-off factor for leaf node granularity (group of $b^3$ polynomials) [S3].

**Edge Cases and Pitfalls:**
*   **Pre-classification False Positives:** In pre-classification, a voxel value might map to zero opacity, but interpolation could yield non-zero color/opacity [S1]. Using min/max alone can lead to false transparent classification (skipping visible regions) [S1]. Use quantized binary histograms to ensure conservative classification (transparent regions may be classified as opaque, but not vice versa) [S1].
*   **Precision:** Min/max values must be conservative estimates. If the estimated max is lower than the true max, empty space skipping will incorrectly skip visible regions [S3].

## Subtopics

### [Octree Traversal with Min/Max Pruning](1739-octree-traversal-with-min-max-pruning.md)
Octree Traversal with Min/Max Pruning is an acceleration technique for volume rendering that uses a hierarchical data structure storing the minimum and maximum scalar values of voxel regions to prune transparent space and determine precise ray entry points. It is specifically designed for unclassified volumes where the opacity transfer function or classification parameters change frequently, avoiding the expensive preprocessing required by pre-classified rendering methods. Unlike block-based entry point determination, it operates at a finer resolution than block granularity, significantly reducing the number of rays intersecting transparent regions.

### [Octree Empty Block Culling](2687-octree-empty-block-culling.md)
Octree Empty Block Culling is a visibility culling technique that recursively traverses an octree to determine if a node contains any non-empty data blocks, returning a status of `EMPTY` or `NONEMPTY` to enable early ray termination or skipping. It builds on [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by providing the specific recursive logic required to classify nodes based on the presence of underlying data blocks. Unlike [Octree Traversal with Min/Max Pruning](1739-octree-traversal-with-min-max-pruning.md) which uses bounding volume overlaps, this method relies on explicit block existence checks.

### [View-Dependent Working Set Generation](4965-view-dependent-working-set-generation.md)
This method constructs a view-dependent working set of non-empty octree nodes for out-of-core volume rendering, hiding I/O latency through asynchronous data loading. It differs from static culling methods by dynamically refining a sorted set of visible nodes based on screen-space projection and transfer-function opacity, ensuring only necessary data resides in GPU memory.

### [Adaptive Empty Node Aggregation into Bounding Volumes](19790-adaptive-empty-node-aggregation-into-bounding-volumes.md)
This method reduces ray intersection tests in empty space by adaptively clustering empty octree nodes into bounding volumes, allowing rays to skip blank areas faster. It sets itself apart from [Octree Traversal with Min/Max Pruning](1739-octree-traversal-with-min-max-pruning.md) and [Octree Empty Block Culling](2687-octree-empty-block-culling.md) by explicitly merging multiple empty nodes into a single larger bounding volume, rather than just culling individual nodes or using min/max bounds for pruning. It builds on [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by optimizing the storage and traversal of those empty regions.

### Adaptive Slice DVR with Octree
An adaptive slice DVR algorithm based on 3DTM that partitions the volume into transparent and non-transparent regions for efficient empty space skipping [S6]. It partitions the volume into transparent and non-transparent regions, uses axis-aligned bounding boxes to enclose the opaque regions, and uses an octree to encode these boxes for efficient empty space skipping [S6].

### Hardware Accelerated Space Carving
A fast hardware-accelerated Space Carving method using texture mapping, optimized with an octree structure and adaptive subdivision [S7, unofficial]. It uses an octree structure and adaptive subdivision methods to keep track of the set of consistent voxels throughout the carving process [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N)$ where $N$ is the number of voxels, as each voxel is visited once to compute min/max [G]. Traversal is $O(K)$ where $K$ is the number of non-empty nodes visited [G]. In sparse volumes, $K \ll N$ [S2].
*   **Memory Complexity:** $O(N)$ for the octree nodes [G]. Each node stores min/max values. The tree size is proportional to the number of nodes, which is at most $8 \times$ the number of leaf nodes in a full octree [G]. Quantized histograms add $O(N/32)$ memory per brick [S1].
*   **Measured Performance:** Octree-based ESL provides speedups of up to 10x in sparse datasets like CT scans [S2].
*   **Strengths:** Effective for sparse volumes with large empty regions. Reduces reconstruction samples significantly [S1].
*   **Limitations:** Preprocessing overhead. Min/max bounds can be conservative, leading to false positives (skipping less likely than false negatives) [S1].
*   **When to use:** Sparse volumes, medical imaging (CT scans), scientific visualization with large empty regions [S2][S4, unofficial].
*   **When not to use:** Dense volumes, volumes with high-frequency details where min/max bounds are too conservative, or when preprocessing time is prohibitive [S1][S4, unofficial].

## Background
Empty space skipping with octrees was introduced by Levoy as an optimization for volume ray casting, allowing rays to advance more quickly through coherent regions of empty voxels [S4, unofficial]. The technique exploits ray coherence between frames to further optimize leaping decisions, resulting in interactive rendering rates for moderately sized volumes [S2]. It is a fundamental acceleration technique in semi-transparent volume rendering, reducing the number of reconstruction samples by skipping empty regions using spatial data structures like octrees, BVHs, and kd-trees [S1].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S3] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
[S4] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S5] PDF GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
[S6] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S7] Accelerated volumetric reconstruction from uncalibrated camera views, http://doras.dcu.ie/157/, fetched 2026-10-26 (unofficial)
