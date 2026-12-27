# Ray-marching reference (min-max octree accelerated)

Also called: Min-Max Octree Ray Casting, Min-Max Octree Ray-Marching, Min-Max Octree Ray-Marching Reference, Knoll et al. octree ray tracing, Interactive Isosurface Ray Tracing (Knoll et al.)

## Overview
This method is an accelerated direct isosurface visualization technique that uses a min-max octree to facilitate empty space skipping during ray marching [S1, S2][S3, unofficial]. It serves as a performance baseline for general volumes, offering negligible memory overhead for the input volume and low auxiliary data requirements (1–4 MB for octree depth $\ge$ 7) [S3, unofficial]. Unlike Sphere Tracing, which requires signed distance functions, or Segment Tracing, which is limited to hierarchical skeletal implicit surfaces, this approach is applicable to a wide range of scalar volumes [S2][S3, unofficial]. It guarantees continuous isosurfaces that locally interpolate the input data, unlike mesh extraction techniques that may produce topologically different piecewise linear meshes [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset (voxels or cells), an isovalue $I$, a camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$, and the cell edge length [S1][S3, unofficial].
*   **Output:** The intersection point $\mathbf{p}$ on the isosurface and the surface normal $\mathbf{n}$ at that point [S1][S3, unofficial].

**Data Structures:**
1.  **Min-Max Octree:** A hierarchical structure where each node stores the bounding box (AABB) of its spatial extent and the scalar range $[min, max]$ of the data contained within that node [G].
    *   The octree is constructed from a MIP texture derived from the min-max texture used for block occupancy determination [S1][S3, unofficial].
    *   The base level of the octree has equal size along all three cardinal axes [S1][S3, unofficial].
    *   Volume dimensions are padded to the nearest power of two for straightforward implementation [S1].
    *   The octree is built directly around voxels (as opposed to cells) [S5, unofficial].
2.  **Scalar Data:** Embedded within the octree structure or accessed via optimized hash schemes for point location and neighbor-finding [S4, unofficial].

**Numbered Steps:**
1.  **Octree Construction:** Construct the min-max octree from a MIP texture derived from the min-max texture used to determine block occupancy [S1][S3, unofficial]. Ensure the base level has equal dimensions and volume dimensions are padded to a power of two [S1].
2.  **Ray Traversal (Empty Space Skipping):** Traverse the octree from the root to the leaves along the ray path [S3, unofficial]. For each node, check if the ray intersects the node's spatial extent and if the isovalue $I$ lies within the node's scalar range $[min, max]$ [G]. If $I \notin [min, max]$, the node is empty with respect to the isosurface; skip the entire subtree [S1, S2][S3, unofficial]. Some implementations use a rasterization-based approach to compute entry/exit points by rendering cubes corresponding to one level of the min/max octree [S6]. This involves rendering cubes with `glCullFace(GL FRONT)` and `glDepthFunc(GL LESS)` to compute exit positions [S6], and with `glCullFace(GL BACK)` and `glDepthFunc(GL GREATER)` to compute entry positions [S6]. A fragment shader discards fragments if the cube is empty or does not contain the isosurface level [S6]. For pure ray-marching traversal, a traversal similar to Gargantini and Atkinson is employed [S5, unofficial].
3.  **Ray Marching:** Once a leaf node containing the isosurface is identified, march the ray through the volume [S3, unofficial]. Use a step size $s = 0.5 \times \text{cell edge length}$ [S1][S3, unofficial]. Sample the scalar value $V$ at the current ray position [S1][S3, unofficial]. If $V$ crosses the isovalue $I$ (i.e., $(V_{prev} - I)(V - I) < 0$), an intersection is found [G].
4.  **Isosurface Refinement:** Refine the intersection position using exactly three iterations of a binary search algorithm [S1][S3, unofficial]. Let $t_{min}$ and $t_{max}$ be the ray parameters bounding the crossing [G]. For $k = 1$ to 3: $t_{mid} = (t_{min} + t_{max}) / 2$, $V_{mid} = \text{Sample}(ray(t_{mid}))$ [S1][S3, unofficial]. If $(V_{mid} - I)$ has the same sign as $(V_{max} - I)$, set $t_{max} = t_{mid}$ and $V_{max} = V_{mid}$ [G]. Else, set $t_{min} = t_{mid}$ [G]. The final intersection point is $\mathbf{p} = \mathbf{o} + t_{mid} \mathbf{d}$ [G].
5.  **Normal Computation and Shading:** Compute surface normals on the fly using the central difference method upon finding the isosurface intersection [S1][S3, unofficial]. Apply Gooch shading using the computed normals [S1][S3, unofficial].

**Formulas:**
*   Step size: $s = 0.5 \times \text{cell edge length}$ [S1][S3, unofficial].
*   Crossing condition: $(V_{prev} - I)(V - I) < 0$ [G].
*   Binary search midpoint: $t_{mid} = (t_{min} + t_{max}) / 2$ [G].
*   Intersection point: $\mathbf{p} = \mathbf{o} + t_{mid} \mathbf{d}$ [G].
*   Normal (central difference): $\mathbf{n} = \nabla V(\mathbf{p})$ computed via finite differences [S1][S3, unofficial].

**Parameters:**
*   Binary search iterations for isosurface refinement: 3 [S1][S3, unofficial].
*   Ray step size: $0.5 \times \text{cell edge length}$ [S1][S3, unofficial].
*   Optimal number of min/max cells: $32^3$ resulted in the best performance in experiments [S6].

**Edge Cases and Pitfalls:**
*   **Cell Size Trade-off:** A large number of small cells induces a tight bound of the isosurface but comes with a large overhead due to the primitives; a small number of large cells reduces the overhead but bounds the isosurface loosely [S6].
*   **Precision:** Floating-point precision during ray marching and binary search refinement can affect intersection accuracy; using double precision for ray parameters is recommended for high-resolution volumes [G].
*   **Degenerate Input:** Rays parallel to grid axes or starting exactly on cell boundaries require careful handling of the AABB intersection logic to avoid division-by-zero or missed intersections [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_min_max_octree(ray_origin, ray_direction, isovalue, octree, volume_data, cell_edge_length):
    """
    Ray march through a min-max octree to find an isosurface intersection.
    
    Args:
        ray_origin: (x, y, z) tuple, ray origin in world space.
        ray_direction: (x, y, z) tuple, normalized ray direction.
        isovalue: float, the target scalar value for the isosurface.
        octree: Object representing the min-max octree with methods:
            - get_node_bounds(node_id): Returns (min_x, min_y, min_z, max_x, max_y, max_z)
            - get_node_scalar_range(node_id): Returns (min_val, max_val)
            - is_leaf(node_id): Returns True if node_id is a leaf.
            - get_children(node_id): Returns list of child node IDs.
            - get_root(): Returns the root node ID.
        volume_data: Object representing the volume with method:
            - sample(x, y, z): Returns scalar value at (x, y, z).
        cell_edge_length: float, length of one voxel edge.
            
    Returns:
        (intersection_point, normal) or None if no intersection found.
    """
    
    # 1. Traverse Octree to find relevant leaf node
    current_node = octree.get_root()
    stack = [current_node]
    
    while stack:
        node_id = stack.pop()
        
        # Check spatial extent intersection with ray
        bounds = octree.get_node_bounds(node_id)
        entry_t, exit_t = ray_aabb_intersection(ray_origin, ray_direction, bounds)
        if entry_t is None:
            continue
            
        # Check scalar range for empty space skipping
        min_val, max_val = octree.get_node_scalar_range(node_id)
        if not (min_val <= isovalue <= max_val):
            continue
            
        if octree.is_leaf(node_id):
            current_node = node_id
            break
        else:
            children = octree.get_children(node_id)
            stack.extend(children)
            
    else:
        return None

    # 2. Ray Marching within the leaf node
    step_size = 0.5 * cell_edge_length
    
    t = entry_t
    prev_val = volume_data.sample(ray_origin[0] + t * ray_direction[0],
                                  ray_origin[1] + t * ray_direction[1],
                                  ray_origin[2] + t * ray_direction[2])
    
    intersection_found = False
    t_cross = None
    
    while t < exit_t:
        curr_val = volume_data.sample(ray_origin[0] + t * ray_direction[0],
                                      ray_origin[1] + t * ray_direction[1],
                                      ray_origin[2] + t * ray_direction[2])
        
        # Check for crossing
        if (prev_val - isovalue) * (curr_val - isovalue) < 0:
            t_cross = t - step_size
            intersection_found = True
            break
            
        prev_val = curr_val
        t += step_size
        
    if not intersection_found:
        return None
        
    # 3. Binary Search Refinement (3 iterations)
    t_min = t_cross
    t_max = t_cross + step_size
    val_max = volume_data.sample(ray_origin[0] + t_max * ray_direction[0],
                                 ray_origin[1] + t_max * ray_direction[1],
                                 ray_origin[2] + t_max * ray_direction[2])
    
    for _ in range(3):
        t_mid = (t_min + t_max) / 2.0
        val_mid = volume_data.sample(ray_origin[0] + t_mid * ray_direction[0],
                                     ray_origin[1] + t_mid * ray_direction[1],
                                     ray_origin[2] + t_mid * ray_direction[2])
        
        # If (V_mid - I) has same sign as (V_max - I), narrow upper bound
        if (val_mid - isovalue) * (val_max - isovalue) > 0:
            t_max = t_mid
            val_max = val_mid
        else:
            t_min = t_mid
            
    t_final = (t_min + t_max) / 2.0
    intersection_point = (
        ray_origin[0] + t_final * ray_direction[0],
        ray_origin[1] + t_final * ray_direction[1],
        ray_origin[2] + t_final * ray_direction[2]
    )
    
    # 4. Compute Normal
    normal = compute_central_difference_normal(volume_data, intersection_point)
    
    return (intersection_point, normal)

def ray_aabb_intersection(origin, direction, bounds):
    """
    Returns (entry_t, exit_t) or (None, None) if no intersection.
    bounds: (min_x, min_y, min_z, max_x, max_y, max_z)
    Handles zero direction components safely.
    """
    t_min = 0.0
    t_max = float('inf')
    
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bounds[i] or origin[i] > bounds[i+3]:
                return None, None
        else:
            t1 = (bounds[i] - origin[i]) / direction[i]
            t2 = (bounds[i+3] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None, None
                
    return t_min, t_max

def compute_central_difference_normal(volume_data, point):
    """
    Computes normal using central differences.
    """
    eps = 1e-6
    dx = volume_data.sample(point[0] + eps, point[1], point[2]) - volume_data.sample(point[0] - eps, point[1], point[2])
    dy = volume_data.sample(point[0], point[1] + eps, point[2]) - volume_data.sample(point[0], point[1] - eps, point[2])
    dz = volume_data.sample(point[0], point[1], point[2] + eps) - volume_data.sample(point[0], point[1], point[2] - eps)
    
    normal = (-dx, -dy, -dz)
    length = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
    if length > 0:
        normal = (normal[0]/length, normal[1]/length, normal[2]/length)
    return normal
```

## Subtopics

### [Object-Order Iso-Surface Rendering with Macro-Cells](1757-object-order-iso-surface-rendering-with-macro-cells.md)
An iso-surface rendering algorithm based on object-order ray casting that subdivides data into macro-cells to build a min/max octree, reducing traversal steps by rasterizing hexagonal footprints. It builds on [Ray-marching reference (min-max octree accelerated)](1554-ray-marching-reference-min-max-octree-accelerated.md) by replacing per-pixel octree traversal with macro-cell rasterization to reuse traversal paths for multiple pixels.

### [Interactive Large Iso-Surface Ray Tracing (DeMarle et al.)](12725-interactive-large-iso-surface-ray-tracing-demarle-et-al.md)
An out-of-core iso-surface ray tracing engine designed to render volume datasets exceeding single-machine main memory limits by leveraging a PC cluster. It employs a hierarchical grid acceleration structure with a three-level bricking approach to minimize memory overhead, enabling interactive frame rates for large-scale data. It differs from its parent [Ray-marching reference (min-max octree accelerated)](1554-ray-marching-reference-min-max-octree-accelerated.md) by using a rectilinear hierarchical grid instead of an octree, and from [Object-Order Iso-Surface Rendering with Macro-Cells](1757-object-order-iso-surface-rendering-with-macro-cells.md) by relying on image-order ray traversal and distributed out-of-core data loading rather than object-order macro-cell processing.

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** The auxiliary octree data memory requirement is 1 to 4 megabytes for octrees with a depth of 7 or more [S3, unofficial]. The memory overhead for the input volume itself is considered negligible [S3, unofficial]. Octree volumes allow lossless compression into 10-30% of their original size [S5, unofficial].
*   **Time:** Performance depends on the sparsity of the isosurface and the resolution. For sparse datasets like Chameleon, it remains efficient at low-to-medium resolutions but is outperformed by raster occlusion culling at high resolutions (e.g., 3840×2160) [S1].

**Measured Performance:**
*   On an Intel Core Duo 2.16 GHz laptop with 2 GB RAM, frame rates were 2.4, 1.3, and 3.3 fps for three test scenes (LLNL Richtmyer-Meshkov, Utah CSAFE heptane, and a closer view) [S4, unofficial].
*   On a 16-node NUMA 2.4 GHz Opteron workstation, frame rates were 17.9, 9.8, and 22.0 fps for the same three test scenes [S4, unofficial].
*   Performance gain up to ≈ 4.95-fold using fine-grained min/max cells for efficient empty space skipping [S6].
*   In experiments, a number of min/max cells of $32^3$ resulted in the best performance [S6].

**Strengths and Limitations:**
*   **Strengths:** Applicable to a wide range of volumes and maintains low auxiliary memory overhead (1–4 MB for depth ≥ 7) [S2][S3, unofficial]. Guarantees continuous isosurfaces that locally interpolate the input data [S4, unofficial]. Allows rendering of extremely large and time-variant data on multicore architectures [S4, S5, unofficial].
*   **Limitations:** Performance is underwhelming compared to GPU volume renderers [S5, unofficial]. A large number of small cells induces a tight bound of the isosurface but comes with a large overhead due to the primitives; a small number of large cells reduces the overhead but bounds the isosurface loosely [S6].

**When to Use:**
*   Use for general accelerated direct isosurface rendering where memory overhead must be low and the volume is not strictly skeletal [S2][S3, unofficial].
*   Use when rendering extremely large and time-variant data that would be difficult to accommodate with GPU paging [S5, unofficial].

**When Not to Use:**
*   Do not use if high-resolution rendering performance is critical and raster occlusion culling is available [S1].
*   Do not use if the volume is a hierarchical skeletal implicit surface, as Segment Tracing may be more appropriate (though octrees still outperform it at depth $\ge$ 7) [S3, unofficial].

## Background
**Origin:**
The method is based on the work of Knoll et al. [KWPH06], who combined the min/max acceleration functions of Wilhelms and Van Gelder [WV92] with a compressed format similar to the "cells octree" of Velasco and Torres [VT01] [S5, unofficial].

**History and Development:**
The technique was developed to enable interactive ray tracing of large compressed structured volumes on common multicore architectures [S4, unofficial]. It addresses the limitations of mesh extraction techniques (e.g., marching cubes) by guaranteeing continuous isosurfaces [S4, unofficial]. It has been used as a baseline reference for direct isosurface visualization performance in evaluations [S3, unofficial].

**Usage:**
It is used in scenarios requiring lossless compression of volume data and dynamic rendering of isosurfaces [S4, unofficial]. It is particularly useful for time-variant data [S5, unofficial].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://doi.org/10.1111/cgf.14670, fetched 2026-10-27
[S2] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S3] Efficient Direct Isosurface Rasterization of Scalar Volumes - EG, https://diglib.eg.org/items/8a65e0f0-c048-4fce-9d0b-5acf07452485, fetched 2026-10-30 (unofficial)
[S4] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S5] PDF A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
[S6] PDF GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
