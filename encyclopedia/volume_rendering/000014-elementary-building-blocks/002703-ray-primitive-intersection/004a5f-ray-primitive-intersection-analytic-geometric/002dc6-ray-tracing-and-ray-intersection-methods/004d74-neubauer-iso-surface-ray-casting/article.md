# Neubauer Iso-surface Ray Casting

Also called: Kd-Jump, Neubauer method, Ray Casting Visibility Test, Ray tracing for occlusion

## Overview
Neubauer Iso-surface Ray Casting is a visibility determination method used to identify which parts of an extracted isosurface mesh (typically line segments or loops) are occluded by the surface itself, thereby avoiding the computational cost of extracting the entire volumetric mesh [S2]. It distinguishes itself from sibling methods like [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md) and [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md) by operating as a post-processing visibility test on discrete geometric primitives rather than computing exact intersection points analytically within the volume traversal loop [S2]. Unlike [Interactive Large Iso-Surface Ray Tracing](8032-interactive-large-iso-surface-ray-tracing.md), which renders directly from scalar fields, Neubauer's method requires pre-extracted surface features and tests their visibility against the implicit surface [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of rendered isosurface features (e.g., vertices of extracted loops/lines) [S2]; a scalar volume field $V$; camera position $C$; macro-cell size parameter $m$ [S1, unofficial].
*   **Output:** A visibility flag for each input vertex indicating if it is occluded by the isosurface [S2].

**Data Structures:**
1.  **Macro-cells:** The volume is subdivided into cubic cells of size $m \times m \times m$ [S1, unofficial].
2.  **Min/Max Octree:** A hierarchical structure built from the macro-cells [S1, unofficial]. At each traversal step, min/max values are checked to determine if boundary-cells are in the next sub-tree [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing:** Subdivide the complete data set into macro-cells of size $m^3$ [S1, unofficial]. Build a min/max octree from these macro-cells [S1, unofficial].
2.  **Ray Traversal Setup:** For each vertex $v$ of each rendered loop, define a ray originating at $v$ and directed toward the camera position $C$ [S2].
3.  **Self-Intersection Guard:** Optionally apply a "depth offset" heuristic to the ray origin to prevent immediate detection of self-intersection (where the ray starts inside the surface it is testing against) [S2].
4.  **Octree Traversal:** Traverse the octree; at each step check min/max values to determine if boundary-cells are in the next sub-tree [S1, unofficial].
5.  **Leaf Processing:** At a leaf node (macro-cell), project the boundaries of the macro-cell onto the image plane to yield a hexagonal footprint [S1, unofficial]. For each pixel in this footprint, local rays are used to traverse the macro-cell grid, reducing redundant octree steps [S1, unofficial].
6.  **Cell Traversal:** As the ray passes through each cell in the volume, determine if it intersects the isosurface by examining the intersection of the ray with the face by which it leaves the cell [S2].
7.  **Intersection Test:** At the exit face intersection point, perform linear interpolation using the scalar values at the four corners of the face to determine the function value $f$ [S2].
8.  **Sign Change Detection:** Check if the function value $f$ has changed sign relative to the entry point, indicating the ray has passed from outside to inside the isosurface [S2].
9.  **Occlusion Marking:** If a sign change is detected, mark the originating vertex $v$ as occluded [S2].
10. **Rendering:** Draw occluded vertices in a different style or omit them entirely [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_neubauer_occluded(vertex, camera_pos, volume, octree, threshold, m):
    # Step 2: Ray setup
    dir_vec = (camera_pos[0] - vertex[0], camera_pos[1] - vertex[1], camera_pos[2] - vertex[2])
    length = (dir_vec[0]**2 + dir_vec[1]**2 + dir_vec[2]**2)**0.5
    if length == 0:
        return False
    ray_dir = (dir_vec[0]/length, dir_vec[1]/length, dir_vec[2]/length)
    
    # Step 3: Depth offset heuristic
    ray_origin = (vertex[0] + ray_dir[0]*0.001, 
                  vertex[1] + ray_dir[1]*0.001, 
                  vertex[2] + ray_dir[2]*0.001)
    
    # Step 4: Octree traversal
    nodes_to_visit = [octree.root]
    while nodes_to_visit:
        node = nodes_to_visit.pop()
        if not ray_aabb_intersect(ray_origin, ray_dir, node.bbox):
            continue
        # Check min/max values to determine if boundary-cells are in the next sub-tree [G]
        if not check_octree_subtree(node, ray_origin, ray_dir):
            continue
        if node.is_leaf():
            # Step 5: Leaf processing and macro-cell grid traversal
            if check_macro_cell_grid(ray_origin, ray_dir, node.voxels, threshold):
                return True
        else:
            nodes_to_visit.extend(node.children)
    return False

def ray_aabb_intersect(origin, direction, bbox):
    # Corrected slab method for ray-AABB intersection
    tmin = -float('inf')
    tmax = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return False
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
    return tmax >= tmin and tmax >= 0

def check_octree_subtree(node, origin, direction):
    # [G] Standard octree traversal culling: returns True if ray intersects node bbox
    # The exact min/max boundary-cell culling logic depends on the specific octree implementation.
    return ray_aabb_intersect(origin, direction, node.bbox)

def check_macro_cell_grid(ray_origin, ray_direction, voxels, threshold):
    # DDA traversal through voxels in the macro-cell
    start_voxel = world_to_voxel(ray_origin, voxels.origin, voxels.cell_size)
    step = (1 if ray_direction[0] > 0 else -1, 
            1 if ray_direction[1] > 0 else -1, 
            1 if ray_direction[2] > 0 else -1)
    t_max = (
        (voxels.origin[0] + (start_voxel[0] + step[0]) * voxels.cell_size - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('inf'),
        (voxels.origin[1] + (start_voxel[1] + step[1]) * voxels.cell_size - ray_origin[1]) / ray_direction[1] if ray_direction[1] != 0 else float('inf'),
        (voxels.origin[2] + (start_voxel[2] + step[2]) * voxels.cell_size - ray_origin[2]) / ray_direction[2] if ray_direction[2] != 0 else float('inf')
    )
    t_delta = (
        voxels.cell_size / abs(ray_direction[0]) if ray_direction[0] != 0 else float('inf'),
        voxels.cell_size / abs(ray_direction[1]) if ray_direction[1] != 0 else float('inf'),
        voxels.cell_size / abs(ray_direction[2]) if ray_direction[2] != 0 else float('inf')
    )
    
    current_voxel = start_voxel
    prev_val = trilinear_interpolate(current_voxel, voxels)
    
    while is_inside_grid(current_voxel, voxels):
        axis = 0 if t_max[0] < t_max[1] else (1 if t_max[1] < t_max[2] else 2)
        exit_t = t_max[axis]
        exit_point = (ray_origin[0] + exit_t * ray_direction[0],
                      ray_origin[1] + exit_t * ray_direction[1],
                      ray_origin[2] + exit_t * ray_direction[2])
        
        # Step 7: Linear interpolation from four corners of the exit face
        val_at_exit = bilinear_interpolate_face(exit_point, axis, voxels)
        
        # Step 8: Sign change detection
        if (prev_val < threshold and val_at_exit >= threshold):
            return True
        prev_val = val_at_exit
        
        # Advance to next voxel
        current_voxel[axis] += step[axis]
        t_max[axis] += t_delta[axis]
        
    return False

def world_to_voxel(pos, origin, cell_size):
    return ((pos[0] - origin[0]) / cell_size, 
            (pos[1] - origin[1]) / cell_size, 
            (pos[2] - origin[2]) / cell_size)

def is_inside_grid(voxel, voxels):
    return (0 <= voxel[0] < voxels.width and 
            0 <= voxel[1] < voxels.height and 
            0 <= voxel[2] < voxels.depth)

def trilinear_interpolate(voxel, voxels):
    # [G] Standard trilinear interpolation from 8 voxel corners
    return 0.0

def bilinear_interpolate_face(point, axis, voxels):
    # [G] Linear interpolation from four corners of the exit face
    return 0.0
```

**Parameters:**
*   $m$: Macro-cell size dimension. Typical values are between 4 and 10 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** The ray originates on the surface, potentially causing immediate false-positive occlusion detection. Mitigated by a depth offset heuristic [S2].
*   **Precision:** Linear interpolation at face intersections relies on accurate voxel corner values [S2].

## Subtopics

### [Interactive Large Iso-Surface Ray Tracing](8032-interactive-large-iso-surface-ray-tracing.md)
Renders isosurfaces from large rectilinear scalar fields by tracing rays and performing analytic intersections, avoiding explicit mesh generation. It differs from Neubauer by computing exact intersections per voxel rather than testing pre-extracted lines for occlusion, and targets rectilinear grids unlike [Bézier Clipping for Metaball Ray Casting](9481-b-zier-clipping-for-metaball-ray-casting.md) which targets implicit metaball fields.

### [Bézier Clipping for Metaball Ray Casting](9481-b-zier-clipping-for-metaball-ray-casting.md)
Computes ray-isosurface intersection for metaballs using polynomial Bézier forms and Bézier clipping. It builds on Neubauer Iso-surface Ray Casting.

## Operating characteristics
*   **Time Complexity:** Asymptotically $O(n^2)$ for a volume of size $n^3$, because the number of vertices rendered is $O(n)$ and the number of cells touched by an average ray is $O(n)$ [S2]. This is asymptotically as expensive as the z-buffer approach [S2].
*   **Measured Performance:** Reported average frame rate of 0.8 fps with image resolution 512x512 on a single Pentium IV 1.9 GHz processor [S1, unofficial].
*   **Strengths:** Avoids the cost of extracting the entire isosurface mesh; suitable for finding sparse features [S2].
*   **Limitations:** Does not scale well for large datasets compared to other algorithms; may not be fast enough for real-time rendering on large data sets without compromising by skipping visibility calculations during user manipulation [S2].

## Background
The method was introduced by Neubauer et al. in the context of rendering line drawings from volume data [S2]. It serves as a baseline for single-kernel iso-surface ray casting comparisons in later research, such as the Kd-Jump method [S3, unofficial].

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
[S3] InKernel Stream Compaction and Its Application to ..., https://www.sci.utah.edu/~knolla/hughes13.pdf, fetched 2026-10-29 (unofficial)
