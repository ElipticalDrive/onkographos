# Ray-Volume Intersection (Face Distance Method)

Also called: Six-face intersection check, Volume::intersect

## Overview
This method determines if a viewing ray intersects the bounding volume of a dataset and calculates the entry point for subsequent volume traversal [S1, unofficial]. It serves as the initial geometric culling step in ray casting, ensuring that rays missing the data volume are discarded before sampling occurs [S1, unofficial]. Unlike [Ray-box intersection](8356-ray-box-intersection.md), which typically uses slab-based interval intersection for axis-aligned bounding boxes, this method explicitly computes distances to the six faces of the data volume to determine a planar impact coordinate [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized to unit length) [S1, unofficial]. The volume is represented by its geometric boundaries, specifically six faces defining a rectangular prism [S1, unofficial].
*   **Output**: Boolean indicating intersection; if intersecting, the entry point (impact point) on the volume surface [S1, unofficial].

**Data Structures**
The volume is defined by its six faces [S1, unofficial]. The ray is defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].

**Steps**
1.  **Check Origin Inside**: Test if the ray origin $\mathbf{o}$ lies within the data volume [S1, unofficial].
    *   If yes, the impact point is set to $\mathbf{o}$ [S1, unofficial].
    *   If no, proceed to step 2.
2.  **Calculate Face Distances**: For each of the six faces of the data volume, calculate the distance from the ray origin to the face [S1, unofficial].
3.  **Compute Parametric Distance**: Divide each distance by the corresponding component of the ray direction vector [S1, unofficial].
4.  **Compute Planar Impact Coordinates**: Multiply each calculated parametric distance by the corresponding ray direction component and add to the ray origin to create a planar impact coordinate [S1, unofficial].
5.  **Validate Face Containment**: Check if the computed point lies on the specific face segment [S1, unofficial].
6.  **Select Nearest Intersection**: Filter valid intersections and select the smallest valid distance/coordinate as the nearest ray-volume impact point [S1, unofficial].
7.  **Miss Handling**: If no intersection points are found, the ray misses the volume entirely, and processing proceeds to the next pixel [S1, unofficial].

**Formulas**
$$ t_i = \frac{f_i - o_i}{d_i}, \quad \mathbf{p}_i = \mathbf{o} + t_i \mathbf{d} $$
where $f_i$ is the boundary coordinate of face $i$, $o_i$ is the corresponding ray origin component, $d_i$ is the corresponding ray direction component, $t_i$ is the parametric distance, and $\mathbf{p}_i$ is the impact coordinate [S1, unofficial].

**Pseudocode**
```python
def ray_volume_intersect_face_distance(ray_origin, ray_direction, bounds):
    """
    ray_origin: tuple (ox, oy, oz)
    ray_direction: tuple (dx, dy, dz)
    bounds: tuple ((xmin, xmax), (ymin, ymax), (zmin, zmax))
    Returns: (hit: bool, t_min: float, impact_point: tuple)
    """
    ox, oy, oz = ray_origin
    dx, dy, dz = ray_direction
    xmin, xmax = bounds[0]
    ymin, ymax = bounds[1]
    zmin, zmax = bounds[2]

    # Step 1: Check if origin is inside volume
    if xmin <= ox <= xmax and ymin <= oy <= ymax and zmin <= oz <= zmax:
        return True, 0.0, ray_origin

    t_min = float('inf')
    hit = False
    best_point = None

    # Step 2-5: Iterate over six faces
    # Each entry: (axis_index, face_limit, direction_component, origin_component, ranges_to_check)
    faces = [
        (0, xmin, dx, ox, [(ymin, ymax), (zmin, zmax)]),
        (0, xmax, dx, ox, [(ymin, ymax), (zmin, zmax)]),
        (1, ymin, dy, oy, [(xmin, xmax), (zmin, zmax)]),
        (1, ymax, dy, oy, [(xmin, xmax), (zmin, zmax)]),
        (2, zmin, dz, oz, [(xmin, xmax), (ymin, ymax)]),
        (2, zmax, dz, oz, [(xmin, xmax), (ymin, ymax)]),
    ]

    for axis, limit, dir_comp, origin_comp, check_ranges in faces:
        # Handle division by zero for rays parallel to face (per parent principles) [G]
        if dir_comp == 0.0:
            continue

        # Step 3: Divide distance to face by corresponding ray component
        t = (limit - origin_comp) / dir_comp

        # Step 4: Compute planar impact coordinate
        px, py, pz = ox + t * dx, oy + t * dy, oz + t * dz

        # Step 5: Check if point lies on the face segment
        valid = True
        if axis == 0:
            if not (ymin <= py <= ymax and zmin <= pz <= zmax): valid = False
        elif axis == 1:
            if not (xmin <= px <= xmax and zmin <= pz <= zmax): valid = False
        else:
            if not (xmin <= px <= xmax and ymin <= py <= ymax): valid = False

        # Step 6: Select nearest intersection
        if valid and t > 0.0 and t < t_min:
            t_min = t
            hit = True
            best_point = (px, py, pz)

    # Step 7: Miss handling
    if not hit:
        return False, float('inf'), None
    return True, t_min, best_point
```

**Parameters**
*   Ray direction normalization: Unit length [S1, unofficial].
*   Volume definition: Six faces [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Ray Parallel to Face**: If the ray direction component corresponding to a face normal is zero, division by zero occurs [G]. Such rays do not intersect that specific infinite plane unless contained within it, which is handled by the origin-inside check [G].
*   **Miss Handling**: If no valid $t_i$ is found, the ray misses the volume entirely [S1, unofficial]. The algorithm must return a miss status to avoid invalid traversal [S1, unofficial].
*   **Precision**: Floating-point precision issues may cause rays to miss thin volumes or intersect incorrectly near boundaries [G].

## Subtopics

### [Homogeneous Volume Intersection](3260-homogeneous-volume-intersection.md)
Assumes uniform density, allowing direct analytical sampling without majorant-based rejection sampling[G].

### [Near/Far Distance Precomputation Pass](3576-near-far-distance-precomputation-pass.md)
Uses rasterization to compute entry/exit depths, differing from this analytical face-distance approach [G].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per ray, as it involves a fixed number of face checks (six for a hexahedron) [S1, unofficial].
*   **Memory Complexity**: $O(1)$ auxiliary memory for storing face parameters [G].
*   **Strengths**: Simple, fast culling for rectangular volumes; avoids rasterization overhead [S1, unofficial].
*   **Limitations**: Requires explicit face definitions; less efficient for complex non-convex geometries compared to hierarchical methods [G].
*   **When to Use**: Initial culling for axis-aligned or simple convex volumes in ray casting [S1, unofficial].

## Background
Described in early volumetric rendering literature for displaying 3D aerodynamic flow field data [S1, unofficial]. Implemented in CUDA-based volume rendering pipelines [S2, unofficial].

## Sources
[S1] DTIC ADA202661: Volumetric Rendering Techniques for the Display of Three-Dimensional Aerodynamic Flow Field Data, https://archive.org/details/DTIC_ADA202661, fetched 2026-10-26 (unofficial)
[S2] ojaisnielsen/dtu-2010-cuda-volume-rendering, https://github.com/ojaisnielsen/dtu-2010-cuda-volume-rendering, fetched 2026-10-27 (unofficial)
