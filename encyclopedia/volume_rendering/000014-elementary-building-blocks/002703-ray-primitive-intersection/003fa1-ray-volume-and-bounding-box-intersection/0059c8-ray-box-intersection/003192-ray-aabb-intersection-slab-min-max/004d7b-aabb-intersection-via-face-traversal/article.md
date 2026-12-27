# AABB Intersection via Face Traversal

Also called: Ray-AABB Intersection (Face-by-Face), Ray::intersectAABB, Ray::intersectAABBFaces, aabbIntersectBack, aabbIntersectFront

## Overview
A method to find the entry (front) and exit (back) points of a ray intersecting an Axis-Aligned Bounding Box (AABB) by testing the ray against each of the six faces of the AABB [S1, S2, unofficial]. It computes the closest intersection by testing all six faces individually, returning the minimum distance and surface normal [S2, unofficial]. Unlike the standard slab method [Ray-AABB Intersection (Slab/Min-Max)](6548-ray-aabb-intersection-slab-min-max.md), which solves for intersections with the infinite planes defined by the box faces and then checks containment, this method explicitly decomposes each quad face into triangles and performs ray-triangle intersection tests [S1, unofficial]. It is explicitly noted as less efficient than the standard slab method but is used in contexts where ray-to-axis-aligned rectangle intersection is required [S1, unofficial].

## How it works
**Inputs:**
- Ray: origin $\mathbf{o}$ and direction $\mathbf{d}$ (must be normalized) [S2, unofficial].
- AABB: defined by its minimum corner $\mathbf{min}$ and maximum corner $\mathbf{max}$ [G].

**Outputs:**
- Entry distance $t_{min}$ and exit distance $t_{max}$ [S1, unofficial].
- Hit status (boolean) [S1, unofficial].
- Surface normal at the hit point [S2, unofficial].

**Data Structures:**
1.  **AABBFaces:**
    -   `faces`: `std::array<std::pair<rayvec3, rayvec2>, 6>` [S2, unofficial].
    -   Each pair stores:
        -   `faceMin`: `rayvec3`, the minimum corner of the face in the two axes parallel to the face plane.
        -   `faceOpposite`: `rayvec2`, the coordinates of the opposite corner in the two axes parallel to the face plane.
2.  **Face (Alternative Representation):**
    -   `v0, v1, v2, v3`: `glm::vec3`, the 4 vertices of the quad face [S1, unofficial].
    -   The face is treated as two triangles: $(v_0, v_1, v_2)$ and $(v_2, v_1, v_3)$ [S1, unofficial].

**Steps:**

1.  **Normalize Direction:**
    -   Ensure $\mathbf{d}$ is a unit vector. If not, divide by its Euclidean length [G].
2.  **Check Inside:**
    -   If $\mathbf{o}$ lies within the AABB bounds, set $t_{min} = 0$, `hit_front = true`, and compute $t_{max}$ by testing all 6 faces for positive $t$ values, returning the maximum [G].
3.  **Initialize Bounds:**
    -   For front (entry) intersection: Initialize $t_{min} = \infty$ (e.g., `FLT_MAX`) and `hit_front = false` [S1, unofficial].
    -   For back (exit) intersection: Initialize $t_{max} = -\infty$ (e.g., `FLT_MIN`) and `hit_back = false` [S1, unofficial].
4.  **Iterate Faces:**
    -   Loop through all 6 faces [S1, unofficial].
    -   For each face, test for ray-face intersection [S1, unofficial].
5.  **Ray-Face Intersection (Triangle Decomposition):**
    -   If using the vertex-based `Face` struct:
        -   Call `glm::intersectRayTriangle` for the two triangles comprising the quad: $(v_0, v_1, v_2)$ and $(v_2, v_1, v_3)$ [S1, unofficial].
        -   If an intersection exists at parameter $t_m$, update $t_{min}$ to $\min(t_m, t_{min})$ and set `hit_front = true` [S1, unofficial].
    -   If using the `AABBFaces` struct:
        -   Compute `rayCoef` for the axis perpendicular to the face:
            $$ \text{rayCoef} = \frac{\text{faceMin.axis} - \text{origin.axis}}{\text{dir.axis}} $$
            [S2, unofficial]
        -   If `rayCoef` < 0, the intersection is behind the ray origin; skip [S2, unofficial].
        -   Compute the intersection point:
            -   The coordinate along the perpendicular axis is `faceMin.axis`.
            -   The other two coordinates are $\text{origin} + \text{rayCoef} \times \text{dir}$ [S2, unofficial].
        -   Check if the point lies within the face bounds using $\ge$ and $\le$ comparisons against `faceMin` and `faceOppositeCorner` [S2, unofficial].
        -   If the point is within bounds, update $t_{min}$ or $t_{max}$ accordingly [S1, unofficial].
6.  **Parallel Ray Handling:**
    -   Check for parallelism: `fabs(dot(dir, axis)) < 1.0E-8` [S2, unofficial].
    -   If parallel, skip the face to avoid division by zero [S2, unofficial].
7.  **Finalize:**
    -   If `hit_front` is true, set $t = t_{min}$ and return true [S1, unofficial].
    -   If `hit_front` is false, return false [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersect_ray_aabb_faces(ray_origin, ray_dir, aabb_min, aabb_max, max_dist=None):
    """
    Intersect a ray with an AABB by testing all 6 faces.
    Returns (hit, t_min, t_max, normal) or (False, None, None, None).
    """
    # Normalize direction if not already [G]
    length = (ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)**0.5
    if length == 0:
        return (False, None, None, None)
    dir = [ray_dir[i] / length for i in range(3)]

    # Check if origin is inside the AABB [G]
    inside = (aabb_min[0] <= ray_origin[0] <= aabb_max[0] and
              aabb_min[1] <= ray_origin[1] <= aabb_max[1] and
              aabb_min[2] <= ray_origin[2] <= aabb_max[2])

    t_min = float('inf')
    t_max = float('-inf')
    hit_front = False
    hit_back = False
    normal_front = None
    normal_back = None

    # Define the 6 faces. Each face is defined by the axis it is perpendicular to,
    # the coordinate of the face plane, the outward normal, and the bounds for the other two axes.
    faces = [
        {'axis': 0, 'coord': aabb_min[0], 'normal': (-1, 0, 0), 'bounds': (aabb_min[1], aabb_max[1], aabb_min[2], aabb_max[2])},
        {'axis': 0, 'coord': aabb_max[0], 'normal': (1, 0, 0), 'bounds': (aabb_min[1], aabb_max[1], aabb_min[2], aabb_max[2])},
        {'axis': 1, 'coord': aabb_min[1], 'normal': (0, -1, 0), 'bounds': (aabb_min[0], aabb_max[0], aabb_min[2], aabb_max[2])},
        {'axis': 1, 'coord': aabb_max[1], 'normal': (0, 1, 0), 'bounds': (aabb_min[0], aabb_max[0], aabb_min[2], aabb_max[2])},
        {'axis': 2, 'coord': aabb_min[2], 'normal': (0, 0, -1), 'bounds': (aabb_min[0], aabb_max[0], aabb_min[1], aabb_max[1])},
        {'axis': 2, 'coord': aabb_max[2], 'normal': (0, 0, 1), 'bounds': (aabb_min[0], aabb_max[0], aabb_min[1], aabb_max[1])},
    ]

    for face in faces:
        axis = face['axis']
        coord = face['coord']
        normal = face['normal']
        bounds = face['bounds'] # (min_u, max_u, min_v, max_v)
        
        dir_axis = dir[axis]
        
        # Check for parallelism to avoid division by zero [S2, unofficial]
        if abs(dir_axis) < 1.0e-8:
            continue
            
        # Compute intersection parameter t [S2, unofficial]
        t = (coord - ray_origin[axis]) / dir_axis
        
        # Ignore intersections behind the ray [S2, unofficial]
        if t < 0:
            continue
            
        # Early exit if t exceeds max_dist [G]
        if max_dist is not None and t > max_dist:
            continue
            
        # Compute intersection point
        point = [ray_origin[i] + t * dir[i] for i in range(3)]
        
        # Check if point is within the face bounds [S2, unofficial]
        u_axis = (axis + 1) % 3
        v_axis = (axis + 2) % 3
        
        min_u, max_u, min_v, max_v = bounds
        
        # Use a small epsilon for robustness against floating-point inaccuracies [G]
        eps = 1e-7
        if (min_u - eps <= point[u_axis] <= max_u + eps and 
            min_v - eps <= point[v_axis] <= max_v + eps):
            
            # Hit found
            if t < t_min:
                t_min = t
                hit_front = True
                normal_front = normal
            if t > t_max:
                t_max = t
                hit_back = True
                normal_back = normal

    if inside:
        t_min = 0.0
        if t_max == float('-inf'):
            return (False, None, None, None)
        return (True, t_min, t_max, normal_back)
    elif hit_front:
        return (True, t_min, t_max, normal_front)
    else:
        return (False, None, None, None)
```

## Subtopics

### Ray-AABB Exit Face Determination via Plücker Products
A method to determine which face of an axis-aligned bounding box (AABB) a ray exits through, using Plücker coordinates products ($\Pi_x^P, \Pi_y^P, \Pi_z^P$) to avoid branching [S3, unofficial]. It encodes the signs of the Plücker products into an 8-bit index: $\Pi^P(R) = \Pi_x^P(R) |\Pi_y^P(R)| \Pi_z^P(R)$, where vertical bars denote bitwise OR or concatenation [S3, unofficial]. A lookup table `outFaceLookup` = [7, 2, 5, 2, 3, 3, 5, 7] maps the ray orientation to a default exit face index, with 7 being a default for inaccessible cases [S3, unofficial]. A 2D lookup table `outFacesLookup` (8x8) maps the exit face index and the Plücker index to the specific exit face number [S3, unofficial]. The calculation consumes 6 multiplications, 6 additions, 5 bitwise operations, 3 shifts, and one memory lookup in constant memory [S3, unofficial].

## Operating characteristics
-   **Time Complexity:** $O(1)$, as it always tests exactly 6 faces.
-   **Memory Complexity:** $O(1)$.
-   **Performance:** Explicitly noted as less efficient than the standard slab method [S1, unofficial]. The method uses ray-triangle intersection for each face (split into two triangles per quad face), which is explicitly noted as a current limitation: "currently doing ray to axis aligned rectangle rather than ray-AABB" [S1, unofficial].
-   **Limitations:** Higher computational cost due to testing 6 faces and performing ray-triangle intersections. Requires careful handling of parallel rays to avoid division by zero [S2, unofficial].

## Background
This method is implemented in the VoxelCore engine [S2, unofficial] and was noted in the CSE-333-Computer-Graphics-2020/VolumeRayCasting project [S1, unofficial]. The CSE-333 project explicitly states that it is "currently doing ray to axis aligned rectangle rather than ray-AABB" and that this is a "current limitation" [S1, unofficial]. The VoxelCore engine uses a face-based representation for AABBs [S2, unofficial]. The Plücker product variant for exit face determination is described in "Lancer de rayons dans un octree" [S3, unofficial].

## Sources
[S1] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S2] MihailRis/voxelcore, https://github.com/MihailRis/voxelcore, fetched 2026-10-26 (unofficial)
[S3] Lancer de rayons dans un octree., https://hal.science/hal-01281450v2, fetched 2026-10-25 (unofficial)
