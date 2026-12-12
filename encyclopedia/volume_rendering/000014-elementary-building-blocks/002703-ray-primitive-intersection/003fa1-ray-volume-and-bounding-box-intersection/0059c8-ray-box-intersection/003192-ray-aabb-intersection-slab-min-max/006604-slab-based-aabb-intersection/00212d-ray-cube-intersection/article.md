# Ray-Cube Intersection

Also called: CubeCast, Kay & Kajiya slab method, Ray-Cube Slab Intersection, Ray-Unit Cube Intersection, RayCubeSlabsIntersection, Slab Method for Path Length

## Overview
Ray-Cube Intersection computes the entry and exit points of a ray against an axis-aligned cube (a special case of an AABB with equal extents) [S1, S2, S3, S4, S6, unofficial]. It solves the problem of identifying precise boundary intersections for cube-based volume sampling, cube map lookups, and voxel brick traversal, enabling correct texture coordinate generation and path length calculation [S1, S3, unofficial]. Unlike general AABB intersection which handles arbitrary dimensions, this method often assumes a unit or symmetric cube, allowing for optimized slab calculations and direct face identification [S2, S4, S6, unofficial]. It builds on [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md) by applying the slab logic to a cube with equal extents, returning both entry and exit parameters to facilitate further traversal or shading [S1, S2, unofficial].

## How it works
The method computes the intersection of a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ with a cube defined by bounds $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$ (or a unit cube centered at the origin) [S1, S2, S4, S6, unofficial].

**Inputs:**
*   Ray origin $\mathbf{o} = (o_x, o_y, o_z)$ [S1, S2, S4, S6, unofficial].
*   Ray direction $\mathbf{d} = (d_x, d_y, d_z)$ [S1, S2, S4, S6, unofficial].
*   Cube bounds:
    *   General: $\mathbf{b}_{min} = (x_{min}, y_{min}, z_{min})$ and $\mathbf{b}_{max} = (x_{max}, y_{max}, z_{max})$ [S1, S2, S4, unofficial].
    *   Unit Cube: Often centered at origin with side length $L$, bounds are $[-L/2, L/2]$ or $[-1, 1]$ with optional padding [S4, S6, unofficial].
    *   Some implementations use `dir_lower` and `dir_upper` as the min/max bounds [S2, unofficial].

**Outputs:**
*   Entry distance $t_{in}$ (or $t_0$) and exit distance $t_{out}$ (or $t_1$) [S1, S2, S4, unofficial].
*   Entry and exit face indices or normals [S2, S4, unofficial].
*   Intersection points $\mathbf{p}_{in} = \mathbf{o} + t_{in}\mathbf{d}$ and $\mathbf{p}_{out} = \mathbf{o} + t_{out}\mathbf{d}$ [S2, S6, unofficial].
*   Texture coordinates for the hit face (if applicable) [S3, unofficial].

**Data Structures:**
*   Ray: Struct or tuple containing origin and direction vectors.
*   Cube: Defined by two 3D vectors (min/max) or a center and half-extent.
*   Hit Structure: Contains $t_{in}, t_{out}$, intersection positions, and face identifiers [S2, S4, unofficial].

**Steps:**

1.  **Precompute Reciprocals:**
    Compute the inverse direction components to avoid division:
    $$ r_i = \frac{1}{d_i}, \quad i \in \{x, y, z\} $$
    If $d_i = 0$, set $r_i = \pm \infty$ to ignore the axis in min/max operations, or handle parallel rays by checking bounds directly [S1, S4, G, unofficial].

2.  **Compute Slab Intersections:**
    For each axis $i$, calculate the intersection parameters with the minimum and maximum planes:
    $$ t_{i,1} = (b_{min,i} - o_i) \cdot r_i $$
    $$ t_{i,2} = (b_{max,i} - o_i) \cdot r_i $$
    These values represent the distances along the ray where it crosses the near and far planes of the slab for axis $i$ [S1, G, unofficial].

3.  **Order Slab Intervals:**
    For each axis, ensure $t_{i,1} \le t_{i,2}$ by swapping them if necessary [G]. This handles rays traveling in negative directions where the "min" plane is hit after the "max" plane [G].

4.  **Compute Global Interval:**
    Determine the global entry and exit distances:
    $$ t_{in} = \max_{i \in \{x,y,z\}} (t_{i,1}) $$
    $$ t_{out} = \min_{i \in \{x,y,z\}} (t_{i,2}) $$
    The ray intersects the cube if $t_{in} \le t_{out}$ [S1, S4, unofficial].

5.  **Handle Edge Cases:**
    *   **No Intersection:** If $t_{in} > t_{out}$, the ray misses the cube [S4, unofficial].
    *   **Behind Ray:** If $t_{out} < 0$, the cube is behind the ray origin [G]. Depending on requirements, this may be considered a miss or a valid intersection for backward rays [G].
    *   **Origin Inside:** If $t_{in} < 0 < t_{out}$, the ray origin is inside the cube. $t_{in}$ is often clamped to $0$ or treated as the entry point if backward visibility is needed [G].
    *   **Parallel Rays:** If $d_i = 0$, the ray is parallel to the slabs perpendicular to $i$. The intersection test relies on the origin being within the slab bounds $[b_{min,i}, b_{max,i}]$ for the intersection to be valid [G].

6.  **Identify Hit Faces (Optional but common):**
    *   **Entry Face:** The axis $i$ corresponding to $t_{in}$ determines the entry face [G].
    *   **Exit Face:** The axis $i$ corresponding to $t_{out}$ determines the exit face [G].
    *   Face determination uses the ray direction sign: if $d_i < 0$, the ray enters through the positive face ($b_{max,i}$) and exits through the negative face ($b_{min,i}$) [G].

7.  **Compute Texture Coordinates (Cube Map Specific):**
    For cube map sampling, texture coordinates are derived from the hit point and face normal [S3, unofficial].
    *   Let $\mathbf{p}$ be the intersection point (entry or exit) [G].
    *   For the X-face (hitPlane 0 or 1):
        $$ u = -p_z \cdot p_x / |p_x|, \quad v = p_y $$
    *   For the Y-face (hitPlane 2 or 3):
        $$ u = p_x, \quad v = -p_z \cdot p_y / |p_y| $$
    *   For the Z-face (hitPlane 4 or 5):
        $$ u = p_x \cdot p_z / |p_z|, \quad v = p_y $$
    *   Normalize to $[0, 1]$ range: $u' = u \cdot 0.5 + 0.5$, $v' = 1.0 - v \cdot 0.5 - 0.5$ [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cube_intersection(ray_origin, ray_dir, cube_min, cube_max):
    """
    Computes intersection of a ray with an axis-aligned cube.
    
    Args:
        ray_origin: tuple (ox, oy, oz)
        ray_dir: tuple (dx, dy, dz)
        cube_min: tuple (xmin, ymin, zmin)
        cube_max: tuple (xmax, ymax, zmax)
        
    Returns:
        tuple (t_in, t_out, hit) where hit is a boolean.
        If hit is True, t_in and t_out are the entry and exit distances.
    """
    # Step 1: Precompute reciprocals
    # Handle division by zero by setting reciprocal to infinity
    rx = 1.0 / ray_dir[0] if ray_dir[0] != 0 else float('inf')
    ry = 1.0 / ray_dir[1] if ray_dir[1] != 0 else float('inf')
    rz = 1.0 / ray_dir[2] if ray_dir[2] != 0 else float('inf')
    
    # Step 2: Compute slab intersections
    # t1 is intersection with min plane, t2 with max plane
    t1_x = (cube_min[0] - ray_origin[0]) * rx
    t2_x = (cube_max[0] - ray_origin[0]) * rx
    
    t1_y = (cube_min[1] - ray_origin[1]) * ry
    t2_y = (cube_max[1] - ray_origin[1]) * ry
    
    t1_z = (cube_min[2] - ray_origin[2]) * rz
    t2_z = (cube_max[2] - ray_origin[2]) * rz
    
    # Step 3: Order intervals
    # Ensure t1 <= t2 for each axis
    if t1_x > t2_x:
        t1_x, t2_x = t2_x, t1_x
    if t1_y > t2_y:
        t1_y, t2_y = t2_y, t1_y
    if t1_z > t2_z:
        t1_z, t2_z = t2_z, t1_z
        
    # Step 4: Compute global interval
    t_in = max(t1_x, t1_y, t1_z)
    t_out = min(t2_x, t2_y, t2_z)
    
    # Step 5: Check intersection
    if t_in > t_out:
        return (0.0, 0.0, False)
        
    # Optional: Check if intersection is in front of ray
    # If we only care about forward rays, ensure t_out >= 0
    # If t_in < 0, the ray origin is inside the cube
    # For standard ray tracing, we might clamp t_in to 0 if origin is inside
    # But for volume rendering, we often want the full segment
    
    return (t_in, t_out, True)

def ray_unit_cube_intersection(ray_origin, ray_dir, padding=0.0):
    """
    Computes intersection with a unit cube centered at origin, with optional padding.
    Bounds are [-side/2 - padding, side/2 + padding] where side=1.
    """
    side = 1.0
    half_side = side / 2.0
    bound = half_side + padding
    
    cube_min = (-bound, -bound, -bound)
    cube_max = (bound, bound, bound)
    
    return ray_cube_intersection(ray_origin, ray_dir, cube_min, cube_max)
```

## Subtopics

### [Ray-Cube Intersection (Brick/Slab)](3620-ray-cube-intersection-brick-slab.md)
This method performs a Digital Differential Analyzer (DDA) traversal within a single $4 \times 4 \times 4$ voxel brick to locate the first solid voxel intersected by a ray. It solves the problem of primary hit resolution in hardware-accelerated voxel rendering, where a coarse bounding volume intersection identifies a candidate brick, but the exact first solid voxel must be determined to handle transparency and fringe cases correctly. Unlike [In-Brick DDA for Occlusion](3623-in-brick-dda-for-occlusion.md), which visits all solid voxels to determine shadowing, this method stops at the first valid hit. It builds on [Ray-Cube Intersection](2466-ray-cube-intersection.md) by refining the entry point into a specific voxel index and material check.

## Operating characteristics
*   **Time Complexity:** $O(1)$, as it involves a fixed number of arithmetic operations (6 subtractions, 6 multiplications, 3 max, 3 min) regardless of scene size [S1, S4, unofficial].
*   **Memory Complexity:** $O(1)$, requiring only a few temporary variables for the intersection parameters [S4, unofficial].
*   **Performance:** Extremely fast, suitable for real-time applications and primary ray tracing [S1, S4, unofficial]. The use of reciprocal direction avoids expensive division operations, which is a significant optimization on many architectures [S2, S4, unofficial].
*   **Strengths:** Analytically exact, robust, and efficient. Handles degenerate cases (parallel rays) gracefully with proper infinity handling or direct bound checks [S4, S2, unofficial].
*   **Limitations:** Assumes axis-aligned cubes. Precision issues can arise with very large or very small cubes due to floating-point arithmetic, though this is mitigated by using double precision or careful epsilon handling [S6, G, unofficial].
*   **When to use:** Ideal for cube map sampling, voxel brick traversal, and any scenario involving axis-aligned cubic volumes [S1, S3, unofficial].
*   **When not to use:** For non-axis-aligned or non-cubic bounding volumes, use [Ray-AABB Intersection](11086-ray-aabb-intersection.md) or [Ray-Triangle Intersection](11087-ray-triangle-intersection.md) [G].

## Background
The slab method for ray-box intersection was introduced by Kay and Kajiya in 1986 [S1, unofficial]. It is a standard technique in ray tracing and volume rendering, widely cited in literature such as Shirley et al. (2021) and recent astronomical simulation codes like RAYTHEIA (2025) [S1, unofficial]. The method is fundamental to efficient ray-primitive intersection, forming the basis for more complex traversal algorithms in voxel grids and hierarchical structures [S1, S2, unofficial].

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
[S2] realazthat/landscapes, https://github.com/realazthat/landscapes, fetched 2026-10-26 (unofficial)
[S3] StarsX/FluidX12, https://github.com/StarsX/FluidX12, fetched 2026-10-26 (unofficial)
[S4] dotcamdev/VolumetricClouds, https://github.com/dotcamdev/VolumetricClouds, fetched 2026-10-26 (unofficial)
[S5] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
[S6] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
