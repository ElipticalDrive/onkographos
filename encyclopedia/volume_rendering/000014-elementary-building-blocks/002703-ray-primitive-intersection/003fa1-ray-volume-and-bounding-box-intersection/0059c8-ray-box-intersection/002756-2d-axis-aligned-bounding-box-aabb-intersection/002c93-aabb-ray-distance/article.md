# AABB Ray Distance

Also called: Axis-Aligned Bounding Box Intersection Distance

## Overview
Computes the distance along a ray direction from a given point to the nearest intersection with an axis-aligned bounding box (AABB) [S1, unofficial]. It solves the problem of determining the entry distance for a ray that originates outside the box, returning -1 if the point is inside or the ray does not intersect [S1, unofficial].

## How it works
**Inputs:**
- `point`: A 3D vector $(v_x, v_y, v_z)$ representing the ray origin [G].
- `direction`: A 3D vector $(d_x, d_y, d_z)$ representing the ray direction [G].
- `bounding_box_min`: A 3D vector $(min_x, min_y, min_z)$ defining the minimum extents of the AABB [S1, unofficial].
- `bounding_box_max`: A 3D vector $(max_x, max_y, max_z)$ defining the maximum extents of the AABB [S1, unofficial].

**Outputs:**
- `dist`: A scalar representing the distance to the nearest intersection [S1, unofficial]. Returns -1 if no valid intersection exists (point inside or ray misses) [S1, unofficial].

**Data Structures:**
- Standard 3D floating-point vectors for point, direction, and box extents [G]. No complex bit-packing is required [G].

**Steps:**
1. Normalize the ray direction vector $\mathbf{d}$ to unit length [S1, unofficial]. Let the normalized components be $d_x, d_y, d_z$ [G].
2. Initialize `dist` to -1 [S1, unofficial].
3. Iterate through each axis $i \in \{x, y, z\}$:
   a. Let $v$ be the coordinate of the point along axis $i$ ($v_x, v_y,$ or $v_z$) [G].
   b. Let $d$ be the direction component along axis $i$ ($d_x, d_y,$ or $d_z$) [G].
   c. If `dist` is -1:
      - If $v < min_i$ and $d > 0$: The ray is outside the minimum bound and moving inward [S1, unofficial]. Set `dist` = $(min_i - v) / d$ [S1, unofficial].
      - If $v > max_i$ and $d < 0$: The ray is outside the maximum bound and moving inward [S1, unofficial]. Set `dist` = $(max_i - v) / d$ [S1, unofficial].
   d. If `dist` is not -1:
      - If $v < min_i$ and $d > 0$: Calculate candidate distance $(min_i - v) / d$ [S1, unofficial]. Update `dist` = $\max(\text{dist}, (min_i - v) / d)$ [S1, unofficial].
      - If $v > max_i$ and $d < 0$: Calculate candidate distance $(max_i - v) / d$ [S1, unofficial]. Update `dist` = $\max(\text{dist}, (max_i - v) / d)$ [S1, unofficial].
4. Return `dist` [S1, unofficial].

**Formulas:**
- Normalization: $d_i = \frac{d_i}{\sqrt{d_x^2 + d_y^2 + d_z^2}}$ [G].
- Distance calculation: $t = \frac{bound - v}{d}$ [S1, unofficial].
- Update rule: $dist = \max(dist, t)$ [S1, unofficial].

**Parameters:**
- `bounding_box_min/max_x/y/z`: World coordinates defining the AABB extents [S1, unofficial]. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Inside the box:** If the starting point is inside the AABB, the algorithm returns -1 [S1, unofficial]. It does not compute exit distances [G].
- **Parallel rays:** If the ray direction component $d_i$ is 0, the division is undefined [G]. The source code implies handling via the conditional checks ($d > 0$ or $d < 0$), effectively ignoring axes where the ray is parallel to the slab [S1, unofficial].
- **Precision:** The use of `fmaxf` ensures that the largest positive distance is selected, which corresponds to the entry point into the box when multiple axes yield intersections [S1, unofficial].
- **Misses:** If the ray points away from the box or misses it entirely, `dist` remains -1 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def aabb_ray_distance(point, direction, bounding_box_min, bounding_box_max):
    # 1. Normalize the ray direction vector
    length_sq = direction.x**2 + direction.y**2 + direction.z**2
    if length_sq == 0:
        return -1.0
    length = length_sq**0.5
    d_x = direction.x / length
    d_y = direction.y / length
    d_z = direction.z / length

    # 2. Initialize dist = -1
    dist = -1.0

    # 3. Iterate through axes
    # Axis X
    v = point.x
    d = d_x
    if dist == -1.0:
        if v < bounding_box_min.x and d > 0:
            dist = (bounding_box_min.x - v) / d
        if v > bounding_box_max.x and d < 0:
            dist = (bounding_box_max.x - v) / d
    else:
        if v < bounding_box_min.x and d > 0:
            dist = max(dist, (bounding_box_min.x - v) / d)
        if v > bounding_box_max.x and d < 0:
            dist = max(dist, (bounding_box_max.x - v) / d)

    # Axis Y
    v = point.y
    d = d_y
    if dist == -1.0:
        if v < bounding_box_min.y and d > 0:
            dist = (bounding_box_min.y - v) / d
        if v > bounding_box_max.y and d < 0:
            dist = (bounding_box_max.y - v) / d
    else:
        if v < bounding_box_min.y and d > 0:
            dist = max(dist, (bounding_box_min.y - v) / d)
        if v > bounding_box_max.y and d < 0:
            dist = max(dist, (bounding_box_max.y - v) / d)

    # Axis Z
    v = point.z
    d = d_z
    if dist == -1.0:
        if v < bounding_box_min.z and d > 0:
            dist = (bounding_box_min.z - v) / d
        if v > bounding_box_max.z and d < 0:
            dist = (bounding_box_max.z - v) / d
    else:
        if v < bounding_box_min.z and d > 0:
            dist = max(dist, (bounding_box_min.z - v) / d)
        if v > bounding_box_max.z and d < 0:
            dist = max(dist, (bounding_box_max.z - v) / d)

    # 4. Return dist
    return dist
```

## Subtopics

### [Analytical AABB Fog Feathering via Case Classification](21194-analytical-aabb-fog-feathering-via-case-classification.md)
Computes optical density for rays intersecting an AABB with edge feathering by classifying geometric relationships. Choose when variable density profiles are required.

### [Optimized Ray-Box Distance for Parallel Projections](23538-optimized-ray-box-distance-for-parallel-projections.md)
Computes entry/exit distances for parallel projection volume rendering using arithmetic shortcuts. Choose when rendering parallel projections with octree scaling.

## Operating characteristics
- **Time Complexity:** $O(1)$ per ray, involving a fixed number of arithmetic operations and comparisons [G].
- **Memory Complexity:** $O(1)$, requiring only scalar storage for the distance and direction components [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Simple implementation, low computational overhead, no branching complexity beyond basic comparisons [G].
- **Limitations:** Does not handle rays originating inside the box [S1, unofficial]. Returns -1 in such cases, requiring external logic if exit distances are needed [G].
- **When to use:** When a fast, single-pass distance to the nearest AABB entry point is required for rays known to originate outside the box [G].
- **When not to use:** When the ray origin might be inside the box, or when high-precision intersection points are required without further refinement [G].

## Background
Originated in the context of differentiable rendering and SDF (Signed Distance Field) processing, as seen in the SDFDiff repository [S1, unofficial]. The method is used to compute intersection positions for shading and loss calculation in neural rendering pipelines [S1, unofficial].

## Sources
[S1] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
