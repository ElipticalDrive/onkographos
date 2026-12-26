# Plane-AABB Overlap Test

Also called: Plane vs Bounds Intersection, Plane-AABB Intersection Test, Plane-Box Overlap Test, planeBoxOverlapCUDA

## Overview
The Plane-AABB Overlap Test determines whether an Axis-Aligned Bounding Box (AABB) intersects with a plane defined by a normal vector and a distance (or a point) [S2, S3, unofficial][S5]. It solves the problem of culling voxels or geometry that lie entirely on one side of a cutting plane, which is essential for efficient voxelization and volume rendering clipping [G]. It differs from [Ray-box intersection](8356-ray-box-intersection.md) by testing a static infinite plane against a box rather than a finite ray, and from [Triangle-AABB Intersection (Separating Axis Theorem)](2050-triangle-aabb-intersection-separating-axis-theorem.md) by operating in 3D space with axis-aligned constraints rather than arbitrary triangle orientations [G].

## How it works
**Inputs:**
- `plane_normal`: A 3D vector $\mathbf{n} = (n_x, n_y, n_z)$ representing the plane's normal [G].
- `plane_d`: A scalar representing the plane's distance parameter (plane equation $\mathbf{n} \cdot \mathbf{x} + d = 0$) [S2, S4, unofficial].
- `aabb_center`: A 3D vector $\mathbf{c} = (c_x, c_y, c_z)$ representing the center of the AABB [G].
- `aabb_extents`: A 3D vector $\mathbf{e} = (e_x, e_y, e_z)$ representing the half-extents of the AABB [S5].
Alternatively, a point $\mathbf{p}$ on the plane can be used, where $d = -\mathbf{n} \cdot \mathbf{p}$ [S3, unofficial].

**Outputs:**
- `bool`: `true` if the AABB overlaps with the plane, `false` otherwise [S2, unofficial][S5].

**Data Structures:**
- Vectors are 3-component floating-point arrays [G].
- No complex data structures; computation is performed using scalar arithmetic on vector components [G].

**Steps:**
1.  **Calculate Projected Radius ($r$):** Compute the maximum extent of the AABB projected onto the plane's normal [S5].
    $$ r = e_x |n_x| + e_y |n_y| + e_z |n_z| $$
2.  **Calculate Signed Distance ($s$):** Compute the signed distance from the plane to the center of the AABB [S5].
    $$ s = \mathbf{n} \cdot \mathbf{c} + d $$
    *Note: If the plane is defined by the equation $\mathbf{n} \cdot \mathbf{x} = d$ instead, use $s = \mathbf{n} \cdot \mathbf{c} - d$ [S5].*
3.  **Test Overlap:** The AABB overlaps the plane if the absolute value of the signed distance is less than or equal to the projected radius [S5].
    $$ |s| \le r $$

**Alternative Implementation (Min/Max Corner Method):**
Some implementations [S1, S2, S4, unofficial] compute the minimum and maximum dot products of the plane normal with the box corners to determine overlap without explicitly calculating $s$ and $r$.

1.  **Compute Corner Projections:** Determine the box corners $\mathbf{v}_{min}$ and $\mathbf{v}_{max}$ that minimize and maximize the dot product with $\mathbf{n}$ [S2, unofficial]. For each dimension $i \in \{x, y, z\}$:
    - If $n_i > 0$:
      $$ v_{min,i} = c_i - e_i $$
      $$ v_{max,i} = c_i + e_i $$
    - Else ($n_i \le 0$):
      $$ v_{min,i} = c_i + e_i $$
      $$ v_{max,i} = c_i - e_i $$
2.  **Evaluate Dot Products:**
    $$ d_{min} = \mathbf{n} \cdot \mathbf{v}_{min} + d $$
    $$ d_{max} = \mathbf{n} \cdot \mathbf{v}_{max} + d $$
3.  **Test Overlap:**
    - If $d_{min} > 0$, the entire box is on the positive side of the plane (no overlap) [S1, S2, S4, unofficial]. Return `false`.
    - If $d_{max} \ge 0$, the box intersects or touches the plane [S2, unofficial]. Return `true`.
    - Otherwise, return `false` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plane_aabb_overlap(plane_normal, plane_d, aabb_center, aabb_extents):
    """
    Determines if an AABB overlaps with a plane.
    
    Args:
        plane_normal (tuple): (nx, ny, nz)
        plane_d (float): Distance parameter d in n·x + d = 0
        aabb_center (tuple): (cx, cy, cz)
        aabb_extents (tuple): (ex, ey, ez)
        
    Returns:
        bool: True if overlapping, False otherwise
    """
    nx, ny, nz = plane_normal
    cx, cy, cz = aabb_center
    ex, ey, ez = aabb_extents
    
    # Method 1: Projected Radius vs Signed Distance
    # Calculate projected radius r
    r = ex * abs(nx) + ey * abs(ny) + ez * abs(nz)
    
    # Calculate signed distance s from plane to AABB center
    s = nx * cx + ny * cy + nz * cz + plane_d
    
    # Check if distance is within projected radius
    return abs(s) <= r
```

**Edge Cases and Pitfalls:**
- **Precision:** When the box is extremely close to the plane, floating-point inaccuracies may cause false negatives or positives [G]. Using a small epsilon tolerance in the comparison `abs(s) <= r + epsilon` can mitigate this [G].
- **Degenerate Box:** If any extent is zero, the box is flat [G]. The formula still holds, but the overlap test becomes a point/line/plane intersection check [G].
- **Normal Normalization:** The plane normal should ideally be normalized for the distance $s$ to represent actual Euclidean distance [G]. If $\mathbf{n}$ is not normalized, $r$ and $s$ scale differently, and the test `|s| <= r` remains valid only if both are scaled by the same factor (which they are, as both are linear in $\mathbf{n}$) [G]. However, for physical interpretation, normalization is recommended [G].

## Subtopics

### [AABB Face Collision Resolution](22430-aabb-face-collision-resolution.md)
Resolves collisions by adjusting velocity vectors based on intersection points with planar faces.

## Operating characteristics
- **Time Complexity:** $O(1)$ constant time [G]. Requires a few multiplications, additions, and absolute value operations [G].
- **Memory Complexity:** $O(1)$ constant space [G]. No auxiliary data structures are required [G].
- **Performance:** Extremely fast, suitable for execution in fragment shaders or tight loops during voxelization [S2, unofficial][S5].
- **Strengths:** Simple implementation, no branching overhead in the radius/distance method, robust for axis-aligned boxes [G].
- **Limitations:** Only works for axis-aligned boxes. For oriented bounding boxes (OBB), the Separating Axis Theorem is required [G].

## Background
The Plane-AABB Overlap Test is a fundamental primitive in computer graphics, particularly in voxelization, collision detection, and spatial partitioning [G]. It is widely used in GPU-based voxelizers to determine which voxels intersect with triangle faces [S2, S4, unofficial][S5]. The method is derived from basic convex geometry, where the intersection of a convex polyhedron (the AABB) and a half-space (defined by the plane) is non-empty if and only if the center of the polyhedron is within the projected radius of the polyhedron along the plane's normal [G].

## Sources
[S1] idealab-isu/GPView, https://github.com/idealab-isu/GPView, fetched 2026-10-26 (unofficial)
[S2] mesh voxelizer library, https://github.com/karimnaaji/voxelizer, fetched 2026-10-26 (unofficial)
[S3] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S4] 3DStuff/voxelizer, https://github.com/3DStuff/voxelizer, fetched 2026-10-27 (unofficial)
[S5] Real-Time GPU-Based Voxelizer - GitHub Pages, https://freder.github.io/UnityGraphicsProgrammingBook1/html-translated/vol2/Chapter%201%20_%20Real-Time%20GPU-Based%20Voxelizer.html, fetched 2026-10-27
