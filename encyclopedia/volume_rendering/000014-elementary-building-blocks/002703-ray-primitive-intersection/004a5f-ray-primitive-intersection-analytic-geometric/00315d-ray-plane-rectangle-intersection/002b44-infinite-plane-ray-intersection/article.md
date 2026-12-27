# Infinite Plane Ray Intersection

Also called: Analytical ray-plane intersection, Infinite Ground Plane, InfinitePlan::rayIntersect, InfinitePlan::rayIntersectP, IsPlaneEdgeIntersect, Matrix-Based Plane Intersection, Ray-Plane Intersection Test, planeIntr

## Overview
The Infinite Plane Ray Intersection method computes the intersection of a ray with an infinite plane defined by a base point and a normal vector [S2, S3, S6, unofficial]. It is primarily used to implement ground planes or infinite boundaries that are kept separate from the scene's bounding volume hierarchy for efficient ray intersection testing [S1, unofficial]. Unlike bounded primitives such as [Ray-Square Intersection](5108-ray-square-intersection.md) or [Axis-Aligned Rectangle Hit Test](5279-axis-aligned-rectangle-hit-test.md), this method operates on infinite extent and does not check edge containment [S1, S4, unofficial]. It is distinguished from [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) and [Ray-Cylinder Intersection](5014-ray-cylinder-intersection.md) by its linear algebraic solution rather than quadratic root finding [G].

## How it works
**Inputs:**
*   Ray origin $\mathbf{O}$ (3D vector) [S2, S3, S4, S6, unofficial].
*   Ray direction $\mathbf{D}$ (3D vector) [S2, S3, S4, S6, unofficial].
*   Plane base point $\mathbf{P}$ (3D vector) [S2, S3, S6, unofficial].
*   Plane normal $\mathbf{N}$ (3D vector) [S2, S3, S4, S6, unofficial].
*   Ray segment bounds $t_{min}, t_{max}$ (floats) [S2, unofficial].

**Outputs:**
*   Intersection distance $t$ (float) [S2, S3, S6, unofficial].
*   Intersection point $\mathbf{I}$ (3D vector) [S2, S3, S5, unofficial].
*   Boolean or optional type indicating success/failure [S2, S3, S4, S6, unofficial].

**Data Structures:**
*   Standard 3D vector structure with fields `x`, `y`, `z` (floats) [G].
*   Dot product function `dot(a, b)` returning a scalar [G].

**Steps:**
1.  Compute the denominator $d$ as the dot product of the ray direction and the plane normal:
    $$ d = \mathbf{N} \cdot \mathbf{D} $$
    [S2, S3, S4, S6, unofficial]
2.  Check for parallelism. If $|d| < \epsilon$, the ray is parallel to the plane and no intersection exists [S2, S4, S6, unofficial]. Source [S4, unofficial] uses a threshold of $0.0001$ [S4, unofficial], while Source [S2, unofficial] notes the epsilon value is not specified in code [S2, unofficial].
3.  Compute the intersection distance $t$ using the point-normal plane equation $\mathbf{N} \cdot (\mathbf{X} - \mathbf{P}) = 0$:
    $$ t = \frac{\mathbf{N} \cdot (\mathbf{P} - \mathbf{O})}{d} $$
    [S2, S3, S6, unofficial]
4.  Check if $t$ lies within the ray segment bounds $[t_{min}, t_{max}]$. If $t < t_{min}$ or $t > t_{max}$, reject the intersection [S2, unofficial]. Source [S4, unofficial] alternatively checks a segment parameter $\lambda$ against $[0, 1]$ [S4, unofficial].
5.  Compute the intersection point:
    $$ \mathbf{I} = \mathbf{O} + t \mathbf{D} $$
    [S2, S3, S5, unofficial]
6.  (Optional) Round the coordinates of $\mathbf{I}$ to 3 decimal places to mitigate floating-point precision errors [S5, unofficial].
7.  Return success with $t$ and $\mathbf{I}$. Source [S2, unofficial] fills an intersection struct with the point, normal, and shape reference, then updates the ray's `maxT` to $t$ [S2, unofficial]. Source [S3, unofficial] returns an optional value [S3, unofficial]. Source [S4, unofficial] returns a boolean [S4, unofficial]. Source [S6, unofficial] returns $t$ or $-1$ [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __add__(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar):
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar):
        return self.__mul__(scalar)

def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z

def intersect_infinite_plane(ray_origin, ray_direction, plane_point, plane_normal, t_min, t_max, epsilon=1e-4):
    """
    Computes intersection of a ray with an infinite plane.
    Args:
        ray_origin: Vector3 (O)
        ray_direction: Vector3 (D)
        plane_point: Vector3 (P)
        plane_normal: Vector3 (N)
        t_min: float
        t_max: float
        epsilon: float
    Returns:
        tuple: (success: bool, t: float, point: Vector3 or None)
    """
    denom = dot(plane_normal, ray_direction)
    if abs(denom) < epsilon:
        return (False, 0.0, None)
    
    numerator = dot(plane_normal, plane_point - ray_origin)
    t = numerator / denom
    
    if t < t_min or t > t_max:
        return (False, 0.0, None)
    
    point = ray_origin + ray_direction * t
    point.x = round(point.x, 3)
    point.y = round(point.y, 3)
    point.z = round(point.z, 3)
    
    return (True, t, point)
```

**Parameters:**
*   `epsilon`: Threshold for parallel ray/plane test. Source [S4, unofficial] uses $0.0001$ [S4, unofficial], while Source [S2, unofficial] states the value is not specified in code [S2, unofficial].
*   `t_min`, `t_max`: Ray segment bounds [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Parallel Ray:** If the ray is parallel to the plane, the denominator approaches zero. This is handled by checking `abs(denom) < epsilon` to avoid division by zero [S2, S4, S6, unofficial].
*   **Segment Bounds:** Some implementations treat the ray as infinite and only check $t \ge 0$, while others enforce explicit $[t_{min}, t_{max}]$ bounds [S2, S4, S5, unofficial].
*   **Floating-Point Precision:** Rounding coordinates to 3 decimal places can mitigate precision errors in downstream systems [S5, unofficial].

## Subtopics

### Plane Primitive
A plane primitive is defined by a base point $\mathbf{p}$, two basis vectors $\mathbf{r}_1$ and $\mathbf{r}_2$, and a normal vector [S8, unofficial]. It is constructed from a polygon by setting $\mathbf{p}$ to the polygon's center, $\mathbf{r}_1$ as the normalized vector from vertex 0 to vertex 1, and $\mathbf{r}_2$ as the normalized vector from vertex 0 to vertex 2, with the normal computed as $\mathbf{r}_1 \times \mathbf{r}_2$ [S8, unofficial]. This variant is used when the plane's local coordinate system is needed for texture mapping or further geometric operations, distinguishing it from the simple point-normal representation used in the main method [S8, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is a fundamental building block in ray tracing and volume rendering, often used to implement "infinite ground planes" kept separate from the scene's BVH [S1, unofficial]. It appears in various implementations of volumetric path tracers and visualization engines [S2, S4, S6, unofficial]. The matrix-based variant for intersecting multiple planes is discussed in the context of dual contouring feature point calculation [S7, unofficial].

## Sources
[S1] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
[S2] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S3] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S4] TanveerAsif/VisualizationEngine-DirectX11, https://github.com/TanveerAsif/VisualizationEngine-DirectX11, fetched 2026-10-26 (unofficial)
[S5] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
[S6] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S7] Dual Contouring - Finding the feature point, normals off, https://gamedev.stackexchange.com/questions/111387, fetched 2026-10-28 (unofficial)
[S8] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
