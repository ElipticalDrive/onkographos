# Axis-Aligned Rectangle Hit Test

Also called: Plane-Rectangle Intersection, XYRect/XZRect/YZRect Hit

## Overview
The Axis-Aligned Rectangle Hit Test determines whether a ray intersects a finite rectangle lying on an axis-aligned plane [S1, unofficial]. It solves the problem of bounding infinite plane intersections to a specific 2D extent, which is essential for modeling flat surfaces in ray tracing [G]. It differs from [Infinite Plane Ray Intersection](5021-infinite-plane-ray-intersection.md) by adding boundary checks for the rectangle's edges, and from [Plane-Cube Intersection](11468-plane-cube-intersection.md) by handling a single planar face rather than a volumetric solid [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, a minimum distance $t_{min}$, a maximum distance $t_{max}$, and a rectangle object [S1, unofficial].
*   **Output:** A boolean indicating hit status, and a `HitRecord` structure populated with intersection distance $t$, point $\mathbf{p}$, normal $\mathbf{n}$, and material [S1, unofficial].

**Data Structures:**
Rectangles are defined by structs containing bounds on two axes, a constant coordinate on the third axis, and a material [S1, unofficial].
*   `XYRect`: Fields `X0`, `X1` (x-bounds), `Y0`, `Y1` (y-bounds), `K` (z-coordinate), `Mat` (material).
*   `XZRect`: Fields `X0`, `X1` (x-bounds), `Z0`, `Z1` (z-bounds), `K` (y-coordinate), `Mat` (material).
*   `YZRect`: Fields `Y0`, `Y1` (y-bounds), `Z0`, `Z1` (z-bounds), `K` (x-coordinate), `Mat` (material).

**Steps:**
1.  **Compute Intersection Parameter ($t$):** Solve the plane equation for the fixed axis [S1, unofficial]. For an `XYRect` (normal along Z), the plane equation is $z = K$ [S1, unofficial]. Substituting the ray equation $z(t) = o_z + t \cdot d_z$, we get:
    $$ t = \frac{K - o_z}{d_z} $$
    For `XZRect` (normal along Y): $ t = \frac{K - o_y}{d_y} $ [S1, unofficial].
    For `YZRect` (normal along X): $ t = \frac{K - o_x}{d_x} $ [S1, unofficial].
2.  **Check Depth Bounds:** If $t < t_{min}$ or $t > t_{max}$, the intersection is outside the valid ray segment [S1, unofficial]. Return false.
3.  **Compute Transverse Coordinates:** Calculate the coordinates on the plane's axes at parameter $t$ [S1, unofficial]. For `XYRect`:
    $$ x = o_x + t \cdot d_x $$
    $$ y = o_y + t \cdot d_y $$
    (Analogous formulas apply for other orientations) [S1, unofficial].
4.  **Check Boundary Bounds:** Verify if the transverse coordinates lie within the rectangle's extents using direct comparisons [S1, unofficial]. For `XYRect`:
    $$ x < X0 \text{ or } x > X1 \text{ or } y < Y0 \text{ or } y > Y1 $$
    If any coordinate is out of bounds, return false [S1, unofficial].
5.  **Populate HitRecord:** Set $t_{rec} = t$, set $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$, determine the outward normal (e.g., $\mathbf{n}_{out} = (0, 0, 1)$ for `XYRect`), orient the normal against the ray direction using a standard face-normal routine, and assign the material from the rectangle object [S1, unofficial].

**Pitfalls:**
*   **Division by Zero:** If the ray direction component along the fixed axis is zero (e.g., $d_z = 0$ for `XYRect`), division by zero occurs [S1, unofficial]. The result is `NaN` or `Inf`, which typically fails the $t_{min}/t_{max}$ bounds check, but explicit guards are omitted in the source implementation [S1, unofficial].
*   **Coordinate Ordering:** Bounds $X0, X1$ are not guaranteed to be sorted ($X0 < X1$) [S1, unofficial]. The implementation relies on direct `<` and `>` comparisons rather than `min`/`max` functions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vector(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vector(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z

class Ray:
    def __init__(self, origin, direction): self.origin, self.direction = origin, direction
    def at(self, t): return self.origin + self.direction * t

class HitRecord:
    def __init__(self): self.t, self.p, self.normal, self.front_face, self.mat = 0.0, None, None, False, None
    def set_face_normal(self, ray, outward_normal):
        self.front_face = ray.direction.dot(outward_normal) < 0
        self.normal = -outward_normal if self.front_face else outward_normal

def hit_xy_rect(rect, ray, t_min, t_max):
    denom = ray.direction.z
    t = (rect.K - ray.origin.z) / denom
    if t < t_min or t > t_max: return False
    x = ray.origin.x + t * ray.direction.x
    y = ray.origin.y + t * ray.direction.y
    if x < rect.X0 or x > rect.X1 or y < rect.Y0 or y > rect.Y1: return False
    rec = HitRecord()
    rec.t = t
    rec.p = ray.at(t)
    outward_normal = Vector(0.0, 0.0, 1.0)
    rec.set_face_normal(ray, outward_normal)
    rec.mat = rect.Mat
    return True
# For XZRect/YZRect, replace fixed axis with Y/X and adjust bounds accordingly.
```

## Subtopics

### [Axis-Aligned Plane Intersection](12131-axis-aligned-plane-intersection.md)
Intersects a ray with an axis-aligned plane defined by an anchor point, extent, and direction index `d`. It returns the intersection distance `t` and barycentric-like coordinates `u, v`. The method uses a direction index to permute coordinate axes, aligning the plane normal with a single axis to simplify the intersection calculation. It sets itself apart by generalizing to any axis-aligned plane rather than a bounded rectangle, and is chosen when only the plane intersection is needed without 2D extent checks [G].

### [Precise Rectangle-Ellipse Intersection Test](23336-precise-rectangle-ellipse-intersection-test.md)
An algorithm to determine if a rectangular tile needs rendering by checking if a projected Gaussian ellipse intersects with it, used to reduce false positives compared to bounding box checks. It improves upon the Axis-Aligned Rectangle Hit Test by performing exact geometric intersection tests rather than conservative bounding volume checks, thereby reducing overdraw in 3D Gaussian Splatting. It sets itself apart by handling elliptical projections instead of flat rectangles, and is chosen when rendering 3D Gaussian splats [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$. The method involves a constant number of arithmetic operations and comparisons [G].
*   **Memory Complexity:** $O(1)$. No auxiliary data structures are required beyond the input ray and rectangle definitions [G].
*   **Strengths:** Extremely fast and numerically stable for axis-aligned primitives. Ideal for bounding boxes and planar surfaces in scene graphs [G].
*   **Limitations:** Only applicable to axis-aligned rectangles. Requires separate implementations for different orientations (XY, XZ, YZ) or a generalized permutation approach [G].
*   **When to use:** When rendering flat, axis-aligned surfaces or as part of bounding volume hierarchies (BVH) leaf nodes [G].
*   **When not to use:** For rotated rectangles or non-planar shapes [G].

## Background
The method is a standard component in educational ray tracers and simple rendering engines [G]. It is derived from the analytic intersection of a ray with a plane, constrained by rectangular bounds [G]. The implementation follows a struct-based design with method receivers, typical of Go-based educational ray tracer repositories [S1, unofficial].

## Sources
[S1] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
