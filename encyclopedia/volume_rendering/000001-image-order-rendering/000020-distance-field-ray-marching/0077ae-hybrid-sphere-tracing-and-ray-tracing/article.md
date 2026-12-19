# Hybrid Sphere Tracing and Ray Tracing
Also called: Hybrid Ray Tracing and Sphere Tracing

## Overview
Hybrid sphere tracing and ray tracing is a rendering technique that accelerates Signed Distance Function (SDF) evaluation by using exact ray tracing for primitives with closed-form intersections or BVH traversability, while falling back to sphere tracing for sub-expressions lacking a ray form, such as smooth blends or offsets [S1, unofficial]. It distinguishes itself from pure sphere tracing by eliminating the iterative closest-point search for standard primitives, and from pure ray tracing by retaining the flexibility of SDF-based CSG operations and procedural shapes that do not have analytic ray intersection functions [S1, unofficial].

## How it works
The method combines two traversal strategies based on the geometric properties of the scene primitives [S1, unofficial]. It operates on a scene defined by a composition of primitives, CSG operations, and affine transformations, represented as a "tape" or expression tree [S1, unofficial].

**Inputs and Outputs**
*   **Input**: A ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the normalized direction vector, and a scene graph containing primitives (analytic shapes, mesh SDFs), CSG operators, and procedural modifiers [S1, unofficial].
*   **Output**: The hit distance $t$, surface normal $\mathbf{n}$, and material properties, or a miss if the ray escapes [G].

**Data Structures**
*   **Ray Interval List**: For CSG operations, each primitive returns a list of intervals $[t_{\text{enter}}, t_{\text{exit}}]$ along the ray where the ray is inside the primitive [S1, unofficial]. To satisfy device constraints (no dynamic allocation, no recursion), these lists have a fixed maximum length per ray [S1, unofficial].
*   **Bounding Boxes**: Each primitive or sub-expression has an axis-aligned bounding box (AABB) [S1, unofficial]. For mesh SDFs, these are the leaf boxes of the BVH [S1, unofficial]. For procedural modifiers (e.g., Offset), the box is grown by the modifier's distance [S1, unofficial].

**Algorithm Steps**
1.  **Primitive Classification**: Determine if the current primitive or sub-expression supports a closed-form ray intersection or BVH traversal [S1, unofficial].
    *   **Ray-Form Primitives**: Analytic shapes (sphere, box, cylinder, cone, torus) and mesh SDFs [S1, unofficial].
    *   **Sphere-Trace Primitives**: Smooth blends, Offset, Annular, Blur, Mollify, Elongate, Repeat, and NotADistance shapes [S1, unofficial].
2.  **Ray Query for Ray-Form Primitives**:
    *   For analytic shapes, compute the intersection analytically [S1, unofficial].
    *   For mesh SDFs, perform a BVH ray traversal using Möller–Trumbore tests against `TriangleSoA` leaves [S1, unofficial]. This uses the existing packed BVH without building a new acceleration structure [S1, unofficial].
    *   Return the hit distance $t$, normal $\mathbf{n}$, and entry/exit status [S1, unofficial].
3.  **CSG Combination via Ray Intervals**:
    *   For CSG operations (Union, Intersection, Difference, Complement), combine the ray intervals from child primitives by walking crossings in order [S1, unofficial].
    *   Affine maps transform the ray $\mathbf{o}, \mathbf{d}$ instead of the query point, ensuring exactness without distance evaluation [S1, unofficial].
4.  **Sphere Tracing for Non-Ray-Form Sub-Expressions**:
    *   If a sub-expression has no ray form, sphere trace only within its bounding box [S1, unofficial].
    *   Initialize $t$ to the entry distance of the bounding box [G].
    *   Evaluate the SDF $f(\mathbf{p})$ at $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
    *   Step: $t \leftarrow t + f(\mathbf{p})$ [G].
    *   Terminate if $f(\mathbf{p}) < \epsilon$ (hit) or $t$ exceeds the box exit distance (miss) [G].
5.  **Shading**: Compute lighting, shadows, and ambient occlusion [S1, unofficial]. Shadows and AO use short ray queries; soft shadows require multiple shadow rays or a sphere-traced penumbra [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def min(self): return min(self.x, self.y, self.z)
    def max(self): return max(self.x, self.y, self.z)

def normalize(v):
    s = (v.x**2 + v.y**2 + v.z**2)**0.5
    return Vec3(v.x/s, v.y/s, v.z/s)

def hybrid_trace(ray_o, ray_d, scene, ray_min_t, ray_max_t, max_intervals=64):
    # ray_o, ray_d: origin and normalized direction vector
    # scene: primitive or CSG node with bounding_box(), supports_ray_query(), ray_intersect(), sdf()
    # Returns (t, normal) or None for miss
    if scene.supports_ray_query():
        hit = scene.ray_intersect(ray_o, ray_d, ray_min_t, ray_max_t)
        if hit is not None:
            return hit
        if hasattr(scene, 'children'):
            intervals = combine_intervals(scene.children, ray_o, ray_d, ray_min_t, ray_max_t, max_intervals)
            return process_intervals(intervals, ray_o, ray_d, ray_min_t, ray_max_t)
        return None

    bbox = scene.bounding_box()
    t_min, t_max = ray_box_intersect(ray_o, ray_d, bbox)
    if t_min > ray_max_t or t_max < ray_min_t:
        return None

    t = max(t_min, ray_min_t)
    while t < t_max and t < ray_max_t:
        p = ray_o + t * ray_d
        d = scene.sdf(p)
        if d < 1e-3:
            return (t, compute_normal(scene, p))
        t += d
    return None

def combine_intervals(children, ray_o, ray_d, ray_min_t, ray_max_t, max_len):
    intervals = []
    for child in children:
        hit = child.ray_intersect(ray_o, ray_d, ray_min_t, ray_max_t)
        if hit is not None:
            intervals.append([hit.t, hit.t + hit.depth])
    return merge_intervals(intervals, max_len)

def ray_box_intersect(o, d, bbox):
    t1 = (bbox.min - o) / d
    t2 = (bbox.max - o) / d
    t_enter = max(min(t1), min(t2))
    t_exit = min(max(t1), max(t2))
    return t_enter, t_exit

def merge_intervals(intervals, max_len):
    if not intervals: return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for curr in intervals[1:]:
        if curr[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], curr[1])
        else:
            merged.append(curr)
    return merged[:max_len]

def process_intervals(intervals, ray_o, ray_d, ray_min_t, ray_max_t):
    for t_start, t_end in intervals:
        if t_start <= ray_max_t:
            return (t_start, None)
    return None

def compute_normal(scene, p):
    eps = 1e-4
    f = scene.sdf
    return normalize(Vec3(
        f(p + Vec3(eps, 0, 0)) - f(p - Vec3(eps, 0, 0)),
        f(p + Vec3(0, eps, 0)) - f(p - Vec3(0, eps, 0)),
        f(p + Vec3(0, 0, eps)) - f(p - Vec3(0, 0, eps))
    ) / (2 * eps))
```

**Parameters**
*   **Maximum Interval List Length**: Fixed to stay within device constraints (no allocation, no recursion) [S1, unofficial].
*   **Mesh Leaf Triangle Count**: Capped at $\le 128$ triangles in tested scenes to balance BVH traversal cost and sphere tracing fallback [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Sharp CSG**: For sharp CSG, the surface lies on the primitives' surfaces [S1, unofficial]. Bounding boxes must cover the mesh's leaf boxes plus any analytic shapes (like cylinders) where the surface is deep inside the mesh and not reached by leaf boxes [S1, unofficial].
*   **Procedural Growth**: Smooth blends and offsets grow the bounding boxes, potentially increasing the sphere tracing volume [S1, unofficial].
*   **Performance**: Sphere tracing near the surface requires many closest-point searches, especially for grazing rays, which can be costly [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Hybrid is approximately 2x faster than pure sphere tracing for mesh scenes, but pure ray tracing is significantly faster (e.g., 17 ms vs 1006 ms for sphere tracing in the tunnel scene) [S1, unofficial].
*   **Memory Complexity**: Fixed-size interval lists per ray to avoid dynamic allocation, with no new acceleration structures for mesh SDFs as it reuses existing BVHs [S1, unofficial].
*   **Measured Performance**: Tunnel scene (960x960, 2x2 SS, RTX 3080 Ti) yields 1006 ms for sphere tracing, 488 ms for hybrid (mesh leaves $\le 128$), and 17 ms for pure ray tracing [S1, unofficial]. Correctness: Hybrid agrees with pure ray tracing to 39 dB PSNR; differing pixels (2%) are due to shading differences (vertex normals vs distance-gradient normals) [S1, unofficial].
*   **Strengths**: Retains SDF flexibility for procedural shapes while accelerating standard primitives; device-capable from the start [S1, unofficial].
*   **Limitations**: Not as fast as pure ray tracing for simple primitives; sphere tracing fallback can be slow for grazing rays or complex procedural shapes [S1, unofficial].

## Background
The method was proposed in the context of the EBGeometry library to optimize sphere-traced rendering of shapes and tapes [S1, unofficial]. It addresses the performance bottleneck of sphere tracing for mesh SDFs by leveraging existing BVH structures and exact ray queries where possible [S1, unofficial].

## Sources
[S1] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
