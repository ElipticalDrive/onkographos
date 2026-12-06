# Distance to Natural Quadrics

Also called: Natural Quadrics SDF, SDF for Natural Quadrics

## Overview
Distance to Natural Quadrics computes the exact Euclidean signed distance from a query point $\mathbf{p}$ to the surfaces of standard geometric primitives (spheres, cylinders, cones, tori, planes, and boxes) [S2][S4, unofficial]. It solves the primitive distance query required for distance-field ray marching (sphere tracing) and Constructive Solid Geometry (CSG) operations [G]. It is distinguished from [Distance to Superquadrics](1561-distance-to-superquadrics.md) by its reliance on the standard Euclidean $L_2$ norm, which yields closed-form algebraic solutions for these specific shapes, whereas superquadrics generalize these forms using $L_p$ norms [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Query point $\mathbf{p} = (p_x, p_y, p_z)$ in local object space; primitive-specific parameters (radii, dimensions, normals) [G].
*   **Output:** Scalar signed distance $d(\mathbf{p})$. $d < 0$ indicates the point is inside the volume; $d > 0$ indicates the point is outside; $d = 0$ is on the surface [S3, unofficial].

**Data Structures:**
No persistent data structures are required. The computation is stateless and evaluates directly from input coordinates and parameters [G].

**Numbered Steps:**
1.  Transform the query point $\mathbf{p}$ into the primitive's local coordinate space using the inverse transformation matrix $M^{-1}$ if the primitive is not at the origin or axis-aligned [G].
2.  Evaluate the appropriate closed-form SDF formula based on the primitive type [G].
3.  Return the scalar distance value $d(\mathbf{p})$ [G].

**Formulas:**
The general definition for a shape centered at the origin with radius $r$ is $d(\mathbf{p}) = \|\mathbf{p}\| - r$ [S2]. Specific primitives are defined as follows:

1.  **Sphere:** Center $\mathbf{c}$, radius $r$ [S2].
    $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
    For a unit sphere at the origin: $d(\mathbf{p}) = \|\mathbf{p}\| - 1$ [S2].

2.  **Box (AABB):** Half-extents $\mathbf{b} = (b_x, b_y, b_z)$, centered at origin [S3, unofficial].
    $$ \mathbf{d} = |\mathbf{p}| - \mathbf{b} $$
    $$ d(\mathbf{p}) = \|\max(\mathbf{d}, 0)\| + \min(\max(\mathbf{d}_x, \max(\mathbf{d}_y, \mathbf{d}_z)), 0) $$

3.  **Cylinder (Infinite):** Axis-aligned with Y, radius $r$ [S2][S3, unofficial].
    $$ d(\mathbf{p}) = \sqrt{p_x^2 + p_z^2} - r $$
    This is derived by projecting into the XZ-plane and measuring the distance to the unit circle [S2].

4.  **Cylinder (Capped):** Radius $r$, half-height $h$ [S1, unofficial].
    $$ d_x = \sqrt{p_x^2 + p_z^2} - r, \quad d_y = |p_y| - h $$
    $$ d(\mathbf{p}) = \min(\max(d_x, d_y), 0) + \|\max(d_x, d_y, 0)\| $$

5.  **Cone:** Base radius $r$, height $h$, axis-aligned with Y. Let $\phi = \arctan(r/h)$ [S1, unofficial][S2].
    $$ d(\mathbf{p}) = \max(\sqrt{p_x^2 + p_z^2}\cos(\phi) - |p_y|\sin(\phi), \max(p_y - h, -p_y)) $$

6.  **Plane:** Unit normal $\mathbf{n}$, offset $d_{\text{offset}}$ (distance from origin along $\mathbf{n}$) [S2].
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} + d_{\text{offset}} $$
    Alternatively defined as $d(\mathbf{p}) = \mathbf{n} \cdot (\mathbf{p} - \mathbf{p}_0)$, where $\mathbf{p}_0$ is a point on the plane [S2].

7.  **Torus:** Major radius $R_{\text{out}}$ (distance from center of tube to center of torus), minor radius $R_{\text{in}}$ (radius of the tube) [S4, unofficial].
    $$ d(\mathbf{p}) = \sqrt{(\sqrt{p_x^2 + p_z^2} - R_{\text{out}})^2 + p_y^2} - R_{\text{in}} $$
    This is evaluated as the distance from the point to the center circle of the tube [S2][S4, unofficial].

**Parameters:**
*   **Sphere:** Center $\mathbf{c}$, radius $r$ [G].
*   **Box (AABB):** Half-extents $\mathbf{b} = (b_x, b_y, b_z)$, centered at origin [G].
*   **Cylinder (Infinite):** Radius $r$, axis-aligned with Y [G].
*   **Cylinder (Capped):** Radius $r$, half-height $h$ [G].
*   **Cone:** Base radius $r$, height $h$, axis-aligned with Y [G].
*   **Plane:** Unit normal $\mathbf{n}$, offset $d_{\text{offset}}$ [G].
*   **Torus:** Major radius $R_{\text{out}}$, minor radius $R_{\text{in}}$. Typical values: $R_{\text{out}}=0.8, R_{\text{in}}=0.3$ [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Near the surface ($d \approx 0$), floating-point precision errors can cause jitter in ray marching. An epsilon threshold is required for termination [S3, unofficial].
*   **Transformations:** When using these primitives in world space, the query point $\mathbf{p}$ must be transformed into the primitive's local coordinate space using the inverse transformation matrix $M^{-1}$ before evaluation [G].
*   **Degenerate Input:** Zero-radius spheres or cylinders produce undefined distances; clamp radii to a minimum positive value [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def vec3_sub(v1, v2):
    return (v1[0]-v2[0], v1[1]-v2[1], v1[2]-v2[2])

def vec3_add(v1, v2):
    return (v1[0]+v2[0], v1[1]+v2[1], v1[2]+v2[2])

def vec3_scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def vec3_abs(v):
    return (abs(v[0]), abs(v[1]), abs(v[2]))

def vec3_max(v, s):
    return (max(v[0], s), max(v[1], s), max(v[2], s))

def vec3_min(v, s):
    return (min(v[0], s), min(v[1], s), min(v[2], s))

def vec3_max_component(v):
    return max(v[0], v[1], v[2])

def vec3_min_component(v):
    return min(v[0], v[1], v[2])

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def mix(a, b, t):
    return a + t * (b - a)

def sdf_sphere(p, center, radius):
    return length(vec3_sub(p, center)) - radius

def sdf_box(p, center, half_extents):
    p_local = vec3_sub(p, center)
    d = vec3_abs(p_local) - half_extents
    dist_outside = length(vec3_max(d, 0))
    dist_inside = vec3_min_component(vec3_min(d, 0))
    return dist_outside + dist_inside

def sdf_torus(p, major_radius, tube_radius):
    q = (length((p[0], p[2])) - major_radius, p[1])
    return length(q) - tube_radius

def sdf_cylinder_capped(p, radius, half_height):
    dx = length((p[0], p[2])) - radius
    dy = abs(p[1]) - half_height
    dist_outside = length(vec3_max((dx, dy, 0), 0))
    dist_inside = vec3_min_component(vec3_min((dx, dy, 0), 0))
    return dist_outside + dist_inside

def sdf_union(d1, d2):
    return min(d1, d2)

def sdf_intersection(d1, d2):
    return max(d1, d2)

def sdf_subtraction(d1, d2):
    return max(d1, -d2)

def sdf_smooth_union(d1, d2, k):
    h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return mix(d2, d1, h) - k * h * (1.0 - h)

def sphere_trace(origin, direction, scene_func, max_steps=64, max_dist=100.0, epsilon=0.001):
    t = 0.0
    for _ in range(max_steps):
        p = (origin[0] + t * direction[0], origin[1] + t * direction[1], origin[2] + t * direction[2])
        d = scene_func(p)
        if d < epsilon:
            return t, p
        if t > max_dist:
            return float('inf'), None
        t += d
    return float('inf'), None
```

## Subtopics

### [Distance to Superquadrics](1561-distance-to-superquadrics.md)
Generalizes natural quadrics using $L_p$ norms to create shapes with rounded, square, or pinched cross-sections. Choose this when non-Euclidean metrics are needed for blending or deformation.

### [Cylinder Signed Distance Function](2739-cylinder-signed-distance-function.md)
Computes the exact distance to a finite cylinder with flat, perpendicular caps. Choose this when specific cylindrical geometry with flat ends is required, distinct from the capped cylinder formula above which may imply different cap handling in some contexts, or when comparing against capsule SDFs.

### [Torus Signed Distance Function](2864-torus-signed-distance-function.md)
Computes the signed distance to a torus centered at the origin. Choose this for closed-loop toroidal topology, distinct from the general torus formula by its specific algebraic optimization for ray marching.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive evaluation [G]. The operations involve basic arithmetic, square roots, and absolute values [G].
*   **Memory Complexity:** $O(1)$. No auxiliary data structures are needed.
*   **Performance:** These closed-form solutions are highly efficient for real-time ray marching [S3, unofficial]. They are less efficient than specialized geometric intersection tests for simple primitives but are essential for higher-order constructions like blends and deformations [S2].
*   **Strengths:** Exact Euclidean distance guarantees valid sphere tracing steps without tunneling.
*   **Limitations:** Not suitable for non-Euclidean metric requirements (use Superquadrics for that). The Lipschitz constant must be 1 for sphere tracing; natural quadrics satisfy this [G].

## Background
Signed distance functions for standard solid modeling primitives were derived to aid in the implementation of sphere tracing and to serve as a tutorial for developing SDFs for other primitives [S2]. The concept of sphere tracing was introduced in early papers on antialiased ray tracing of implicit surfaces [S2]. The specific formulas for planes, spheres, cylinders, cones, and tori are standard results in computational geometry and implicit surface rendering [S2][S4, unofficial]. Superquadrics, which generalize these natural quadrics, were introduced by Barr in 1981 [S2].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S3] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S4] Introduction to Raymarching Distance Functions, https://observablehq.com/@gre/introduction-to-raymarching-distance-functions, fetched 2026-10-29 (unofficial)
