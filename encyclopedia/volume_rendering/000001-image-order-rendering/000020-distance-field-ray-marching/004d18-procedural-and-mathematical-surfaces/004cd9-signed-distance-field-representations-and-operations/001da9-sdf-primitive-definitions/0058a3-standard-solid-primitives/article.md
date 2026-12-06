# Standard Solid Primitives


## Overview
Standard Solid Primitives provide exact, closed-form Signed Distance Functions (SDFs) for canonical geometric shapes, enabling efficient distance-field ray marching without explicit mesh tessellation [S1, unofficial]. Unlike [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md), which focuses on the geometric properties of conic sections, this family emphasizes the practical implementation of exact distance bounds for spheres, boxes, tori, and their combinations, guaranteeing that sphere tracing steps do not overshoot surfaces [S1, unofficial].

## Shared principles
The family operates on the principle that a scene is defined by a scalar field $f(\mathbf{p})$ where the zero-level set $f(\mathbf{p}) = 0$ represents the surface [G]. For sphere tracing to be valid, the function must satisfy the Lipschitz condition with constant 1, ensuring $|f(\mathbf{p}_1) - f(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ . This guarantees that the value $f(\mathbf{p})$ is a safe lower bound on the distance to the surface, allowing the ray marcher to step forward by exactly $f(\mathbf{p})$ without tunneling .

Composition is achieved through Boolean operations on the distance values:
*   **Union**: $f_{\text{union}}(\mathbf{p}) = \min(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md).
*   **Intersection**: $f_{\text{intersect}}(\mathbf{p}) = \max(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md).
*   **Subtraction**: $f_{\text{sub}}(\mathbf{p}) = \max(-f_1(\mathbf{p}), f_2(\mathbf{p}))$ [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md).

Transformations are applied by mapping the query point $\mathbf{p}$ into the local coordinate space of the primitive using the inverse transformation matrix $M^{-1}$ before evaluation .

### Formulas
The general definition for a shape centered at the origin with radius $r$ is $d(\mathbf{p}) = \|\mathbf{p}\| - r$ . Specific primitives are defined as follows :

*   **Sphere:** Center $\mathbf{c}$, radius $r$.
    $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
*   **Box (AABB):** Half-extents $\mathbf{b} = (b_x, b_y, b_z)$, centered at origin.
    $$ \mathbf{d} = |\mathbf{p}| - \mathbf{b} $$
    $$ d(\mathbf{p}) = \|\max(\mathbf{d}, 0)\| + \min(\max(\mathbf{d}_x, \max(\mathbf{d}_y, \mathbf{d}_z)), 0) $$
    *Note: A cheaper, non-exact approximation is $\max(|\mathbf{p}| - \mathbf{b})$ .*
*   **Cylinder (Infinite):** Axis-aligned with Y, radius $r$.
    $$ d(\mathbf{p}) = \sqrt{p_x^2 + p_z^2} - r $$
*   **Cylinder (Capped):** Radius $r$, half-height $h$.
    $$ d_x = \sqrt{p_x^2 + p_z^2} - r, \quad d_y = |p_y| - h $$
    $$ d(\mathbf{p}) = \min(\max(d_x, d_y), 0) + \|\max(d_x, d_y, 0)\| $$
*   **Cone:** Radius $r$, height $h$, axis-aligned with Y. Let $\phi = \arctan(r/h)$.
    $$ d(\mathbf{p}) = \max(\sqrt{p_x^2 + p_z^2}\cos(\phi) - |p_y|\sin(\phi), \max(p_y - h, -p_y)) $$
    *Implementation detail: Requires checking distance to tip and base ring if the projection falls outside the mantle .*
*   **Plane:** Normal $\mathbf{n}$ (unit length), offset $d_{\text{offset}}$.
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} + d_{\text{offset}} $$
*   **Torus:** Major radius $R_{\text{out}}$, tube radius $R_{\text{in}}$.
    $$ d(\mathbf{p}) = \sqrt{(\sqrt{p_x^2 + p_z^2} - R_{\text{out}})^2 + p_y^2} - R_{\text{in}} $$
*   **Capsule:** Endpoints $\mathbf{a}, \mathbf{b}$, radius $r$.
    $$ \mathbf{ab} = \mathbf{b} - \mathbf{a} $$
    $$ t = \text{clamp}\left(\frac{(\mathbf{p} - \mathbf{a}) \cdot \mathbf{ab}}{\|\mathbf{ab}\|^2}, 0, 1\right) $$
    $$ d(\mathbf{p}) = \|\mathbf{a} + t\mathbf{ab} - \mathbf{p}\| - r $$

### Pseudocode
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
            return -1.0, None
        t += d
    return -1.0, None
```

## Subtopics

### [Signed Distance Field (SDF) Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md)
A method for representing 3D geometry using analytical scalar functions that return the shortest Euclidean distance from a query point $\mathbf{p}$ to the surface of a canonical shape, with a sign indicating whether the point is inside (negative) or outside (positive) the shape. It solves the problem of defining complex scene geometry without explicit mesh tessellation, replacing discrete triangle lists with continuous, closed-form algebraic solutions for primitives like spheres, boxes, and tori. Unlike [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md), which focuses on the geometric properties of conic sections, SDF primitives provide exact distance bounds required for safe sphere tracing in ray marching.

### [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md)
Provides closed-form Signed Distance Functions (SDFs) for standard solid modeling primitives, including the plane, sphere, cylinder, cone, and torus. These functions compute the exact Euclidean distance from a query point to the surface of the primitive, enabling valid sphere tracing in volume rendering and constructive solid geometry (CSG). Unlike general implicit surface solvers, these methods offer high efficiency and analytical precision, serving as the foundational building blocks for complex scene composition.

### Cylindrical SDF Primitives
A technique for rendering implicit geometry defined by SDFs using ray marching, specifically for cap cylinder shapes [S1, unofficial]. The `capCylinder` function computes the distance as $d = \text{abs}(\text{vec2f}(\text{length}(p.yz), p.x)) - \text{vec2}(r, h)$, returning $\min(\max(d.x, d.y), 0.) + \text{length}(\max(d, \text{vec2f}(0.)))$ [S1, unofficial]. Nested cylinder calculations are used for complex lighting or structural details, such as calculating outer and inner cylinder distances and returning a boolean-like SDF via $\max(-d_1, d_2)$ [S1, unofficial]. Normals are calculated using finite differences with $h=0.001$ and kernel $k=\text{vec2f}(1, -1)$ [S1, unofficial]. Ray marching initializes $d = \text{map}(pp)$, $t = \text{abs}(d)$, and loops while counter < 30 and $d > 0.001$, updating $d = \text{map}(pp + t \times \text{rayReflect})$ and $t += \text{abs}(d)$, stepping $pp$ if $d \le 0.01$ [S1, unofficial]. Parameters include `OUTER_RADIUS` (0.4255), `INNER_RADIUS` (0.385), and `LIGHT_POS` (0.035) [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
