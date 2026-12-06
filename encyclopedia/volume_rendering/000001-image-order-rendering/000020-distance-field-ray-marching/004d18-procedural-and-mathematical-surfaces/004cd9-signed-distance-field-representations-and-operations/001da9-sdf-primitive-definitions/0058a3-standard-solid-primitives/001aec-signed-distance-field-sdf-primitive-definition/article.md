# Signed Distance Field (SDF) Primitive Definition

Also called: SDF Function, SDF Shapes, Signed Distance Field (SDF), Signed Distance Function (SDF), Signed Distance Function Primitives

## Overview

A Signed Distance Field (SDF) Primitive Definition is a mathematical function $f(\mathbf{p})$ that returns the shortest Euclidean distance from a query point $\mathbf{p}$ to the surface of a geometric primitive, with a sign indicating whether the point is inside (negative) or outside (positive) the shape [S1, S3, S8, S9, S10, S17, unofficial]. It serves as the atomic building block for procedural geometry in ray marching, replacing explicit mesh intersection tests with analytical distance queries [S2, S10, unofficial]. Unlike mesh-based representations or higher-order algebraic approximations, standard SDF primitives provide exact Euclidean distances with minimal computational cost, enabling the construction of complex scenes through composition [G]. It is distinguished from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by defining base geometry rather than transforming space, and from [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

## How it works

**Inputs and Outputs:**
*   **Input:** A 3D query point $\mathbf{p} = (p_x, p_y, p_z)$ in world or local space, and primitive-specific parameters (e.g., radius, center, half-extents) [S14, unofficial].
*   **Output:** A scalar float $d = f(\mathbf{p})$ representing the signed distance.

**Data Structures:**
Primitives are typically defined by simple structs or parameter tuples [S15, unofficial]. Common layouts include:
*   **Sphere:** Center $\mathbf{c}$ (vec3), Radius $r$ (float) [S15, unofficial].
*   **Box:** Center $\mathbf{c}$ (vec3), Half-extents $\mathbf{b}$ (vec3) [S15, unofficial].
*   **Cylinder:** Radius $r$ (float), Half-height $h$ (float) [S15, unofficial].
*   **Torus:** Major radius $R_{\text{out}}$ (float), Tube radius $R_{\text{in}}$ (float) [S15, unofficial].
*   **Plane:** Normal $\mathbf{n}$ (vec3, unit length), Offset $d_{\text{offset}}$ (float) [S15, unofficial].

**Method Steps:**
1.  **Transform Point (Optional):** If the primitive is not centered at the origin or aligned with axes, transform the query point $\mathbf{p}$ into the primitive's local coordinate space using the inverse transformation matrix $M^{-1}$ [S12, S14, unofficial].
2.  **Evaluate SDF:** Compute the analytical distance using the query point $\mathbf{p}$ (or its locally transformed equivalent if the primitive is not centered at the origin) [S3, S10, unofficial].
3.  **Return Result:** Return the scalar distance value $d$ [S18].

**Formulas:**
The general definition for a shape centered at the origin with radius $r$ is $d(\mathbf{p}) = \|\mathbf{p}\| - r$ [S3, S10, unofficial]. Specific primitives are defined as follows [S7, S14, S15, unofficial]:

*   **Sphere:** Center $\mathbf{c}$, radius $r$.
    $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
*   **Box (AABB):** Half-extents $\mathbf{b} = (b_x, b_y, b_z)$, centered at origin.
    $$ \mathbf{d} = |\mathbf{p}| - \mathbf{b} $$
    $$ d(\mathbf{p}) = \|\max(\mathbf{d}, 0)\| + \min(\max(d_x, \max(d_y, d_z)), 0) $$
    *Note: A cheaper, non-exact approximation is $\max(|\mathbf{p}| - \mathbf{b})$ [S7, S14, unofficial].*
*   **Cylinder (Infinite):** Axis-aligned with Y, radius $r$.
    $$ d(\mathbf{p}) = \sqrt{p_x^2 + p_z^2} - r $$
*   **Cylinder (Capped):** Radius $r$, half-height $h$.
    $$ d_x = \sqrt{p_x^2 + p_z^2} - r, \quad d_y = |p_y| - h $$
    $$ d(\mathbf{p}) = \min(\max(d_x, d_y), 0) + \|\max(d_x, d_y, 0)\| $$
*   **Cone:** Radius $r$, height $h$, axis-aligned with Y. Let $\phi = \arctan(r/h)$.
    $$ d(\mathbf{p}) = \max(\sqrt{p_x^2 + p_z^2}\cos(\phi) - |p_y|\sin(\phi), \max(p_y - h, -p_y)) $$
    *Implementation detail: Requires checking distance to tip and base ring if the projection falls outside the mantle [S7, S14, unofficial].*
*   **Plane:** Normal $\mathbf{n}$ (unit length), offset $d_{\text{offset}}$.
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} + d_{\text{offset}} $$
*   **Torus:** Major radius $R_{\text{out}}$, tube radius $R_{\text{in}}$.
    $$ d(\mathbf{p}) = \sqrt{(\sqrt{p_x^2 + p_z^2} - R_{\text{out}})^2 + p_y^2} - R_{\text{in}} $$
*   **Capsule:** Endpoints $\mathbf{a}, \mathbf{b}$, radius $r$.
    $$ \mathbf{ab} = \mathbf{b} - \mathbf{a} $$
    $$ t = \text{clamp}\left(\frac{(\mathbf{p} - \mathbf{a}) \cdot \mathbf{ab}}{\|\mathbf{ab}\|^2}, 0, 1\right) $$
    $$ d(\mathbf{p}) = \|\mathbf{a} + t\mathbf{ab} - \mathbf{p}\| - r $$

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
            return -1.0, None
        t += max(d, 0.0)
    return -1.0, None
```

**Parameters:**
*   **Smoothing Constant ($k$):** Used in smooth unions, typically $0.2$ [S12, unofficial].
*   **Gradient Step Size:** For normal approximation, typically $0.0001$ [S12, unofficial].
*   **Torus Radii:** Example values: Major $70$, Minor $15$ [S5, unofficial].
*   **Box Extents:** Example: $\text{vec3}(20, 20, 5)$ with radius $10$ [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Lipschitz Condition:** The function must satisfy the Lipschitz condition with constant 1 to guarantee that $f(\mathbf{p})$ is a safe lower bound on the distance, preventing ray tunneling [G].
*   **Non-Exact Bounds:** Some primitives like `fBlob` are not correct distance bounds and should be avoided for ray marching [S7, S14, unofficial].
*   **Performance:** Generalized Distance Functions (GDF) with variable exponents are slow and may cause driver loop unrolling issues on some hardware (e.g., Nvidia 350.12) [S7, S14, unofficial].
*   **Discontinuities:** Taking the min/max of two SDFs yields a sharp discontinuity in the derivative, which can affect shading smoothness [S12, unofficial].

## Subtopics

### [SDF Primitives & Operations](1075-sdf-primitives-operations.md)
SDF Primitives & Operations define the atomic geometric shapes and mathematical operators used to construct complex procedural geometry for ray marching. They represent geometry by evaluating the shortest distance from a query point to a surface, enabling efficient scene composition. Unlike mesh-based intersection tests or higher-order algebraic approximations, standard SDF primitives provide exact Euclidean distances with minimal cost, enabling the construction of complex scenes through composition [G]. They are distinguished from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by defining the base geometry rather than transforming space, and from [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

### [SDF Transformation](1086-sdf-transformation.md)
SDF Transformation is a technique for applying geometric transformations (rotation, translation, scaling, and deformation) to Signed Distance Field primitives by manipulating the query point coordinates before evaluating the distance function. It solves the problem of positioning, orienting, and scaling implicit surfaces without modifying the underlying primitive definitions or requiring mesh regeneration. Unlike [Spatial and nD transforms](3106-spatial-and-nd-transforms.md) which describe the general coordinate change, this method specifically details the inverse-application strategy and the necessary distance compensation for non-isometric transforms. It sets itself apart from [Uniform Scaling of SDFs](2394-uniform-scaling-of-sdfs.md) by handling general affine and non-linear deformations, though uniform scaling is a specific sub-case requiring distance multiplication.

### [k-SDF](9530-k-sdf.md)
k-SDF is a representation for real-time view synthesis of fuzzy geometries using $k$ lightweight, semi-transparent mesh shells rendered via rasterization in a fixed order, bounding the number of sampling locations per ray to a small range ($3 \le k \le 9$). It models implicit geometry as $k$ distinct signed distance fields combined with a view-dependent transparency field and a color field. Unlike [3D Gaussian Splatting](52-3d-gaussian-splatting.md) or [SMERF](53-smurf.md), it is sorting-free and bounds samples per ray, enabling real-time rendering on low-cost smartphones. Unlike [AdaptiveShells](54-adaptive-shells.md), it learns multiple SDFs and finds sampling locations via rasterization using 2D textures rather than volume rendering.

### [SDF Representation DOP](12996-sdf-representation-dop.md)
The SDF Representation DOP creates a signed distance field from geometry to enable fast inside/outside testing for collision detection. It supports multiple construction modes, including ray intersection and laser scanning, to handle various geometry types and watertightness requirements.

### SDF Grid Modeling
SDF Grid Modeling uses a float grid where active values describe the distance to a surface [S19, unofficial]. Negative values are on the inside and positive on the outside, and the surface is where the values are zero [S19, unofficial]. SDF grids allow for efficient boolean operations with smooth transitions, which are hard to perform on meshes [S19, unofficial]. The SDF Grid Mean node is used to smooth an SDF grid [S19, unofficial].

## Operating characteristics

**Time and Memory Complexity:**
*   **Time:** $O(1)$ per primitive evaluation. The cost is dominated by the number of arithmetic operations (sqrt, dot product, max/min) [G].
*   **Memory:** $O(1)$ per primitive instance. No mesh data or BVH traversal is required [S17, unofficial].

**Measured Performance:**
*   Exact SDF primitives speed up the ray marching process and improve accuracy compared to traditional mesh intersection tests [S2, unofficial].

**Scaling:**
*   SDFs scale well with resolution-independent rendering [G]. The accuracy is determined by the ray marching step size and the precision of the distance function, not by polygon count [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Compact representation, easy composition via CSG, robust collision detection, smooth normals via gradient estimation [S1, S12, unofficial].
*   **Limitations:** Not every shape has a closed-form SDF (arbitrary meshes require approximations) [S17, unofficial]. Non-uniform scaling distorts distances, requiring compensation [S12, unofficial]. Sharp edges from min/max operations can cause shading artifacts [S12, unofficial].

**When to Use:**
*   Use for procedural geometry, ray marching, and collision detection where exact distance bounds are required [S1, S2, unofficial].
*   Do not use for highly complex, non-analytic geometry where no closed-form SDF exists [S17, unofficial].

## Background

**Origin:**
Signed Distance Functions are a common implicit function used to represent real surfaces, where the value at any point is the distance to the nearest surface [S3, unofficial]. They are widely used in 3D scanning techniques that use volumetric fusion to incrementally reconstruct surfaces [S1, unofficial]. Quilez's 'Modeling with Distance Functions' provides a collection of standard SDF implementations [S8, unofficial].

**History and Development:**
SDFs have been used in computer graphics for decades, initially for collision detection and then for procedural rendering [G]. The integration of SDFs with ray marching (sphere tracing) allows for efficient rendering of complex implicit surfaces without explicit mesh data [S2, S10, unofficial].

**Usage:**
SDFs are used in neural rendering to learn geometry, producing clearer and noise-free geometry compared to density fields [S6]. They are also used in 3D shaders to build scenes from procedural distance fields instead of editable polygon meshes [S18].

## Sources

[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S3] Implicit Functions and extracting an isosurface, https://gamedev.stackexchange.com/questions/85873/implicit-functions-and-extracting-an-isosurface, fetched 2026-10-26 (unofficial)
[S4] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S5] a1k0n/asciitracing, https://github.com/a1k0n/asciitracing, fetched 2026-10-26 (unofficial)
[S6] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S7] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S8] Ray Marching and Signed Distance Functions, https://github.com/guevara/read-it-later/issues/4535, fetched 2026-10-26 (unofficial)
[S9] Ray Marching: Signed Distance Fields, Sphere Tracing, and SDF Shading, https://tutorials.tektite.studio/ray-marching/, fetched 2026-10-27 (unofficial)
[S10] AJKKinney/Mandelbulb, https://github.com/AJKKinney/Mandelbulb, fetched 2026-10-27 (unofficial)
[S11] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S12] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1819/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S13] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S14] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S15] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S16] Signed Distance Fields - by Xor - GM Shaders, https://mini.gmshaders.com/p/sdf, fetched 2026-10-27 (unofficial)
[S17] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S18] 3D Shaders - Drambo Visual, https://www.beepstreet.com/drambo-visual/3d-shaders.html, fetched 2026-10-30
[S19] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
