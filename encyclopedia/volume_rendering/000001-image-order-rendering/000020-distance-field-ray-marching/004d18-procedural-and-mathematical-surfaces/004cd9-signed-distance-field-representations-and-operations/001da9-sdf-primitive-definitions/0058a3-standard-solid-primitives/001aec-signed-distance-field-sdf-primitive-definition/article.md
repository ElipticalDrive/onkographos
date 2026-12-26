# Signed Distance Field (SDF) Primitive Definition

Also called: SDF Function, SDF Shapes, Signed Distance Field (SDF), Signed Distance Function (SDF), Signed Distance Function Primitives

## Overview

A Signed Distance Field (SDF) Primitive Definition is a method for representing geometric surfaces as the zero-level set of a scalar function $d(\mathbf{p})$ that returns the exact Euclidean distance from a query point $\mathbf{p}$ to the nearest surface [S1, S3, S8, S9, unofficial]. It solves the problem of defining complex 3D geometry for rendering and collision detection using analytical closed-form expressions rather than polygonal meshes or voxel grids [S10, unofficial][S18]. Unlike [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md), which provides approximations for general quadric surfaces, SDF primitives provide exact distances for standard shapes (spheres, boxes, tori) and their Boolean combinations, enabling efficient sphere tracing in ray marching [G].

## How it works

**Inputs and Outputs**
*   **Input:** A 3D query point $\mathbf{p} = (x, y, z)$ in local space, and primitive parameters (e.g., radius, half-extents) [G].
*   **Output:** A scalar float $d$. If $d < 0$, $\mathbf{p}$ is inside the object; if $d = 0$, $\mathbf{p}$ is on the surface; if $d > 0$, $\mathbf{p}$ is outside. The magnitude $|d|$ is the shortest distance to the surface [S3, S9, S17, unofficial].

**Data Structures**
Common structures include:
*   Sphere: radius $r$, center $\mathbf{c}$ [S15, unofficial].
*   Box: position $\mathbf{p}_{box}$, half-extents $\mathbf{b}$ [S15, unofficial].
*   Cylinder: radius $r$, half-height $h$, center $\mathbf{c}$ [S15, unofficial].
*   Torus: major radius $R_{out}$, minor radius $R_{in}$ [S15, unofficial].
*   Plane: normal $\mathbf{n}$, offset $d_{offset}$ [S15, unofficial].

**Numbered Steps**
1.  **Transform:** If the primitive is not at the origin or aligned with axes, transform the query point $\mathbf{p}$ into the primitive's local space using the inverse of the world transformation matrix $M^{-1}$ [G].
2.  **Compute Local Distance:** Evaluate the analytical SDF formula for the specific primitive shape using the transformed point $\mathbf{p}_{local}$ [S3, S12, unofficial].
3.  **Return Result:** Return the scalar distance value $d$ [S18].

**Formulas**
The following formulas assume the primitive is centered at the origin with the Y-axis as 'up' [S7, S14, unofficial].

*   **Sphere:**
    $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
    Where $\mathbf{c}$ is the center and $r$ is the radius [S12, S15, unofficial]. For a unit sphere at the origin: $d(\mathbf{p}) = \sqrt{x^2 + y^2 + z^2} - 1$ [S8, unofficial].

*   **Box (Exact):**
    $$ \mathbf{d} = |\mathbf{p}| - \mathbf{b} $$
    $$ d(\mathbf{p}) = \|\max(\mathbf{d}, 0)\| + \min(\max(d_x, \max(d_y, d_z)), 0) $$
    Where $\mathbf{b}$ is the half-extent vector [S7, S15, unofficial].
    *Cheap Box (Overestimates corners):* $d(\mathbf{p}) = \max(|\mathbf{p}| - \mathbf{b})$ [S7, unofficial].

*   **Cylinder (Infinite):**
    $$ d(\mathbf{p}) = \|\mathbf{p}_{xz}\| - r $$
    Where $\mathbf{p}_{xz} = (x, z)$ [S15, unofficial].

*   **Cylinder (Capped):**
    $$ d_x = \|\mathbf{p}_{xz}\| - r, \quad d_y = |y| - h $$
    $$ d(\mathbf{p}) = \min(\max(d_x, d_y), 0) + \sqrt{\max(d_x, 0)^2 + \max(d_y, 0)^2} $$
    Where $h$ is the half-height [S15, unofficial].

*   **Torus:**
    $$ \mathbf{q} = (\|\mathbf{p}_{xz}\| - R_{out}, y) $$
    $$ d(\mathbf{p}) = \|\mathbf{q}\| - R_{in} $$
    Where $R_{out}$ is the major radius and $R_{in}$ is the minor radius [S7, S15, unofficial].

*   **Cone:**
    Let $\phi = \arctan(r/h)$.
    $$ d(\mathbf{p}) = \max(\sqrt{x^2+z^2}\cos(\phi) - |y|\sin(\phi), \max(y-h, -y)) $$
    [S15, unofficial]. More detailed implementation handles tip and base ring distances explicitly [S7, S14, unofficial].

*   **Plane:**
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} + d_{offset} $$
    Where $\mathbf{n}$ is the normalized normal vector [S7, S15, unofficial].

*   **Capsule (Line Segment):**
    $$ d(\mathbf{p}) = \text{dist}(\mathbf{p}, \text{segment } \mathbf{a}, \mathbf{b}) - r $$
    Where $\text{dist}$ is the distance to the closest point on the line segment defined by endpoints $\mathbf{a}$ and $\mathbf{b}$ [S7, S14, unofficial].

*   **Generalized Distance Function (GDF):**
    Uses a set of normalized vectors $\mathbf{v}_i$ (e.g., 19 vectors including axes and golden ratio directions) [S7, S14, unofficial].
    $$ d(\mathbf{p}) = \left( \sum_{i} |\mathbf{p} \cdot \mathbf{v}_i|^e \right)^{1/e} - r $$
    For sharp edges, $e \to \infty$ (max operator) [S7, S14, unofficial].

**Parameters**
*   **Smoothing Constant ($k$):** Used in smooth minimum blending (e.g., $k=0.2$) [S12, unofficial].
*   **Gradient Step ($\epsilon$):** Used for normal approximation (e.g., $0.0001$) [S12, unofficial].
*   **Golden Ratio ($\Phi$):** $\frac{\sqrt{5}+1}{2}$, used in GDF vector generation [S14, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def abs_vec(v):
    return (abs(v[0]), abs(v[1]), abs(v[2]))

def max_vec(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))

def min_vec(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    l = length(v)
    if l == 0: return (0,0,0)
    return (v[0]/l, v[1]/l, v[2]/l)

def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def sdf_sphere(p, center, radius):
    """Returns distance to sphere surface. Negative inside."""
    return length((p[0]-center[0], p[1]-center[1], p[2]-center[2])) - radius

def sdf_box(p, half_extents):
    """Returns exact distance to box surface."""
    d = abs_vec(p)
    d = (d[0] - half_extents[0], d[1] - half_extents[1], d[2] - half_extents[2])
    q = max_vec(d, (0,0,0))
    r = min_vec(d, (0,0,0))
    return length(q) + min(r[0], max(r[1], r[2]))

def sdf_torus(p, major_radius, minor_radius):
    """Returns distance to torus surface."""
    q = (length((p[0], p[2])) - major_radius, p[1])
    return length(q) - minor_radius

def sdf_cylinder_capped(p, radius, half_height):
    """Returns distance to capped cylinder along Y axis."""
    dx = length((p[0], p[2])) - radius
    dy = abs(p[1]) - half_height
    inside = min(max(dx, dy), 0)
    outside = math.sqrt(max(dx, 0)**2 + max(dy, 0)**2)
    return inside + outside

def sdf_plane(p, normal, offset):
    """Returns distance to plane. Normal must be normalized."""
    return dot(p, normal) + offset

def sdf_union(d1, d2):
    """Boolean union of two SDFs."""
    return min(d1, d2)

def sdf_intersection(d1, d2):
    """Boolean intersection of two SDFs."""
    return max(d1, d2)

def sdf_difference(d1, d2):
    """Boolean difference (A - B)."""
    return max(d1, -d2)

def sdf_smooth_union(d1, d2, k):
    """Smooth boolean union."""
    h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0, 1)
    return (d2 * (1 - h) + d1 * h) - k * h * (1 - h)

def sdf_normal(p, sdf_func, epsilon=0.0001):
    """Approximate normal using finite differences."""
    d = sdf_func(p)
    n = (
        sdf_func((p[0] + epsilon, p[1], p[2])) - d,
        sdf_func((p[0], p[1] + epsilon, p[2])) - d,
        sdf_func((p[0], p[1], p[2] + epsilon)) - d
    )
    return normalize(n)
```

**Edge Cases and Pitfalls**
*   **Lipschitz Condition:** The SDF must satisfy the Lipschitz condition with constant 1 ($|d(\mathbf{p}_1) - d(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$) to guarantee safe ray marching steps [G].
*   **Non-Uniform Scaling:** Standard SDFs do not support non-uniform scaling directly because it breaks the Euclidean distance property [G].
*   **GDF Performance:** Loops in Generalized Distance Functions (e.g., for icosahedrons) may fail to unroll on certain GPU drivers (e.g., Nvidia 350.12), causing slowdowns [S7, S14, unofficial].
*   **Approximations:** Functions like `fBlob` are not correct distance bounds and should not be used for sphere tracing [S7, S14, unofficial].
*   **Arbitrary Meshes:** Not every shape has a closed-form SDF. Arbitrary meshes require approximate SDFs (e.g., baked into 3D textures or generated via BVH traversal) [S17, unofficial].

## Subtopics

### [SDF Primitives & Operations](1075-sdf-primitives-operations.md)
Defines atomic geometric shapes and operators (union, intersection, difference) to construct complex procedural geometry. Distinguished from domain manipulation operators by defining base geometry rather than transforming space, and from Quadric SDFs by providing exact distances for standard shapes.

### [SDF Transformation](1086-sdf-transformation.md)
Applies geometric transformations (rotation, translation, scaling) by manipulating query point coordinates before evaluation. Handles inverse-application strategy and distance compensation for non-isometric transforms, unlike general spatial transforms.

### [k-SDF](9530-k-sdf.md)
A representation for real-time view synthesis of fuzzy geometries using $k$ lightweight mesh shells. It bounds sampling locations per ray ($3 \le k \le 9$) and uses rasterization to find samples, enabling real-time rendering on low-cost smartphones without sorting.

### [SDF Representation DOP](12996-sdf-representation-dop.md)
Creates an SDF from geometry for fast inside/outside testing in collision detection. Supports multiple construction modes including ray intersection and laser scanning.

### SDF Grid Modeling
A float grid where active values describe the distance to a surface (negative inside, positive outside) [S19, unofficial]. It allows for efficient boolean operations with smooth transitions and smoothing via mean nodes, which are difficult to perform on meshes [S19, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(1)$ per primitive evaluation. Complex scenes composed of $N$ primitives require $O(N)$ evaluations per ray step [G].
*   **Memory Complexity:** $O(1)$ for primitive definitions. No mesh or voxel storage required for the geometry itself [G].
*   **Performance:** Sphere tracing converges quadratically near surfaces. Exact SDFs guarantee no surface is closer than $d(\mathbf{p})$, preventing tunneling [S9, S17, unofficial].
*   **Strengths:** Resolution-independent geometry, easy boolean composition, compact representation [S1, S10, unofficial][S18].
*   **Limitations:** No closed-form SDF exists for arbitrary meshes; non-uniform scaling is difficult; sharp discontinuities in boolean operations can cause artifacts in shading if not smoothed [S12, S17, unofficial].
*   **When to Use:** Procedural rendering, ray marching, collision detection, and scenes requiring dynamic boolean composition [S1, S10, unofficial][S18].
*   **When Not to Use:** When exact representation of arbitrary scanned meshes is required without approximation [S17, unofficial].

## Background

Signed Distance Functions are the most commonly used implicit surface representation [S1, unofficial]. They are used in volumetric fusion for 3D scanning [S1, unofficial], neural rendering to learn geometry [S6], and procedural graphics for real-time ray marching [S2, S8, unofficial]. The method relies on the zero-level set of the function to define the surface [S6].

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
