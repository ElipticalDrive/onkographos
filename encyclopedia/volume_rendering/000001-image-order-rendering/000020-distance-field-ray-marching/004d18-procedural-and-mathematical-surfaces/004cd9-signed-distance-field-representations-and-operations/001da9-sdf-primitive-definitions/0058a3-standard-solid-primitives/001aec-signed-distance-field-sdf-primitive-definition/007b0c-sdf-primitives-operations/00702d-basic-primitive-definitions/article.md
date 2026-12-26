# Basic Primitive Definitions

Also called: Standard SDF Primitives, Analytical Distance Functions, Atomic SDFs

## Overview
Basic Primitive Definitions provide closed-form analytical Signed Distance Functions (SDFs) for simple geometric shapes, serving as the atomic building blocks for Constructive Solid Geometry (CSG) and complex procedural scenes in ray marching [S1, S5, S7, S9, unofficial]. They compute the exact Euclidean distance from a query point to the surface of a primitive, where the zero-level set defines the surface, negative values indicate the interior, and positive values indicate the exterior [G]. Unlike higher-order algebraic approximations or mesh-based intersection tests, these primitives offer exact solutions with minimal computational cost, enabling the construction of complex scenes through composition [G]. They are distinguished from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by defining the base geometry rather than transforming space, and from [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

## How it works
The method evaluates a scalar function $d(p)$ for a query point $p \in \mathbb{R}^3$ [S4, S5, S7, unofficial]. The inputs are the query point coordinates and the primitive's parameters (e.g., radius, half-extents) [S5, S11, unofficial]. The output is a single floating-point value representing the signed distance [S4, unofficial]. No complex data structures are required for the primitives themselves [S14, unofficial]. Transformations (translation, rotation, scale) are applied to the query point $p$ before evaluation or to the primitive's parameters [S4, S11, unofficial].

### Data Structures
*   **Point:** $p = (x, y, z)$, represented as a 3D vector [S5, S11, unofficial].
*   **Parameters:** Scalars or vectors defining size/position (e.g., $r$ for radius, $b$ for half-extents) [S5, S11, unofficial].

### Transformations
To place primitives in world space, the query point is transformed into the primitive's local coordinate system [S4, S11, unofficial]:
1.  **Translation:** $p' = p - c$, where $c$ is the center [S11, unofficial].
2.  **Rotation:** $p' = R^{-1} p$, where $R$ is the rotation matrix [S11, unofficial].
3.  **Uniform Scale:** $p' = p / s$, where $s$ is the scale factor [S11, unofficial]. The returned distance must be scaled back: $d_{world} = d_{local}(p') \times s$ [S11, unofficial].

### Primitive Formulas and Algorithms

#### Sphere
A sphere of radius $r$ centered at the origin [S1, S2, S6, S11, unofficial].
*   **Formula:** $d(p) = \|p\| - r$ [S1, S2, S6, S11, unofficial].
*   **Pseudocode:**
    ```python
    def sd_sphere(p: tuple, r: float) -> float:
        return (p[0]**2 + p[1]**2 + p[2]**2)**0.5 - r
    ```

#### Axis-Aligned Box (Cube)
An axis-aligned box centered at the origin with half-extents $b = (b_x, b_y, b_z)$ [S11, unofficial].
*   **Formula:** Let $q = |p| - b$. The distance is $\| \max(q, 0) \| + \min(\max(q_x, \max(q_y, q_z)), 0)$ [S2, S5, S6, S11, unofficial].
*   **Logic:** The term $\| \max(q, 0) \|$ computes the Euclidean distance to the corner/edge if outside. The term $\min(\max(q_x, \max(q_y, q_z)), 0)$ adds the negative distance to the nearest face if inside [S7, unofficial].
*   **Pseudocode:**
    ```python
    def sd_box(p: tuple, b: tuple) -> float:
        q = tuple(abs(p[i]) - b[i] for i in range(3))
        outside_dist = (max(q[0], 0.0)**2 + max(q[1], 0.0)**2 + max(q[2], 0.0)**2)**0.5
        inside_dist = min(max(q[0], max(q[1], q[2])), 0.0)
        return outside_dist + inside_dist
    ```

#### Plane
An infinite plane defined by a normalized normal vector $n$ and a scalar offset $d$ (distance from origin along $n$) [S11, unofficial]. The normal $n$ must be normalized [S3, unofficial].
*   **Formula:** $d(p) = p \cdot n + d$ [S3, S7, S11, unofficial]. In code, $n$ is often packed as a 4D vector where `n.w` stores the offset: `dot(p, n.xyz) + n.w` [S3, unofficial].
*   **Pseudocode:**
    ```python
    def sd_plane(p: tuple, n: tuple, d: float) -> float:
        return p[0]*n[0] + p[1]*n[1] + p[2]*n[2] + d
    ```

#### Torus
A torus in the XZ plane with major radius $R$ (distance from center of tube to center of torus) and minor radius $r$ (radius of the tube) [S9, unofficial].
*   **Formula:** Let $q = (\sqrt{p_x^2 + p_z^2} - R, p_y)$. The distance is $\|q\| - r$ [S1, S2, S7, S9, S11, unofficial].
*   **Pseudocode:**
    ```python
    def sd_torus(p: tuple, R: float, r: float) -> float:
        q_x = (p[0]**2 + p[2]**2)**0.5 - R
        q_y = p[1]
        return (q_x**2 + q_y**2)**0.5 - r
    ```

#### Cylinder (Capped)
A cylinder aligned with the Y-axis, radius $r$, and half-height $h$ [S11, unofficial].
*   **Formula:** Let $d = (|\sqrt{p_x^2 + p_z^2}| - r, |p_y| - h)$. The distance is $\min(\max(d_x, d_y), 0) + \| \max(d) \|$ [S7, S11, unofficial].
*   **Logic:** The formula combines the distance to the side walls and the caps [S7, unofficial].
*   **Pseudocode:**
    ```python
    def sd_cylinder(p: tuple, r: float, h: float) -> float:
        d_x = abs((p[0]**2 + p[2]**2)**0.5) - r
        d_y = abs(p[1]) - h
        return min(max(d_x, d_y), 0.0) + (max(d_x, 0.0)**2 + max(d_y, 0.0)**2)**0.5
    ```

#### Capsule
A capsule defined by endpoints $a, b$ and radius $r$ [S11, unofficial].
*   **Formula:** Let $ba = b - a$ and $pa = p - a$. Calculate parameter $h = \max(0, \min(1, \frac{pa \cdot ba}{ba \cdot ba}))$ [S7, S11, unofficial]. The closest point on the segment is $a + ba \cdot h$ [S7, unofficial]. The distance is $\|pa - ba \cdot h\| - r$ [S7, S11, unofficial].
*   **Pseudocode:**
    ```python
    def sd_capsule(p: tuple, a: tuple, b: tuple, r: float) -> float:
        ab = tuple(b[i] - a[i] for i in range(3))
        ap = tuple(p[i] - a[i] for i in range(3))
        ab_len_sq = sum(x*y for x, y in zip(ab, ab))
        if ab_len_sq < 1e-6:
            return (sum(x**2 for x in ap))**0.5 - r
        t = max(0.0, min(1.0, sum(x*y for x, y in zip(ap, ab)) / ab_len_sq))
        closest = tuple(a[i] + ab[i]*t for i in range(3))
        dist_vec = tuple(p[i] - closest[i] for i in range(3))
        return (sum(x**2 for x in dist_vec))**0.5 - r
    ```

#### Tetrahedron
A regular tetrahedron centered at the origin [S7, unofficial].
*   **Formula:** Let $md = \max(-p_x - p_y - p_z, p_x + p_y - p_z, -p_x + p_y + p_z, p_x - p_y + p_z)$. The distance is $md / \sqrt{3}$ [S7, unofficial].
*   **Pseudocode:**
    ```python
    def sd_tetrahedron(p: tuple) -> float:
        md = max(-p[0]-p[1]-p[2], p[0]+p[1]-p[2], -p[0]+p[1]+p[2], p[0]-p[1]+p[2])
        return md / (3.0**0.5)
    ```

#### Octahedron
An octahedron with size parameter $s$ [S5, unofficial].
*   **Formula:** $d = \frac{|x| + |y| + |z| - s}{\sqrt{3}}$ [S5, unofficial].
*   **Pseudocode:**
    ```python
    def sd_octahedron(p: tuple, s: float) -> float:
        return (abs(p[0]) + abs(p[1]) + abs(p[2]) - s) / (3.0**0.5)
    ```

#### CSG Operations
Basic primitives are combined using Boolean operations [S7, unofficial]:
*   **Union:** $d_{union} = \min(d_1, d_2)$ [S7, unofficial].
*   **Intersection:** $d_{int} = \max(d_1, d_2)$ [S7, unofficial].
*   **Subtraction:** $d_{sub} = \max(-d_1, d_2)$ [S7, unofficial].
*   **Smooth Union:** Blends two SDFs using parameter $k$. $h = \max(k - |d_1 - d_2|, 0) / k$. Result: $\min(d_1, d_2) - h^2 k 0.25$ [S7, unofficial].

#### L-Norm Approximations
For shapes with sharp corners (like a cube or torus with square cross-section), the L-norm can be used to approximate the distance [S8, unofficial]:
*   **Formula:** $len(v, n) = (|v_x|^n + |v_y|^n + |v_z|^n)^{1/n}$ [S8, unofficial].
*   **Example:** The L8 norm torus (`Torus88`) uses $n=8$ to approximate a torus with a square cross-section [S8, unofficial].

### Ray Marching Loop
To render these primitives, a ray marching loop evaluates the SDF along a ray $p(s) = o + s \cdot \hat{d}$ until convergence or maximum distance [S4, S7, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march(o: tuple, d: tuple, sdf_func, max_steps: int = 1000, max_dist: float = 100.0, eps: float = 1e-3) -> float:
    d_len = (d[0]**2 + d[1]**2 + d[2]**2)**0.5
    d_norm = tuple(x / d_len for x in d)
    t = 0.0
    for _ in range(max_steps):
        p = tuple(o[i] + d_norm[i] * t for i in range(3))
        dist = sdf_func(p)
        if dist < eps:
            return t
        if dist > max_dist:
            return float('inf')
        t += dist
    return float('inf')
```

### Edge Cases and Pitfalls
*   **Normalization:** Plane normals must be normalized for correct distance calculation [S3, unofficial].
*   **Inside/Outside:** The sign of the distance is critical for CSG operations and ray marching termination [S7, unofficial].
*   **Torus Inversion:** To render the interior of a torus as empty space (for tube effects), the SDF can be negated: $-(d_{ring} - r)$ [S13, unofficial]. This prevents "donut-hole" artifacts by ensuring ray marching only operates inside the tube cavity [S13, unofficial].
*   **Degenerate Capsules:** If endpoints $a$ and $b$ coincide, the denominator in the capsule parameter calculation becomes zero [G]. A guard clause returning the distance to the sphere at $a$ prevents division-by-zero errors [G].

## Subtopics

### [Polyhedral Primitives](2529-polyhedral-primitives.md)
Defines SDFs for convex polyhedra and prisms (e.g., octahedra, dodecahedra) using flat faces and sharp edges, differing from basic primitives by handling complex convex shapes rather than smooth or simple quadratic forms [G].

### [Arc Signed Distance Function](3922-arc-signed-distance-function.md)
Computes the signed distance to a 3D tube wrapping a circular arc, distinguished from capsules by its curved path and from torus by its limited angular aperture.

### [Basic Geometric Primitives](23026-basic-geometric-primitives.md)
Provides exact or approximate Euclidean distance functions for simple shapes like spheres, boxes, and planes, serving as atomic elements for CSG with low computational cost [G].

### Rhombic Triacontahedron SDF
A Signed Distance Function for a Rhombic Triacontahedron crystal shape, constructed by folding 3D space using specific "magic numbers" and directions multiple times [S12, unofficial].
*   **Magic Numbers:** $c = \cos(\pi/5)$, $s = \sqrt{0.75 - c^2}$ [S12, unofficial].
*   **Magic Direction:** $n = (-0.5, -c, s)$ [S12, unofficial].
*   **Algorithm:**
1.  $p = |p|$
2.  $p -= 2 \cdot \min(0, p \cdot n) \cdot n$
3.  $p.xy = |p.xy|$
4.  $p -= 2 \cdot \min(0, p \cdot n) \cdot n$
5.  $p.xy = |p.xy|$
6.  $p -= 2 \cdot \min(0, p \cdot n) \cdot n$
7.  Return $p.z - 1.0$ [S12, unofficial].

### Butterfly SDF Primitives
SDF functions for butterfly components: `sdWing` (flapping wings), `sdBody` (thorax/abdomen), and `sdAntenna` (antennae) [S14, unofficial].
*   **Wing:** Un-bends point to wing space, checks outline (two rounded triangles), and calculates thickness/camber to form a slab [S14, unofficial].
*   **Body:** Uses a parametric radius function based on normalized Z coordinate [S14, unofficial].
*   **Antenna:** Uses a quadratic bezier-like curve for the spine with varying radius [S14, unofficial].

### Death Star SDF Primitive
Constructs a Death Star shape using radii $r_a=5.0, r_b=2.0, d=6.0$, with optional rotation and offset [S15, unofficial].

### Spherical Signed Distance Field
A structure used to represent visibility by encoding the signed distance to the boundary of the occluded region in the sphere [S16, unofficial].

### Superellipsoid Primitives
Uses superellipsoids and a 'slice-27 grid' for geometry primitives, allowing rounded 3D shapes with customizable corners [S17, unofficial].
*   **Properties:** Corner distance (xyz), wall thickness, bounding box [S17, unofficial].
*   **Combination:** Voronoi style distance or advanced boolean intersections with material priority [S17, unofficial].
*   **Texturing:** Volumetric texturing in object space with UVW coordinates generated in meters [S17, unofficial].

### Dispatch-based SDF Primitive Evaluation
Dispatches SDF primitive evaluation based on an operation code (op code) [S18, unofficial]. Currently supports Sphere (code 0) by returning `point.truncate().length() - op_specific.floats[0]` [S18, unofficial]. Other codes trigger an error [S18, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive evaluation [G].
*   **Memory Complexity:** $O(1)$ per primitive [G].
*   **Performance:** Extremely fast, enabling real-time ray marching of complex scenes composed of many primitives [S5, S7, unofficial].
*   **Strengths:** Exact distances, no mesh intersection overhead, easy to compose via CSG, differentiable (useful for optimization) [G].
*   **Limitations:** Limited to specific shapes; complex organic shapes require many primitives or higher-order approximations [G].
*   **When to Use:** Ideal for hard-surface modeling, abstract scenes, and procedural generation where exact distance is required [G].
*   **When Not to Use:** For highly detailed organic models where a mesh or voxel representation might be more efficient or accurate [G].

## Background
Basic SDF primitives were popularized by Inigo Quilez in his article "Signed Distance Functions" (distfunctions.htm), which provided analytical solutions for common shapes [S9, S11, unofficial]. The technique is widely used in ray marching, a rendering method adapted from sphere tracing [S9, unofficial]. The field has been further developed by various researchers and artists, including those implementing these primitives in various graphics engines and shaders [S1, S3, S5, S7, S8, S12, S14, unofficial]. The use of SDFs for visibility representation and global illumination has also been explored in academic literature [S16, unofficial].

## Sources
[S1] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S2] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S3] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
[S4] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S5] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S6] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S7] 0gecco/csRaymarching, https://github.com/0gecco/csRaymarching, fetched 2026-10-27 (unofficial)
[S8] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S9] jk9g13/LaFortuna-SDF-Ray-marching, https://github.com/jk9g13/LaFortuna-SDF-Ray-marching, fetched 2026-10-27 (unofficial)
[S10] GPU Ray Marching Techniques, https://www.scribd.com/document/814069988/5-GPU-Ray-Marching, fetched 2026-10-28 (unofficial)
[S11] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S12] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S13] Add OpenGL GPU ray marching renderers for Intel HD Graphics 630 with Jump Flood Algorithm optimization, https://github.com/rhythmatician/phyllotaxis-torus/pull/1, fetched 2026-10-26 (unofficial)
[S14] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S15] agill-dev-0/SDF-ray-marcher, https://github.com/agill-dev-0/SDF-ray-marcher, fetched 2026-10-26 (unofficial)
[S16] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S17] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
[S18] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
