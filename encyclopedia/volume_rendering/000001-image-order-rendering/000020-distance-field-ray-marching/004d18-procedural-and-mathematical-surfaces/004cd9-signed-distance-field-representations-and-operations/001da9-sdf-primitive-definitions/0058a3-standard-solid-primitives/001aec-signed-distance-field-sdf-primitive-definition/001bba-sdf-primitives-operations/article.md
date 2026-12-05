# SDF Primitives & Operations

Also called: Implicit Shape Functions, Raycasting with SDFs, Raymarching with SDFs, Signed Distance Function (SDF) Primitives and Operators, Signed Distance Function Primitives

## Overview
SDF Primitives & Operations define the atomic geometric shapes and mathematical operators used to construct complex procedural geometry for ray marching [S8, unofficial]. They represent geometry by evaluating the shortest distance from a query point to a surface, enabling efficient scene composition [S1, S5, S7, S9, unofficial]. Unlike mesh-based intersection tests or higher-order algebraic approximations, standard SDF primitives provide exact Euclidean distances with minimal cost, enabling the construction of complex scenes through composition [G]. They are distinguished from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by defining the base geometry rather than transforming space, and from [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

## How it works

### Inputs and Outputs
**Inputs:**
1. Query point $\mathbf{p} \in \mathbb{R}^3$ (in local or world space, depending on the primitive) [G].
2. Primitive parameters (e.g., radius $r$, half-extents $\mathbf{b}$, normal $\mathbf{n}$) [G].
3. For composite operations: Signed distance values $d_A, d_B$ from child SDFs [G].

**Outputs:**
- A scalar float $d = f(\mathbf{p})$ representing the signed distance [G].
- $d < 0$: Point is inside the shape.
- $d = 0$: Point is on the surface.
- $d > 0$: Point is outside the shape.

### Data Structures
The implementation relies on standard vector and scalar types [G]. No complex data structures are required for the primitives themselves, though composite operations may use structs to hold child SDFs and parameters [G].

**Example Composite Structure (Union):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class UnionSDF:
    sdf1: SDF  # Child primitive 1
    sdf2: SDF  # Child primitive 2
```

### Standard Solid Primitives

#### Sphere
Parametrized by position $\mathbf{p}$ (center) and radius $r$ [S6, unofficial].
**Formula:**
$$d(\mathbf{p}) = \|\mathbf{p}\| - r$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere(p: Vec3, r: f32) -> f32:
    return length(p) - r
```

#### Box (AABB)
Parametrized by position $\mathbf{p}$ (center) and half-extents $\mathbf{b} = (b_x, b_y, b_z)$ [S6, unofficial].
**Formula:**
$$d(\mathbf{p}) = \|\max(|\mathbf{p}| - \mathbf{b}, 0)\| + \min(\max(p_x, \max(p_y, p_z)), 0)$$
where $|\mathbf{p}|$ is component-wise absolute value [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def box(p: Vec3, b: Vec3) -> f32:
    q = abs(p) - b
    q_max = max(q, 0.0)
    return length(q_max) + min(max(q.x, max(q.y, q.z)), 0.0)
```

#### Torus
Parametrized by position $\mathbf{p}$, major radius $R$, and minor radius $r$ [S6, unofficial]. The torus lies in the XY plane, centered at the origin [G].
**Formula:**
$$d(\mathbf{p}) = \|\vec{2}(\|\mathbf{p}_{xy}\| - R, p_z)\| - r$$
where $\mathbf{p}_{xy} = (p_x, p_y)$.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def torus(p: Vec3, R: f32, r: f32) -> f32:
    dist_xz = length(vec2(length(p.xy) - R, p.z))
    return dist_xz - r
```

#### Cylinder
Parametrized by position $\mathbf{p}$, height $h$, and radius $r$ [S6, unofficial]. The cylinder is aligned with the Y axis, centered at the origin [G].
**Formula:**
$$d(\mathbf{p}) = \max(\|\mathbf{p}_{xz}\| - r, |p_y| - h/2)$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cylinder(p: Vec3, h: f32, r: f32) -> f32:
    dist_xz = length(p.xz)
    return max(dist_xz - r, abs(p.y) - h / 2.0)
```

#### Plane
Parametrized by position $\mathbf{p}$ and normal vector $\mathbf{n}$ (unit length) [S6, unofficial]. The plane passes through the origin.
**Formula:**
$$d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n}$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plane(p: Vec3, n: Vec3) -> f32:
    return dot(p, n)
```

#### Cone
Parametrized by position $\mathbf{p}$, surface normal $\mathbf{c}$ (axis direction), and height $h$ [S6, unofficial]. Distance to the cone segment between apex and base requires projection and clamping [S2, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cone(p: Vec3, h: f32, r: f32) -> f32:
    # Standard capped cone aligned with Y axis, apex at origin, base at y=h, radius r
    q = vec3(length(p.xz), p.y)
    k1 = vec2(h, r)
    k2 = vec2(h * r / sqrt(h*h + r*r), r * r / sqrt(h*h + r*r))
    p1 = k1 * dot(q, k1) / dot(k1, k1)
    p2 = k2 * dot(q - k1, k2) / dot(k2, k2) - k1
    d = min(dot(q - p1, q - p1), dot(q - p2, q - p2))
    return sqrt(d) * sign(q.y)
```

#### Ellipsoid
Parametrized by position $\mathbf{p}$ and radii $\mathbf{r} = (r_x, r_y, r_z)$ [S6, unofficial].
**Note:** Exact analytical SDF for ellipsoids is complex [G]. Often approximated or solved iteratively [G].

#### Octahedron
Parametrized by position $\mathbf{p}$ and size $s$ [S5, unofficial].
**Formula:**
Analytical SDF for an octahedron.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octahedron(p: Vec3, s: f32) -> f32:
    return (abs(p.x) + abs(p.y) + abs(p.z) - s) / sqrt(3.0)
```

#### Pyramid
Parametrized by position $\mathbf{p}$ and height $h$ [S6, unofficial].
**Formula:**
Complex analytical SDF.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pyramid(p: Vec3, h: f32) -> f32:
    # Complex analytical SDF for pyramid of height h; exact formula not given in sources.
    return 0.0
```

### CSG Operations
CSG operations combine SDFs to create new shapes [S7, S9, unofficial]. They operate on the scalar distance values [S6, S7, unofficial].

#### Union
The union of two shapes A and B is the minimum distance to either surface [S2, S7, unofficial].
**Formula:**
$$d_{union}(\mathbf{p}) = \min(d_A(\mathbf{p}), d_B(\mathbf{p}))$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def union(a: f32, b: f32) -> f32:
    return min(a, b)
```

#### Intersection
The intersection of two shapes A and B is the maximum distance to either surface (point must be inside both) [S9, unofficial].
**Formula:**
$$d_{intersect}(\mathbf{p}) = \max(d_A(\mathbf{p}), d_B(\mathbf{p}))$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersection(a: f32, b: f32) -> f32:
    return max(a, b)
```

#### Difference (Subtraction)
Subtracting B from A. The point is inside A if it is inside A and outside B [S7, S9, unofficial].
**Formula:**
$$d_{diff}(\mathbf{p}) = \max(d_A(\mathbf{p}), -d_B(\mathbf{p}))$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def difference(a: f32, b: f32) -> f32:
    return max(a, -b)
```

### Transformations
Transformations modify the query point $\mathbf{p}$ before evaluation [S1, S9, unofficial]. The inverse transform is applied to the point [S9, unofficial].

#### Translation
Shift the shape by offset $\mathbf{t}$.
**Formula:**
$$d_{translated}(\mathbf{p}) = d(\mathbf{p} - \mathbf{t})$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def translate(sdf: SDF, offset: Vec3) -> f32:
    return sdf(p - offset)
```

#### Rotation
Rotate the shape by rotation matrix $M$ or quaternion $q$ [S1, unofficial].
**Formula:**
$$d_{rotated}(\mathbf{p}) = d(M^{-1}\mathbf{p})$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rotate(sdf: SDF, rot_mat: Mat3) -> f32:
    return sdf(rot_mat * p)
```

#### Scaling
Scale the shape by factor $s$. Note: This breaks the exact distance property unless compensated.
**Formula:**
$$d_{scaled}(\mathbf{p}) = d(\mathbf{p} / s) / s$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale(sdf: SDF, s: f32) -> f32:
    return sdf(p / s) / s
```

### Domain Manipulation

#### Tiling (Modulo)
Create periodic repetitions of a shape.
**Formula:**
$$\mathbf{p}' = \mathbf{p} - \text{period} \cdot \lfloor \frac{\mathbf{p}}{\text{period}} + 0.5 \rfloor$$
$$d_{tiling}(\mathbf{p}) = d(\mathbf{p}')$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def repeat(sdf: SDF, period: Vec3) -> f32:
    p_mod = p - period * floor(p / period + 0.5)
    return sdf(p_mod)
```

#### Mirroring
Mirror space across an axis or plane.
**Formula:**
Mirror Y axis: $p_y = |p_y|$.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mirror_y(sdf: SDF) -> f32:
    p_mirrored = vec3(p.x, abs(p.y), p.z)
    return sdf(p_mirrored)
```
**Pitfall:** Mirroring creates concave edges, breaking the interior distance field because the new distance field doesn't know there's a corner there [S8, unofficial].

### Rounding and Hollowing

#### Rounding
Subtract a thickness $r$ from the distance [S8, unofficial].
**Formula:**
$$d_{rounded}(\mathbf{p}) = d(\mathbf{p}) - r$$
**Pitfall:** Rounding makes the shape larger. The size must be reduced by the thickness first [S8, unofficial].

#### Hollowing
Take the absolute value of the distance and subtract thickness [S8, unofficial].
**Formula:**
$$d_{hollow}(\mathbf{p}) = |d(\mathbf{p})| - r$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hollow(sdf: SDF, thickness: f32) -> f32:
    return abs(sdf(p)) - thickness
```

#### Onion Layering
Create layered edges.
**Formula:**
$$d_{layered}(\mathbf{p}) = | \text{mod}(d(\mathbf{p}) + \text{spacing}/2.0, \text{spacing}) - \text{spacing}/2.0 | - \text{thickness}$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def onion_layered(sdf: SDF, spacing: f32, thickness: f32) -> f32:
    layered_edge = mod(sdf(p) + spacing / 2.0, spacing) - spacing / 2.0
    return abs(layered_edge) - thickness
```

### Outline Generation
Calculate outline distance by subtracting thickness from the shape's distance field value [S8, unofficial].
**Formula:**
$$d_{outline} = d(\mathbf{p}) - \text{outline\_thickness}$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def outline(sdf: SDF, thickness: f32) -> f32:
    return sdf(p) - thickness
```

### Gradient Computation
Normals are computed via central differences [S3, unofficial].
**Formula:**
$$\mathbf{n} = \text{normalize}(\nabla d(\mathbf{p}))$$
$$\nabla d(\mathbf{p}) \approx \left( \frac{d(\mathbf{p} + \epsilon \mathbf{x}) - d(\mathbf{p} - \epsilon \mathbf{x})}{2\epsilon}, \dots \right)$$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_normal(sdf: SDF, p: Vec3, eps: f32 = 0.001) -> Vec3:
    delta_x = sdf(p + vec3(eps, 0, 0)) - sdf(p - vec3(eps, 0, 0))
    delta_y = sdf(p + vec3(0, eps, 0)) - sdf(p - vec3(0, eps, 0))
    delta_z = sdf(p + vec3(0, 0, eps)) - sdf(p - vec3(0, 0, eps))
    return normalize(vec3(delta_x, delta_y, delta_z))
```

### Ray Marching (Sphere Tracing)
Iteratively step along a ray using the SDF to find surface intersections [S8, unofficial].
**Pseudocode:**
```python
def sphere_trace(origin: Vec3, direction: Vec3, sdf_func: Callable[[Vec3], f32], max_dist: f32, max_steps: i32) -> f32:
    t = 0.0
    for _ in range(max_steps):
        if t > max_dist:
            return -1.0  # Ray missed or exceeded bounds
        p = origin + direction * t
        d = sdf_func(p)
        if d < 1e-4:  # Surface hit threshold
            return t
        t += d  # Step forward by estimated distance
    return -1.0  # Max steps reached without hit
```

### Pitfalls and Edge Cases
1.  **Discontinuities:** Taking min/max of two SDFs yields a sharp discontinuity in the derivative, which can cause artifacts in lighting or smooth blending [S9, unofficial].
2.  **Division by Zero:** In fractal SDFs like Mandelbulb, division by zero can occur if $w.z = 0$ in `atan(w.x/w.z)` or if $r=0$ in `acos(w.y/r)` [S1, unofficial].
3.  **Mirroring Artifacts:** Mirroring breaks the distance field accuracy at concave edges [S8, unofficial].
4.  **Rounding Size:** Rounding increases the effective size of the shape; initial dimensions must be adjusted [S8, unofficial].

## Subtopics

### [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md)
SDF Domain Manipulation Operators modify the input position vector $\mathbf{p}$ before evaluation to create periodic, mirrored, reflected, or stretched spatial structures. They partition space into cells and optionally return a cell index for use as a random seed. They differ from [SDF Rounding](1829-sdf-rounding.md) and [CSG Operations on Implicit Functions](1329-csg-operations-on-implicit-functions.md) by transforming the query position $\mathbf{p}$ rather than operating directly on the scalar distance output.

### [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md)
Computes an approximate signed distance from a query point to a general quadric surface defined by a quadratic implicit equation, using a first-order Taylor approximation. It differs from exact SDF primitives by handling arbitrary second-order surfaces (ellipsoids, hyperboloids, paraboloids) at the cost of geometric accuracy, trading precision for the ability to model complex algebraic shapes without analytical distance formulas.

### [SDF Tiling via Modulo](4713-sdf-tiling-via-modulo.md)
SDF Tiling via Modulo creates a periodic tiling of a base signed distance field by folding 3D coordinates into a fundamental domain centered at the origin. It segments space into infinite parallel regions of repeated distance by taking the modulus of a point’s position along one or more axes before computing the signed distance. This allows for the infinite repetition of geometry for no extra computational cost in terms of scene complexity. It differs from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by specifically using arithmetic wrapping to create periodicity rather than general transformations, and from [Basic Primitive Definitions](5346-basic-primitive-definitions.md) by enabling complex, repeated structures from simple primitives.

### [Basic Primitive Definitions](5346-basic-primitive-definitions.md)
Basic Primitive Definitions provide closed-form analytical Signed Distance Functions (SDFs) for simple geometric shapes, serving as the atomic building blocks for Constructive Solid Geometry (CSG) and complex procedural scenes in ray marching. They compute the exact Euclidean distance from a query point to the surface of a primitive, where the zero-level set defines the surface, negative values indicate the interior, and positive values indicate the exterior [G]. Unlike higher-order algebraic approximations or mesh-based intersection tests, these primitives offer exact solutions with minimal computational cost, enabling the construction of complex scenes through composition [G]. They are distinguished from [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) by defining the base geometry rather than transforming space, and from [Quadric SDF (First-Order Approximation)](2682-quadric-sdf-first-order-approximation.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

### [Higher Order Algebraic Signed Distance Fields](8500-higher-order-algebraic-signed-distance-fields.md)
Higher Order Algebraic Signed Distance Fields (HOASDFs) generalize traditional signed distance fields by approximating the distance function over a larger area using local Taylor approximations or least squares fit polynomials.

### [Smooth Blending and CSG Operations](14568-smooth-blending-and-csg-operations.md)
This family defines the mathematical operators and coordinate transformations required to construct complex procedural geometry from primitive Signed Distance Fields (SDFs). It solves the problem of combining simple shapes into complex models and positioning them in world space. It is distinguished from exact Boolean operations by its support for smooth blending approximations, which allow for continuous gradients and organic transitions between shapes, at the cost of distance field accuracy.

### [Gradient-SDF](22971-gradient-sdf.md)
Gradient-SDF is a hybrid 3D geometry representation that augments a voxel-based implicit Signed Distance Field (SDF) with the SDF gradient vector field at each voxel, combining implicit topology handling with explicit surface feature access. It solves the problem of costly neighbor lookups required for gradient computation in sparse SDF storage (e.g., hash maps) by storing gradients directly, enabling efficient interpolation via first-order Taylor expansion without accessing multiple voxels. Unlike standard sparse SDFs which require accessing 8 voxels for interpolation or gradient computation, Gradient-SDF allows direct access to the gradient per voxel, facilitating direct SDF tracking from depth images and photometric bundle adjustment directly in the voxel representation.

### Solid Noise Primitive
A sphere-based primitive that uses the location and radius to 'window' a noise function, where density is the sum of a windowing function and a fractal function [S10, unofficial].
**Formula:**
$$\text{noiseDensity}(\mathbf{P}) = m(\mathbf{P}) + (1 - |\mathbf{P}/r|)$$
where $\mathbf{P}$ is in the local space of the primitive and $m(\mathbf{P})$ is the fractal function [S10, unofficial].
**Parameter:** $A$: The maximal amplitude of the fractal function fbm [S10, unofficial].
**Pitfall:** Due to the fractal function, density may be positive outside the sphere's radius. The function has non-negative values at most $A$ units away from the radius, requiring bounds padding [S10, unofficial].

### Procedural SDF Primitives
Perlin or Simplex noise can be treated as an SDF because it returns a real number at every point in space and is locally smooth [S11, unofficial].
**Step:** To create a height map terrain, ignore the z value in the noise function and define the surface as all points where $z$ equals the noise value at $(x, y, 0)$ [S11, unofficial]. To add overhangs or caves, implement 3D noise functions using all values [S11, unofficial]. When iterating over all 3 dimensions for 3D noise, add fall-off values to reduce the area to compute because it is more expensive [S11, unofficial].
**Formula:**
$$\text{surface\_perlin} = \text{all } x, y, z \text{ such that } \text{Perlin}(x, y, z) = 0$$ [S11, unofficial].

### Backface Distance Field (BDF)
An implicit volume representation that improves sphere tracing convergence by using the closest signed distances to backfacing surface points, creating a relaxed representation of SDFs [S12, abstract only, unofficial].
**Step:** For external points, the step size is determined by the backface distance, which is proven to be the largest direction-independent step along a ray that does not pass through the volume boundary more than once [S12, abstract only, unofficial]. Inside the volume, backface distance functions coincide with standard signed distance functions [S12, abstract only, unofficial].
**Comparison:** Generally outperforms basic, relaxed, and enhanced sphere tracing methods in rendering performance [S12, abstract only, unofficial].

### KIFS Recursive Fractal Schema with Smooth-Min/Abs
A technique using a classic KIFS recursive fractal schema where spheres are blended into a single organic shape using smooth-minimum and smooth-abs operators [S13, unofficial]. Used in the 'Sea Creature' Shadertoy example (2022) for volumetric rendering to achieve transparencies [S13, unofficial].

### ObjectSDF
A method utilizing Signed Distance Function (SDF) to model scene and objects, including an object-SDF for modeling all instances and a scene-SDF for compositing decomposed objects, using semantic labels for supervising individual object SDFs [S14].
**Step:** 1. Utilize object-SDF for modeling all instances [S14]. 2. Utilize scene-SDF for compositing decomposed objects [S14]. 3. Utilize semantic labels for supervising individual object SDFs. 4. Enable precise object extraction [S14].

### CAA Clone
An operation that clones a child SDF along a lattice defined by displacement, bounded by neg_limit and pos_limit. Identified by op_id 1 [S15, unofficial].
**Step:** Downtree Transform: Maps query point to local lattice coordinates using modulo operation: $p_{local} = (p - d/2) \mod d$, where $d$ is displacement [S15, unofficial]. Uptree Operation: Returns right_dist, discarding left_dist [S15, unofficial].
**Layout:** SdfOpSpecificBlock for CAA Clone: vec4s[0] is displacement (x,y,z,0), vec4s[1] is neg_limit (x,y,z,0), vec4s[2] is pos_limit (x,y,z,0) [S15, unofficial].

### Analytic Anti-aliasing with SDFs
A method to implement anti-aliasing for shapes drawn with SDFs, described as super easy to implement compared to other methods [S8, unofficial].

## Operating characteristics

**Time Complexity:**
- Primitive evaluation: $O(1)$ per primitive.
- CSG operations: $O(1)$ per combination (min/max).
- Ray marching: $O(N)$ where $N$ is the number of steps, typically bounded by `MAX_STEPS` (e.g., 1000) [S1, unofficial].

**Memory Complexity:**
- $O(1)$ for procedural primitives. No mesh data or voxel grids are stored [S1, unofficial].

**Measured Performance:**
- Performance depends on scene complexity (number of CSG operations) and ray marching steps.
- Backface Distance Fields (BDF) generally outperform basic sphere tracing in rendering performance [S12, abstract only, unofficial].

**Scaling:**
- Scales well with resolution as it is resolution-independent.
- Complex fractal SDFs (e.g., Mandelbulb) may require more iterations, increasing cost [S1, unofficial].

**Strengths:**
- Intuitive to build and modify shapes [S8, unofficial].
- Cheap soft shadows in 2D and efficient 3D rendering [S8, unofficial].
- Exact distances for standard primitives [G].

**Limitations:**
- Sharp discontinuities in derivatives with min/max operations [S9, unofficial].
- Mirroring breaks distance field accuracy at concave edges [S8, unofficial].
- Division by zero risks in fractal SDFs [S1, unofficial].

## Background

**Origin:**
The mathematical foundation of implicit surfaces and CSG operations dates back to Hart's work on implicit surfaces [S7, unofficial].

**History and Development:**
- Early work on implicit surfaces and CSG operations by Hart [S7, unofficial].
- Recent developments include Backface Distance Fields (BDF) for improved convergence [S12, abstract only, unofficial] and Gradient-SDF for efficient gradient computation [S1, unofficial].

**Usage:**
- Used in real-time rendering, procedural generation, and physics simulations [S8, unofficial].
- Used in volumetric rendering and fractal generation [S13, unofficial].

## Sources

[S1] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S2] agill-dev-0/SDF-ray-marcher, https://github.com/agill-dev-0/SDF-ray-marcher, fetched 2026-10-26 (unofficial)
[S3] HeartofTheForce/Isosurface, https://github.com/HeartofTheForce/Isosurface, fetched 2026-10-26 (unofficial)
[S4] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S5] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S6] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S7] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S8] Signed Distance Fields - by Xor - GM Shaders, https://mini.gmshaders.com/p/sdf, fetched 2026-10-27 (unofficial)
[S9] GPU Ray Marching Techniques, https://www.scribd.com/document/814069988/5-GPU-Ray-Marching, fetched 2026-10-28 (unofficial)
[S10] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S11] Implicit Functions and extracting an isosurface, https://gamedev.stackexchange.com/questions/85873/implicit-functions-and-extracting-an-isosurface, fetched 2026-10-26 (unofficial)
[S12] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S13] Raymarching Distance Fields, https://iquilezles.org/articles/raymarchingdf/, fetched 2026-10-27 (unofficial)
[S14] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S15] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
