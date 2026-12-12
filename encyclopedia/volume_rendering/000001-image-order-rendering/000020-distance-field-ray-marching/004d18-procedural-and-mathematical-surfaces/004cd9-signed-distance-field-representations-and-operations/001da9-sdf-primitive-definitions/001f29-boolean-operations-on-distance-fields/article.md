# Boolean Operations on Distance Fields

Also called: Boolean Operations on SDFs, Boolean SDF Operations, CSG Operations on Signed Distance Fields, Constructive Solid Geometry, SDF Boolean Operations, SDF Boolean Operators, SDF Set Operations, SDF Surface Boolean Combination (Subtraction)

## Overview
Boolean operations on Signed Distance Fields (SDFs) combine two or more primitive distance fields to construct complex geometric shapes using Constructive Solid Geometry (CSG) principles [S2, S4, S15, unofficial]. The method evaluates scalar fields at query points to represent composite objects without explicit mesh topology [S2, unofficial]. It is distinguished from its siblings by relying on simple component-wise minimum and maximum operators to enforce set-theoretic unions, intersections, and differences [S4, S15, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two signed distance fields, $f_1(\mathbf{p})$ and $f_2(\mathbf{p})$, representing two geometric primitives or composite shapes [S4, S15, unofficial]. Each field returns a scalar distance value at point $\mathbf{p}$ [S21, unofficial]. In implementations tracking material identity, inputs may be structured as a pair $(d, \text{id})$ where $d$ is the distance and $\text{id}$ is a material marker [S7, S8, unofficial].
*   **Outputs:** A combined signed distance field $f_{result}(\mathbf{p})$ representing the boolean result. If material IDs are tracked, the output includes the ID of the primitive that determined the minimum distance [S7, S17, unofficial].

**Data Structures:**
*   **Scalar SDF:** A function returning a single floating-point value $d \in \mathbb{R}$ [S15, unofficial].
*   **Record SDF (Optional):** A structure or vector pair containing:
    *   `distance`: `float` (signed distance to the surface).
    *   `material_id`: `int` or `float` (identifier of the active primitive).
    *   Layout: `vec2` in GLSL, or a struct `{ float x; int y; }` in C++/Python [S7, S8, S17, unofficial].

**Formulas:**
Let $d_1 = f_1(\mathbf{p})$ and $d_2 = f_2(\mathbf{p})$ [S4, S15, unofficial].

1.  **Union (Add):** The volume of either primitive [S4, S15, unofficial]. The distance is the minimum of the two [S3, S4, S15, unofficial].
    $$d_{union} = \min(d_1, d_2)$$
2.  **Intersection:** The volume common to both primitives [S4, S15, unofficial]. The distance is the maximum of the two [S3, S4, S15, unofficial].
    $$d_{intersect} = \max(d_1, d_2)$$
3.  **Subtraction (Difference):** The volume of the first primitive with the second removed [S4, S15, unofficial]. The second primitive's distance is negated before taking the maximum [S3, S4, S15, unofficial].
    $$d_{sub} = \max(d_1, -d_2)$$
    *Note: Some sources define subtraction as $d_{sub} = \max(-d_1, d_2)$, which subtracts the first from the second [S3, S17, unofficial]. The standard CSG interpretation $A - B$ uses $\max(d_A, -d_B)$ [S4, S8, unofficial][S11].*

**Gradient/Normal Computation:**
The normal is derived from the gradient of the active primitive [S14, unofficial]. If $d_1 < d_2$ (for Union), the gradient is $\nabla f_1$ [S14, unofficial]. If $d_2 < d_1$, it is $\nabla f_2$. For Subtraction ($d_1 > -d_2$), the gradient is $\nabla f_1$; otherwise, it is $-\nabla f_2$ (due to the negation) [S14, unofficial].

**Pseudocode:**
The following Python-like pseudocode implements the standard boolean operations for scalar SDFs [S14, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_union(d1, d2):
    """Computes the union of two SDFs. Returns the minimum distance."""
    return min(d1, d2)

def sdf_intersection(d1, d2):
    """Computes the intersection of two SDFs. Returns the maximum distance."""
    return max(d1, d2)

def sdf_subtraction(d1, d2):
    """Computes the subtraction of SDF2 from SDF1 (d1 - d2). Returns max(d1, -d2)."""
    return max(d1, -d2)

def sdf_union_with_material(a, b):
    """
    Computes union for SDFs carrying material IDs.
    a: (distance, material_id)
    b: (distance, material_id)
    Returns the record with the smaller distance.
    """
    if a[0] < b[0]:
        return a
    else:
        return b

def sdf_subtraction_with_material(a, b):
    """
    Computes subtraction (a - b) with material IDs.
    The material ID of the result is taken from 'a' (the base object).
    """
    neg_b_dist = -b[0]
    if a[0] > neg_b_dist:
        return (a[0], a[1])
    else:
        return (neg_b_dist, a[1])
```

**Parameters:**
*   **Smoothing Factor ($k$):** For smooth boolean operations, a blending parameter $k$ controls the radius of the smooth transition [S17, unofficial]. Standard smooth union uses:
    $$j = \text{clamp}\left(0.5 + 0.5 \frac{d_2 - d_1}{k}, 0, 1\right)$$
    $$d_{smooth} = \text{mix}(d_2, d_1, j) - j \cdot k \cdot (1 - j)$$
    [S17, unofficial].
*   **csgPrimitiveValueMultiplier:** In some voxel-based implementations, a multiplier (e.g., 7.5) is applied to primitive SDF values to narrow the interval of small values near the isosurface, limiting perturbation of nearby SDFs [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Interior Distance Problem:** Standard boolean operations break the exact distance property for the interior of the union and the exterior of the intersection/subtraction [S20, unofficial][S22]. The resulting field is only a lower bound (safe for ray marching) but not the exact Euclidean distance [S20, unofficial][S22].
*   **Gradient Discontinuity:** At the boundary where the active primitive switches (e.g., where $d_1 = d_2$ in a union), the gradient is discontinuous [S17, unofficial]. This can cause artifacts in normal-based shading or physics [S17, unofficial]. Smooth unions mitigate this [S17, unofficial].
*   **Tunneling:** Because the result is a lower bound, sphere tracing remains safe (no tunneling), but it may take more steps than necessary if the bound is loose [S22].

## Subtopics

### [FRep R-function Boolean Operations](19951-frep-r-function-boolean-operations.md)
FRep R-function Boolean Operations perform set-theoretic unions, intersections, and subtractions on implicit surfaces defined by scalar fields $f_1$ and $f_2$ using R-functions. Unlike standard SDF operations which use simple min/max operators, this method allows for configurable continuity classes (specifically $\alpha=1$ and $\alpha=0$) to control the smoothness of the resulting surface at boundaries.

### [Contact Operator](23047-contact-operator.md)
The Contact Operator produces a contact surface between two distinct phases $\mathcal{A}$ and $\mathcal{B}$ within their intersection $\mathcal{A} \cap \mathcal{B}$, simulating collision without deformation. It interpolates between the Over and Under operators defined in [Boolean Operations on Distance Fields](1961-boolean-operations-on-distance-fields.md) using a weight parameter $\alpha$, allowing for a tunable boundary between the two materials.

### [Under Operator (Non-commutative Union)](23053-under-operator-non-commutative-union.md)
The under operator is a non-commutative Boolean operator for multiphase Signed Distance Fields (SDFs) that performs a union of phases while replacing the phase labels of the first operand with those of the second operand. It solves the problem of assembling composite objects where one material must visually cover or replace the identity of another in overlapping regions, without altering the underlying geometric distance values of the covering material. It differs from the standard commutative union (min) by enforcing a strict occlusion order, and from the [Contact Operator](23047-contact-operator.md) by not generating an internal interface surface between phases.

### Interior Distance Problem
An unsolved problem where set operations (union, intersection, subtraction) break the exact distance field (interior for union, exterior for others), requiring case-by-case solutions or Jump Flooding Algorithm (JFA) [S20, unofficial].

### Constructive SDF Modeling
A scene construction function that combines a floor with a rounded box from which a sphere has been subtracted [S8, unofficial].
1. Compute the SDF of the floor at point p: `obj_floor(p)` [S8, unofficial].
2. Compute the SDF of the rounded box at point p: `obj_round_box(p)` [S8, unofficial].
3. Compute the SDF of the sphere at point p: `obj_sphere(p)` [S8, unofficial].
4. Perform boolean subtraction on the rounded box and sphere: `op_sub(obj_round_box(p), obj_sphere(p))` [S8, unofficial].
5. Perform boolean union between the floor and the result of step 4: `obj_union(floor_result, subtraction_result)` [S8, unofficial].
6. Return the resulting vec2 (distance and material ID) [S8, unofficial].

### SDF Boolean Union (Point Record)
Performs a hard union on two point_records, returning the one with the smaller distance [S23, unofficial]. If `p1.dist < p2.dist`, return `p1`, else return `p2` [S23, unofficial].

### SDF Intersection with Shape (Multiphase)
Computes the intersection or difference of a multiphase object $\mathcal{A}$ with an external shape $\mathcal{S}$ defined by SDF $f$ [S24]. The intersection is $\mathcal{B} = \mathcal{A} \cap \mathcal{S}$ [S24]. A variant computes intersection/difference only for a specified set of phase indexes, preserving others [S24]. The second term in the phase $k$ equation enforces phase exclusivity by preventing overlaps with competing phases [S24].
For all phases $i \in [1, n]$, the intersection phase function is:
$$\phi_i = \max(\phi_{\mathcal{A}_i}, f)$$
The difference operator uses $-f$ instead of $f$ [S24].
For intersection with shape $\mathcal{S}$ on a single phase $k$ ($\mathcal{B} = \mathcal{A} \cap_k \mathcal{S}$):
$$\phi_i = \phi_{\mathcal{A}_i} \quad \forall i \neq k$$
$$\phi_k = \max \left( \min(\phi_{\mathcal{A}_k}, f), -\min_{j \neq k} \phi_{\mathcal{A}_j} \right)$$

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(N)$ where $N$ is the number of primitives combined in the scene graph. Each ray march step requires evaluating the SDF of the active primitive, which is $O(1)$ for analytical primitives [S4, S15, unofficial]. The boolean operation itself is $O(1)$ [S4, S15, unofficial].
*   **Memory:** $O(1)$ per primitive if evaluated procedurally. If storing voxel grids, $O(V)$ where $V$ is the number of voxels [S6, S16, unofficial].

**Measured Performance:**
*   Performance depends heavily on the complexity of the base primitives [S17, unofficial]. Simple primitives (spheres, boxes) are extremely fast [G].
*   Smooth boolean operations require additional arithmetic operations (clamp, mix, multiplication) compared to hard min/max [S17, unofficial].

**Scaling:**
*   Scales linearly with the number of primitives in a flat list. For complex scenes, spatial partitioning (BVH, Grid) is often used to cull primitives, but the boolean logic itself remains local to the active primitives [S9, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement; no mesh generation required; resolution-independent (analytical); easy to animate and modify [S2, unofficial][S11].
*   **Limitations:** The resulting field is not an exact distance field (Interior Distance Problem), leading to potentially slower convergence in ray marching due to smaller step sizes [S20, unofficial][S22]. Normals are discontinuous at boolean boundaries unless smoothed [S17, unofficial].

**When to Use:**
*   Use for procedural modeling, real-time ray marching, and scenes with dynamic or user-defined geometry [S2, unofficial][S11].

## Background
Boolean operations on SDFs leverage the mathematical properties of distance functions, specifically that the minimum of two distance functions is a lower bound on the distance to the union of their zero-level sets [G]. This allows for the construction of complex CSG models directly in shaders or compute kernels without intermediate mesh representations [S2, S4, unofficial]. The method was popularized in the context of ray marching and procedural graphics by Inigo Quilez and others in the early 2010s [S15, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S3] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
[S4] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S5] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S6] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S7] 6 – Raymarching: Floor + Union of Rounded Box and Sphere, http://www.geeks3d.com/20130524/building-worlds-with-distance-functions-in-glsl-raymarching-glslhacker-tutorial-opengl/6/, fetched 2026-10-26 (unofficial)
[S8] 7 – Raymarching: Floor + Rounded Box minus Sphere, http://www.geeks3d.com/20130524/building-worlds-with-distance-functions-in-glsl-raymarching-glslhacker-tutorial-opengl/7/, fetched 2026-10-26 (unofficial)
[S9] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
[S10] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S11] Skipping Spheres: SDF Scaling & Early Ray Termination for Fast Sphere ..., https://diglib.eg.org/items/7f21e58c-639e-4359-bf94-414738612006, fetched 2026-10-27
[S12] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S13] yeicor/sdf-viewer, https://github.com/yeicor/sdf-viewer, fetched 2026-10-27 (unofficial)
[S14] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S15] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S16] Dmajster/surface_nets, https://github.com/Dmajster/surface_nets, fetched 2026-10-27 (unofficial)
[S17] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S18] jk9g13/LaFortuna-SDF-Ray-marching, https://github.com/jk9g13/LaFortuna-SDF-Ray-marching, fetched 2026-10-27 (unofficial)
[S19] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S20] Signed Distance Fields - by Xor - GM Shaders, https://mini.gmshaders.com/p/sdf, fetched 2026-10-27 (unofficial)
[S21] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S22] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
[S23] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S24] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
