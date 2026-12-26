# Linear Edge Intersection

Also called: Edge Interpolation, Edge Intersection for Isosurface Extraction, Isosurface Vertex Placement, Linear Edge Interpolation, Marching Cubes Edge Crossing, Marching Cubes Vertex Interpolation, SPLITSEGMENT

## Overview
Linear Edge Intersection determines the precise position of an isosurface intersection on a cube edge by linearly interpolating between the two vertices defining that edge, based on their scalar field values and the target isovalue [S2, S3, unofficial][S5][S6, S8, unofficial]. It sets itself apart from its siblings by providing an analytic, closed-form solution based on the assumption of linear scalar variation, offering a balance of computational speed and geometric accuracy, whereas [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md) uses numerical approximation and [Linear Intersection Approximation](1232-linear-intersection-approximation.md) ignores scalar values entirely [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $P_1, P_2 \in \mathbb{R}^3$: The 3D Cartesian coordinates of the two grid vertices defining the edge.
    *   $V_1, V_2 \in \mathbb{R}$: The scalar field values (e.g., density, signed distance) at $P_1$ and $P_2$, respectively.
    *   $T$ (or $iso$): The target isovalue or threshold at which the surface is defined.
*   **Output:**
    *   $P_{hit} \in \mathbb{R}^3$: The 3D coordinate of the intersection point on the edge.

**Data Structures:**
No complex data structures are required. The method operates on two 3D vectors and two scalar floats [S2, unofficial][S5]. In fixed-point implementations, the interpolation parameter $t$ may be stored as an integer with fractional bits [S12, unofficial].

**Parameters:**
*   $\epsilon$: A small tolerance for degenerate cases, typically $10^{-7}$ to $10^{-5}$ [S6, S8, unofficial].

**Steps:**
1.  **Check for Degeneracy:** Calculate the difference $\Delta V = V_2 - V_1$. If $|\Delta V| < \epsilon$, the scalar values are effectively equal. Return $P_1$ as the intersection point [S8, S9, unofficial]. This prevents division by zero.
2.  **Calculate Interpolation Factor:** Compute the relative position $t$ along the edge where the scalar value equals $T$ [S9, unofficial]. The standard formula is:
    $$ t = \frac{T - V_1}{V_2 - V_1} $$
    Alternatively, using signed distances $d_0, d_1$ from the plane (where $d_i$ is the signed distance of $P_i$ to the plane), the formula can be written as:
    $$ \mathbf{x}_p = \frac{d_0 \mathbf{x}_1 - d_1 \mathbf{x}_0}{d_0 - d_1} $$
    This form is numerically more stable when vertices are very close to the plane [S4, unofficial].
3.  **Clamp Factor:** To handle floating-point inaccuracies or values slightly outside the expected range due to noise, clamp $t$ to the interval $[0, 1]$:
    $$ t = \max(0.0, \min(1.0, t)) $$
    [S8, unofficial].
4.  **Compute Intersection Point:** Calculate the final position using linear interpolation:
    $$ P_{hit} = P_1 + t (P_2 - P_1) $$
    Or in component form for each axis $k \in \{x, y, z\}$:
    $$ P_{hit,k} = P_{1,k} + t (P_{2,k} - P_{1,k}) $$
    [S2, S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_edge_intersection(p1, p2, v1, v2, isovalue, epsilon=1e-7):
    """
    Computes the intersection point of an isosurface with an edge.
    
    Args:
        p1: Vector3, coordinates of the first endpoint.
        p2: Vector3, coordinates of the second endpoint.
        v1: Float, scalar value at p1.
        v2: Float, scalar value at p2.
        isovalue: Float, the target threshold.
        epsilon: Float, tolerance for degenerate cases.
        
    Returns:
        Vector3, the intersection point.
    """
    # Step 1: Check for degeneracy (equal values)
    if abs(v2 - v1) < epsilon:
        return p1
    
    # Step 2: Calculate interpolation factor t
    # t represents the fraction of the distance from p1 to p2
    t = (isovalue - v1) / (v2 - v1)
    
    # Step 3: Clamp t to [0, 1] to handle precision errors
    t = max(0.0, min(1.0, t))
    
    # Step 4: Compute the intersection point
    # P_hit = p1 + t * (p2 - p1)
    intersection_point = p1 + t * (p2 - p1)
    
    return intersection_point
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $V_1 = V_2$, the denominator in the interpolation formula is zero. This must be guarded against [S3, S7, S8, unofficial].
*   **Numerical Stability:** When vertices are very close to the isosurface, standard interpolation can suffer from cancellation errors. Using the signed distance form guarantees $d_0 - d_1 > 0$ if strict inequalities are used in classification, protecting against divide-by-zero and improving stability [S4, unofficial].
*   **Endpoint Assignment:** Consistency in assigning $P_1/V_1$ and $P_2/V_2$ is crucial. $P_1$ should correspond to the vertex with the lower coordinate value along the edge axis to ensure correct orientation in subsequent mesh generation steps [S2, S3, unofficial].
*   **Multiple Roots:** Linear interpolation assumes a single root per edge. If the scalar field has two roots within the voxel/edge segment, this method will fail to detect the second root, as the signs at the endpoints will be identical [S11, unofficial].

## Subtopics

### [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md)
Iterative Bisection Intersection Refinement is a post-detection technique used to accurately locate the intersection point of a viewing ray with an isosurface within a volume dataset. It solves the problem of geometric inaccuracy inherent in coarse adaptive sampling or sphere tracing by iteratively narrowing the interval known to contain the root. It sets itself apart from its siblings by relying on repeated linear interpolation (bisection) to refine the position, offering a balance of speed and moderate accuracy at the cost of potential artifacts in complex topologies.

### [Linear Intersection Approximation](1232-linear-intersection-approximation.md)
Linear Intersection Approximation (also known as Midpoint Intersection) estimates the intersection point of an isosurface with a grid edge by calculating the geometric midpoint of the edge, rather than performing linear interpolation based on scalar values. It differs from its parent, [Linear Edge Intersection](868-linear-edge-intersection.md), by ignoring endpoint scalar values entirely, and from its sibling, [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md), by using a single fixed geometric step instead of recursive refinement [G].

### [Triangle Point Generation (Linear Interpolation with Snap)](3506-triangle-point-generation-linear-interpolation-with-snap.md)
This method computes the intersection point on a triangle edge where a scalar field equals a threshold, using linear interpolation between two grid vertices. It applies a deterministic snapping heuristic to vertices near the threshold to stabilize the interpolation result.

### [Iterative Bisection for Zero-Crossing](9121-iterative-bisection-for-zero-crossing.md)
This method finds the point where a Signed Distance Function (SDF) assumes the isovalue $c=0$ along an edge exhibiting a material change, reduced to finding a value $t \in [0,1]$ representing the relative intersection point. It distinguishes itself from [Linear Edge Intersection](868-linear-edge-intersection.md) by using iterative numerical approximation rather than analytic linear interpolation to handle non-linear SDF variations.

### [Vertex Handling for Grid Vertices](10118-vertex-handling-for-grid-vertices.md)
Vertex Handling for Grid Vertices resolves topological ambiguities when a scalar field's surface passes exactly through grid vertices. It establishes a deterministic sign convention by treating the field as strictly positive whenever $F \ge 0$.

### [Inverse Linear Interpolation](12154-inverse-linear-interpolation.md)
Inverse Linear Interpolation calculates the non-integer position $x$ corresponding to a specific scalar value $v$ between two known values $v_1$ and $v_2$ at positions $x_1$ and $x_2$. It solves the inverse interpolation problem for isosurface extraction by determining the exact location along a grid line segment where an interpolated scalar field takes on a specific isosurface value $T_m$. Unlike forward linear interpolation which estimates a value at a known position, this method inverts the relationship to find the exact position for a known value, which is necessary for precise isosurface mesh generation. It builds on [Linear Edge Intersection](868-linear-edge-intersection.md) by providing the specific arithmetic to resolve the intersection point analytically.

### [Hermite Interpolation for Isosurface Extraction](13666-hermite-interpolation-for-isosurface-extraction.md)
Hermite interpolation for isosurface extraction determines the precise position of an isovertex along a zero-crossing edge by utilizing both scalar field values and gradient information (Hermite data) at the edge endpoints. Unlike [Linear Edge Intersection](868-linear-edge-intersection.md), which assumes linear variation and produces artifacts on non-linear implicit functions, this method fits higher-order polynomials to the local field behavior, significantly improving surface accuracy. It is primarily used in contouring algorithms like Marching Cubes where gradient data is available or can be approximated.

### [Edge-Crossing Error Approximation](15075-edge-crossing-error-approximation.md)
This method estimates the positional error introduced by linear interpolation when determining the intersection of a scalar field with an isovalue on a grid edge. It leverages Taylor series expansion to bound the difference between the true root and the linear approximation without solving a linear system.

### Linear Density Minimization for Zero-Crossing
Approximates the zero-crossing position along an edge by sampling discrete points and selecting the one with minimum absolute density [S13, unofficial]. It initializes a minimum value and iterates through a fixed number of steps along the edge, updating the best position if the current density is lower [S13, unofficial].

### Wall Edge Clipping
Clips wall edges to the screen/player boundary when they fall behind the player (e.g., $y < 1$) using linear interpolation to find the intersection point [S14, unofficial]. If an endpoint is below the boundary, it computes the interpolation factor $t$ and updates the coordinates to lie exactly on the boundary plane [S14, unofficial].

### Three-segment interpolation
An interpolation method between linear interpolation and midpoint selection used to calculate the intersection point of an edge and an iso-surface [S15]. It modifies the interpolation ratio $k$ based on thresholds $m$ and $n$, clamping or zeroing $k$ to reduce artifacts in specific ranges [S15].

### Multiple Edge Intersection Removal
Handles the case where the surface intersects a grid edge more than once (e.g., at consecutive points $\alpha$ and $\beta$) [S16]. It identifies a point $p$ between $\alpha$ and $\beta$ where the gradient is perpendicular to the edge, and removes the pair of intersections by linear interpolation in the direction of the gradient, deforming the surface to one with only single edge intersections [S16].

### Uniform Grid Intersection Detection
Samples a scalar field on a uniform grid over each chunk to find edges crossing a threshold, storing them in a dictionary keyed by edge name [S7, unofficial]. It calculates a grid step, iterates through subdivisions, and checks for intersections to build an edge list [S7, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method has $O(1)$ time complexity per edge, involving a constant number of arithmetic operations (subtraction, division, multiplication, addition) [S2, S8, unofficial]. Memory complexity is $O(1)$ as it requires only a few scalar and vector variables [S1][S8, unofficial].

**Measured Performance:**
Linear interpolation is significantly faster than higher-order methods (like cubic or Hermite) and iterative refinement methods [S5][S11, unofficial]. It is widely used for real-time isosurface extraction due to its low computational cost [S5][S11, unofficial].

**Scaling:**
Performance scales linearly with the number of edges in the mesh. It is highly parallelizable, as each edge intersection is independent [S11, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fast, simple to implement, numerically stable with proper formulation (signed distance form) [S4, unofficial][S5].
*   **Limitations:** Assumes linear scalar variation, which can lead to geometric inaccuracies (jaggedness or artifacts) on highly non-linear fields [S5][S11, unofficial]. It cannot detect multiple roots within a single edge segment [S11, unofficial].

**When to Use:**
Use when computational efficiency is critical and the scalar field is relatively smooth or linear within voxels [S5][S11, unofficial].

**When Not to Use:**
Avoid when high geometric fidelity is required for highly non-linear fields, or when multiple roots per edge are expected [S5][S11, unofficial]. In such cases, use [Hermite Interpolation for Isosurface Extraction](13666-hermite-interpolation-for-isosurface-extraction.md) or [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md) [G].

## Background
Linear Edge Intersection is a foundational technique in isosurface extraction, most notably associated with the Marching Cubes algorithm [S2, S3, unofficial]. It is a core step in polygonizing 3D scalar fields to generate triangle meshes [S2, unofficial]. The method relies on the assumption that the scalar field varies linearly between grid points, a common approximation in computer graphics for its balance of speed and simplicity [S5].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] Linear interpolation on Plane (Marching Cubes), https://computergraphics.stackexchange.com/questions/2501/linear-interpolation-on-plane-marching-cubes, fetched 2026-10-26 (unofficial)
[S3] Marching Cubes - Holes in Mesh, https://stackoverflow.com/questions/67152672/marching-cubes-holes-in-mesh, fetched 2026-10-27 (unofficial)
[S4] An exact general remeshing scheme applied to conservative voxelization, https://arxiv.org/pdf/1412.4941, fetched 2026-10-26 (unofficial)
[S5] Estimation and Visualization of Isosurface Uncertainty from Linear and High-Order Interpolation Methods, https://arxiv.org/abs/2409.00043v1, fetched 2026-10-26
[S6] Magnus2/MeshReconstruction, https://github.com/Magnus2/MeshReconstruction, fetched 2026-10-26 (unofficial)
[S7] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
[S8] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S9] samsfisher/3d-model-xray, https://github.com/samsfisher/3d-model-xray, fetched 2026-10-27 (unofficial)
[S10] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S11] PDF Fast and Accurate Ray-Voxel Intersection Techniques for Iso-Surface Ray ..., https://www.sci.utah.edu/~wald/Publications/2004/iso/IsoIsec_VMV2004.pdf, fetched 2026-10-29 (unofficial)
[S12] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
[S13] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S14] VidFurlan/Voxel1993, https://github.com/VidFurlan/Voxel1993, fetched 2026-10-27 (unofficial)
[S15] A marching cube algorithm based on edge growth, https://doi.org/10.1016/j.vrih.2021.08.006, fetched 2026-10-26
[S16] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
