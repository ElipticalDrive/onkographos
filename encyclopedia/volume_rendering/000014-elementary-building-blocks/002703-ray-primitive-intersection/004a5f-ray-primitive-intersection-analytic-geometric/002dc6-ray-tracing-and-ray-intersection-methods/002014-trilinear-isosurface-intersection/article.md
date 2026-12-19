# Trilinear Isosurface Intersection

Also called: Ray-Trilinear Isosurface Intersection, Trilinear Isosurface Ray Intersection, Analytic trilinear intersection

## Overview
Trilinear Isosurface Intersection is a method for computing the exact intersection of a ray with an isosurface defined by a threshold value within a rectilinear volume cell, where the scalar field is interpolated using trilinear interpolation [S7]. It computes the exact intersection point analytically, avoiding the discretization errors of polygonal approximations like marching cubes [S7]. It differs from [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md) primarily in the root-finding strategy: while Neubauer uses an iterative re-parameterization for single-precision stability, the standard analytic approach uses a closed-form cubic solver [S3][S6].

## How it works
**Inputs:**
*   Ray origin $\vec{a} = (x_a, y_a, z_a)$ and direction $\vec{b} = (x_b, y_b, z_b)$ in world space. [S4, unofficial]
*   Cell bounding box defined by minimum corner $(x_0, y_0, z_0)$ and maximum corner $(x_1, y_1, z_1)$. [S7]
*   Eight scalar values $\rho_{ijk}$ at the cell corners, where $i,j,k \in \{0,1\}$. [S7]
*   Target isovalue $\rho_{\text{iso}}$.

**Outputs:**
*   The smallest positive root $t$ of the intersection polynomial, if it exists and lies within the cell bounds. [S7]
*   The intersection point $\vec{p} = \vec{a} + t\vec{b}$. [S4, unofficial]
*   The surface normal $\vec{N}$ at $\vec{p}$ [S4, unofficial][S7].

**Data Structures:**
The cell data structure consists of:
*   `corners[8]`: Array of 8 floats representing $\rho_{000}$ to $\rho_{111}$.
*   `bounds[6]`: Array of 6 floats representing $x_0, y_0, z_0, x_1, y_1, z_1$.
*   `dimensions[3]`: Array of 3 floats representing $\Delta x = x_1-x_0$, $\Delta y = y_1-y_0$, $\Delta z = z_1-z_0$.

**Steps:**

1.  **Range Check:** Compute the minimum and maximum of the eight corner values $\rho_{ijk}$. If $\rho_{\text{iso}}$ is not within $[\min(\rho_{ijk}), \max(\rho_{ijk})]$, the ray does not intersect the isosurface in this cell [S3][S6]. Return miss.

2.  **Coordinate Transformation:** Transform the ray into the local coordinate system of the cell. [S4, unofficial] Define normalized local coordinates $u, v, w$ such that the cell maps to $[0,1]^3$. [S7]
    *   Compute ray origin components relative to the $(u_0, v_0, w_0)$ basis (where $u_0=1-u$):
        $$ u_0^a = \frac{x_1 - x_a}{x_1 - x_0}, \quad v_0^a = \frac{y_1 - y_a}{y_1 - y_0}, \quad w_0^a = \frac{z_1 - z_a}{z_1 - z_0} $$
        $$ u_0^b = \frac{x_b}{x_1 - x_0}, \quad v_0^b = \frac{y_b}{y_1 - y_0}, \quad w_0^b = \frac{z_b}{z_1 - z_0} $$
    *   Compute ray origin components relative to the $(u_1, v_1, w_1)$ basis (where $u_1=u$):
        $$ u_1^a = \frac{x_a - x_0}{x_1 - x_0}, \quad v_1^a = \frac{y_a - y_0}{y_1 - y_0}, \quad w_1^a = \frac{z_a - z_0}{z_1 - z_0} $$
        $$ u_1^b = \frac{-x_b}{x_1 - x_0}, \quad v_1^b = \frac{-y_b}{y_1 - y_0}, \quad w_1^b = \frac{-z_b}{z_1 - z_0} $$
    *   Note: $t$ is invariant across these coordinate systems [S4, unofficial][S7].

3.  **Polynomial Coefficient Calculation:** Expand the trilinear interpolation equation $\rho(u,v,w) = \rho_{\text{iso}}$ into a cubic polynomial $At^3 + Bt^2 + Ct + D = 0$. [S3] The coefficients are computed as follows [S4, unofficial][S7]:
    $$ A = \sum_{i,j,k=0,1} u_i^b v_j^b w_k^b \rho_{ijk} $$
    $$ B = \sum_{i,j,k=0,1} (u_i^a v_j^b w_k^b + u_i^b v_j^a w_k^b + u_i^b v_j^b w_k^a) \rho_{ijk} $$
    $$ C = \sum_{i,j,k=0,1} (u_i^b v_j^a w_k^a + u_i^a v_j^b w_k^a + u_i^a v_j^a w_k^b) \rho_{ijk} $$
    $$ D = -\rho_{\text{iso}} + \sum_{i,j,k=0,1} u_i^a v_j^a w_k^a \rho_{ijk} $$
    Here, $u_0 = 1-u_1$, $v_0 = 1-v_1$, $w_0 = 1-w_1$. [S7] The indices $i,j,k$ in the summation correspond to the binary selection of the basis vector components ($u_0$ or $u_1$, etc.) associated with the corner $\rho_{ijk}$. [G] Specifically, if $i=0$, use $u_0$; if $i=1$, use $u_1$. [G]

4.  **Root Finding:** Solve the cubic equation for real roots $t$. [S8]
    *   **Degenerate Case:** If $A \approx 0$ (specifically $|A| < \epsilon$), the equation reduces to a quadratic $Bt^2 + Ct + D = 0$. [S4, unofficial] If $B \approx 0$, it reduces to a linear equation $Ct + D = 0$. [G] Handle these cases separately to avoid division by zero [S4, unofficial][S7].
    *   **Cubic Solver:** For $A \neq 0$, use a standard cubic solver. [S4, unofficial]
        *   *Analytic Approach:* Use Cardano's formula or the Schwarze implementation [S4, unofficial][S7]. Set the stability parameter `EQN_EPS` to $10^{-30}$ to handle large coefficients [S4, unofficial][S7].
        *   *Iterative Approach (Neubauer variant):* Iteratively re-parameterize the ray into sub-intervals within the cell until a sign change is detected, then find the root [S3][S6]. This yields single-precision, numerically stable results and is slightly faster than the analytic solver in some implementations [S6].
    *   **Discriminant Analysis:** Compute the discriminant $D_3$ to determine the nature of the roots [S8]:
        $$ \delta^2 = \frac{G_2^2 - 3G_3G_1}{9G_3^2} $$
        $$ x_N = -\frac{G_2}{3G_3}, \quad y_N = G_3 x_N^3 + G_2 x_N^2 + G_1 x_N + G_0 $$
        $$ D_3 = y_N^2 - 4G_3^2 \delta^3 $$
        (Note: In the standard $At^3+Bt^2+Ct+D$ form, $G_3=A, G_2=B, G_1=C, G_0=D$. [G])
        *   $D_3 > 0$: 1 real root, 2 complex conjugate roots.
        *   $D_3 < 0$: 3 distinct real roots.
        *   $D_3 = 0$: Multiple real roots (equal).

5.  **Selection:** Filter the real roots. A valid intersection must satisfy $t > 0$ (forward direction) and the resulting point $\vec{p}$ must lie within the cell bounds (which is guaranteed if $t$ is a root of the derived polynomial and the range check passed, but explicit bounds checking $0 \le t \le t_{\text{exit}}$ is recommended to avoid numerical drift) [S7]. If multiple valid roots exist, select the smallest $t$ (closest to the eye) [S7].

6.  **Normal Calculation:** If an intersection is found, compute the surface normal $\vec{N} = \nabla \rho$ at the intersection point $\vec{p}$ [S4, unofficial][S7].
    $$ N_x = \sum_{i,j,k=0,1} \frac{(-1)^{i+1} v_j w_k}{x_1 - x_0} \rho_{ijk} $$
    $$ N_y = \sum_{i,j,k=0,1} \frac{(-1)^{j+1} u_i w_k}{y_1 - y_0} \rho_{ijk} $$
    $$ N_z = \sum_{i,j,k=0,1} \frac{(-1)^{k+1} u_i v_j}{z_1 - z_0} \rho_{ijk} $$
    Here, $u, v, w$ are the local coordinates of the intersection point $\vec{p}$:
    $$ u = \frac{x_p - x_0}{x_1 - x_0}, \quad v = \frac{y_p - y_0}{y_1 - y_0}, \quad w = \frac{z_p - z_0}{z_1 - z_0} $$
    And $u_0 = 1-u, v_0 = 1-v, w_0 = 1-w$.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_isosurface_intersection(ray_origin, ray_dir, cell_bounds, corners, isovalue):
    """
    ray_origin: (x_a, y_a, z_a)
    ray_dir: (x_b, y_b, z_b)
    cell_bounds: (x0, y0, z0, x1, y1, z1)
    corners: list of 8 floats [rho000, rho001, ..., rho111]
    isovalue: float
    Returns: t (float) or None if no intersection
    """
    x0, y0, z0, x1, y1, z1 = cell_bounds
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    
    # 1. Range Check [S3][S6]
    min_val = min(corners)
    max_val = max(corners)
    if not (min_val <= isovalue <= max_val):
        return None

    # 2. Coordinate Transformation [S4, unofficial][S7]
    u0_a = (x1 - ray_origin[0]) / dx
    v0_a = (y1 - ray_origin[1]) / dy
    w0_a = (z1 - ray_origin[2]) / dz
    
    u0_b = ray_dir[0] / dx
    v0_b = ray_dir[1] / dy
    w0_b = ray_dir[2] / dz
    
    u1_a = (ray_origin[0] - x0) / dx
    v1_a = (ray_origin[1] - y0) / dy
    w1_a = (ray_origin[2] - z0) / dz
    
    u1_b = -ray_dir[0] / dx
    v1_b = -ray_dir[1] / dy
    w1_b = -ray_dir[2] / dz

    # 3. Polynomial Coefficients [S4, unofficial][S7]
    def get_corner(i, j, k):
        return corners[i * 4 + j * 2 + k]

    A = 0.0
    B = 0.0
    C = 0.0
    D = 0.0

    for i in [0, 1]:
        for j in [0, 1]:
            for k in [0, 1]:
                rho = get_corner(i, j, k)
                ub = u0_b if i == 0 else u1_b
                vb = v0_b if j == 0 else v1_b
                wb = w0_b if k == 0 else w1_b
                ua = u0_a if i == 0 else u1_a
                va = v0_a if j == 0 else v1_a
                wa = w0_a if k == 0 else w1_a
                
                A += ub * vb * wb * rho
                B += (ua * vb * wb + ub * va * wb + ub * vb * wa) * rho
                C += (ub * va * wa + ua * vb * wa + ua * va * wb) * rho
                D += ua * va * wa * rho

    D = -isovalue + D

    # 4. Solve Cubic [S4, unofficial][S7][S8]
    if abs(A) < 1e-30: # EQN_EPS [S4, unofficial]
        if abs(B) < 1e-30:
            if abs(C) < 1e-30:
                return None
            t = -D / C
        else:
            disc = C*C - 4*B*D
            if disc < 0:
                return None
            sqrt_disc = disc**0.5
            t1 = (-C - sqrt_disc) / (2*B)
            t2 = (-C + sqrt_disc) / (2*B)
            valid_ts = [t for t in (t1, t2) if t > 1e-6]
            if not valid_ts:
                return None
            t = min(valid_ts)
    else:
        B /= A
        C /= A
        D /= A
        # Sources do not provide a complete cubic solver implementation; use a standard Cardano or Schwarze solver [S4, unofficial][S7].
        roots = solve_cubic(1, B, C, D)
        valid_ts = [t for t in roots if t > 1e-6]
        if not valid_ts:
            return None
        t = min(valid_ts)

    return t

def solve_cubic(a, b, c, d):
    """Solves ax^3 + bx^2 + cx + d = 0. Returns list of real roots."""
    # Sources do not provide a complete cubic solver implementation; use a standard Cardano or Schwarze solver [S4, unofficial][S7].
    pass
```

## Subtopics

### [Analytic Voxel Intersection](9669-analytic-voxel-intersection.md)
Analytic Voxel Intersection is a method for computing the intersection between a ray and the isosurface defined by the zero level set of a signed distance function (SDF) within a single voxel of an SDF grid. It solves the cubic polynomial derived from trilinear interpolation of the corner signed distances to find the exact intersection distance $t$. Unlike sphere tracing, which requires iterative stepping that slows down near the surface, this method provides a direct solution, avoiding iterative step reduction and offering superior performance for silhouette and secondary rays. The method computes the intersection by solving the cubic polynomial derived from trilinear interpolation of the corner signed distances.

### [Monotone Path Construction in Trilinear Cells](11651-monotone-path-construction-in-trilinear-cells.md)
Monotone Path Construction is an algorithm to find the start (low) and end (high) vertices of a monotone path passing through a sample point inside a trilinear cell. It solves the problem of mapping a continuous sample position to discrete mesh vertices to identify the corresponding arc in a contour tree subgraph. It differs from analytic voxel intersection methods by using a deterministic, axis-parallel greedy descent and ascent strategy rather than solving polynomial roots for exact intersections.

### [Face Saddle Detection](22735-face-saddle-detection.md)
Face Saddle Detection determines whether a critical point located on the shared face between two adjacent trilinear cells is a true saddle point of the piecewise trilinear interpolant or merely a regular point. While a point on a shared face is always a saddle of the 2D bilinear interpolant defined on that face, it is only a saddle of the full 3D trilinear field if the connectivity of the isosurface regions matches across the boundary. This method distinguishes true 3D saddles from false positives arising from the planar constraint of the face, ensuring correct topological classification during isosurface extraction.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per cell intersection, dominated by the cubic root solver. [G] The traversal overhead depends on the acceleration structure (e.g., uniform sampling or voxel-oriented traversal) [S2, unofficial][S7].
*   **Memory Complexity:** $O(1)$ auxiliary memory per cell. [G] The scalar field data must be accessible. [G]
*   **Performance:** The analytic solution is generally fast enough that it is not the bottleneck in volume rendering pipelines, allowing for the use of higher-order interpolants if desired [S7]. However, iterative methods like Neubauer's can be slightly faster on GPUs due to single-precision stability and lack of complex branching in cubic solvers [S6].
*   **Strengths:** Provides exact intersections without discretization artifacts. Handles complex topologies (e.g., case 4 from Lorensen and Cline) that may be ambiguous in marching cubes [S7]. Suitable for parallel ray tracing architectures [S7].
*   **Limitations:** Trilinear interpolation produces more complex isosurfaces than marching cubes, potentially creating topological cases that require careful handling [S7]. The cubic solver must handle degenerate cases (quadratic/linear) [S4, unofficial]. Visual discontinuities (grid patterns) may occur at node boundaries if trilinear gradients are used for normals instead of higher-order interpolants [S11].
*   **When to use:** When exact ray-surface intersection is required for volume visualization, especially in parallel ray tracing systems or when avoiding the topological ambiguities of polygonization methods [S7].
*   **When not to use:** When gradient continuity is critical and higher-order interpolation is required for normals [S11].

## Background
Trilinear Isosurface Intersection was previously described in reference [1] of the paper in the context of parallel ray tracing [S7]. It is a fundamental technique in interactive ray tracing for volume visualization, specifically for extracting isosurfaces from rectilinear scalar fields [S7]. The method relies on the algebraic expansion of the trilinear interpolation function along a ray, resulting in a cubic equation. The solution to this cubic polynomial was discussed in articles by Schwarze [13] and implemented with modifications for stability [S4, unofficial]. The technique has been used in systems running on distributed shared-memory multiprocessors like the SGI Reality Monster [S7].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] Efficient and Effective Volume Visualization with Enhanced Isosurface Rendering, https://doi.org/10.48550/arxiv.1202.5360, fetched 2026-10-26 (unofficial)
[S3] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S4] Interactive Ray Tracing for Isosurface Rendering To appear ..., https://www.ppsloan.org/publications/iso98.pdf, fetched 2026-10-27 (unofficial)
[S5] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S6] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S7] Interactive Ray Tracing for Volume Visualization, https://www.ppsloan.org/publications/tvcg99.pdf, fetched 2026-10-29
[S8] Using Ray Intersection for Dual Isosurfacing, http://www.scitepress.net/api/PaperFile/Download?id=kJgq94qrpaA=&t=1&type=nHg6mGyw+oQ=&t=1&year=hwU2oyWbE78=&t=1, fetched 2026-10-29
[S9] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S10] (No) More Marching Cubes, https://doi.org/10.2312/vg/vg07/081-090, fetched 2026-10-26
[S11] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
