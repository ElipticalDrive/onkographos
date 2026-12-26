# Algebraic Surface Raycasting

Also called: Implicit Surface Raycasting via Polynomial Composition, Polynomial Raycasting

## Overview
Algebraic Surface Raycasting is a rendering approach where the core steps are composition and rootfinding [S1]. It solves the problem of accurately intersecting viewing rays with smooth, high-degree implicit surfaces without converting the volume data into an explicit triangle mesh [S1]. It builds on the shared principles of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset represented as a piecewise trivariate polynomial $f(x, y, z)$ of degree $d$ along each dimension [S1]. The scalar field is represented as a voxel grid of samples, interpolated into piecewise algebraic surfaces [S1]. The coefficients $f_{ijk}$ for each cell are required [S1]. A viewing ray $\mathbf{r}(t) = \mathbf{p} + t \cdot \mathbf{v}$, where $\mathbf{p}$ is the origin and $\mathbf{v}$ is the direction [S1]. An isovalue $c$ [S1].
*   **Output:** The first intersection parameter $t^*_0$ along the ray, and the corresponding 3D position $\mathbf{p}^* = \mathbf{r}(t^*_0)$ [S1].

**Data Structures:**
For a cell of degree $d$, the data structure contains coefficients $f_{ijk}$ for $0 \leq i, j, k \leq d$ [S1]. The polynomial is in power form:
$$ f(x, y, z) = \sum_{0 \leq i, j, k \leq d} f_{ijk} x^i y^j z^k $$
[S1].

**Steps:**
1.  **Ray-Cell Intersection:** Determine the interval $[t_{enter}, t_{exit}]$ where the ray intersects the bounding box of the current polynomial cell [G]. If no intersection, terminate.
2.  **Composition:** Substitute the ray equation $\mathbf{r}(t) = \mathbf{p} + t \cdot \mathbf{v}$ into the trivariate polynomial $f(x, y, z)$ to obtain a univariate polynomial $P(t)$ [S1].
    $$ P(t) = f(\mathbf{p} + t \cdot \mathbf{v}) - c $$
    [S1]. The degree of $P(t)$ is $3d$ [S1].
3.  **Rootfinding:** Find the smallest real root $t^*_0$ of $P(t) = 0$ within the valid interval $[t_{enter}, t_{exit}]$ [S1].
4.  **Hit Validation:** If a valid root $t^*_0$ exists and $t^*_0 \geq t_{enter}$, record the hit [G]. Otherwise, continue to the next cell along the ray [G].
5.  **Shading:** Compute the surface normal $\mathbf{n}$ at $\mathbf{p}^*$ using the gradient $\nabla f(\mathbf{p}^*)$ [G]. The gradient is computed by differentiating the polynomial coefficients [G]. Apply a lighting model (e.g., Phong) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def algebraic_surface_raycast(ray_origin, ray_direction, isovalue, grid):
    """
    ray_origin: (x, y, z)
    ray_direction: (dx, dy, dz)
    isovalue: float c
    grid: Object with domain_min, domain_max, and traverse_cells method
    """
    # 1. Find initial ray-box intersection for the entire grid domain
    t_enter, t_exit = ray_aabb_intersect(ray_origin, ray_direction, grid.domain_min, grid.domain_max)
    if t_exit < 0.0:
        return None

    t_hit = float('inf')
    hit_cell = None

    # 2. Traverse cells along the ray
    # Standard grid traversal logic omitted [G].
    for cell in grid.traverse_cells(ray_origin, ray_direction, t_enter, t_exit):
        # Ray-cell bounding box intersection
        t_enter_cell, t_exit_cell = ray_aabb_intersect(ray_origin, ray_direction, cell.bounding_box_min, cell.bounding_box_max)
        if t_exit_cell < t_enter:
            continue

        # 3. Composition: Transform trivariate poly to univariate poly P(t)
        uni_coeffs = compose_polynomial(cell.coefficients, ray_origin, ray_direction, isovalue)

        # 4. Rootfinding: Find first root in [t_enter_cell, t_exit_cell]
        # Sources do not provide a rootfinding implementation [G].
        roots = find_roots(uni_coeffs, t_enter_cell, t_exit_cell)

        if roots:
            t_candidate = min(r for r in roots if r >= t_enter_cell)
            if t_candidate < t_hit:
                t_hit = t_candidate
                hit_cell = cell

    if t_hit == float('inf'):
        return None

    hit_point = [ray_origin[i] + t_hit * ray_direction[i] for i in range(3)]

    # 5. Shading: Compute normal via gradient
    normal = evaluate_gradient(hit_point, hit_cell)
    length = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
    if length > 0.0:
        normal = [n / length for n in normal]

    return hit_point, normal

def ray_aabb_intersect(origin, direction, box_min, box_max):
    """Robust slab method for ray-AABB intersection handling zero direction components."""
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return (t_min, t_max)

def compose_polynomial(coeffs_tri, origin, direction, isovalue):
    """
    coeffs_tri: dict of f_ijk for i,j,k in 0..d
    Returns coeffs_uni: list of c_n for P(t) = sum(c_n * t^n)
    """
    d = int(len(coeffs_tri)**(1/3))
    uni_coeffs = [0.0] * (3 * d + 1)
    for (i, j, k), f_ijk in coeffs_tri.items():
        # Expand (ox + t*dx)^i, (oy + t*dy)^j, (oz + t*dz)^k using binomial theorem
        poly_x = [0.0] * (i + 1)
        poly_y = [0.0] * (j + 1)
        poly_z = [0.0] * (k + 1)
        for m in range(i + 1):
            poly_x[m] = f_ijk * binom(i, m) * (origin[0]**(i-m)) * (direction[0]**m)
        for m in range(j + 1):
            poly_y[m] = f_ijk * binom(j, m) * (origin[1]**(j-m)) * (direction[1]**m)
        for m in range(k + 1):
            poly_z[m] = f_ijk * binom(k, m) * (origin[2]**(k-m)) * (direction[2]**m)

        # Convolve polynomials
        temp = [0.0] * (i + j + 1)
        for a in range(i + 1):
            for b in range(j + 1):
                temp[a + b] += poly_x[a] * poly_y[b]
        final = [0.0] * (i + j + k + 1)
        for a in range(i + j + 1):
            for b in range(k + 1):
                final[a + b] += temp[a] * poly_z[b]

        for n in range(len(final)):
            uni_coeffs[n] += final[n]

    # Subtract isovalue from constant term (n=0)
    uni_coeffs[0] -= isovalue
    return uni_coeffs

def binom(n, k):
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    if k > n // 2:
        k = n - k
    res = 1
    for i in range(k):
        res = res * (n - i) // (i + 1)
    return res

def find_roots(coeffs, t_min, t_max):
    # Sources do not provide a rootfinding implementation [G].
    return []

def evaluate_gradient(point, cell):
    """Compute gradient of f at point by differentiating polynomial coefficients."""
    grad = [0.0, 0.0, 0.0]
    for (i, j, k), f_ijk in cell.coefficients.items():
        if i > 0:
            grad[0] += i * f_ijk * (point[0]**(i-1)) * (point[1]**j) * (point[2]**k)
        if j > 0:
            grad[1] += j * f_ijk * (point[0]**i) * (point[1]**(j-1)) * (point[2]**k)
        if k > 0:
            grad[2] += k * f_ijk * (point[0]**i) * (point[1]**j) * (point[2]**(k-1))
    return grad
```

**Parameters:**
*   $d$: Degree of the polynomial per dimension. Typical values are 1 (trilinear) or 3 (tricubic) [S1].
*   $c$: Isovalue.

**Edge Cases and Pitfalls:**
*   **Runge's Phenomenon:** Using higher-degree approximations for non-polynomial fields (e.g., via Hermite interpolation) can lead to oscillations and fitting errors [S2].
*   **Subdivision Coherence:** In GPU implementations, adaptive subdivision of intervals can lead to incoherent data access patterns, requiring additional management [S2].

## Subtopics

### [Polynomial Root Finding (Compact Kernel)](4022-polynomial-root-finding-compact-kernel.md)
Polynomial Root Finding (Compact Kernel) is a variant that uses compact polynomial kernels to define the field function along a ray as a piecewise polynomial. It distinguishes itself by leveraging the algebraic structure of compact kernels to apply closed-form solutions for degrees up to 4 and Bézier clipping for higher degrees. Choose this when rendering point-primitive-based implicit surfaces where the field is defined by a compact kernel. See [Polynomial Root Finding (Compact Kernel)](4022-polynomial-root-finding-compact-kernel.md).

### [Hybrid Implicit Isosurface Ray Tracing](11176-hybrid-implicit-isosurface-ray-tracing.md)
Hybrid Implicit Isosurface Ray Tracing extracts active vertex-centered cubic primitives from cell-centered TB-AMR data, builds a BVH, and performs implicit ray-isosurface intersections within each primitive. It combines explicit extraction with implicit tracing to produce crack-free isosurfaces. It adapts to local resolution, providing more detail and better framerates for AMR data compared to fixed-step methods. Choose this for adaptive mesh refinement data. See [Hybrid Implicit Isosurface Ray Tracing](11176-hybrid-implicit-isosurface-ray-tracing.md).

### [Interactive Isocontouring of High-Order Surfaces (iHOS)](11927-interactive-isocontouring-of-high-order-surfaces-ihos.md)
iHOS is a GPU-based hybrid method for interactive visualization of isosurfaces defined by high-order multivariate polynomials, such as those from hp-adaptive finite element simulations. It divides workload between object-space pre-processing (gradient-based seed projection) and image-space ray-casting. It avoids expensive per-isovalue pre-processing by performing heuristic analysis only once per dataset. Choose this for high-degree FEM data requiring interactive frame rates. See [Interactive Isocontouring of High-Order Surfaces (iHOS)](11927-interactive-isocontouring-of-high-order-surfaces-ihos.md).

### Hermite Polynomial Approximation for Convolution Surfaces
A method where polynomial approximations of the field value are built along the ray for convolution surfaces, allowing analytical computation of roots [S2]. It approximates each primitive by one or several polynomials on the interval defined by the ray-primitive intersection [S2]. The interval is uniformly subdivided, and polynomial approximations are calculated from Hermite data (field value and derivative) sampled at subinterval boundaries [S2]. Roots of the resulting cubic polynomial approximations are computed analytically [S2]. When primitives are combined with the summation operator, new polynomials are defined by summation of polynomials on the intersection of primitive subintervals [S2]. Pitfalls include choosing an adequate level of subdivision: small intervals result in poor approximation, while higher numbers increase computational time and cause incoherence on GPU [S2]. Higher degree approximations prevent closed-form expressions and suffer from Runge's phenomenon [S2].

## Operating characteristics
*   **Time Complexity:** The composition step is the bottleneck [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Algebraic Surface Raycasting originated from the need to render isosurfaces from voxel data without explicit mesh extraction [S1]. The method was formalized in the context of wavelet-based multiresolution isosurface rendering, where piecewise algebraic surfaces are rendered directly [S1]. It has been applied in medical visualization, engineering, and computer games [S1].

## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
[S2] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
