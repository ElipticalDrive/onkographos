# Tricubic Interpolation
Also called: 3D Tricubic Interpolation, Tricubic Convolution Interpolation, Tricubic Hermite Interpolation

## Overview
Tricubic interpolation is a higher-order method that approximates a continuous scalar field from a discrete grid by evaluating cubic polynomials over a $4 \times 4 \times 4$ neighborhood of 64 points [S2]. It provides $C^1$ continuity and fourth-order accuracy $O(h^4)$, making it superior to trilinear interpolation for smooth functions in gradient-sensitive tasks like volume rendering [S2]. It is chosen when differentiable outputs are required, at the cost of increased computational expense [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A dense grid $\mathbf{G}$ of shape $(D_x, D_y, D_z)$ containing scalar values [G]. A query point $\mathbf{p} = (x, y, z)$ in continuous space [G]. Grid origin $\mathbf{x}_0 = (x_0, y_0, z_0)$ and spacing $\mathbf{dx} = (dx, dy, dz)$ [G].
*   **Output:** The interpolated scalar value $u(\mathbf{p})$ [G].

**Data Structures:**
*   **Grid $\mathbf{G}$:** 3D array of scalars [G].
*   **Basis Coefficients:** Cubic Catmull-Rom blending functions $C_0(t), C_1(t), C_2(t), C_3(t)$ [S4].

**Numbered Steps:**
1.  **Coordinate Mapping:** Transform the continuous query point to voxel space: $x' = (x - x_0)/dx$, $y' = (y - y_0)/dy$, $z' = (z - z_0)/dz$. Compute integer base indices $i = \lfloor x' \rfloor, j = \lfloor y' \rfloor, k = \lfloor z' \rfloor$ and fractional coordinates $u = x' - i, v = y' - j, w = z' - k$ [G].
2.  **Support Selection:** Select the $4 \times 4 \times 4$ block of 64 vertices surrounding the query point. The indices are $(i+\alpha, j+\beta, k+\gamma)$ for $\alpha, \beta, \gamma \in \{0, 1, 2, 3\}$ [S2, S4].
3.  **Basis Evaluation:** Compute the Catmull-Rom blending functions for each fractional coordinate:
    $$ C_0(t) = -\frac{1}{2}t^3 + t^2 - \frac{1}{2}t $$
    $$ C_1(t) = \frac{3}{2}t^3 - \frac{5}{2}t^2 + 1 $$
    $$ C_2(t) = -\frac{3}{2}t^3 + 2t^2 + \frac{1}{2}t $$
    $$ C_3(t) = \frac{1}{2}t^3 - \frac{1}{2}t^2 $$
    where $t \in [0, 1]$ [S4].
4.  **Tensor Product Interpolation:** Perform interpolation sequentially along each axis using the selected 64 points [S1, unofficial].
    *   **X-interpolation:** For each fixed $y_{idx} \in \{0,1,2,3\}$ and $z_{idx} \in \{0,1,2,3\}$, interpolate along the X-axis using the 4 points in X. This yields 16 intermediate values [S1, unofficial].
    *   **Y-interpolation:** For each fixed $z_{idx} \in \{0,1,2,3\}$, interpolate along the Y-axis using the 4 results from the X-interpolation [S1, unofficial].
    *   **Z-interpolation:** Interpolate along the Z-axis using the 4 results from the Y-interpolation to produce the final scalar value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tricubic_interpolate(grid, p, origin, spacing):
    """
    Tricubic Convolution Interpolation using a 4x4x4 support.
    grid: 3D array of scalar values
    p: (x, y, z) query point
    origin: (x0, y0, z0) grid origin
    spacing: (dx, dy, dz) grid spacing
    """
    # 1. Coordinate mapping to voxel space
    x_v = (p[0] - origin[0]) / spacing[0]
    y_v = (p[1] - origin[1]) / spacing[1]
    z_v = (p[2] - origin[2]) / spacing[2]

    ix, iy, iz = math.floor(x_v), math.floor(y_v), math.floor(z_v)
    u, v, w = x_v - ix, y_v - iy, z_v - iz

    # 2. Catmull-Rom basis functions
    def catmull_rom(t):
        t2, t3 = t*t, t*t*t
        c0 = -0.5*t3 + t2 - 0.5*t
        c1 = 1.5*t3 - 2.5*t2 + 1.0
        c2 = -1.5*t3 + 2.0*t2 + 0.5*t
        c3 = 0.5*t3 - 0.5*t2
        return c0, c1, c2, c3

    cu = catmull_rom(u)
    cv = catmull_rom(v)
    cw = catmull_rom(w)

    # 3. Boundary clamping (standard practice) [G]
    def clamp(idx, dim_size):
        return max(0, min(idx, dim_size - 1))

    # 4. X-interpolation: 16 intermediate values
    # ux[dy][dz] stores the interpolated value for fixed y_idx=dy, z_idx=dz
    ux = [[0.0] * 4 for _ in range(4)]
    for dy in range(4):
        for dz in range(4):
            y_idx = clamp(iy + dy, grid.shape[1])
            z_idx = clamp(iz + dz, grid.shape[2])
            val = (cu[0] * grid[clamp(ix, grid.shape[0]), y_idx, z_idx] +
                   cu[1] * grid[clamp(ix + 1, grid.shape[0]), y_idx, z_idx] +
                   cu[2] * grid[clamp(ix + 2, grid.shape[0]), y_idx, z_idx] +
                   cu[3] * grid[clamp(ix + 3, grid.shape[0]), y_idx, z_idx])
            ux[dy][dz] = val

    # 5. Y-interpolation: 4 intermediate values
    uy = [0.0] * 4
    for dz in range(4):
        val = (cv[0] * ux[0][dz] +
               cv[1] * ux[1][dz] +
               cv[2] * ux[2][dz] +
               cv[3] * ux[3][dz])
        uy[dz] = val

    # 6. Z-interpolation: Final scalar value
    result = (cw[0] * uy[0] +
              cw[1] * uy[1] +
              cw[2] * uy[2] +
              cw[3] * uy[3])
    return result
```

**Parameters:**
*   **Grid Spacing:** Uniform spacing is assumed in the standard formulation [S4]; non-uniform spacing requires basis function adjustment [G].
*   **Boundary Conditions:** Not given in the sources; standard practice is clamping or repeating indices [G].

**Edge Cases:**
*   **Precision:** Cubic polynomials can exhibit oscillations (Runge's phenomenon) if data is not smooth [S2].
*   **Boundaries:** The $4 \times 4 \times 4$ support extends beyond the query voxel. Indices must be clamped to the grid boundaries [G].

## Subtopics

### Tricubic Hermite Interpolation
Uses 8 vertices and their stored gradients (tangents) to construct cubic patches, requiring fewer memory accesses than the 64-point convolution method but demanding gradient data [S3, unofficial]. Chosen when gradients are explicitly available and memory bandwidth is constrained [S3, unofficial]. [Hermite-based Interpolation](17109-hermite-based-interpolation.md)

### Tricubic Spline Approximation (Catmull-Rom)
A technique to estimate function values at vertices of grid $T$ using a tensor-product cubic Catmull-Rom spline, requiring a stencil of 64 vertices from grid $S$ [S4]. Chosen for smooth isosurface rendering and uniform grid upsampling [S4]. [Tricubic Spline Approximation](link)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query, but with a high constant factor due to 64 points and cubic arithmetic [S2].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Performance:** Slower than trilinear due to more coefficients and arithmetic operations [S2].
*   **Strengths:** $C^1$ continuity, $O(h^4)$ accuracy, reduced artifacts in volume rendering [S2].
*   **Limitations:** High computational cost, potential for overshoot/undershoot on non-smooth data [S2].
*   **When to use:** Visualization requiring smooth gradients, medical imaging upsampling [S2].
*   **When not to use:** Real-time rendering with strict latency constraints, non-smooth data [S2].

## Background
Tricubic interpolation originates from the need for higher-order smoothness in volume rendering and medical imaging [S2]. It was highlighted in the context of irradiance volumes for games, where Hermite patches were used to reduce GPU memory requirements compared to higher-order spherical harmonics [S3, unofficial].

## Sources
[S1] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S2] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
[S3] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)
[S4] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
