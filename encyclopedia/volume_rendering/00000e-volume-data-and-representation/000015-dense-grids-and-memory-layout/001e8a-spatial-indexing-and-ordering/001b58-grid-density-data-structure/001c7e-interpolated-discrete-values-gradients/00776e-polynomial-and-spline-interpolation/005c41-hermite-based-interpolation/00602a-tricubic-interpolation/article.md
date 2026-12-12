# Tricubic Interpolation

Also called: 3D Tricubic Interpolation, Tricubic Convolution Interpolation, Tricubic Hermite Interpolation

## Overview
Tricubic interpolation is a higher-order method for estimating values in a 3D scalar field by employing cubic polynomials over a $4 \times 4 \times 4$ neighborhood of 64 points [S2]. It provides $C^1$ continuity and fourth-order accuracy $O(h^4)$, making it superior to trilinear interpolation ($O(h^2)$, $C^0$) for smooth functions and gradient-sensitive tasks like volume rendering [S2]. It builds on [Hermite-based Interpolation](17109-hermite-based-interpolation.md) by using tensor-product cubic basis functions to ensure smooth gradients across cell boundaries [S1, unofficial][S2].

## How it works
**Inputs:**
*   A 3D scalar field $f$ defined on a uniform grid with spacing $h$ [S2].
*   A query point $\mathbf{p} = (x, y, z)$ in continuous space [G].
*   (Optional) Gradient data $\nabla f$ at grid vertices if using Hermite formulation; otherwise, only function values are used (Catmull-Rom variant) [S3, unofficial].

**Outputs:**
*   Interpolated scalar value $u(\mathbf{p})$ [G].
*   (Optional) Interpolated gradient $\nabla u(\mathbf{p})$ [G].

**Data Structures:**
*   The grid is stored as a 3D array. For a query point, the algorithm accesses a $4 \times 4 \times 4$ block of 64 neighboring grid vertices [S2].
*   Indices are determined by $\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor$ [G]. The stencil covers indices $i \in \{0,1,2,3\}$, $j \in \{0,1,2,3\}$, $k \in \{0,1,2,3\}$ relative to the base corner [G].

**Basis Functions:**
The method uses tensor-product cubic basis functions [S1, unofficial][S2]. Two common variants exist:
1.  **Hermite:** Requires values and derivatives [S3, unofficial]. Uses the standard cubic Hermite basis functions defined in the parent article [G].
2.  **Catmull-Rom (Spline):** Uses only function values [S4]. The blending functions $C_i(t)$ for $i \in \{0,1,2,3\}$ are:
    $$ C_0(t) = \frac{-t^3 + 2t^2 - t}{2} $$
    $$ C_1(t) = \frac{3t^3 - 5t^2 + 2}{2} $$
    $$ C_2(t) = \frac{-3t^3 + 4t^2 + t}{2} $$
    $$ C_3(t) = \frac{t^3 - t^2}{2} $$
    where $t$ is the local coordinate within the cell ($0 \le t < 1$) [S4].

**Algorithm Steps:**
1.  **Locate Stencil:** Determine the integer base coordinates $(x_0, y_0, z_0) = (\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor)$ [G]. Identify the 64 grid points in the range $[x_0, x_0+3] \times [y_0, y_0+3] \times [z_0, z_0+3]$ [S4].
2.  **Compute Local Coordinates:** Calculate fractional parts $u = x - x_0$, $v = y - y_0$, $w = z - z_0$ [G].
3.  **1D Interpolation (X-axis):** For each combination of $j \in \{0,1,2,3\}$ and $k \in \{0,1,2,3\}$, interpolate along the X-axis using the 4 points $f(x_0+i, y_0+j, z_0+k)$ for $i \in \{0,1,2,3\}$ [S1, unofficial]. Let the result be $V_{jk}(u)$.
    *   If using Catmull-Rom: $V_{jk}(u) = \sum_{i=0}^3 f_{x_0+i, y_0+j, z_0+k} C_i(u)$ [S4].
    *   If using Hermite: Use the 1D Hermite interpolation formula with values and $\partial_x f$ at the 4 points [G].
4.  **2D Interpolation (Y-axis):** For each $k \in \{0,1,2,3\}$, interpolate the 4 results $V_{0k}(v), V_{1k}(v), V_{2k}(v), V_{3k}(v)$ along the Y-axis [S1, unofficial]. Let the result be $W_k(u, v)$.
5.  **3D Interpolation (Z-axis):** Interpolate the 4 results $W_0(u, v), W_1(u, v), W_2(u, v), W_3(u, v)$ along the Z-axis to get the final value $u(\mathbf{p})$ [S1, unofficial].
    *   $u(\mathbf{p}) = \sum_{k=0}^3 W_k(u, v) C_k(w)$ (Catmull-Rom) or Hermite equivalent [S4].

**Pseudocode (Catmull-Rom Variant):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tricubic_catmull_rom(grid, x, y, z):
    # 1. Locate stencil base
    x0 = math.floor(x)
    y0 = math.floor(y)
    z0 = math.floor(z)
    
    # 2. Local coordinates
    u = x - x0
    v = y - y0
    w = z - z0
    
    # 3. Catmull-Rom basis functions
    def C(t, i):
        if i == 0: return (-t**3 + 2*t**2 - t) / 2.0
        if i == 1: return (3*t**3 - 5*t**2 + 2) / 2.0
        if i == 2: return (-3*t**3 + 4*t**2 + t) / 2.0
        if i == 3: return (t**3 - t**2) / 2.0

    # 4. Interpolate along X for all Y, Z neighbors
    # V[j][k] stores the interpolated value along X for fixed y_offset=j, z_offset=k
    V = [[0.0 for _ in range(4)] for _ in range(4)]
    for j in range(4):
        for k in range(4):
            val = 0.0
            for i in range(4):
                val += grid[x0+i][y0+j][z0+k] * C(u, i)
            V[j][k] = val

    # 5. Interpolate along Y for all Z neighbors
    # W[k] stores the interpolated value along Y for fixed z_offset=k
    W = [0.0 for _ in range(4)]
    for k in range(4):
        val = 0.0
        for j in range(4):
            val += V[j][k] * C(v, j)
        W[k] = val

    # 6. Interpolate along Z
    result = 0.0
    for k in range(4):
        result += W[k] * C(w, k)
        
    return result
```

**Edge Cases:**
*   **Boundary Conditions:** The $4 \times 4 \times 4$ stencil extends 3 units beyond the query cell [G]. If the query point is within 3 units of the grid boundary, extrapolation or clamping is required. Standard implementations often clamp indices or assume zero-gradient boundaries [G].

## Subtopics

### Tricubic Spline Approximation (Catmull-Rom)
A technique to estimate function values at vertices of grid $T$ using a tensor-product cubic Catmull-Rom spline, requiring a stencil of 64 vertices from grid $S$ [S4]. For a vertex $\mathbf{p}$ of grid $T$, the algorithm identifies the cell in grid $S$ containing $\mathbf{p}$ and uses the 64 vertices of the associated stencil cell [S4]. The function value is computed as $f(\mathbf{p}) = \sum_{k=0}^3 \sum_{j=0}^3 \sum_{i=0}^3 f_{\lfloor x_p \rfloor + i, \lfloor y_p \rfloor + j, \lfloor z_p \rfloor + k} C_i(u) C_j(v) C_k(w)$, where $C_i(t)$ are the cubic Catmull-Rom blending functions [S4].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query, but with a high constant factor. It requires 64 memory accesses and 64 multiplications/additions per dimension (tensor product), totaling roughly $64 \times 3$ operations for the full 3D interpolation if optimized, or more naively [G].
*   **Memory Complexity:** Requires access to a $4 \times 4 \times 4$ neighborhood. Cache locality can be poor if the grid is large and strides are large [G].
*   **Accuracy:** $O(h^4)$ for smooth functions, significantly better than trilinear's $O(h^2)$ [S2].
*   **Continuity:** $C^1$ continuous, ensuring smooth gradients. This reduces artifacts in volume rendering compared to trilinear [S2].
*   **Strengths:** High accuracy, smooth gradients, suitable for differentiable visualization [S2].
*   **Limitations:** High computational cost compared to trilinear or nearest-neighbor. Requires uniform grid spacing for the standard Catmull-Rom formulation [S4]. Not suitable for non-uniform or scattered data without modification (e.g., RBFs) [S2].

## Background
Tricubic interpolation is a standard technique in computer graphics and scientific visualization for high-quality volume rendering and image upsampling [S2]. It was discussed in the context of irradiance volumes for games, where Hermite patches were used to store radiance and gradients [S3, unofficial]. The Catmull-Rom variant for 3D grids is described in literature on high-quality isosurface rendering [S4]. It is widely used in medical imaging for volume upsampling due to its superior accuracy over trilinear methods [S2].

## Sources
[S1] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S2] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
[S3] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)
[S4] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
