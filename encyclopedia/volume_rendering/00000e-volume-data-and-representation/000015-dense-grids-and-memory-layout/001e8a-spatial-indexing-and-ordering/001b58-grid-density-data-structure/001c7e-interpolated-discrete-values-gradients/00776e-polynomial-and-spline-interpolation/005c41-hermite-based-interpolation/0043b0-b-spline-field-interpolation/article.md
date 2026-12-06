# B-spline Field Interpolation

Also called: B-spline deformation field, Cubic B-spline field, Cubic B-spline interpolation for heterogeneous refractive fields, Heterogeneous refractive field representation

## Overview
B-spline Field Interpolation represents a continuous scalar or vector field (such as a heterogeneous refractive index or a deformation field) using a dense grid of control points and cubic B-spline basis functions [S1][S2, unofficial]. It solves the problem of querying a smooth, continuously differentiable field from discrete samples, ensuring $C^2$ continuity across voxel boundaries [S1][S2, unofficial]. It sets itself apart from linear or Hermite-based interpolation by using a $4 \times 4 \times 4$ support region and cubic basis functions that guarantee second-order continuity and affine invariance, allowing for analytical gradient and Hessian computation in constant time [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of control points defined by origin $\mathbf{x}_0 = (x_0, y_0, z_0)$, spacing $\mathbf{dx} = (dx, dy, dz)$, and dimensions $M \times N \times P$ [S1][S2, unofficial]. Each control point $(i, j, k)$ has an associated scalar weight $w_{i,j,k}$ (or a vector of weights for multi-component fields) [S1][S2, unofficial]. A query point $\mathbf{p} = (x, y, z)$ [S2, unofficial].
*   **Output:** The interpolated value $u(\mathbf{p})$ (and optionally its gradient $\nabla u(\mathbf{p})$) [S1][S2, unofficial].

**Data Structures:**
The field is stored as a 3D array of weights $W$ of shape $(M, N, P)$ [S1][S2, unofficial]. For vector fields (e.g., displacement), three such arrays are maintained for the $x, y, z$ components [S2, unofficial]. The minimum grid size for a valid 3D B-spline field is $4 \times 4 \times 4$ (64 control points) [S2, unofficial].

**Steps:**
1.  **Index Calculation:** Determine the integer indices $(i_x, i_y, i_z)$ of the bottom-left-back corner of the $4 \times 4 \times 4$ support block surrounding the query point $\mathbf{p}$ [S2, unofficial]:
    $$ i_x = \left\lfloor \frac{x - x_0}{dx} - 1 \right\rfloor $$
    $$ i_y = \left\lfloor \frac{y - y_0}{dy} - 1 \right\rfloor $$
    $$ i_z = \left\lfloor \frac{z - z_0}{dz} - 1 \right\rfloor $$
    The support region spans indices $[i_x, i_x+3]$, $[i_y, i_y+3]$, and $[i_z, i_z+3]$ [S2, unofficial].

2.  **Normalized Coordinates:** Calculate the fractional coordinates $(\tilde{x}, \tilde{y}, \tilde{z})$ within the local support cell, normalized to the range $[0, 1]$ [S2, unofficial]:
    $$ \tilde{x} = \frac{x - x_0}{dx} - 1 - i_x $$
    $$ \tilde{y} = \frac{y - y_0}{dy} - 1 - i_y $$
    $$ \tilde{z} = \frac{z - z_0}{dz} - 1 - i_z $$

3.  **Basis Evaluation:** Compute the cubic B-spline basis functions $B_0, B_1, B_2, B_3$ for each dimension using the normalized coordinates [S2, unofficial]:
    $$ B_0(\tilde{x}) = \frac{(1 - \tilde{x})^3}{6} $$
    $$ B_1(\tilde{x}) = \frac{3\tilde{x}^3 - 6\tilde{x}^2 + 4}{6} $$
    $$ B_2(\tilde{x}) = \frac{-3\tilde{x}^3 + 3\tilde{x}^2 + 3\tilde{x} + 1}{6} $$
    $$ B_3(\tilde{x}) = \frac{\tilde{x}^3}{6} $$
    These functions satisfy the partition of unity ($\sum B_i = 1$) and provide $C^2$ continuity [S2, unofficial].

4.  **Weighted Summation:** Compute the interpolated value $u(\mathbf{p})$ by summing the products of the basis functions and the weights of the 64 control points in the support region [S2, unofficial]:
    $$ u(\mathbf{p}) = \sum_{l=0}^{3} \sum_{m=0}^{3} \sum_{n=0}^{3} B_l(\tilde{x}) B_m(\tilde{y}) B_n(\tilde{z}) w_{i_x+l, i_y+m, i_z+n} $$
    For vector fields, this is performed independently for each component [S2, unofficial].

5.  **Gradient Computation (Optional):** To support direct connections in path tracing or optimization, the gradient $\nabla u(\mathbf{p})$ is computed analytically in $O(1)$ time by differentiating the basis functions with respect to $\tilde{x}, \tilde{y}, \tilde{z}$ and scaling by the inverse grid spacing [S1]. Numerical differentiation is avoided to prevent errors and maintain performance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def b_spline_interpolate(grid, origin, spacing, p):
    """
    Interpolate a value from a 3D B-spline field.
    
    Args:
        grid: 3D numpy array of shape (M, N, P) containing control point weights.
        origin: Tuple (x0, y0, z0) defining the grid origin.
        spacing: Tuple (dx, dy, dz) defining the grid spacing.
        p: Tuple (x, y, z) query point coordinates.
        
    Returns:
        float: Interpolated value u(p).
    """
    x, y, z = p
    x0, y0, z0 = origin
    dx, dy, dz = spacing
    
    # 1. Calculate integer indices for the 4x4x4 support block
    ix = math.floor((x - x0) / dx - 1)
    iy = math.floor((y - y0) / dy - 1)
    iz = math.floor((z - z0) / dz - 1)
    
    # 2. Calculate normalized coordinates within the support region [0, 1]
    tx = (x - x0) / dx - 1 - ix
    ty = (y - y0) / dy - 1 - iy
    tz = (z - z0) / dz - 1 - iz
    
    # 3. Evaluate cubic B-spline basis functions
    def basis(t):
        t2 = t * t
        t3 = t2 * t
        b0 = (1 - t) ** 3 / 6.0
        b1 = (3 * t3 - 6 * t2 + 4) / 6.0
        b2 = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6.0
        b3 = t3 / 6.0
        return b0, b1, b2, b3
    
    bx = basis(tx)
    by = basis(ty)
    bz = basis(tz)
    
    # 4. Compute weighted sum over the 4x4x4 support region
    value = 0.0
    for l in range(4):
        for m in range(4):
            for n in range(4):
                # Gather weight from grid, handling boundary checks if necessary [G]
                w = grid[ix + l, iy + m, iz + n]
                value += bx[l] * by[m] * bz[n] * w
                
    return value
```

**Parameters:**
*   **Grid Origin ($x_0, y_0, z_0$):** The coordinate of the first control point [S2, unofficial].
*   **Grid Spacing ($dx, dy, dz$):** The distance between adjacent control points [S2, unofficial]. Default step size in implementations is often 1 mm [S1].
*   **Precision:** For exact intersection with boundaries in path tracing, a precision of 1 µm is used [S1].

**Edge Cases and Pitfalls:**
*   **Non-Interpolatory Nature:** The field value at a control point ($\tilde{x}=0$) is generally *not* equal to the weight of that control point due to the blending of neighboring weights [S2, unofficial]. For example, a single non-zero weight in a 1D field results in a peak value of $2/3$ at the control point location [S2, unofficial].
*   **Boundary Conditions:** The method assumes the query point lies within the support of the grid [G]. Queries outside the grid bounds require extrapolation or clamping [G].
*   **Gradient Accuracy:** Numerical differentiation must be avoided for gradients and Hessians required by direct connections in rendering; analytical derivatives of the basis functions must be used to ensure $O(1)$ performance and accuracy [S1].

## Subtopics

### [B-spline Curve Modeling](14651-b-spline-curve-modeling.md)
B-spline Curve Modeling applies uniform B-spline basis functions to 1D parametric curves rather than 3D scalar fields [G]. It is chosen over Hermite interpolation because it guarantees second-order continuity ($C^2$), preventing random twisting of the curve space, and possesses affine invariance. It is primarily used to define the spines of volumetric flames.

### [Cox-de Boor recursion for B-spline basis functions](16031-cox-de-boor-recursion-for-b-spline-basis-functions.md)
The Cox-de Boor recursion is a numerically stable algorithm for evaluating B-spline basis functions. It solves the problem of efficiently computing the shape functions that define the local influence of control points in a B-spline field. It sets itself apart from direct polynomial evaluation by using a recursive linear combination of lower-degree basis functions, which avoids numerical instability and leverages the local support property of B-splines.

### Time-varying B-spline Deformation Field
A time-varying displacement field $\mathbf{u}(\mathbf{x}, t)$ parametrized by cubic B-splines on a fixed 3D grid, allowing arbitrary continuous position and time queries [S2, unofficial]. The grid control points remain fixed in space, but the weights $w(t)$ vary with time [S2, unofficial]. The weights are generated implicitly as a function of time $t$ by a Multi-Layer Perceptron (MLP) $\phi(t) \rightarrow w(t)$, rather than being discretized into timesteps [S2, unofficial]. This approach ensures implicit time continuity and efficiency [S2, unofficial]. The displacement component $u$ at position $(x, y, z)$ and time $t$ is calculated by interpolating the weights of the 64 closest grid points using the same cubic B-spline basis functions as the static case [S2, unofficial]. For a 3D displacement field, the minimum number of degrees of freedom is $3 \times 64 = 192$ weights [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Coefficient computation is linear time $O(N)$ [S1]. Interpolation at a query point is $O(1)$ constant time, as it only requires accessing 64 control points and evaluating basis functions [S1][S2, unofficial].
*   **Memory Complexity:** The memory footprint is proportional to the number of control points [S2, unofficial]. For a scalar field, it is $M \times N \times P$ weights [S1][S2, unofficial]. For a vector field (e.g., displacement), it is $3 \times M \times N \times P$ weights [S2, unofficial]. The minimum grid size is $4 \times 4 \times 4$ [S2, unofficial].
*   **Strengths:** Provides $C^2$ continuity, ensuring smooth gradients and Hessians which are critical for direct connections in path tracing and optimization [S1]. Analytical gradients are available in $O(1)$ time [S1]. Local support reduces computational cost compared to global basis functions [S2, unofficial].
*   **Limitations:** The field is not interpolatory (control points do not lie on the surface), which may require careful initialization or fitting [S2, unofficial]. Boundary handling requires explicit care [G].
*   **When to use:** When smooth, differentiable fields are required for rendering (e.g., heterogeneous refractive indices) or deformation (e.g., medical imaging registration) [S1][S2, unofficial].
*   **When not to use:** When exact interpolation of data points is required (use Hermite or Lagrange instead) [S2, unofficial].

## Background
B-spline interpolation was introduced as a method for function interpolation using cubic B-splines, defined by a grid of control points and weights [S2, unofficial]. The method was adopted in volume rendering for representing heterogeneous refractive fields to enable direct connections in path tracing [S1]. It was also adapted for neural rendering to represent time-varying deformation fields in dynamic tomography [S2, unofficial]. The basis functions are based on the work of Unser [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
[S2] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
