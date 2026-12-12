# B-spline Field Interpolation

Also called: B-spline deformation field, Cubic B-spline field, Cubic B-spline interpolation for heterogeneous refractive fields, Heterogeneous refractive field representation

## Overview
B-spline Field Interpolation represents a continuous scalar or vector field (such as a heterogeneous refractive index or a deformation field) as a set of discrete grid values interpolated using cubic B-spline basis functions [S1][S2, unofficial]. It solves the problem of querying a smooth, continuously differentiable field from a grid of control points, ensuring $C^2$ continuity across grid boundaries [S2, unofficial]. Unlike Hermite-based interpolation which explicitly stores derivatives, B-spline interpolation achieves smoothness through the blending of neighboring control point weights, providing local support where each query depends on a fixed $4 \times 4 \times 4$ neighborhood [S2, unofficial]. It is chosen over Hermite methods when derivative storage is undesirable or when affine invariance and guaranteed higher-order continuity are required [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} = (x, y, z)$; a grid of control points defined by origin $(x_0, y_0, z_0)$, spacing $(dx, dy, dz)$, and scalar weights $w_{i,j,k}$ associated with each integer grid index $(i, j, k)$ [S2, unofficial]. For vector fields, three independent sets of weights are stored [S2, unofficial].
*   **Output:** The interpolated scalar value $u(\mathbf{p})$ or vector $\mathbf{u}(\mathbf{p})$ [S2, unofficial].

**Data Structures:**
*   **Grid:** A 3D array of weights $w_{i,j,k}$. The minimum grid size for a valid 3D field is $4 \times 4 \times 4$ (64 points) [S2, unofficial].
*   **Parameters:**
    *   $x_0, y_0, z_0$: Origin of the grid [S2, unofficial].
    *   $dx, dy, dz$: Spacing between control points [S2, unofficial].
    *   $w_{i,j,k}$: Weight at grid index $(i, j, k)$ [S2, unofficial].

**Basis Functions:**
The interpolation uses fixed cubic B-spline basis functions $B_0, B_1, B_2, B_3$ defined over the normalized local coordinate $\tilde{t} \in [0, 1]$ [S2, unofficial]:
$$ B_0(\tilde{t}) = \frac{(1 - \tilde{t})^3}{6} $$
$$ B_1(\tilde{t}) = \frac{3\tilde{t}^3 - 6\tilde{t}^2 + 4}{6} $$
$$ B_2(\tilde{t}) = \frac{-3\tilde{t}^3 + 3\tilde{t}^2 + 3\tilde{t} + 1}{6} $$
$$ B_3(\tilde{t}) = \frac{\tilde{t}^3}{6} $$
These functions sum to 1 and have local support [S2, unofficial].

**Algorithm Steps:**
1.  **Calculate Integer Indices:** Determine the base indices of the $4 \times 4 \times 4$ support grid for the query point $\mathbf{p}$ [S2, unofficial]:
    $$ i_x = \left\lfloor \frac{x - x_0}{dx} - 1 \right\rfloor $$
    $$ i_y = \left\lfloor \frac{y - y_0}{dy} - 1 \right\rfloor $$
    $$ i_z = \left\lfloor \frac{z - z_0}{dz} - 1 \right\rfloor $$
2.  **Calculate Normalized Coordinates:** Compute the local coordinates within the support cell [S2, unofficial]:
    $$ \tilde{x} = \frac{x - x_0}{dx} - 1 - i_x $$
    $$ \tilde{y} = \frac{y - y_0}{dy} - 1 - i_y $$
    $$ \tilde{z} = \frac{z - z_0}{dz} - 1 - i_z $$
3.  **Interpolate Value:** Compute the value $u$ by summing the weighted basis functions over the $4 \times 4 \times 4$ support grid [S2, unofficial]:
    $$ u(x, y, z) = \sum_{l=0}^{3} \sum_{m=0}^{3} \sum_{n=0}^{3} B_l(\tilde{x}) B_m(\tilde{y}) B_n(\tilde{z}) w_{i_x+l, i_y+m, i_z+n} $$
    For a vector field, this is repeated independently for each component using its respective weight set [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cubic_b_spline_basis(t):
    """
    Computes the 4 cubic B-spline basis functions for a normalized coordinate t in [0, 1].
    Returns a list [B0, B1, B2, B3].
    """
    t2 = t * t
    t3 = t2 * t
    b0 = (1.0 - t) ** 3 / 6.0
    b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    b3 = t3 / 6.0
    return [b0, b1, b2, b3]

def interpolate_b_spline_field(x, y, z, grid_origin, grid_spacing, weights):
    """
    Interpolates a value from a 3D B-spline field.
    
    Args:
        x, y, z: Query point coordinates.
        grid_origin: Tuple (x0, y0, z0) of the grid origin.
        grid_spacing: Tuple (dx, dy, dz) of the grid spacing.
        weights: 3D array of weights w[i, j, k].
        
    Returns:
        Interpolated scalar value u.
    """
    x0, y0, z0 = grid_origin
    dx, dy, dz = grid_spacing
    
    # Step 1: Calculate integer indices
    ix = math.floor((x - x0) / dx - 1)
    iy = math.floor((y - y0) / dy - 1)
    iz = math.floor((z - z0) / dz - 1)
    
    # Step 2: Calculate normalized coordinates
    x_tilde = (x - x0) / dx - 1 - ix
    y_tilde = (y - y0) / dy - 1 - iy
    z_tilde = (z - z0) / dz - 1 - iz
    
    # Step 3: Get basis function values
    b_x = cubic_b_spline_basis(x_tilde)
    b_y = cubic_b_spline_basis(y_tilde)
    b_z = cubic_b_spline_basis(z_tilde)
    
    # Step 4: Sum weighted contributions
    u = 0.0
    for l in range(4):
        for m in range(4):
            for n in range(4):
                w = weights[ix + l, iy + m, iz + n]
                u += b_x[l] * b_y[m] * b_z[n] * w
                
    return u
```

**Edge Cases and Pitfalls:**
*   **Non-Interpolatory Nature:** The field value at a control point ($\tilde{x}=0$) is not equal to the weight of that control point due to the blending of neighboring weights [S2, unofficial]. For example, with a single non-zero weight of 1, the field value at that point is $2/3$ [S2, unofficial].
*   **Gradient Computation:** For applications requiring direct connections (e.g., in path tracing), the gradient and Hessian must be computed analytically in $O(1)$ time to avoid numerical differentiation errors [S1].
*   **Boundary Conditions:** The method assumes the grid extends sufficiently to cover the query domain. Queries outside the grid bounds require clamping or extrapolation strategies not defined in the base method [G].

## Subtopics

### [B-spline Curve Modeling](14651-b-spline-curve-modeling.md)
B-spline Curve Modeling is a technique for generating smooth parametric space curves that interpolate a sequence of control points, primarily used to define the spines of volumetric flames. It is chosen over Hermite interpolation because it guarantees second-order continuity ($C^2$), preventing random twisting of the curve space, and possesses affine invariance. It builds on [B-spline Field Interpolation](11066-b-spline-field-interpolation.md) by applying uniform B-spline basis functions to 1D parametric curves rather than 3D scalar fields [G].

### [Cox-de Boor recursion for B-spline basis functions](16031-cox-de-boor-recursion-for-b-spline-basis-functions.md)
The Cox-de Boor recursion is a numerically stable algorithm for evaluating B-spline basis functions. It generalizes de Casteljau's algorithm for Bezier curves to B-splines. It sets itself apart from direct polynomial evaluation by using local support properties to limit computation to only $n+1$ control points per segment, ensuring efficiency and numerical stability.

### Time-varying B-spline Deformation Field
A time-varying displacement field $u(\mathbf{x}, t)$ parametrized by cubic B-splines on a fixed 3D grid, allowing arbitrary continuous position and time queries [S2, unofficial]. It is chosen when dynamic deformation needs to be represented smoothly without discretizing time into timesteps [S2, unofficial]. The grid of control points remains fixed in space, but the weights $w(t)$ vary with time [S2, unofficial]. The weights are generated implicitly as a function of time, often via a Multi-Layer Perceptron (MLP) $\phi(t) \to w(t)$, ensuring implicit time continuity and efficiency [S2, unofficial]. The displacement component $u$ at position $(x, y, z)$ and time $t$ is calculated by interpolating weights of the 64 closest grid points: $u(x, y, z, t) = \sum_{l=0}^3 \sum_{m=0}^3 \sum_{n=0}^3 B_l(\tilde{x}) B_m(\tilde{y}) B_n(\tilde{z}) w(t)_{i_x+l, i_y+m, i_z+n}$ [S2, unofficial]. Each grid point has trainable weights for each of the 3 displacement components ($u_x, u_y, u_z$), totaling $3 \times n_x \times n_y \times n_z$ degrees of freedom [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Coefficients (weights) can be computed in linear time $O(N)$ with respect to the number of data points, and interpolation values can be queried in constant time $O(1)$ [S1]. This is because the support is fixed at $4 \times 4 \times 4 = 64$ points regardless of grid size [S2, unofficial].
*   **Memory Complexity:** Requires storing one weight per control point. For a 3D grid of size $M \times N \times P$, memory is $O(MNP)$ [S1]. For vector fields, memory is tripled [S2, unofficial].
*   **Performance:** The constant-time interpolation and analytical gradient computation make it highly efficient for rendering and optimization tasks [S1].
*   **Strengths:** $C^2$ continuity, local support, affine invariance, and efficient $O(1)$ query time [S1][S2, unofficial].
*   **Limitations:** Non-interpolatory (values do not pass through control points), requiring careful interpretation of weights [S2, unofficial].
*   **When to use:** When smooth, differentiable fields are needed for rendering (e.g., refractive index) or deformation, and derivative information is required for optimization or direct lighting [S1][S2, unofficial].
*   **When not to use:** When exact interpolation of control point values is required (use Hermite or Lagrange instead) [S2, unofficial].

## Background
B-spline interpolation was introduced as a method for function interpolation using cubic B-splines, defined by a grid of control points and weights, where shape functions have local influence [S2, unofficial]. The mathematical foundation for B-splines was established by Unser [Unser 1999], who demonstrated their efficiency in coefficient computation and interpolation [S1]. In volume rendering, it was adopted to represent heterogeneous refractive fields, allowing for the calculation of refractive indices and their gradients for direct connections in path tracing [S1]. In neural rendering, it was adapted to represent time-varying deformation fields, where weights are parameterized by a neural network to allow arbitrary continuous position and time queries [S2, unofficial].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
[S2] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
