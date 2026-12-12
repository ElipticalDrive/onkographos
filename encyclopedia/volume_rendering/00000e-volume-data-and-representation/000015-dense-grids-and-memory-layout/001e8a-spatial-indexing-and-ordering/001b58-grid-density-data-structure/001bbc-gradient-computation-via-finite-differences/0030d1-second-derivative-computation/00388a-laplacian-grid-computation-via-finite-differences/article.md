# Laplacian Grid Computation via Finite Differences

Also called: First Derivative and Laplacian Operators, Laplacian Field Transformation, Laplian Grid Computation via Finite Differences, Volume Laplacian, applyDx, applyDy

## Overview
This method computes the discrete Laplacian $\nabla^2 f$ of a scalar field $f$ on a grid by applying finite difference stencils to approximate second derivatives [S2]. It quantifies local curvature or edge strength in volumetric data for regularization in inverse problems and image processing [S1, unofficial][S2]. It differs from [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md) by computing the trace of the Hessian rather than the normalized mean, and from [Divergence Grid Computation](3151-divergence-grid-computation.md) by operating on a scalar field rather than a vector field [G]. It builds on [Second Derivative Computation](6353-second-derivative-computation.md) by providing specific implementations for the Laplacian operator using forward/backward and central difference conventions [S1, unofficial][S2].

## How it works
The method supports two primary computational approaches: a standard central difference approach used in visualization software [S2], and a matrix-operator approach used in inverse problem solvers that allows for weighted regularization [S1, unofficial].

### Inputs and Outputs
*   **Input**: A scalar field $f$ on a grid. In the matrix approach, $f$ is treated as a flattened vector or 2D array [S1, unofficial]. In the stencil approach, $f$ is a 3D array of shape $(D_x, D_y, D_z)$ [S2].
*   **Output**: The Laplacian grid $\Delta f$, with the same dimensions as $f$ [S1, unofficial][S2].

### Data Structures
*   **Grid $f$**: A dense array of floating-point values representing the scalar field [S1, unofficial][S2].
*   **Weight Matrix $\Gamma$ (Optional)**: In the weighted variant, a diagonal matrix or element-wise multiplier used to weight derivatives along specific axes [S1, unofficial].

### Steps: Standard Central Difference (3D)
This approach approximates the Laplacian as the sum of second derivatives along each axis [S2].

1.  **Initialize Output**: Create an output grid $L$ of the same shape as $f$, initialized to zero [S2].
2.  **Iterate Interior Voxels**: For each voxel $(i, j, k)$ where $0 < i < D_x-1$, $0 < j < D_y-1$, and $0 < k < D_z-1$:
    *   Compute the second difference along the X-axis: $d_{xx} = f(i-1, j, k) - 2f(i, j, k) + f(i+1, j, k)$ [S2].
    *   Compute the second difference along the Y-axis: $d_{yy} = f(i, j-1, k) - 2f(i, j, k) + f(i, j+1, k)$ [S2].
    *   Compute the second difference along the Z-axis: $d_{zz} = f(i, j, k-1) - 2f(i, j, k) + f(i, j, k+1)$ [S2].
    *   Set $L(i, j, k) = d_{xx} + d_{yy} + d_{zz}$ [S2].
3.  **Handle Boundaries**: Set all voxels on the boundary of the grid (where any index is 0 or $D-1$) to zero [S2]. This assumes zero-padding outside the domain [G].
4.  **Normalization**: If the grid has physical voxel spacing $\Delta x$, multiply the result by $1/\Delta x^2$ [G].

### Steps: Matrix Operator Approach (2D/Flattened)
This approach uses forward and backward difference operators to construct the Laplacian matrix implicitly [S1, unofficial].

**Definitions**: Let $f$ be a 2D grid of shape $(H, W)$. The operators are defined as follows [S1, unofficial]:
1.  **Forward Difference along Rows (X-axis)**: Compute $D_x f$ using `np.diff(f, axis=0)`, resulting in shape $(H-1, W)$. Append a zero row at the bottom to maintain shape $(H, W)$ [S1, unofficial].
2.  **Forward Difference along Columns (Y-axis)**: Compute $D_y f$ using `np.diff(f, axis=1)`, resulting in shape $(H, W-1)$. Append a zero column at the right to maintain shape $(H, W)$ [S1, unofficial].
3.  **Backward Difference (Transpose of Forward)**: The transpose operator $D_x^T$ is computed as `np.vstack([-u[0:1, :], -np.diff(u[:-1, :], axis=0), u[-2:-1, :]])` [S1, unofficial]. The transpose operator $D_y^T$ is computed as `np.hstack([-u[:, 0:1], -np.diff(u[:, :-1], axis=1), u[:, -2:-1]])` [S1, unofficial].
4.  **Compute Laplacian**: 
    *   **Unweighted**: $\Delta f = D_x^T D_x f + D_y^T D_y f$ [S1, unofficial].
    *   **Weighted (with $\Gamma$)**: If a weight matrix $\Gamma$ is provided, the operation is $\Delta_\Gamma f = \sqrt{\Gamma} D_x^T (\sqrt{\Gamma} D_x f) + \sqrt{\Gamma} D_y^T (\sqrt{\Gamma} D_y f)$ [S1, unofficial]. If $\Gamma$ is not an array, it is treated as the identity matrix [S1, unofficial].

### Pseudocode (Matrix Operator Approach)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def apply_dx(u):
    """Forward difference along axis 0 (rows)."""
    diff = np.diff(u, axis=0)
    return np.vstack([diff, np.zeros((1, u.shape[1]), dtype=u.dtype)])

def apply_dy(u):
    """Forward difference along axis 1 (columns)."""
    diff = np.diff(u, axis=1)
    return np.hstack([diff, np.zeros((u.shape[0], 1), dtype=u.dtype)])

def apply_dx_trans(u):
    """Transpose of forward difference along axis 0 (Backward difference)."""
    return np.vstack([-u[0:1, :], -np.diff(u[:-1, :], axis=0), u[-2:-1, :]])

def apply_dy_trans(u):
    """Transpose of forward difference along axis 1 (Backward difference)."""
    return np.hstack([-u[:, 0:1], -np.diff(u[:, :-1], axis=1), u[:, -2:-1]])

def laplacian_matrix_operator(f, gamma=None):
    """
    Compute Laplacian using matrix operators.
    f: 2D numpy array (H, W)
    gamma: Optional weight matrix or scalar. If None, unweighted.
    """
    if gamma is None:
        return (apply_dx_trans(apply_dx(f)) + apply_dy_trans(apply_dy(f))).flatten()
    
    if not isinstance(gamma, np.ndarray):
        gamma = np.ones_like(f)
        
    sqrt_g = np.sqrt(gamma)
    # Apply weights element-wise for grid data to match source [S1, unofficial] intent
    # while avoiding dimension mismatch with matrix multiplication @
    dxx = apply_dx_trans(apply_dx(f) * sqrt_g) * sqrt_g
    dyy = apply_dy_trans(apply_dy(f) * sqrt_g) * sqrt_g
    return (dxx + dyy).flatten()
```

### Parameters
*   **Gamma ($\Gamma$)**: Weighting factor for anisotropic Laplacian. Default is identity (unweighted) [S1, unofficial].
*   **Boundary Condition**: Zero-padding is the default assumption in the matrix operator approach [S1, unofficial]. The stencil approach explicitly sets boundary voxels to zero [S2].

### Edge Cases and Pitfalls
*   **Noise Amplification**: The Laplacian is a high-pass filter that significantly amplifies high-frequency noise. Pre-smoothing the input field $f$ (e.g., with a Gaussian filter) is often necessary before computing the Laplacian [S2].
*   **Boundary Artifacts**: Setting boundary voxels to zero creates a discontinuity if the field values at the edge are non-zero. This introduces artifacts. Zero-padding assumes the field is zero outside the domain [S2].
*   **Precision**: When using the matrix operator approach with large grids, the resulting matrix can be sparse but large. Using sparse matrix formats is recommended for memory efficiency [G].

## Subtopics

### Time Smoothness Regularization via Second Derivative
A regularizer that enforces smoothness over the time dimension of spatiotemporal grids by penalizing the second derivative [S3, unofficial].
*   **Identification**: If grid length is 3, there are no time grids. If grid length is not 3, time grids are indices [2, 4, 5] [S3, unofficial].
*   **Computation**: For each time grid, compute plane smoothness as $\frac{1}{N} \sum (t_{i+2} - 2t_{i+1} + t_i)^2$, where the second difference is computed along the time dimension [S3, unofficial].
*   **Usage**: Applied during training to enforce temporal consistency in dynamic scene representations [S3, unofficial].

### Heat Diffusion Simulator via Implicit Euler and Jacobi
A differentiable physics simulator for heat diffusion using implicit Euler time discretization solved via Jacobi iterative scheme, validating physical fidelity through analytical consistency checks [S4, unofficial].
*   **Governing Equation**: $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$, where $T$ is temperature and $\alpha$ is constant isotropic thermal diffusivity [S4, unofficial].
*   **Initial Condition**: A Gaussian distribution $T(x,0) = A \exp(-\|x - x_0\|^2 / (2\sigma_0^2))$ [S4, unofficial].
*   **Numerical Method**: The spatial Laplacian $\nabla^2 T$ is computed on a uniform Cartesian grid. Time advancement uses the Implicit Euler scheme, solved via Jacobi iterations [S4, unofficial].
*   **Boundary Conditions**: Periodic in X and Y; Zero-flux (Neumann) in Z [S4, unofficial].
*   **Validation**: The variance $\sigma^2(t)$ of the temperature distribution grows linearly as $\sigma^2(t) = \sigma_0^2 + 2\alpha t$. The simulator is validated by checking that the measured slope $d\sigma^2/dt$ matches $2\alpha$ [S4, unofficial].
*   **Pitfall**: An initial transient period exists before the linear growth stabilizes; regression should be performed after this period [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ for the stencil method, where $N$ is the number of voxels, as each voxel is visited a constant number of times [S2]. The matrix operator approach has similar complexity for the forward/backward passes, but constructing the full matrix explicitly is $O(N^2)$ or more, so it is typically applied implicitly [S1, unofficial].
*   **Memory Complexity**: $O(N)$ to store the input and output grids [S1, unofficial][S2].
*   **Strengths**: Simple to implement; computationally efficient; provides a direct measure of local curvature; widely applicable for regularization [S1, unofficial][S2].
*   **Limitations**: Highly sensitive to noise; boundary effects are significant unless handled carefully; the standard 3D stencil assumes isotropic grid spacing [S2].
*   **When to Use**: Edge detection, smoothing regularization, solving Poisson equations, physics-based simulation (heat diffusion) [S1, unofficial][S2][S4, unofficial].
*   **When Not to Use**: When noise is high and pre-smoothing is not feasible; when anisotropic features require higher-order or directional derivatives not captured by the trace of the Hessian [G].

## Background
The Laplacian operator is a fundamental concept in vector calculus and partial differential equations. In the context of discrete grids, its approximation via finite differences is a standard technique in numerical analysis. The specific matrix operator formulation using forward and backward differences (adjoints) is commonly used in inverse problem solvers and image processing libraries [S1, unofficial]. The stencil approach using $v(i-1)-2v(i)+v(i+1)$ is standard in visualization software for edge detection and filtering [S2]. The use of Laplacian in heat diffusion simulation is a classic application of the finite difference method to parabolic PDEs [S4, unofficial].

## Sources
[S1] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S3] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S4] [2603.11045] Neural Field Thermal Tomography: A Differentiable Physics ..., https://arxiv.org/abs/2603.11045, fetched 2026-10-29 (unofficial)
