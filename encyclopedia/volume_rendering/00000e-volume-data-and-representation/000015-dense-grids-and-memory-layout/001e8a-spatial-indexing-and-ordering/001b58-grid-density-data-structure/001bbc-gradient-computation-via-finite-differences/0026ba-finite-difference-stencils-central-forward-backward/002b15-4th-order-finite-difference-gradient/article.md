# 4th-Order Finite Difference Gradient

Also called: 4th-Order Accurate Finite Difference Scheme, Grid Normal Computation via 4th-Order Finite Differences

## Overview
The 4th-Order Finite Difference Gradient computes the gradient (normal vector) of a scalar field, typically a Signed Distance Function (SDF) grid, at every voxel center using a 4th-order accurate finite difference scheme [S1, unofficial]. It solves the problem of generating smooth normals for ray marching and shading in volume rendering, distinguishing itself from lower-order schemes by maintaining high accuracy even at domain boundaries through specific extrapolation techniques [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D scalar grid $V$ of resolution $(N_x, N_y, N_z)$, and the physical voxel size $h$ (assumed isotropic) [S1, unofficial].
- Output: Three 3D grids representing the partial derivatives $\frac{\partial V}{\partial x}$, $\frac{\partial V}{\partial y}$, and $\frac{\partial V}{\partial z}$, collectively forming the gradient vector field [S1, unofficial].

**Data Structures:**
- The grid is stored as a dense 3D array or tensor [G]. Indices range from $0$ to $N_i-1$ for each dimension $i \in \{x, y, z\}$ [G].

**Algorithm Steps:**
The method computes the gradient along each axis independently [S1, unofficial]. For a given axis (e.g., $x$), it constructs two shifted versions of the grid: a forward-shifted version ($X_1$) and a backward-shifted version ($X_2$) [S1, unofficial]. These shifts are handled such that boundary conditions are satisfied using 4th-order extrapolation rather than simple clamping or zero-padding [S1, unofficial].

1. **Define Boundary Indices:** Let $n_x = N_x - 1$, $n_y = N_y - 1$, and $n_z = N_z - 1$ be the maximum indices for each dimension [G].
2. **Compute Forward Difference Approximation ($X_1$):**
   - For indices $i = 0$ to $n_x-1$, the value is taken directly from the next voxel: $V(i+1, j, k)$ [S1, unofficial].
   - For the boundary index $i = n_x$, the value is extrapolated from the last three voxels of the grid using the formula:
     $$ V_{extrap} = 3V(n_x, j, k) - 3V(n_x-1, j, k) + V(n_x-2, j, k) $$ [S1, unofficial].
   - Concatenate the shifted interior values with the extrapolated boundary value to form $X_1$ [S1, unofficial].
3. **Compute Backward Difference Approximation ($X_2$):**
   - For the boundary index $i = 0$, the value is extrapolated from the first three voxels of the grid using the formula:
     $$ V_{extrap} = -3V(0, j, k) + 3V(1, j, k) + V(2, j, k) $$ [S1, unofficial].
   - For indices $i = 1$ to $n_x$, the value is taken directly from the previous voxel: $V(i-1, j, k)$ [S1, unofficial].
   - Concatenate the extrapolated boundary value with the shifted interior values to form $X_2$ [S1, unofficial].
4. **Calculate Gradient:**
   - The partial derivative along the axis is computed as:
     $$ G = \frac{X_1 - X_2}{2h} $$ [S1, unofficial].
5. **Repeat:** Apply steps 2–4 for the $y$ and $z$ axes, adjusting tensor dimensions and indexing accordingly [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_4th_order_gradient(grid, voxel_size):
    """
    Computes the gradient of a 3D scalar grid using 4th-order finite differences.
    grid: 3D array of shape (Nx, Ny, Nz).
    voxel_size: float, the physical spacing h.
    Returns: list of 3 arrays [grad_x, grad_y, grad_z].
    """
    Nx, Ny, Nz = grid.shape
    n_x, n_y, n_z = Nx - 1, Ny - 1, Nz - 1
    
    # X-axis gradient
    ext_0_x = 3 * grid[n_x] - 3 * grid[n_x-1] + grid[n_x-2]
    ext_n_x = -3 * grid[0] + 3 * grid[1] + grid[2]
    X_1 = [grid[i+1] for i in range(n_x)] + [ext_0_x]
    X_2 = [ext_n_x] + [grid[i-1] for i in range(1, n_x+1)]
    grad_x = [(X_1[i] - X_2[i]) / (2.0 * voxel_size) for i in range(Nx)]
    
    # Y-axis gradient
    ext_0_y = 3 * grid[:, n_y, :] - 3 * grid[:, n_y-1, :] + grid[:, n_y-2, :]
    ext_n_y = -3 * grid[:, 0, :] + 3 * grid[:, 1, :] + grid[:, 2, :]
    Y_1 = [grid[:, i+1, :] for i in range(n_y)] + [ext_0_y]
    Y_2 = [ext_n_y] + [grid[:, i-1, :] for i in range(1, n_y+1)]
    grad_y = [(Y_1[i] - Y_2[i]) / (2.0 * voxel_size) for i in range(Ny)]
    
    # Z-axis gradient
    ext_0_z = 3 * grid[:, :, n_z] - 3 * grid[:, :, n_z-1] + grid[:, :, n_z-2]
    ext_n_z = -3 * grid[:, :, 0] + 3 * grid[:, :, 1] + grid[:, :, 2]
    Z_1 = [grid[:, :, i+1] for i in range(n_z)] + [ext_0_z]
    Z_2 = [ext_n_z] + [grid[:, :, i-1] for i in range(1, n_z+1)]
    grad_z = [(Z_1[i] - Z_2[i]) / (2.0 * voxel_size) for i in range(Nz)]
    
    return [grad_x, grad_y, grad_z]
```

**Parameters:**
- `voxel_size` ($h$): The physical size of a single voxel. Used to normalize the finite difference result to physical units [S1, unofficial]. Typical values are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Grid Resolution:** The extrapolation formulas require at least 3 voxels in each dimension ($N_i \ge 3$) [G]. If $N_i < 3$, the indices $n_i-2$ or $2$ may be invalid [G]. In such cases, fallback to 2nd-order central differences or clamping is required [G].
- **Precision:** The extrapolation coefficients ($3, -3, 1$) can amplify noise if the grid is noisy. Smoothing the input grid before gradient computation is often recommended [G].

## Subtopics

### [2nd-Order Finite Difference Gradient](13052-2nd-order-finite-difference-gradient.md)
Uses a simpler 3-point stencil. Chosen when computational resources are limited or grid resolution is very low, but it is more susceptible to directional bias and artifacts compared to the 4th-order scheme.

## Operating characteristics
- **Time Complexity:** $O(N_x N_y N_z)$, as each voxel is accessed a constant number of times [G].
- **Memory Complexity:** $O(N_x N_y N_z)$ for storing the input grid and the three output gradient grids [G].
- **Performance:** Faster than spectral methods but more expensive than 2nd-order central differences due to the complex boundary handling logic [G].
- **Strengths:** Provides high-accuracy normals even at boundaries, avoiding the artificial gradients caused by zero-padding or clamping [S1, unofficial]. Ideal for SDF-based rendering where smooth normals are critical for shading [S1, unofficial].
- **Limitations:** Requires a minimum grid resolution of 3 voxels per dimension [G]. Sensitive to input noise due to the extrapolation coefficients [G].

## Background
The method originates from a 2020 implementation for differentiable rendering of Signed Distance Functions [S1, unofficial]. It was presented in the context of shape optimization and reconstruction [S1, unofficial].

## Sources
[S1] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
