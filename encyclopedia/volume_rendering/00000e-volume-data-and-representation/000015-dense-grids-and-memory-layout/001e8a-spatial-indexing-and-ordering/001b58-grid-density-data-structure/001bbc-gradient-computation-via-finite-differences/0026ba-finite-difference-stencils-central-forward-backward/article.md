# Finite Difference Stencils (Central/Forward/Backward)
## Overview
Finite difference stencils approximate the spatial gradient of a scalar volume field by computing weighted differences of voxel values at discrete grid positions [G]. Unlike [Analytic Gradient Computation](2167-analytic-gradient-computation.md) which uses exact derivatives of the underlying function, or [Gradient Estimation from Samples](2180-gradient-estimation-from-samples.md) which relies on ray-marching samples, finite difference methods operate directly on the structured grid data using fixed local neighborhoods [G].

## Shared principles
All methods in this family approximate the partial derivative $\frac{\partial V}{\partial x_i}$ at a voxel center $\mathbf{p}$ using a linear combination of scalar field values $V(\mathbf{p}_k)$ at neighboring positions $\mathbf{p}_k$ [G]. The general form is:
$$ G_i = \sum_{k} w_k V(\mathbf{p}_k) $$
where $w_k$ are weights determined by the stencil type (central, forward, backward) and $h$ is the voxel spacing (step size) [G]. For isotropic grids, $h$ is uniform across all axes [G].

Boundary handling is required when stencil neighbors fall outside the volume domain; common strategies include clamping to the nearest boundary voxel, zero-padding, or extrapolation [G]. Clamping preserves the value at the edge but may introduce directional bias, while zero-padding can create artificial gradients at boundaries [G].

The core gradient computation for an isotropic grid using central differences is implemented as follows:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_central_gradient(grid, p, h):
    """
    Computes the gradient of a scalar field at point p using central differences.
    Assumes isotropic grid with spacing h. Boundary handling uses clamping [G].
    p is a tuple (x, y, z).
    """
    # Offsets for central difference
    dx = (h, 0.0, 0.0)
    dy = (0.0, h, 0.0)
    dz = (0.0, 0.0, h)
    
    # Evaluate field at neighbors
    v_plus_x = grid.sample((p[0] + dx[0], p[1] + dx[1], p[2] + dx[2]))
    v_minus_x = grid.sample((p[0] - dx[0], p[1] - dx[1], p[2] - dx[2]))
    v_plus_y = grid.sample((p[0] + dy[0], p[1] + dy[1], p[2] + dy[2]))
    v_minus_y = grid.sample((p[0] - dy[0], p[1] - dy[1], p[2] - dy[2]))
    v_plus_z = grid.sample((p[0] + dz[0], p[1] + dz[1], p[2] + dz[2]))
    v_minus_z = grid.sample((p[0] - dz[0], p[1] - dz[1], p[2] - dz[2]))
    
    # Compute partial derivatives
    gx = (v_plus_x - v_minus_x) / (2.0 * h)
    gy = (v_plus_y - v_minus_y) / (2.0 * h)
    gz = (v_plus_z - v_minus_z) / (2.0 * h)
    
    return (gx, gy, gz)
```

## Subtopics

### [Neumann Gradient](3342-neumann-gradient.md)
Approximates the gradient by fitting a 3D regression hyperplane to 26 neighbors, reducing staircase artifacts and directional bias at high computational cost. Choose when isotropic gradients are critical and performance is secondary.

### [Forward Difference Gradient](3362-forward-difference-gradient.md)
Uses a one-sided stencil ($V_{i+1} - V_i$) for first-order accuracy. Choose for real-time applications where memory bandwidth is limited, accepting orientation dependence and blocky artifacts.

### [4th-Order Finite Difference Gradient](4889-4th-order-finite-difference-gradient.md)
Employs a wider stencil and boundary extrapolation to achieve 4th-order accuracy. Choose for ray marching requiring smooth normals, provided the grid has at least 3 voxels per dimension.

### [Gradient Selection](5889-gradient-selection.md)
A runtime-configurable method that switches between central difference and Sobel stencils based on a mode parameter. Choose when flexibility in noise handling is needed without recompilation.

### [Gauss-Seidel with Successive Over-Relaxation (SOR)](6904-gauss-seidel-with-successive-over-relaxation-sor.md)
An iterative solver for the Laplace equation that uses finite difference approximations for the Laplacian. Choose for steady-state heat diffusion problems requiring fast convergence.

### [Brick-local Gradient Estimation](8810-brick-local-gradient-estimation.md)
Computes gradients within a brick's atlas slot using clamped central differences and span normalization. Choose for hierarchical grid structures to maintain continuity across brick boundaries without global lookups.

### [Sobel-based Gradient Estimation](9967-sobel-based-gradient-estimation.md)
Uses a 3x3x3 separable kernel (smoothing and differentiation) to estimate gradients. Choose for softer edges and edge strength detection, accepting higher computational cost.

### [Central Difference Stencils](9968-central-difference-stencils.md)
The standard second-order accurate method using symmetric neighbors ($V_{i+1} - V_{i-1}$). Choose for smooth fields requiring higher precision than one-sided methods.

### [Sharded Gradient Computation](12597-sharded-gradient-computation.md)
Computes gradients on partitioned volume shards, handling inter-shard boundary conditions in the z-dimension. Choose for distributed or GPU-accelerated rendering of massive volumes.

### WENO5 Interpolation
- **Definition**: Implementation of nominally fifth-order finite-difference WENO that returns the numerical flux for interpolation [S1].
- **Formula**: Given $v_1 = f(x-2dx)$, $v_2 = f(x-dx)$, $v_3 = f(x)$, $v_4 = f(x+dx)$ and $v_5 = f(x+2dx)$, return an interpolated value $f(x+dx/2)$ with the special property that $( f(x+dx/2) - f(x-dx/2) ) / dx = df/dx (x) + error$, where the error is fifth-order in smooth regions: $O(dx) \le error \le O(dx^5)$ [S1].
- **Parameters**: `scale2` (scaling factor, default 1.0), `v1` through `v5` (input values), `RealT` (type for scale2, defaults to ValueType) [S1].
- **History**: Introduced by Chi-Wang Shu. Referenced in 'High Order Finite Difference and Finite Volume WENO Schemes and Discontinuous Galerkin Methods for CFD' (ICASE Report No 2001-11, page 6) and ICASE No 97-65 (Shu, 1997) [S1].

## Background
Finite difference methods are foundational in numerical analysis for approximating derivatives of functions defined on discrete grids [G]. In the context of volume rendering, they were adopted to provide surface normals for shading models when the volume data was stored as discrete voxel arrays rather than analytic functions [G]. The specific WENO5 implementation is documented in OpenVDB's mathematical utilities, citing Chi-Wang Shu's work on high-order schemes for computational fluid dynamics [S1].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
