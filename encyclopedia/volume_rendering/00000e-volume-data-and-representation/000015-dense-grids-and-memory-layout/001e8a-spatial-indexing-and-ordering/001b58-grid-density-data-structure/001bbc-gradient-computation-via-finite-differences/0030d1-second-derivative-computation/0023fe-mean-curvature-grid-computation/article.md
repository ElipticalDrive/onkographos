# Mean Curvature Grid Computation


## Overview
Computes the mean curvature $\kappa = \nabla \cdot (\frac{\nabla f}{|\nabla f|})$ at every active voxel of a scalar field grid $f$ [S1, unofficial]. It avoids intermediate gradient grids by evaluating all derivatives within a single stencil pass [S1, unofficial].

## How it works
**Inputs**: A discrete scalar grid $f$ with active voxels and voxel size [S1, unofficial].
**Outputs**: A scalar grid of mean curvature values $\kappa$ [S1, unofficial].

**Data Structures**:
- `BoxStencil`: A temporary structure holding values of $f$ at the 27 neighbors of the current voxel (3×3×3 box) [S1, unofficial].
- `data[c]`: The output value at coordinate $c$ [S1, unofficial].

**Parameters**:
- `half`: The scalar multiplier $0.5$ for first derivatives [S1, unofficial].
- `quarter`: The scalar multiplier $0.25$ for cross derivatives [S1, unofficial].

**Steps**:
1. Initialize a `BoxStencil` with the grid tree [S1, unofficial].
2. Iterate over all active voxels $(c, \_)$ in the grid tree [S1, unofficial].
3. Move the stencil to the current coordinate $c$ [S1, unofficial].
4. Retrieve the center value of the stencil [S1, unofficial].
5. Compute first derivatives $f_x, f_y, f_z$ using central differences with half multiplier [S1, unofficial].
6. Compute $\text{grad\_sq} = f_x^2 + f_y^2 + f_z^2$ [S1, unofficial].
7. If $\text{grad\_sq} < \text{eps}(T)$, set $\text{data}[c] = \text{zero}(T)$ and continue to next voxel [S1, unofficial].
8. Compute second derivatives $f_{xx}, f_{yy}, f_{zz}$ using the center value and two multiplier [S1, unofficial].
9. Compute cross derivatives $f_{xy}, f_{xz}, f_{yz}$ using quarter multiplier [S1, unofficial].
10. Compute the numerator of the curvature formula [S1, unofficial].
11. Compute the final curvature as $\text{numer} / (\text{grad\_sq} \cdot \sqrt{\text{grad\_sq}})$ and store in $\text{data}[c]$ [S1, unofficial].
12. Build the result grid using the computed data, a background value of zero, and the original grid's voxel size [S1, unofficial].

**Formulas**:
$$ f_x = (\text{value\_at}(s, 1, 0, 0) - \text{value\_at}(s, -1, 0, 0)) \cdot 0.5 $$
$$ f_y = (\text{value\_at}(s, 0, 1, 0) - \text{value\_at}(s, 0, -1, 0)) \cdot 0.5 $$
$$ f_z = (\text{value\_at}(s, 0, 0, 1) - \text{value\_at}(s, 0, 0, -1)) \cdot 0.5 $$
$$ \text{grad\_sq} = f_x^2 + f_y^2 + f_z^2 $$
$$ f_{xx} = \text{value\_at}(s, 1, 0, 0) + \text{value\_at}(s, -1, 0, 0) - 2 \cdot \text{center\_value}(s) $$
$$ f_{yy} = \text{value\_at}(s, 0, 1, 0) + \text{value\_at}(s, 0, -1, 0) - 2 \cdot \text{center\_value}(s) $$
$$ f_{zz} = \text{value\_at}(s, 0, 0, 1) + \text{value\_at}(s, 0, 0, -1) - 2 \cdot \text{center\_value}(s) $$
$$ f_{xy} = (\text{value\_at}(s, 1, 1, 0) - \text{value\_at}(s, -1, 1, 0) - \text{value\_at}(s, 1, -1, 0) + \text{value\_at}(s, -1, -1, 0)) \cdot 0.25 $$
$$ f_{xz} = (\text{value\_at}(s, 1, 0, 1) - \text{value\_at}(s, -1, 0, 1) - \text{value\_at}(s, 1, 0, -1) + \text{value\_at}(s, -1, 0, -1)) \cdot 0.25 $$
$$ f_{yz} = (\text{value\_at}(s, 0, 1, 1) - \text{value\_at}(s, 0, -1, 1) - \text{value\_at}(s, 0, 1, -1) + \text{value\_at}(s, 0, -1, -1)) \cdot 0.25 $$
$$ \kappa = \frac{f_x^2(f_{yy}+f_{zz}) + f_y^2(f_{xx}+f_{zz}) + f_z^2(f_{xx}+f_{yy}) - 2(f_x f_y f_{xy} + f_x f_z f_{xz} + f_y f_z f_{yz})}{|\nabla f|^3} $$

**Pitfalls**: If $\text{grad\_sq}$ is less than $\text{eps}(T)$, the curvature is set to zero to avoid division by zero [S1, unofficial].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mean_curvature(grid_tree, voxel_size, dtype):
    # grid_tree: iterable of (coord, value) for active voxels
    # voxel_size: scalar delta_x
    # dtype: floating point type T
    
    # Helper to safely lookup grid values, returning 0.0 for out-of-bounds
    def lookup(coord):
        for c, v in grid_tree:
            if c == coord:
                return v
        return 0.0
    
    # Helper for machine epsilon
    def get_eps(T):
        import math
        return math.eps if T == float else 1e-6
        
    result_data = {}
    eps = get_eps(dtype)
    
    for c, _ in grid_tree:
        # 1. Fetch 3x3x3 neighborhood values
        offsets = [
            (0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
            (1,1,0), (-1,1,0), (1,-1,0), (-1,-1,0),
            (1,0,1), (-1,0,1), (1,0,-1), (-1,0,-1),
            (0,1,1), (0,-1,1), (0,1,-1), (0,-1,-1)
        ]
        vals = {off: lookup((c[0]+off[0], c[1]+off[1], c[2]+off[2])) for off in offsets}
        
        f0 = vals[(0,0,0)]
        
        # 2. First derivatives (central diff, half multiplier)
        fx = (vals[(1,0,0)] - vals[(-1,0,0)]) * 0.5
        fy = (vals[(0,1,0)] - vals[(0,-1,0)]) * 0.5
        fz = (vals[(0,0,1)] - vals[(0,0,-1)]) * 0.5
        
        # 3. Gradient magnitude squared
        grad_sq = fx*fx + fy*fy + fz*fz
        
        # 4. Handle near-zero gradient
        if grad_sq < eps:
            result_data[c] = 0.0
            continue
            
        # 5. Second derivatives (Laplacian components)
        fxx = vals[(1,0,0)] + vals[(-1,0,0)] - 2.0 * f0
        fyy = vals[(0,1,0)] + vals[(0,-1,0)] - 2.0 * f0
        fzz = vals[(0,0,1)] + vals[(0,0,-1)] - 2.0 * f0
        
        # 6. Cross derivatives (quarter multiplier)
        fxy = (vals[(1,1,0)] - vals[(-1,1,0)] - vals[(1,-1,0)] + vals[(-1,-1,0)]) * 0.25
        fxz = (vals[(1,0,1)] - vals[(-1,0,1)] - vals[(1,0,-1)] + vals[(-1,0,-1)]) * 0.25
        fyz = (vals[(0,1,1)] - vals[(0,-1,1)] - vals[(0,1,-1)] + vals[(0,-1,-1)]) * 0.25
        
        # 7. Numerator of mean curvature formula
        numer = (fx*fx * (fyy + fzz) + 
                 fy*fy * (fxx + fzz) + 
                 fz*fz * (fxx + fyy) - 
                 2.0 * (fx*fy*fxy + fx*fz*fxz + fy*fz*fyz))
                 
        # 8. Final curvature: numer / |grad|^3
        curvature = numer / (grad_sq * (grad_sq ** 0.5))
        
        result_data[c] = curvature
        
    return result_data
```

## Operating characteristics
- **Complexity**: $O(N)$ where $N$ is the number of active voxels [S1, unofficial]. Each voxel requires 27 lookups and constant arithmetic [G].
- **Memory**: $O(1)$ auxiliary memory per voxel during computation, avoiding intermediate gradient grids [S1, unofficial].
- **Strengths**: Single-pass efficiency; avoids memory bandwidth bottlenecks of multi-pass gradient/Laplacian approaches [S1, unofficial].
- **Limitations**: Sensitive to noise because second derivatives amplify high-frequency components [G]. Degenerate at flat regions where $\nabla f \approx 0$, handled by zeroing out [S1, unofficial].

## Background
Originated in the Lyr.jl library [S1, unofficial]. It builds on [Second Derivative Computation](6353-second-derivative-computation.md) by combining Hessian and gradient terms into the divergence of the normalized gradient [G].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
