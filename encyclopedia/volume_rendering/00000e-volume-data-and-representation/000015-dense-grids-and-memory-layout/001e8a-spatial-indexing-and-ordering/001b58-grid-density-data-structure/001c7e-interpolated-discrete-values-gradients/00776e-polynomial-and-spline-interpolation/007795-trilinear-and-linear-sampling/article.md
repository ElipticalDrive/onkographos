# Trilinear and Linear Sampling


## Overview
Trilinear and Linear Sampling interpolates scalar or vector values at arbitrary continuous coordinates within a dense grid by computing a weighted sum of neighboring voxel values [G]. It solves the problem of evaluating continuous fields from discrete voxel data. It differs from its siblings by using a fixed $2 \times 2 \times 2$ support set with linear basis functions, providing $C^0$ continuity and significantly lower computational cost than cubic splines or NURBS [G]. Builds on [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md).

## Shared principles
This family implements the parent's general interpolation model $u(\mathbf{p}) = \sum_{i} w_i(\mathbf{p}) \cdot \mathbf{v}_i$ using linear basis functions over a cubic voxel grid [G].

1. **Coordinate Mapping:** The world-space query point $\mathbf{p}$ is transformed to local grid coordinates $\tilde{\mathbf{x}} = (\mathbf{p} - \mathbf{x}_0) / \mathbf{dx}$ [G].
2. **Support Selection:** The eight corners of the voxel enclosing $\tilde{\mathbf{x}}$ are selected [G].
3. **Weight Computation:** Fractional offsets $t_x = \tilde{x} - i$, $t_y = \tilde{y} - j$, $t_z = \tilde{z} - k$ define linear weights $w_{\delta_x, \delta_y, \delta_z} = (t_x \text{ if } \delta_x=1 \text{ else } 1-t_x) \cdot (t_y \text{ if } \delta_y=1 \text{ else } 1-t_y) \cdot (t_z \text{ if } \delta_z=1 \text{ else } 1-t_z)$ [G].
4. **Interpolation:** The value is computed by accumulating the product of corner values and their weights [G]. The operation is associative and can be implemented as three sequential 1D linear interpolations (lerps) along the z, y, and x axes [G].
5. **Boundary Handling:** Indices outside the grid bounds $[0, D-1]$ must be handled via clamping, periodic wrapping, or returning a default value to prevent out-of-bounds memory access [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(V, p, origin, spacing):
    # Map to grid coordinates
    grid_p = [(p[d] - origin[d]) / spacing[d] for d in range(3)]
    
    # Check bounds: return 0.0 if outside valid grid range [0, dim-1]
    for d in range(3):
        if grid_p[d] < 0.0 or grid_p[d] >= len(V[d]):
            return 0.0
            
    # Floor for correct negative coordinate handling
    i = math.floor(grid_p[0])
    j = math.floor(grid_p[1])
    k = math.floor(grid_p[2])
    
    # Fractional offsets
    tx = grid_p[0] - i
    ty = grid_p[1] - j
    tz = grid_p[2] - k
    
    # Fetch 8 neighbors
    v000 = V[i][j][k]
    v100 = V[i+1][j][k]
    v010 = V[i][j+1][k]
    v110 = V[i+1][j+1][k]
    v001 = V[i][j][k+1]
    v101 = V[i+1][j][k+1]
    v011 = V[i][j+1][k+1]
    v111 = V[i+1][j+1][k+1]
    
    # Interpolate along x
    v00 = v000 + tx * (v100 - v000)
    v01 = v010 + tx * (v110 - v010)
    v10 = v001 + tx * (v101 - v001)
    v11 = v011 + tx * (v111 - v011)
    
    # Interpolate along y
    v0 = v00 + ty * (v01 - v00)
    v1 = v10 + ty * (v11 - v10)
    
    # Interpolate along z
    return v0 + tz * (v1 - v0)
```

## Subtopics

### [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md)
[Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md) explicitly resolves the support set $\{\mathbf{v}_i\}$ by generating all 8 corner indices and handling boundary conditions (clamp, periodic, fill) before interpolation. It is chosen when robust access to the support set is required, particularly in differentiable rendering pipelines where out-of-bounds gradients must be managed.

### [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md)
[Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md) provides the specific coordinate mapping and boundary handling for volume rendering, often returning gradients alongside values. It is chosen for standard ray-marching pipelines where $C^0$ continuity is sufficient and gradient magnitude is used for transfer functions.

### 1D Interpolation
Performs 1D interpolation on a batch of signals using grid sampling, masking out-of-bounds values [S1, unofficial]. It constructs a 2D grid for `grid_sample` where the x-coordinate is 0 and the y-coordinate is normalized from the input positions `x` [S1, unofficial]. The input feature map `fp` is reshaped to 4D `(N, C, W, 1)` for `grid_sample` [S1, unofficial]. Sampling uses `F.grid_sample` with `padding_mode='zeros'` and `align_corners=False` [S1, unofficial]. Values where `x` is outside the range `[-img_shape//2, img_shape - 1 - img_shape//2]` are masked to 0 [S1, unofficial]. The `mode` parameter maps 'nearest' to 'nearest', 'linear' to 'bilinear', and 'cubic' to 'bicubic' [S1, unofficial].

## Background
Trilinear interpolation is a standard technique in computer graphics for sampling dense volume data [G]. It is widely used in ray marching, texture sampling, and differentiable rendering [G]. The method is computationally efficient, requiring only 8 memory accesses and 15 additions/multiplications per sample [G].

## Sources
[S1] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
