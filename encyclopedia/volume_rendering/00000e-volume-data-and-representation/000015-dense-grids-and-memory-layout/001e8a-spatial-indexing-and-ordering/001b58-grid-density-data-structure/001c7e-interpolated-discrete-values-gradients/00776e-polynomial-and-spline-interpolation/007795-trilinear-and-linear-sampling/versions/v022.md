# Trilinear and Linear Sampling


## Overview
Trilinear and Linear Sampling evaluates a continuous scalar field defined on a dense 3D rectilinear grid by interpolating the values at the eight corners of the enclosing voxel [G]. It solves the problem of retrieving smooth, continuous values from discrete voxel data during ray marching or field evaluation, distinguishing itself from higher-order methods like [NURBS Spline Representation](16136-nurbs-spline-representation-for-measurement-coordinates.md) by using only first-order basis functions and from [Scattered Data Interpolation](20173-scattered-data-interpolation-hardy-shepard.md) by relying on strict grid topology [G].

## Shared principles
This family operates on dense rectilinear grids where spatial relationships between indices are strictly linear [G]. The core mechanism involves mapping a query point $\mathbf{p}$ to local fractional offsets within a voxel and computing a weighted sum of the eight surrounding corner values [G].
1. **Coordinate Mapping:** The query point $\mathbf{p} = (x, y, z)$ is mapped to grid coordinates. If the input is in world space with origin $\mathbf{x}_0$ and spacing $\mathbf{dx}$, the grid coordinate is $\tilde{\mathbf{x}} = (\mathbf{p} - \mathbf{x}_0) / \mathbf{dx}$ [G]. If the input is already in normalized texture coordinates $[0, 1]$, it is scaled by dimensions $W, H, D$ to get grid coordinates $X, Y, Z$ [G].
2. **Support Selection:** The eight corners of the voxel enclosing $\mathbf{p}$ are selected. The integer indices are $i = \lfloor X \rfloor, j = \lfloor Y \rfloor, k = \lfloor Z \rfloor$ [G]. The ceiling indices are $i_1 = \min(i+1, D_x-1)$, etc., to handle boundary conditions [G].
3. **Weight Computation:** Fractional offsets are computed as $t_x = X - i, t_y = Y - j, t_z = Z - k$ [G]. The weights for the corners are products of linear basis functions: $w_{\delta_x, \delta_y, \delta_z} = (1-t_x)^{1-\delta_x} t_x^{\delta_x} \cdot (1-t_y)^{1-\delta_y} t_y^{\delta_y} \cdot (1-t_z)^{1-\delta_z} t_z^{\delta_z}$ for $\delta \in \{0, 1\}$ [G].
4. **Interpolation:** The value is computed as $\sum w_{\delta_x, \delta_y, \delta_z} V(i+\delta_x, j+\delta_y, k+\delta_z)$ [G]. This can be implemented as three sequential 1D linear interpolations (lerps) along the Z, Y, and X axes [G].
5. **Gradient Computation:** Gradients $\nabla u(\mathbf{p})$ are interpolated using the same weights applied to stored gradient vectors at the corners, enabling differentiable rendering [G].

## Subtopics

### [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md)
[Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md) is a method that specifically focuses on the data-fetching step of collecting the 8 corner values and their indices, often optimized for GPU kernels or differentiable frameworks. It is distinct from full interpolation implementations by separating index generation and boundary handling logic. It supports boundary modes: 'clamp' (indices clamped to $[0, D-1]$), 'periodic' (indices wrapped via modulo), and 'fill' (returns `outside_value` if out of bounds). It explicitly handles NaN/Infinity contamination by skipping zero-weight neighbors and discarding results if any valid neighbor is invalid. Choose this method when only corner indices and values are needed for downstream differentiable operations or custom GPU kernels.

### [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md)
[Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md) provides the full interpolation logic including gradient retrieval and transfer function application. It distinguishes itself by supporting `INTER_MODE` (1 for trilinear, 2 for nearest neighbor) and `TRN_MODE` (1 for scalar-only, 2 for scalar + gradient magnitude). In `TRN_MODE` 2, the gradient magnitude is clamped to $[0, 1]$, scaled by 256, and passed to the transfer function alongside the scalar value. It uses row-major indexing: $\text{index}(x, y, z) = x + y \cdot W + z \cdot W \cdot H$. Choose this method when full scalar and gradient evaluation with transfer function mapping is required during ray casting.

### 1D Interpolation
#### definition
- [S1, unofficial] Performs 1D interpolation on a batch of signals using grid sampling, masking out-of-bounds values.
#### step
- [S1, unofficial] Construct a 2D grid for `grid_sample` where the x-coordinate is 0 and the y-coordinate is normalized from the input positions `x`.
- [S1, unofficial] Reshape the input feature map `fp` to 4D `(N, C, W, 1)` for `grid_sample`.
- [S1, unofficial] Sample using `F.grid_sample` with `padding_mode='zeros'` and `align_corners=False`.
- [S1, unofficial] Mask out values where `x` is outside the range `[-img_shape//2, img_shape - 1 - img_shape//2]` by setting them to 0.
#### parameter
- [S1, unofficial] mode: String mapping to grid_sample modes: 'nearest'->'nearest', 'linear'->'bilinear', 'cubic'->'bicubic'.

## Background
Trilinear interpolation is a standard technique in volume rendering for dense grids, originating from the need to sample scalar fields defined on voxel structures [G]. It is computationally efficient compared to higher-order splines, making it suitable for real-time ray marching [G]. Not given in the sources.

## Sources
[S1] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
