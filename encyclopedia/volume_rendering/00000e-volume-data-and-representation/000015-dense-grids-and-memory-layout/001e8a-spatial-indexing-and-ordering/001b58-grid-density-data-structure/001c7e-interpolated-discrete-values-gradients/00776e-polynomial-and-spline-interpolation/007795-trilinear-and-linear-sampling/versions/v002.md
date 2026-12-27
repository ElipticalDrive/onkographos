# Trilinear and Linear Sampling

## Overview
Trilinear and Linear Sampling is a family of interpolation methods that evaluate continuous fields from dense 3D voxel grids by computing weighted averages of the 8 surrounding voxel corners [G]. It solves the problem of reconstructing smooth scalar or vector fields from discrete samples, ensuring $C^0$ continuity across voxel boundaries [G]. It is distinguished from its parent [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md) by its fixed support of exactly 8 neighbors and linear basis functions, and from its siblings like [NURBS Spline Representation for Measurement Coordinates](16136-nurbs-spline-representation-for-measurement-coordinates.md) by its lower computational cost and lack of higher-order continuity [G].

## Shared principles

## Subtopics

### [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md)
Grid Cell Collection via Corner Indices is a method to sample a 3D volume at a continuous coordinate by interpolating the 8 surrounding voxel corners using linear weights. It serves as the fundamental indexing and gathering primitive for trilinear interpolation, extracting geometry and feature parameters from a dense grid based on voxel keys and care indices. Unlike [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md) which may describe broader interpolation strategies, this method specifically focuses on the efficient collection of the 8 corner values required for the subsequent weighted combination.

### [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md)
Voxel Data Interpolation and Sampling retrieves scalar values, gradients, and transformed colors at arbitrary 3D positions within a dense volume grid. It solves the problem of evaluating continuous fields from discrete voxel data, supporting both nearest-neighbor and trilinear interpolation modes. It distinguishes itself from its parent [Trilinear and Linear Sampling](23763-trilinear-and-linear-sampling.md) by explicitly handling gradient computation and transfer function transformation modes (scalar-only vs. scalar-plus-gradient), and from its sibling [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md) by providing the actual interpolation arithmetic rather than just index calculation.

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
Trilinear interpolation is a standard technique in computer graphics and scientific visualization for volume rendering, dating back to the early days of voxel-based rendering [G]. It is widely used in ray casting algorithms where continuous density or color fields are required along ray segments [G]. The method is computationally efficient, requiring only 8 memory accesses and 7 additions/multiplications per sample, making it suitable for real-time applications [G].

## Sources
[S1] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
