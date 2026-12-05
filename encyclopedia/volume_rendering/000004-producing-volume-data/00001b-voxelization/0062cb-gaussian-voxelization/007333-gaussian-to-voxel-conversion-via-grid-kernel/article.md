# Gaussian to Voxel Conversion via Grid/Kernel
## Overview
This family converts continuous 3D Gaussian primitives into discrete voxel grid representations for efficient processing by 3D networks or differentiable renderers [G]. It solves the problem of mapping continuous spatial distributions to a fixed-resolution grid while preserving geometric and photometric information [G]. It differs from [Point Cloud Voxelization](1000-point-cloud-voxelization.md) by using analytical Gaussian kernels rather than simple occupancy or nearest-neighbor assignment, and from [De-voxelization](8432-de-voxelization.md) by operating in the forward direction (continuous to discrete) [G].

## Shared principles
The core mechanism involves mapping continuous Gaussian primitives $G_k$ (defined by mean $\mu_k$, covariance $\Sigma_k$, opacity $\alpha_k$, and features $F_k$) to a discrete voxel grid [G]. Common principles include:
1. **Spatial Mapping**: Determining which voxels a Gaussian influences, typically via bounding box checks or distance kernels [G].
2. **Aggregation**: Combining contributions from multiple Gaussians into a single voxel cell. This often involves weighted sums based on opacity or kernel distance [G].
3. **Discretization**: Converting continuous attributes (like position or color) into grid-aligned values, often requiring handling of floating-point precision and boundary conditions [G].
4. **Sparsification**: Reducing the density of the voxel grid by culling empty or low-confidence voxels to manage memory and computational load [G].

## Subtopics

### [Gaussian Kernel Interpolation](17203-gaussian-kernel-interpolation.md)
Interpolates values from scattered points to voxel centers using a Gaussian weight function based on distance [17203]. It produces smoother results than Nearest Neighbor interpolation but is sensitive to non-uniform point distributions when using a fixed number of neighbors [17203]. Choose this method when smooth interpolation of point-cloud variables is required.

### [Gaussian Preprocessing and Voxelization](19076-gaussian-preprocessing-and-voxelization.md)
Computes voxel-space bounding boxes and conic matrices (inverse covariance) for each Gaussian to determine overlap [19076]. It differs from siblings by using analytical bounding boxes and conic matrices rather than kernel density estimation, and focuses on pre-rasterization metadata generation rather than volumetric density reconstruction [19076]. Choose this method when preparing data for rasterization or efficient voxel-based rendering.

### [3DGR-CT Gaussian Voxelization](20578-3dgr-ct-gaussian-voxelization.md)
A CUDA-based method for computing the contribution of 3D Gaussians to a voxel grid, specifically designed for sparse-view CT reconstruction [20578]. It sets itself apart by using a specialized work-stealing CUDA kernel with shared memory caching to handle variable-sized Gaussian influence regions and avoid race conditions via atomic operations [20578]. Choose this method when explicit volumetric density field construction for differentiable CT projection is required.

## Background
This family is foundational for 3D Gaussian Splatting variants that require volumetric representations, such as those used in CT reconstruction or neural rendering pipelines that operate on voxel grids rather than point clouds [G]. The transition from point-based to voxel-based representations allows for the application of standard 3D CNNs or differentiable volume renderers to Gaussian primitives [G].

## Sources
Not given in the sources.
