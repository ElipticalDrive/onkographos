# Non-Baked Models
Also called: Hybrid Representations, Learning separate scene features from MLP parameters
## Overview
Non-baked models decouple the learning of scene features from MLP parameters using hybrid representations [S1]. This separation enables smaller MLPs, which improves both training and inference speed at the cost of increased memory [S1]. Unlike baked models that fix features in network weights, non-baked models explicitly manage scene data structures to optimize computational efficiency [S1].
## Shared principles
Builds on [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md). Non-baked models learn separate scene features from MLP parameters via hybrid representations [S1]. This architectural choice enables smaller MLPs, improving both training and inference speed at the cost of increased memory [S1]. Some methods in this family omit neural networks entirely and use purely explicit scene representations, which are included due to their relevance and similarity to NeRF [S1]. Other techniques frequently combined with these models include ray termination, space skipping, and hierarchical sampling using coarse and fine MLPs [S1].
## Subtopics

### [AdaNeRF](6195-adanerf.md)
Uses adaptive feature grids that can be refined locally.

### [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md)
Partitions the space into large voxels to manage memory for large scenes.

### [MultiPlaneNeRF](8875-multiplanenerf.md)
Represents the scene using a set of learned 2D planes.

### [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)
Uses a sparse voxel grid to store features, skipping empty space.

### [KiloNeRF](8942-kilonerf.md)
Decomposes the scene into small, independent MLPs, each responsible for a local region.

### [ProNeRF](9673-pronerf.md)
Optimizes the trade-off between memory and accuracy using progressive feature resolution.

### [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)
Projects the scene onto four planes to reduce memory usage.

## Background
Non-baked models are categorized alongside baked models in comprehensive reviews of NeRF architectures [S1]. Baked models improve inference speed significantly but do not affect training time [S1]. Non-baked models encompass various innovations, primarily learning separate scene features from MLP parameters via hybrid representations [S1]. This approach enables smaller MLPs, improving both training and inference speed at the cost of increased memory [S1]. Some methods push this further by omitting neural networks entirely and using purely explicit scene representations, which are included in this family due to their relevance and similarity to NeRF [S1]. Other techniques often combined with these models include ray termination, space skipping, and hierarchical sampling using coarse and fine MLPs [S1].
## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
