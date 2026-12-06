# Sparse and Efficient Representations
## Overview
Sparse and Efficient Representations address the computational and memory bottlenecks of dense Neural Radiance Fields (NeRFs) by reducing the number of parameters, sample points, or network evaluations required for rendering [G]. Unlike global implicit models that map every 3D coordinate to radiance via a single large MLP, these methods decompose the scene into localized structures, sparse data structures, or fixed geometric primitives to enable real-time rendering and scalability to large scenes [G]. They set themselves apart from sibling methods by explicitly trading off global scene coherence for localized, parallelizable, or sparsified computations [G].

## Shared principles
The family shares the goal of decoupling scene complexity from the computational cost of the neural decoder [G]. Common mechanisms include:
1. **Spatial Decomposition:** Dividing the scene into independent regions (cells, voxels, or tiles), each handled by a separate, smaller network or data structure [G]. See [AdaNeRF](6195-adanerf.md), [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md), [KiloNeRF](8942-kilonerf.md).
2. **Sparsity:** Storing or evaluating features only at occupied locations, skipping empty space or low-importance samples [G]. See [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md), [AdaNeRF](6195-adanerf.md).
3. **Explicit/Implicit Hybridization:** Using fixed geometric structures (planes, grids) to store features, allowing the neural network to act as a lightweight decoder rather than a full scene representation [G]. See [MultiPlaneNeRF](8875-multiplanenerf.md), [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md), [Non-Baked Models](11926-non-baked-models.md).

## Subtopics

### [AdaNeRF](6195-adanerf.md)
A compact dual-network representation that reduces sample counts per ray to as few as 2 by using a sampling network to predict importance and a shading network to evaluate only significant samples. Unlike sibling methods relying on spatial partitioning, AdaNeRF uses fixed sample locations and a 4-phase training scheme to incrementally introduce sparsity without preprocessing.

### [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md)
Decomposes large-scale scenes into localized spatial cells, each with its own centroid and dedicated neural network submodule, enabling parallel training and reduced memory consumption. Unlike global NeRFs, it distributes capacity across geometry, allowing separate submodules to train on disjoint pixel subsets.

### [MultiPlaneNeRF](8875-multiplanenerf.md)
Replaces trainable 3D structures with a fixed set of pre-existing 2D images, projecting 3D points onto these non-trainable planes to aggregate color and coordinate data. Unlike methods optimizing explicit geometry parameters, it uses a small implicit decoder, allowing generalization across objects by simply swapping input images without retraining.

### [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)
A voxel-grid-based representation encoding the radiance field into a sparse set of 3D coordinates (COO format), storing density and color features only at occupied voxels. It differs from dense MLPs by enabling faster optimization and rendering through sparse data structures, though it faces challenges with vanishing gradients at high sparsity.

### [KiloNeRF](8942-kilonerf.md)
Accelerates rendering by three orders of magnitude by replacing the global MLP with thousands of independent, small MLPs arranged on a regular 3D grid, trained via teacher-student distillation. Unlike adaptive sampling methods, it uses uniform grid decomposition combined with empty space skipping and early ray termination for real-time performance.

### [ProNeRF](9673-pronerf.md)
A sampler-based method using a Projection-Aware Sampling (PAS) network to predict sparse 3D sampling points and opacity adjustments, achieving faster inference than vanilla NeRF. Unlike generalizable fields that project from all training views, ProNeRF uses a fixed subset of reference views, eliminating nearest-neighbor projection overhead.

### [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)
Represents scenes using four multi-channel 2D feature planes (three positional, one view-direction) coupled with a lightweight decoder, enabling volumetric super-resolution. It sets itself apart by explicitly incorporating a view-direction plane to handle non-uniform lighting, which positional planes alone cannot capture.

### [Non-Baked Models](11926-non-baked-models.md)
Decouple spatial feature learning from the neural decoder parameters, using hybrid architectures with explicit data structures and lightweight networks. This separation allows significantly smaller MLPs for faster training/inference, at the expense of increased memory usage compared to fully implicit models.

### NeRF-XL Multi-GPU Representation Strategy
A parameter distribution strategy for multi-GPU training where each GPU handles a distinct 3D tiled region with independent hash encoding and density MLP, but shares the color MLP and appearance/camera embeddings across all GPUs [S1]. Unlike independent training, this unifies instantiations as a 'single NeRF' with spatially partitioned parameters, increasing capacity without redundancy [S1].

## Background
The need for sparse and efficient representations arose from the prohibitive memory and compute costs of dense NeRFs, which scale poorly with scene size and resolution [G]. Early works like [KiloNeRF](8942-kilonerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) introduced spatial decomposition to enable parallelization and large-scale scenes [G]. Subsequent research focused on sparsity ([Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)), adaptive sampling ([AdaNeRF](6195-adanerf.md), [ProNeRF](9673-pronerf.md)), and hybrid explicit-implicit structures ([MultiPlaneNeRF](8875-multiplanenerf.md), [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)) to achieve real-time rendering and generalization [G]. The [NeRF-XL Multi-GPU Representation Strategy](8776-mega-nerf-spatial-partitioning.md) extended these concepts to multi-GPU scaling by sharing specific parameters across spatially partitioned instances [S1].

## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
