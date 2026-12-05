# Sparse and Efficient Representations
## Overview
Sparse and Efficient Representations address the computational and memory bottlenecks of dense Neural Radiance Fields (NeRFs) by decoupling scene representation from global implicit models [G]. This family reduces per-query costs through spatial partitioning, adaptive sampling, or explicit feature storage, enabling real-time rendering and scalability to large scenes [G]. Unlike standard NeRF which queries a single deep network for every sample, methods in this family distribute representational capacity across localized regions, sparse structures, or fixed geometric priors, allowing for highly parallelized evaluation or significantly fewer sample points per ray [G].
## Shared principles
The family shares the mechanism of learning separate scene features from MLP parameters via hybrid representations, which enables smaller MLPs that improve both training and inference speed at the cost of increased memory [S1].
## Subtopics

### [AdaNeRF](6195-adanerf.md)
A compact dual-network representation that decouples sampling and shading to enable real-time rendering with significantly fewer samples per ray [AdaNeRF](6195-adanerf.md). It uses an adaptive culling strategy on fixed discrete sample locations, supporting variable sample counts without auxiliary spatial structures [AdaNeRF](6195-adanerf.md). Choose when real-time performance on standard ray marching is required without the overhead of spatial data structures [AdaNeRF](6195-adanerf.md).

### [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md)
Decomposes large-scale scenes into a grid of spatial cells, each with an independent MLP submodule, enabling parallel training and reduced memory usage for virtual fly-throughs [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md). It distributes capacity across localized regions to scale to city-scale environments [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md). Choose for large-scale outdoor scenes where global NeRF capacity limits cause reconstruction errors [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md).

### [MultiPlaneNeRF](8875-multiplanenerf.md)
Replaces trainable 3D parameters with a fixed set of pre-existing 2D images as the spatial prior, decoupling representation from the neural decoder [MultiPlaneNeRF](8875-multiplanenerf.md). It uses non-trainable, explicit image data allowing a small implicit decoder to generalize across many objects [MultiPlaneNeRF](8875-multiplanenerf.md). Choose for generalizable radiance fields where training time and generalization to unseen data are critical [MultiPlaneNeRF](8875-multiplanenerf.md).

### [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)
Encodes density and view-dependent radiance into a sparse set of voxels (COO format), serving as an explicit alternative to dense MLPs [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md). It stores features directly in a sparse data structure, enabling faster optimization and mesh extraction [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md). Choose when explicit mesh extraction and faster optimization are prioritized over fully implicit continuity [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md).

### [KiloNeRF](8942-kilonerf.md)
Replaces a single large MLP with thousands of independent, small MLPs arranged in a regular 3D grid, accelerating rendering by three orders of magnitude [KiloNeRF](8942-kilonerf.md). It uses spatial binning and teacher-student distillation [KiloNeRF](8942-kilonerf.md). Choose for high-fidelity rendering where massive speedup is needed and a pre-trained teacher model is available [KiloNeRF](8942-kilonerf.md).

### [ProNeRF](9673-pronerf.md)
Uses a Projection-Aware Sampling (PAS) network to predict high-density 3D sampling points and opacity adjustments, enabling high-quality rendering with significantly fewer samples [ProNeRF](9673-pronerf.md). It uses a fixed subset of reference views for color-to-ray projection [ProNeRF](9673-pronerf.md). Choose for fast inference with high PSNR using a fixed set of reference views [ProNeRF](9673-pronerf.md).

### [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)
Represents a 3D scene using four multi-channel 2D feature planes coupled with a decoder MLP, enabling computationally efficient volumetric super-resolution [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md). It replaces positional encoding and global MLPs with explicit, learnable feature planes [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md). Choose when leveraging 2D super-resolution architectures for scene enhancement is desired [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md).

### [Non-Baked Models](11926-non-baked-models.md)
Learns separate scene features from MLP parameters via hybrid representations, enabling smaller MLPs that improve both training and inference speed at the cost of increased memory [Non-Baked Models](11926-non-baked-models.md). Unlike baked models, features are computed dynamically [Non-Baked Models](11926-non-baked-models.md). Choose when dynamic feature computation is preferred over pre-computed structures [Non-Baked Models](11926-non-baked-models.md).

### NeRF-XL Multi-GPU Representation Strategy
A parameter distribution strategy for multi-GPU NeRF training where each GPU handles a distinct 3D tiled region with independent hash encoding and density MLP, but shares the color MLP and appearance/camera embeddings across all GPUs [S1]. Unlike independent training, this unifies instantiations as a 'single NeRF' with spatially partitioned parameters, increasing model capacity without redundancy [S1]. Choose for large-scale training requiring multi-GPU scaling with consistent novel-view color prediction [S1].

## Background
The concept emerged to address the computational bottlenecks of dense MLP-based NeRFs [G]. These methods collectively shift the paradigm from monolithic implicit fields to hybrid, localized, or adaptive representations [G].
## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
