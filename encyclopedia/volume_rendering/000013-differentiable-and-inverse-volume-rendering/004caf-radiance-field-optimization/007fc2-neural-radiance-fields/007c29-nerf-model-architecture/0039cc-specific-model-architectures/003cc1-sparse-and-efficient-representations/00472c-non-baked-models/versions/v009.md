# Non-Baked Models

Also called: Hybrid Representations, Learning separate scene features from MLP parameters

## Overview
Non-baked models are scene representations that rely on on-the-fly computation via hybrid representations rather than pre-computed accessible data structures [S1]. They differ from baked models by learning separate scene features from MLP parameters, which enables smaller MLPs and improves both training and inference speed at the cost of increased memory [S1].

## Shared principles
The family shares the mechanism of learning separate scene features from MLP parameters via hybrid representations, which enables smaller MLPs that improve both training and inference speed at the cost of increased memory [S1].

## Subtopics

### [AdaNeRF](6195-adanerf.md)
Adapts feature resolution based on view-dependent details. Not given in the sources for what sets it apart from siblings or when to choose it.

### [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md)
Uses spatial partitioning to manage large-scale scenes. Not given in the sources for what sets it apart from siblings or when to choose it.

### [MultiPlaneNeRF](8875-multiplanenerf.md)
Represents the scene using multiple planes. Not given in the sources for what sets it apart from siblings or when to choose it.

### [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)
Uses sparse voxel grids for explicit representation. Not given in the sources for what sets it apart from siblings or when to choose it.

### [KiloNeRF](8942-kilonerf.md)
Decomposes the scene into local MLPs. Not given in the sources for what sets it apart from siblings or when to choose it.

### [ProNeRF](9673-pronerf.md)
Optimizes neural network architecture for efficiency. Not given in the sources for what sets it apart from siblings or when to choose it.

### [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)
Uses four planes to encode the scene. Not given in the sources for what sets it apart from siblings or when to choose it.

## Background
The term "non-baked models" distinguishes methods that do not pre-compute the radiance field from "baked models" which use accessible data structures to improve inference speed without affecting training time [S1]. This category includes innovations such as learning separate scene features from MLP parameters via hybrid representations [S1]. Some methods within this family push the concept further by omitting neural networks entirely and using purely explicit scene representations, which are included due to their relevance and similarity to NeRF [S1]. Other techniques often combined with these innovations include ray termination, space skipping, and hierarchical sampling using coarse and fine MLPs [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
