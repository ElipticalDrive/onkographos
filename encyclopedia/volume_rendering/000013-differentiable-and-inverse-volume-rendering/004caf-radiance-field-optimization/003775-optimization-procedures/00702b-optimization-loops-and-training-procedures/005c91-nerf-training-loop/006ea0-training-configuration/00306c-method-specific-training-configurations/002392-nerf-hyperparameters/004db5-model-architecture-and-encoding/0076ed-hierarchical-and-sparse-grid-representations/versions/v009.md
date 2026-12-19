# Hierarchical and Sparse Grid Representations


## Overview
Hierarchical and Sparse Grid Representations store scene information in discretized 3D structures rather than relying solely on coordinate-based MLPs [S1, unofficial][S2]. This family decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation [G]. It maintains full 3D spatial coherence compared to planar representations, and provides an explicit, queryable data structure that can be sparsified or binarized for efficiency [S2].

## Shared principles
The family shares a mechanism of discretizing 3D space into learnable structures and querying them via differentiable interpolation [G].

**Discretization**
The 3D scene space is divided into voxels organized in a hierarchy (e.g., coarse-to-fine levels, octrees) or a regular tensor $\mathbb{R}^{H \times W \times D}$ [S1, unofficial][S2].

**Feature Storage**
Each voxel (or octree node) stores learnable parameters, which may include:
*   Volume density $\sigma$ [S1, unofficial][S2].
*   Latent feature vectors $f$ or $e$ used to decode color or SDF [G].
*   Binary values $\{-1, +1\}$ for compressed storage [S2] or $\{0, 1\}$ for occupancy [S2].

**Differentiable Query**
For a query point $\mathbf{x}$, values are retrieved via interpolation. Standard trilinear interpolation is used for 3D grids:
$$ f(\mathbf{x}) = \text{interp}(\mathbf{x}, \mathbf{V}) $$
where $\mathbf{V}$ is the feature grid [S1, unofficial][S2]. This operation is differentiable, allowing gradients to flow back to the grid values during optimization [G].

**Decoding**
Interpolated features are passed to a small decoder network (typically an MLP) $S_\Theta$ to predict final outputs like color $\mathbf{c}$ or SDF $s$:
$$ \mathbf{c}(\mathbf{x}) = S_\Theta(\text{interp}(\mathbf{x}, \mathbf{V}_a)) $$
[S1, unofficial][S2].

## Subtopics

### [Voxel and Grid Representations](18218-voxel-and-grid-representations.md)
Stores scene information in discretized 3D structures. Decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation. Maintains full 3D spatial coherence.

### [Triplane and Planar Representations](18410-triplane-and-planar-representations.md)
Encodes 3D scenes using a set of learnable 2D feature grids (planes) aligned with the canonical coordinate axes. Reduces memory complexity from cubic to linear relative to resolution while maintaining high fidelity. Distinguishes itself from standard 3D voxel grids by leveraging 2D convolutions for efficient feature aggregation and is specifically optimized for integration into Generative Adversarial Networks (GANs) for 3D-aware image synthesis.

### [HIVE (HIerarchical Volume Encoding)](20376-hive-hierarchical-volume-encoding.md)
A hierarchical volume encoding module for neural implicit surface reconstruction that explicitly encodes spatial information using multi-scale feature volumes to capture high-frequency details while enforcing spatial consistency. Replaces or augments the implicit encoding of MLPs by concatenating trilinearly interpolated features from low-to-medium resolution volumes with sparsified high-resolution volumes. Unlike single high-resolution volumes that suffer from global incoherence due to isolated voxel updates, or hash-table encodings that suffer from collisions, HIVE uses low-resolution volumes to enforce smoothness and high-resolution volumes for detail, reducing memory consumption via sparsification.

### [Octree-based Implicit Surface Representation with SH and SDF Optimization](22788-octree-based-implicit-surface-representation-with-sh-and-sdf.md)
Represents a 3D scene using an adaptive octree structure where leaf nodes store learnable property values, specifically Spherical Harmonic (SH) coefficients for color and Signed Distance Function (SDF) values for geometry. Solves the trade-off between the high quality of continuous neural fields and the computational cost of trilinear interpolation by using constant property values at leaf nodes for rendering, achieving over 30x speedup while maintaining visual fidelity through fine-tuning. Unlike standard grid-based methods that rely on interpolation for continuity, this approach explicitly optimizes the discrete leaf node values to approximate the continuous field, allowing for real-time rendering speeds comparable to or exceeding point-based methods like 3DGS.

### Localized NeRFs
Handles large-scale scenes by decomposing the scene on different scales, including a progressive training scheme [S1, unofficial]. Decomposes the scene on different scales [S1, unofficial]. Uses a progressive training scheme [S1, unofficial].

### MERF (Memory-Efficient Radiance Field)
A representation introduced by Reiser et al. that allows for fast rendering of large-scale scenes [S2]. Utilizes a sparse feature grid and high-resolution 2D feature planes [S2].

## Background
Origin: Reiser et al. introduced Memory-Efficient Radiance Field (MERF) representation, which allows for the fast rendering of large-scale scenes by utilizing a sparse feature grid and high-resolution 2D feature planes [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
