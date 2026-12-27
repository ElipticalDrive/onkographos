# Hierarchical and Sparse Grid Representations


## Overview
Hierarchical and Sparse Grid Representations replace or augment coordinate-based MLPs with discretized 3D structures (voxels, octrees, or planes) to store scene features [S1, unofficial][S2]. This family decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation [G]. It is primarily used to handle large-scale scenes such as street-view data, buildings, and entire cities [S1, unofficial], distinguishing itself from coordinate-only MLPs by providing explicit spatial structures that can be sparsified or adapted to resolution [G].

## Shared principles
The family shares a mechanism of discretizing 3D space into learnable structures and querying them via differentiable interpolation [G].

**Discretization**
The 3D scene space is divided into voxels organized in a hierarchy (e.g., coarse-to-fine levels, octrees) or sparse feature grids [S1, unofficial][S2].

**Feature Storage**
Each voxel (or octree node) stores learnable parameters, which may include latent feature vectors used to decode color or SDF [G]. Specific implementations store volume density $\sigma$ [S1, unofficial], Signed Distance Function (SDF) values, or Spherical Harmonic (SH) coefficients for color [S1, unofficial].

**Differentiable Query**
For a query point $\mathbf{x}$, values are retrieved via interpolation. Standard trilinear interpolation is used for 3D grids:
$$ f(\mathbf{x}) = \text{interp}(\mathbf{x}, \mathbf{V}) $$
[G]. This operation is differentiable, allowing gradients to flow back to the grid values during optimization [G].

**Decoding**
Interpolated features are passed to a small decoder network (typically an MLP) $S_\Theta$ to predict final outputs like color $\mathbf{c}$ or SDF $s$:
$$ \mathbf{c}(\mathbf{x}) = S_\Theta(\text{interp}(\mathbf{x}, \mathbf{V}_a)) $$
[G].

## Subtopics

### [Voxel and Grid Representations](18218-voxel-and-grid-representations.md)
Stores scene information in discretized 3D structures. Decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation [G]. Maintains full 3D spatial coherence compared to planar representations.

### [Triplane and Planar Representations](18410-triplane-and-planar-representations.md)
Encodes 3D scenes using a set of learnable 2D feature grids (planes) aligned with the canonical coordinate axes [G]. Reduces memory complexity from cubic to linear relative to resolution while maintaining high fidelity [G]. Optimized for integration into Generative Adversarial Networks (GANs).

### [HIVE (HIerarchical Volume Encoding)](20376-hive-hierarchical-volume-encoding.md)
A hierarchical volume encoding module for neural implicit surface reconstruction that explicitly encodes spatial information using multi-scale feature volumes to capture high-frequency details while enforcing spatial consistency. Replaces or augments the implicit encoding of MLPs by concatenating trilinearly interpolated features from low-to-medium resolution volumes with sparsified high-resolution volumes. Unlike single high-resolution volumes that suffer from global incoherence due to isolated voxel updates, or hash-table encodings that suffer from collisions, HIVE uses low-resolution volumes to enforce smoothness and high-resolution volumes for detail, reducing memory consumption via sparsification.

### [Octree-based Implicit Surface Representation with SH and SDF Optimization](22788-octree-based-implicit-surface-representation-with-sh-and-sdf.md)
Represents a 3D scene using an adaptive octree structure where leaf nodes store learnable property values, specifically Spherical Harmonic (SH) coefficients for color and Signed Distance Function (SDF) values for geometry. Solves the trade-off between the high quality of continuous neural fields and the computational cost of trilinear interpolation by using constant property values at leaf nodes for rendering, achieving over 30x speedup while maintaining visual fidelity through fine-tuning. Unlike standard grid-based methods that rely on interpolation for continuity, this approach explicitly optimizes the discrete leaf node values to approximate the continuous field, allowing for real-time rendering speeds comparable to or exceeding point-based methods like 3DGS.

### Localized NeRFs
Handles large-scale scenes by decomposing the scene on different scales, including a progressive training scheme [S1, unofficial].

### MERF (Memory-Efficient Radiance Field)
A representation introduced by Reiser et al. that allows for fast rendering of large-scale scenes [S2]. It utilizes a sparse feature grid and high-resolution 2D feature planes [S2].

## Background
Originated from the need to handle large-scale scenes such as street-view data, buildings, and entire cities [S1, unofficial]. To handle such large scenes, methods use localized NeRFs by decomposing the scene into spatial cells or on different scales (including a progressive training scheme) [S1, unofficial]. Reiser et al. introduced Memory-Efficient Radiance Field (MERF) representation, which allows for the fast rendering of large-scale scenes by utilizing a sparse feature grid and high-resolution 2D feature planes [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
