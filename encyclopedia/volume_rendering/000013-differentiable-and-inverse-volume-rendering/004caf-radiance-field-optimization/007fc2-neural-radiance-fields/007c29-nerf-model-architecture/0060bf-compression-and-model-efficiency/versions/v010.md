# Compression and Model Efficiency
## Overview
This family covers techniques that reduce the storage and computational requirements of neural radiance fields through weight decomposition and pruning [S1]. Unlike sibling methods that modify the network architecture (e.g., [Switch-NeRF](18158-switch-nerf.md)) or use sparse voxel grids (e.g., [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)), these approaches compress the learned MLP weights or the field representation directly [CCNeRF](15008-ccnerf.md), [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md). Key strategies include low-rank tensor decompositions and structured pruning.

## Shared principles
Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

## Subtopics

### [CCNeRF](15008-ccnerf.md)
CCNeRF is a neural field representation that enables efficient compression and composition of 3D scenes without using neural networks for rendering [CCNeRF](15008-ccnerf.md). Unlike NeRF variants that rely on a shared MLP renderer or hybrid tensor-MLP approaches, CCNeRF models the scene entirely with tensor rank decomposition, preserving low-rank approximation properties for dynamic rank truncation and arbitrary composition [CCNeRF](15008-ccnerf.md). Choose this method when dynamic rank truncation and arbitrary scene composition are required without MLP rendering overhead.

### [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md)
This method reduces the storage size of a trained NeRF by decomposing its fully connected layer weight matrices into Tensor Train (TT) format [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md). It solves the resulting rank-constrained optimization problem using the Alternating Direction Method of Multipliers (ADMM) to minimize reconstruction error while enforcing low-rank structure [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md). Unlike standard low-rank approximation which may incur large errors, this approach iteratively refines the weights to guarantee low-rank properties without significant performance degradation [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md). Choose this method when iterative refinement is needed to maintain rendering fidelity during weight matrix compression.

### PackNet with NeRF
A pruning-based continual learning approach applied to NeRF for multiple scenes [S1]. It uses a pruning rate of 0.5 to manage memory efficiency across multiple sequences [S1]. Choose this method when continual learning across multiple scenes is required.

## Background
The SCARF framework introduced PackNet with NeRF as a pruning-based continual learning approach for memory-efficient multiple neural radiance fields across multiple scenes [S1]. Iterative optimization methods like ADMM-based decomposition and hybrid tensor rank formulations were developed to address reconstruction errors from standard low-rank approximations [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md), [CCNeRF](15008-ccnerf.md).

## Sources
[S1] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
