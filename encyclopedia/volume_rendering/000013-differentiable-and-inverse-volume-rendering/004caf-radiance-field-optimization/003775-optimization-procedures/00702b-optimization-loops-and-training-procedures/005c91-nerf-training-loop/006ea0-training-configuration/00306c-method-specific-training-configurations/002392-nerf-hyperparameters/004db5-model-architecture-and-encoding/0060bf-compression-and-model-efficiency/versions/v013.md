# Compression and Model Efficiency


## Overview
This family reduces the memory footprint and computational cost of Neural Radiance Fields (NeRFs) by compressing MLP weight matrices or replacing the MLP entirely with compact tensor structures [15008, 18163, S1]. Unlike standard NeRFs that rely on dense fully connected layers [13550-model-architecture-and-encoding.md], these methods enforce low-rank approximations or sparse pruning to enable efficient storage and rendering [15008-ccnerf.md, 18163-low-rank-nerf-approximation-with-admm.md]. The primary distinction lies in the compression mechanism: some methods decompose weight matrices into tensor formats like Tensor Train or CP decomposition, while others apply pruning techniques for continual learning scenarios [15008-ccnerf.md, 18163-low-rank-nerf-approximation-with-admm.md, S1].

## Shared principles

## Subtopics

### CCNeRF
CCNeRF is a neural field representation that models 3D scenes using hybrid tensor rank decomposition, enabling efficient compression and arbitrary composition without relying on neural networks for rendering [15008-ccnerf.md]. Unlike NeRF variants that use shared MLP renderers or hybrid tensor methods that retain MLPs, CCNeRF represents the scene entirely as tensor components, preserving low-rank approximation properties to allow dynamic model size adjustment via rank truncation and composition via rank concatenation [15008-ccnerf.md]. Choose this method when dynamic rank truncation and multi-object composition without retraining are required [15008-ccnerf.md]. Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

### [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md)
This method reduces the model size of a trained NeRF by decomposing its fully connected layer weight matrices into a Tensor Train (TT) format using the Alternating Direction Method of Multipliers (ADMM) [18163-low-rank-nerf-approximation-with-admm.md]. It addresses the problem that standard NeRF models are too large for efficient transmission in light field compression scenarios [18163-low-rank-nerf-approximation-with-admm.md]. Unlike direct low-rank approximation which causes significant reconstruction error, this approach formulates compression as a rank-constrained optimization problem solved via ADMM to maintain rendering fidelity [18163-low-rank-nerf-approximation-with-admm.md]. Choose this method when post-hoc compression of a trained MLP is needed while preserving rendering quality through iterative rank-constrained optimization [18163-low-rank-nerf-approximation-with-admm.md].

#### PackNet with NeRF
- [S1] A pruning-based continual learning approach applied to NeRF for multiple scenes.
- [S1] Pruning rate: 0.5.

## Background
The high memory cost of NeRFs, primarily due to the large weight matrices in the MLP renderer, has motivated various compression techniques [18163-low-rank-nerf-approximation-with-admm.md]. Early work focused on post-hoc compression using singular value decomposition (SVD) or pruning [18163-low-rank-nerf-approximation-with-admm.md]. The Alternating Direction Method of Multipliers (ADMM) was introduced to enforce low-rank constraints during the optimization process, allowing for iterative refinement of the tensor structure [18163-low-rank-nerf-approximation-with-admm.md]. CCNeRF introduced a different paradigm by replacing the MLP entirely with a hybrid tensor decomposition, enabling both compression and composition [15008-ccnerf.md]. PackNet was adapted to NeRFs for continual learning, demonstrating that pruning can effectively manage memory in multi-scene scenarios [S1].

## Sources
[S1] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
