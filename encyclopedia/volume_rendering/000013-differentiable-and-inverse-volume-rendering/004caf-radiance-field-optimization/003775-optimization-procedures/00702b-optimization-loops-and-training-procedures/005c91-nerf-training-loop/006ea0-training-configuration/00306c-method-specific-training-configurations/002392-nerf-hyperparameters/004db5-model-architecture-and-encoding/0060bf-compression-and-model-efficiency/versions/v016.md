# Compression and Model Efficiency
## Overview
This family encompasses methods that reduce the memory footprint and computational cost of Neural Radiance Fields (NeRFs) by compressing the model parameters or the scene representation [G]. It sets itself apart from standard NeRFs by employing low-rank tensor decompositions, weight pruning, or structured factorization instead of dense weight matrices or high-dimensional feature grids [G]. See [CCNeRF](15008-ccnerf.md) for hybrid tensor rank decomposition, [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md) for Tensor Train weight decomposition, and [PackNet with NeRF](#packnet-with-nerf) for pruning-based continual learning.
## Shared principles
Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) for the shared architectural principles [G].
## Subtopics

### [CCNeRF](15008-ccnerf.md)
CCNeRF is a neural field representation that enables efficient compression and composition of 3D scenes by learning a hybrid tensor rank decomposition of the scene volume without using neural networks for rendering. Unlike NeRF variants that rely on a shared MLP renderer (e.g., NSVF) or hybrid tensor-MLP approaches (e.g., TensoRF), CCNeRF models the radiance field *only* with tensor rank decomposition, preserving low-rank approximation properties to allow dynamic model size adjustment via rank truncation and arbitrary composition via rank concatenation. Choose this method when memory efficiency and scene composition are prioritized over the flexibility of MLP-based rendering.

### [Low Rank NeRF Approximation with ADMM](18163-low-rank-nerf-approximation-with-admm.md)
This method reduces the model size of a trained Neural Radiance Field (NeRF) by decomposing its fully connected layer weights into a Tensor Train (TT) format using the Alternating Direction Method of Multipliers (ADMM). It solves the rank-constrained optimization problem to minimize approximation error while enforcing low-rank structure, addressing the issue that straightforward decomposition causes significant quality degradation. It differs from sibling methods like [CCNeRF](15008-ccnerf.md) by explicitly using ADMM to iteratively enforce the TT rank constraint during the weight update process rather than relying solely on post-hoc compression or differentiable rank approximation. Choose this method when compressing pre-trained MLP weights with algebraic tensor decomposition is required.

### PackNet with NeRF
A pruning-based continual learning approach applied to NeRF for multiple scenes [S1]. The pruning rate is set to 0.5 [S1]. Choose this method when continual learning across multiple scenes with memory constraints is needed [S1].

## Background
The SCARF framework introduced PackNet with NeRF to address continual learning across multiple scenes with memory constraints [S1]. It adapts the PackNet pruning methodology to NeRFs, setting a pruning rate of 0.5 to maintain reconstruction quality while enabling scalable memory-efficient training [S1].

## Sources
[S1] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
