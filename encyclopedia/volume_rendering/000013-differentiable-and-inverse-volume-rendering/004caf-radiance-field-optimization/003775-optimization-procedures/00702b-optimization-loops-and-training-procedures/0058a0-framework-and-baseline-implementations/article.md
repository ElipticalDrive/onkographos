# Framework and Baseline Implementations
## Overview
Framework and Baseline Implementations provide the structural scaffolding and reference configurations for executing differentiable volume rendering optimization loops [G]. While the parent article [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md) defines the generic forward-backward-update cycle, this family specifies how computational graphs are constructed, how specific data structures are managed, and how baseline hyperparameters are configured for standard datasets [G].
## Shared principles
This family builds on the fundamental execution model defined in [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md) [G].
## Subtopics

### [DressiAD Optimization Loop](10728-dressiad-optimization-loop.md)
The DressiAD Optimization Loop is a define-and-run differentiable rendering procedure that constructs a computational graph, marks variables for gradient tracking, and pre-compiles backward passes into Vulkan command buffers for hardware-agnostic execution [G]. It differs from standard automatic differentiation libraries by avoiding dynamic graph construction and eager execution [G]. Choose this method when explicit graph construction and Vulkan-based hardware-agnostic execution are required for mesh or vertex optimization [G].

### [Training & Optimization Protocol](12939-training-optimization-protocol.md)
This protocol defines the training loop and hyperparameter configuration for decomposed Gaussian splatting, optimizing static scene Gaussians and dynamic distractor Gaussians jointly [G]. It differs from standard single-splatting protocols by explicitly separating static geometry from dynamic distractors and using distinct learning rates for distractor parameters to stabilize optimization [G]. Choose this method when distractor-free rendering is needed for decomposed Gaussian splatting [G].

### 4DGS Baseline Implementation
The 4DGS Baseline Implementation processes multi-view videos using an open-source implementation [S1]. The optimization is staged: first, the first frame is optimized for 3,000 iterations, and then the full multi-view video sequence is optimized for 14,000 iterations [S1]. Choose this method when processing multi-view videos with a staged optimization approach for the first frame and full sequence [G].

## Background
## Sources
[S1] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
