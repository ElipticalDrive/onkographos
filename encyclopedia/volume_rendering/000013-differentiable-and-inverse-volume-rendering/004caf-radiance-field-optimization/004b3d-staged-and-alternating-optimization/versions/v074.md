# Staged and Alternating Optimization
## Overview
Staged and Alternating Optimization decomposes coupled optimization problems into sequential phases or alternating sub-problems to stabilize convergence and manage computational cost [S1, S2]. It sets itself apart from joint optimization by decoupling parameters that are difficult to optimize simultaneously (e.g., geometry versus material [7387-two-stage-inverse-rendering-optimization.md], or shape versus point spread function [5832-staggered-optimization-scheme.md]) or by progressively increasing resolution across training stages [4241-stage-based-differentiable-volume-radiance-field-training.md, 16049-multi-stage-albedo-optimization.md].
## Shared principles

## Subtopics

### [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md)
A stage-based optimization loop that alternates between image-based and ray-based sampling modes, applies stochastic preconditioning with exponential alpha decay, and optionally upsamples parameters between stages. It addresses memory constraints and convergence stability during large-scale radiance field training by decoupling data sampling strategies from field resolution. Unlike [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md) which staggers parameter updates, this method staggers the sampling mode and field resolution across training stages. Choose it when training large radiance fields requires managing memory overhead and improving convergence stability through progressive refinement.

### [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md)
The Staggered Optimization Scheme decomposes the coupled optimization of geometric shape and Point Spread Function (PSF) parameters into two sequential sub-problems to manage computational cost and avoid bias. Unlike joint optimization where all parameters are updated simultaneously, this method stabilizes gradient descent by freezing one group while optimizing the other. Choose it for differentiable rendering pipelines involving mesh-based surfaces, such as 3D fluorescence microscopy reconstruction.

### [Two-Stage Inverse Rendering Optimization](7387-two-stage-inverse-rendering-optimization.md)
Two-Stage Inverse Rendering Optimization is a pipeline that first optimizes geometry using an approximate differentiable renderer (silhouette-based) and then optimizes reflectance (diffuse/specular albedo) using a physically-based differentiable renderer (ray-tracing). It differs from NeRF, IDR, and PhySG by using triangle meshes and physically-based rendering (PBR) materials instead of SDFs/occupancy functions and Spherical Gaussians, allowing direct deployment on graphics engines and better specular handling. Choose it when reconstructing scene geometry and material reflectance simultaneously requires decoupling to handle the ill-posed nature of inverse rendering.

### [Optimization Schedule](14063-optimization-schedule.md)
Optimization Schedule refers to the structured sequencing of training phases, parameter updates, and resolution changes used to converge differentiable volume or radiance field models. It solves the problem of non-convex optimization landscapes where naive gradient descent fails due to local minima, ambiguous geometry-texture coupling, or noisy initialization. It distinguishes itself from standard single-phase training by decoupling coarse global alignment from fine-grained detail reconstruction, or by dynamically adapting the optimization state based on convergence metrics. Choose it when training requires phased execution and dynamic resolution progression.

### [Multi-Stage Albedo Optimization](16049-multi-stage-albedo-optimization.md)
Multi-stage albedo optimization is a staged training procedure for differentiable volume and radiance field rendering that decouples the optimization of surface albedo from other scene parameters by optimizing albedo at increasing resolutions. It solves the problem of uneven convergence in inverse rendering when observation distances or densities vary. It sets itself apart from general staged optimization by specifically targeting the albedo texture resolution hierarchy and including a sparsity enforcement step for emissive components between stages. Choose it when uneven observation density causes convergence issues in albedo reconstruction.

### [Differentiable uncalibrated imaging optimization](16123-differentiable-uncalibrated-imaging-optimization.md)
This method jointly optimizes the volume reconstruction and the measurement coordinates (such as view angles or detector positions) by minimizing a differentiable objective function. It solves the problem of tomographic reconstruction when the imaging geometry (projection angles or detector locations) is unknown or uncertain. Choose it when tomographic reconstruction requires simultaneous optimization of volume and measurement coordinates.

### Two-Stage Differentiable Inverse Rendering
A differentiable renderer based on path-space techniques, used in both implicit and explicit stages for inverse rendering optimization [S1]. Use the Adam method implemented in PyTorch for inverse-rendering optimizations in both stages [S1]. For updating mesh vertex positions in the explicit stage, use Nicolet et al.’s approach instead of the Adam optimizer [S1]. Choose it for inverse rendering with complex topology requiring combined implicit and explicit geometries.

### Alternating Normal and Point Update
Optimize normals and point positions in an alternating fashion because gradients w.r.t. $n$ and $p$ assume the other stays fixed [S2]. Start with normals, execute optimization for $T_n$ times, then optimize point positions for $T_p$ times [S2]. Choose it for point-based geometry processing where normal and position gradients are coupled.

## Background
The concept of decoupling optimization variables to improve convergence is foundational in inverse rendering [S2]. Early work on differentiable surface splatting highlighted that gradients with respect to point positions and normals are coupled, necessitating alternating updates to stabilize optimization [S2]. Similarly, physics-based inverse rendering using combined implicit and explicit geometries employed a two-stage approach, using a Monte Carlo differentiable renderer based on path-space techniques for both stages to handle complex topology [S1]. The explicit stage updates mesh vertex positions using Nicolet et al.’s approach instead of the Adam optimizer [S1].

## Sources
[S1] Physics‐Based Inverse Rendering using Combined Implicit and Explicit Geometries, https://doi.org/10.1111/cgf.14592, fetched 2026-10-26
[S2] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
