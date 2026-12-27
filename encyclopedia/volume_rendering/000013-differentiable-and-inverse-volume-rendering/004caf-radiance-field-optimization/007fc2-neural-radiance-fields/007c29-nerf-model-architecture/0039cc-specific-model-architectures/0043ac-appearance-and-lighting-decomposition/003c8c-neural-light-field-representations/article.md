# Neural Light Field Representations


## Overview
Neural Light Field Representations are scene representation methods that map camera rays directly to RGB color values, bypassing the volumetric ray-marching and alpha-composition steps required by Neural Radiance Fields (NeRF) [G]. Unlike NeRF, which requires multiple forward passes per ray to aggregate radiance, methods like [Neural Light Field (NeLF)](9257-neural-light-field-nelf.md) achieve novel view synthesis with a single forward pass per ray, enabling rendering speeds that are orders of magnitude faster. While standard implementations often use shallow networks, efficient variants employ deep residual MLPs trained via knowledge distillation from a pre-trained NeRF teacher to maintain high visual fidelity [G].

## Shared principles
All methods in this family build on the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G], as detailed in [Appearance and Lighting Decomposition](11061-appearance-and-lighting-decomposition.md).

## Subtopics

### [Neural Light Field (NeLF)](9257-neural-light-field-nelf.md)
Neural Light Field (NeLF) is a scene representation method that maps camera rays directly to RGB color values, bypassing the volumetric ray-marching and alpha-composition steps required by Neural Radiance Fields (NeRF). Unlike NeRF, which requires multiple forward passes per ray to aggregate radiance, NeLF achieves novel view synthesis with a single forward pass per ray, enabling rendering speeds that are orders of magnitude faster. While standard NeLF implementations often use shallow networks, efficient variants like R2L employ deep residual MLPs trained via knowledge distillation from a pre-trained NeRF teacher to maintain high visual fidelity. The method builds on [Specific Model Architectures](8585-specific-model-architectures.md) by decoupling view-independent geometric features from view-dependent lighting effects.

### [Progressively-connected Light Field Network (ProLiF) Architecture](17211-progressively-connected-light-field-network-prolif-architect.md)
ProLiF is a neural light field representation that trains with a progressively connected architecture, replacing a single monolithic MLP with a set of independent subnetworks merged during training. It sets itself apart from standard NeRF or NeLF by enforcing an inductive bias for consistent scene geometry at early stages to prevent overfitting and improve detail reconstruction.

### Neural Multi-Light Implicit Representation (Stage 1)
An extension of Neuralangelo that incorporates light position as an input to the network to enable multi-light implicit representation [S1]. Input includes Camera pose, Light position, and Points (x, y, z) [S1]. Training Time: Stage 1 follows Neuralangelo training time [S1]. Stage 2 takes 19 hours [S1]. Hardware: Experiments conducted on a single Nvidia RTX 3090 [S1].

### LANe
Train on a single scene under varying lighting conditions to learn adaptation by creating a light field [S2]. Use a corresponding shader to modulate object appearances for coherent integration into scenes with different lighting [S2].

### Neural Light Transport (NLT)
Method using neural networks to learn light transport in static and dynamic 3D scenes, supporting inference in both 3D and 2D spaces for global illumination and 3D scene geometry processing [S3, unofficial].
1. Light transport layer uses MLP to transform feature-rich point clouds to processed features [S3, unofficial].
2. Transformation and projection layer processes features [S3, unofficial].
3. Image synthesis layer employs U-Net-like architecture with residual blocks to achieve image rendering [S3, unofficial].
Architecture: U-Net based. Downsampling stride 2 via convolutions. Upsampling via linear interpolation. 3 skip connections (original U-Net has 4) [S3, unofficial].
Compared to existing 2D image-domain methods, NLT supports inference in both 3D and 2D spaces, achieving global illumination effects and 3D scene geometry processing [S3, unofficial].
Memory overhead: Skip connection and concatenation layers store input images and two intermediate feature maps, increasing memory access overhead [S3, unofficial].

## Background
Neural Light Field Representations emerged as a response to the computational bottleneck of volumetric rendering in NeRF, which requires dense sampling and composition along each ray [G]. The foundational NeLF approach demonstrated that direct mapping from ray coordinates to color could achieve significant speedups [G]. Subsequent work introduced progressive training strategies to stabilize the learning of complex light fields [G] and extended the representation to handle multi-light intrinsic decomposition [S1] and global illumination effects in both 3D and 2D spaces [S3, unofficial].

## Sources
[S1] MLI-NeRF: Multi-Light Intrinsic-Aware Neural Radiance Fields, https://arxiv.org/abs/2411.17235v1, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
