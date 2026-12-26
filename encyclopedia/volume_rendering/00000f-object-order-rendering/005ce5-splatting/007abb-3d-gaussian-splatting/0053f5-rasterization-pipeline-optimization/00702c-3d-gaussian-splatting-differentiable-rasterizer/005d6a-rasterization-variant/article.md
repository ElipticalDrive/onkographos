# Rasterization Variant
## Overview
This family comprises variants of the differentiable rasterization pipeline for 3D Gaussian Splatting that modify the forward pass, shading model, or output metrics to address specific rendering artifacts, hardware constraints, or application domains [G]. They differ from the standard parent [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) by altering how alpha compositing, covariance projection, or gradient flow is handled [G].
## Shared principles
All variants in this family operate on a set of 3D Gaussians defined by mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $\alpha$, and color $\mathbf{c}$ [G]. They share the core mechanism of projecting 3D Gaussians to 2D screen space, sorting them by depth, and accumulating color per pixel using alpha compositing [G]. The fundamental rendering equation remains:
$$ C = \sum_{i \in \mathcal{N}} T_i \alpha_i \mathbf{c}_i $$
where $T_i = \prod_{j < i} (1 - \alpha_j)$ is the transmittance [G]. All variants maintain differentiability with respect to Gaussian parameters to enable gradient-based optimization [G].
## Subtopics

### [Gaussian Splat Rasterization (Vertex Shader)](3253-gaussian-splat-rasterization-vertex-shader.md)
Implements the vertex shader stage of the rasterizer, offloading linear algebra and culling to the GPU geometry/vertex shader pipeline. It differs from CUDA-based variants by using texture buffers for data storage and relying on hardware culling. Choose this for high-performance rendering on architectures supporting geometry shaders.

### [Masked-Rasterization](4366-masked-rasterization.md)
Applies probabilistic masks during alpha-compositing to allow "stale" Gaussians to receive gradients for their existence probability. It differs from standard pruning by preventing premature removal of Gaussians that are temporarily invisible. Choose this for dynamic Gaussian pruning frameworks.

### [Differentiable Radiative Rasterization](4526-differentiable-radiative-rasterization.md)
Renders X-ray projections by summing weighted radiation contributions from intersection points along the ray, using Gaussian probability density as weights. It differs from visible-light alpha-blending by treating the object as a radiative point cloud. Choose this for differentiable X-ray imaging.

### [3D/2D Hybrid Gaussian Rasterization with Fallback Sigma](4812-3d-2d-hybrid-gaussian-rasterization-with-fallback-sigma.md)
Combines 3D geometric sigma with a 2D screen-space fallback sigma to determine splat spread. It differs from standard rasterization by using a hybrid bound to prevent artifacts when Gaussians are far from the camera or numerically unstable. Choose this for robust rendering at large distances.

### [Gaussian Rasterization with F-Count](17250-gaussian-rasterization-with-f-count.md)
Computes the number of times each Gaussian is activated during the forward pass. It differs from the standard rasterizer by exposing per-Gaussian rendering statistics (`gaussians_count`). Choose this for importance scoring and adaptive refinement.

### [Single-Pass Rasterization with Alpha-Blending](19202-single-pass-rasterization-with-alpha-blending.md)
Unifies 3D Gaussian Splatting and triangle mesh rendering in a single pass using MSAA logic for triangles. It differs from standard 3DGS rasterization by handling depth-adjacent triangles as a single entity to avoid color overflow. Choose this for hybrid Gaussian-mesh scenes.

### Analytic Tau Rasterization
A variant that computes the per-pixel accumulated analytic line-integral optical thickness $\tau$ along the view ray. Alpha is derived physically as $\text{alpha} = 1 - \exp(-\tau)$ using Beer-Lambert extinction, rather than using heuristic alpha values [S1, unofficial].

## Background
The standard differentiable rasterizer for 3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [G]. Variants have emerged to address specific limitations: vertex shader implementations for hardware acceleration [3253-gaussian-splat-rasterization-vertex-shader.md], masked rasterization for dynamic pruning [4366-masked-rasterization.md], radiative rasterization for X-ray imaging [4526-differentiable-radiative-rasterization.md], hybrid sigma for stability [4812-3d-2d-hybrid-gaussian-rasterization-with-fallback-sigma.md], F-count for importance metrics [17250-gaussian-rasterization-with-f-count.md], and hybrid mesh rendering [19202-single-pass-rasterization-with-alpha-blending.md]. Analytic tau rasterization is available in the `diff-gaussian-rasterization` submodule [S1, unofficial].
## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
