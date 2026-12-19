# SplattingAvatar / GoMAvatar


## Overview
SplattingAvatar and GoMAvatar are methods for dynamic human avatar reconstruction that embed 3D Gaussians onto a canonical human body mesh [S1, unofficial]. They solve the problem of unbalanced Gaussian aggregation and geometric inconsistency in standard 3D Gaussian Splatting by constraining Gaussian positions to a surface representation [S1, unofficial].

## How it works
**Inputs:**
*   A canonical human body mesh in a reference pose [G].
*   Monocular video sequences of a human subject [G].
*   Camera parameters for each frame [G].

**Outputs:**
*   Deformed 3D Gaussians mapped to target poses [G].
*   Rendered images via differentiable rasterization [G].

**Data Structures:**
*   **Canonical Gaussian $i$**: Defined by position, rotation, scale, opacity, and spherical harmonics coefficients [G].
*   **Mesh Constraint**: The canonical position $\mathbf{p}_i^{\text{canonical}}$ is not a free 3D vector. It is determined by a barycentric coordinate on the mesh surface and a displacement along the mesh normal direction [S1, unofficial].

**Steps:**
1.  **Initialization**: Gaussians are placed on the canonical mesh surface [S1, unofficial].
2.  **Deformation**: Canonical Gaussians are mapped to target poses using a deformation function driven by pose parameters [G]. The rotation and scale of each Gaussian are transformed to maintain physical consistency with the deformed mesh [G].
3.  **Rasterization**: Deformed Gaussians are projected to 2D and sorted front-to-back per pixel $\mathcal{O}_p$ [G].
4.  **Accumulation**: Color is rendered using differentiable alpha-blending [G].
5.  **Optimization**: Gaussian attributes and deformation parameters are optimized via photometric loss [G].

**Parameters:**
*   Canonical mesh resolution: Not given in the sources.
*   Number of Gaussians: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Unbalanced Aggregation**: Standard densification and splitting operations in 3DGS can cause uneven Gaussian distribution [S1, unofficial].
*   **Mesh Topology**: The method relies on the quality of the canonical mesh; degenerate triangles or poor surface parameterization can lead to rendering artifacts [G].

## Subtopics

### Minimal Host Model Conversion
A validation baseline model described in [S2, unofficial] that converts a vanilla 2DGS scene (using per-Gaussian centre-depth ordering) into a per-pixel depth-ordered model to isolate the effect of a denoiser. It is not a primary avatar reconstruction method but a control for evaluating rendering pipelines. The conversion process consists of three stages: Stage 1 optimizes a vanilla 2DGS scene under conventional per-Gaussian ordering for 30,000 steps; Stage 2 cleans low-opacity floaters by finetuning opacity only for 1,000 steps; Stage 3 converts to the per-pixel depth-ordered model by full finetuning through a depth-peeling differentiable rasterizer for 3,000 steps. The conversion leaves a residual gap of about 1 dB PSNR to vanilla 2DGS on average, and a dense, unpruned reconstruction is kept to maintain geometry comparability [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Real-time rendering is supported [S1, unofficial].
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Surface constraint improves geometric fit to the human body [S1, unofficial].
*   **Limitations**: Relies on the accuracy and topology of the canonical mesh [G].
*   **When to use**: When reconstructing dynamic human avatars from monocular video with a need for geometric consistency [G].
*   **When not to use**: When the subject's topology deviates significantly from the canonical mesh or when high-fidelity head modeling is required separately (see [GaussianHead](8051-gaussianhead.md)) [G].

## Background
SplattingAvatar and GoMAvatar were introduced as part of recent advances in 3D Gaussian Splatting for dynamic human reconstruction [S1, unofficial]. They build upon the foundation of 3DGS by integrating mesh-based constraints to improve the quality and efficiency of avatar reconstruction [G].

## Sources
[S1] Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
