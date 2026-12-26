# Multi-Stage Albedo Optimization


## Overview
Multi-stage albedo optimization is a training procedure for differentiable rendering that refines an albedo texture across multiple resolution stages [S1]. It addresses convergence instability in inverse rendering by optimizing albedo at a coarse resolution first, then refining it at higher resolutions [S1]. It sets itself apart from single-stage optimization by using a hierarchical resolution schedule [S1].

## How it works
The method optimizes a scene's appearance by iteratively refining an albedo texture [S1]. The core inputs are the scene geometry, camera poses, and input images [S1]. The primary output is a high-resolution albedo texture and optimized lighting/emitter parameters [S1].

**Data Structures:**
*   **Albedo Texture:** A 2D RGB texture, initialized at $1024 \times 1024$ and refined to $4096 \times 4096$ [S1].
*   **Emitters:** A set of light sources contributing to scene radiance [S1].

**Steps:**
1.  **Coarse Albedo Optimization:** Optimize the albedo texture at $1024 \times 1024$ resolution [S1]. The optimization minimizes a pixel-wise mean squared error (MSE) loss between rendered and input images [S1].
2.  **Emitter Pruning:** After the first stage, identify emitters that contribute a small fraction of the total scene radiance [S1]. Round their contributions to zero [S1].
3.  **High-Resolution Refinement:** Refine the albedo texture in two subsequent stages to reach the final $4096 \times 4096$ resolution [S1].

**Parameters:**
*   Initial resolution: $1024 \times 1024$ [S1].
*   Final resolution: $4096 \times 4096$ [S1].
*   Loss function: Pixel-wise Mean Squared Error [S1].

**Pitfalls:**
*   **Convergence Stability:** Unstructured capture results in uneven observation density, which leads to uneven convergence with naive inverse rendering [S1].
*   **Repetition:** Any subset of steps can be repeated by restarting the optimization from previous results, but a single run through the sequence yields good convergence [S1].

## Subtopics

### Intrinsic Decomposition with DiffusionRenderer
A pipeline using DiffusionRenderer to extract albedo from input images, which are then used to reconstruct intrinsic fields (albedo, shading, residual) [S2]. It is chosen when multi-view consistent albedo maps are required from real-world captures [S2]. It differs from standard optimization by relying on a diffusion model prior [S2]. Pitfalls include non-linear outputs from DiffusionRenderer; gamma inversion is applied as an approximation, but color shifts may remain [S2]. Blurry predicted albedo maps cause high-frequency details to be reconstructed by the shading field instead of the albedo field [S2].

## Operating characteristics
*   **Time Complexity:** The method requires additional render calls for each reconstruction layer [S2]. In related intrinsic decomposition pipelines, this yields slower rendering times and longer training times compared to vanilla 3D Gaussian Splatting [S2].
*   **Memory:** Not given in the sources.
*   **Strengths:** Addresses uneven convergence caused by uneven observation density in unstructured captures [S1].
*   **Limitations:** The reliance on diffusion models (in variants) introduces blur and potential color shifts [S2]. The "fuzzy" nature of underlying representations (like 3DGS) can complicate editing [S2].
*   **Hardware:** Experiments reported on H100 GPU [S2].

## Background
Originated in material and lighting reconstruction for complex indoor scenes using texture-space differentiable rendering [S1]. It addresses issues arising from unstructured capture where observation distances vary and density is uneven [S1].

## Sources
[S1] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
[S2] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
