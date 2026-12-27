# Geometry Regularization

Also called: Gaussian Flattening, Geometry Regularization Losses, Normal Consistency and Flattening

## Overview
Geometry regularization is a technique in differentiable volume rendering that improves geometric fidelity and smoothness by constraining the shape of the surface representation, distinct from depth supervision which only constrains location [S1, unofficial]. It addresses artifacts like foggy back surfaces and floating geometry (floaters) by enforcing structural priors on volumetric primitives [S2]. It differs from sibling methods like [Adaptive Rendering Loss Regularization](10454-adaptive-rendering-loss-regularization.md) by applying explicit geometric constraints (normal alignment, flattening) rather than adaptively weighting photometric loss [S1, unofficial].

## How it works
Geometry regularization builds on [Geometric and Structural Regularization](16814-geometric-and-structural-regularization.md) [G]. It combines normal consistency, orientation constraints, and shape regularization (flattening) during optimization [S1, unofficial][S2][S3, unofficial].

### Inputs and Outputs
*   **Inputs**: Rendered depth maps, rendered normal maps, per-primitive parameters (e.g., Gaussian scaling factors and orientations), and camera parameters [G].
*   **Outputs**: Gradient updates to primitive parameters that minimize geometric inconsistency [G].

### Data Structures
*   **Rendered Depth Map**: $D \in \mathbb{R}^{H \times W}$, containing accumulated depth along each ray [G].
*   **Rendered Normal Map**: $N \in \mathbb{R}^{H \times W \times 3}$, containing surface normals derived from the depth map or accumulated from primitives [G].
*   **Primitive Parameters**: For 3D Gaussians, the scaling factor $s \in \mathbb{R}^3$ defines the kernel shape [S3, unofficial].

### Steps and Formulas
The method is typically enabled via a boolean flag such as `use_normal_loss` [S1, unofficial]. It consists of the following components:

1.  **Depth Normal Consistency**: Normals derived from the rendered depth map must align with the per-Gaussian normals [S1, unofficial]. For each pixel, the normal $n_{\text{depth}}$ is computed from the depth map (e.g., via finite differences) [G]. The loss penalizes misalignment between $n_{\text{depth}}$ and the representative primitive normal $n_{\text{prim}}$:
    $$ \mathcal{L}_{\text{normal}} = \sum_{i} (1 - n_{\text{depth}, i} \cdot n_{\text{prim}, i}) $$
    where $i$ indexes pixels, and $\cdot$ denotes the dot product [G].
2.  **Orient Loss**: To prevent surface normals from facing backward relative to the camera, an orient loss is applied [S2]. The standard formulation penalizes negative dot products between the surface normal and the view direction $v$:
    $$ \mathcal{L}_{\text{orient}} = \sum_{i} \max(0, -n_i \cdot v_i) \quad [G] $$
    where $v_i$ is the camera-to-pixel view direction [G].
3.  **Flattening Surface (Scaling Loss)**: To enforce primitives lie on a surface rather than filling volume, each Gaussian is flattened along its smallest axis [S1, unofficial]. This minimizes the smallest component of the scaling factor vector $s \in \mathbb{R}^3$ towards zero [S3, unofficial]:
    $$ \mathcal{L}_{\text{flatten}} = \sum_{j} \min(s_j) $$
    where $j$ indexes Gaussians and $\min(s_j)$ selects the smallest axis length [S3, unofficial]. This regularization aids in determining Gaussian normals by selecting the shortest scaled edge [S3, unofficial].
4.  **Additional Regularizations**: Depth smoothness loss, sparsity loss, and distortion loss are incorporated to avoid the NeRF filling empty space with floaters [S2]. Sparsity is often enforced via an entropy loss that encourages opacities to be binary (0 or 1) [S3, unofficial]. The specific mathematical definitions for distortion loss and depth smoothness loss are not provided in the sources [S2].

### Parameters
*   `use_normal_loss`: A boolean parameter that enables geometry regularization [S1, unofficial].
*   Weights for individual loss terms ($\lambda_{\text{normal}}, \lambda_{\text{orient}}, \lambda_{\text{flatten}}$) are required but specific values are not given in the sources [G].

### Edge Cases and Pitfalls
*   **Depth Refitting**: Depth maps may vary in scale between frames and must be refitted against a prior point cloud to the same scale; frames that fail refitting are discarded [S1, unofficial].
*   **Sky/Background**: Geometry regularization may pull geometry onto itself if not handled, so a "Sky Dome" (a frozen shell of Gaussians at a large radius) is used to disentangle distant background and reduce floaters [S1, unofficial].
*   **Trade-offs**: Strong regularization (e.g., entropy loss for sparsity) may reduce the number of remaining points, potentially compromising detail [S3, unofficial].

## Subtopics

### Scaling Loss for Geometry Modeling
A regularization technique to flatten Gaussian kernels into 3D surfels aligned with the surface by minimizing the smallest component of the scaling factor towards zero [S3, unofficial]. It aids in determining Gaussian normals by selecting the shortest scaled edge [S3, unofficial]. It is chosen when the goal is to enforce surface-like geometry from volumetric primitives [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [G].
*   **Memory Complexity**: Not given in the sources [G].
*   **Strengths**: Significantly reduces floaters and foggy artifacts; improves surface smoothness and geometric consistency [S1, unofficial][S2].
*   **Limitations**: May require careful tuning of weights; can reduce the number of primitives if combined with aggressive sparsity/entropy losses [S3, unofficial].
*   **When to use**: Not given in the sources [G].
*   **When not to use**: Not given in the sources [G].

## Background
Geometry regularization was introduced as a set of losses to avoid undesired artifacts in 3D object reconstruction from 2D images [S2]. It builds on techniques from Ref-NeRF (orient loss) and other NeRF regularization methods (distortion, sparsity) [S2]. In the context of 3D Gaussian Splatting, it is used to constrain the shape of the Gaussians to better represent surfaces [S1, unofficial][S3, unofficial]. The specific "Scaling Loss" for geometry modeling is discussed in the context of Gaussian Splatting frameworks like GauStudio [S3, unofficial].

## Sources
[S1] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S2] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
[S3] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
