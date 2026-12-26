# Decoupled Neural Fields

Also called: Decoupled geometry-appearance network, WildSplat Network Architecture

## Overview
Decoupled Neural Fields is a feedforward neural network architecture that predicts pixel-aligned 3D Gaussians from unposed images by separating the learning of geometric structure and visual appearance [S1]. Unlike single-network baselines that attempt to regress all Gaussian parameters simultaneously, this method employs distinct branches for geometry and appearance to prevent interference, thereby avoiding the rendering artifacts and geometric inaccuracies (such as gaps and holes) associated with joint optimization [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Unposed 2D images of a scene [S1].
*   **Output:** A set of pixel-aligned 3D Gaussians, where each Gaussian is defined by position, covariance, opacity, and view-dependent color [S1].

**Data Structures:**
The architecture consists of three primary components:
1.  **Geometry Branch:** A DINOv2-large encoder followed by alternating-attention layers [S1].
    *   Embedding dimension $D = 1024$ [S1].
    *   Number of alternating-attention layers $L = 24$ [S1].
2.  **Appearance Extraction:** A pretrained DINOv2-base model [S1].
3.  **Appearance Injector:** Composed of four identical blocks [S1]. Each block contains:
    *   AdaLN-Zero modulation layer [S1].
    *   Cross-attention layer [S1].
    *   Self-attention layer [S1].
    *   MLP [S1].

**Parameters:**
*   Spherical Harmonics degree $k = 4$ for view-dependent color parameterization [S1].
*   Optimizer: Adam with $\beta_1 = 0.9, \beta_2 = 0.95$ [S1].
*   Learning rates: $2 \times 10^{-5}$ for network backbones, $2 \times 10^{-4}$ for DPT heads [S1].
*   Loss weights: $\lambda_1 = 10.0$ (pose distillation), $\lambda_2 = 10.0$ (MSE), $\lambda_3 = 1.0$ (SSIM), $\lambda_4 = 0.05$ (LPIPS) [S1].
*   Baseline comparison hash size: $2^{18}$ (configured for the single neural field baseline to maintain experimental fairness, resulting in a slightly larger parameter count than the decoupled architecture) [S2].

**Steps:**
1.  **Geometry Encoding:** Pass input images through the DINOv2-large encoder to obtain features with dimension $D=1024$. Process these features through $L=24$ alternating-attention layers to generate geometric representations [S1].
2.  **Appearance Extraction:** Extract appearance features using the pretrained DINOv2-base model [S1].
3.  **Feature Fusion:** Inject appearance features into the geometric representations using the Appearance Injector. The four blocks apply AdaLN-Zero modulation, cross-attention, self-attention, and MLP transformations sequentially [S1].
4.  **Gaussian Prediction:** Predict the parameters for pixel-aligned 3D Gaussians. View-dependent colors are represented using spherical harmonics of degree $k=4$ [S1].
5.  **Optimization:** Optimize all network parameters except those in the geometry encoder [S1].
6.  **Merging:** Apply a voxel-based merging strategy to aggregate spatially redundant Gaussians, reducing memory consumption during training and inference [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decoupled_neural_fields(images):
    # 1. Geometry Branch (Frozen)
    geo_features = apply_dinov2_large_encoder(images)  # DINOv2-Large encoder, D=1024 [S1]
    for _ in range(24):
        geo_features = apply_alternating_attention(geo_features)  # L=24 alternating-attention layers [S1]

    # 2. Appearance Extraction (Frozen)
    app_features = apply_dinov2_base_extractor(images)  # Pretrained DINOv2-Base model for appearance extraction [S1]

    # 3. Appearance Injector (Trainable)
    for _ in range(4):
        geo_features = apply_adaln_zero_modulation(geo_features, app_features)  # AdaLN-Zero modulation [S1]
        geo_features = apply_cross_attention(geo_features, app_features)  # Cross-attention [S1]
        geo_features = apply_self_attention(geo_features)  # Self-attention [S1]
        geo_features = apply_mlp(geo_features)  # MLP within Appearance Injector block [S1]

    # 4. Gaussian Prediction
    gaussians = predict_gaussian_parameters(geo_features)  # Predict pixel-aligned 3D Gaussians [S1]

    # 5. View-dependent Color Parameterization
    for g in gaussians:
        g.color = evaluate_spherical_harmonics(g.direction, degree=4)  # k=4 [S1]

    # 6. Voxel-based Merging
    merged_gaussians = apply_voxel_merging(gaussians)  # Aggregate spatially redundant Gaussians [S1]

    return merged_gaussians

# Helper definitions (implementation details not fully specified in sources) [G]
def apply_dinov2_large_encoder(images): return images  # DINOv2-Large encoder [S1]
def apply_alternating_attention(features): return features  # Alternating-attention layer [S1]
def apply_dinov2_base_extractor(images): return images  # DINOv2-Base model [S1]
def apply_adaln_zero_modulation(geo, app): return geo  # AdaLN-Zero modulation [S1]
def apply_cross_attention(geo, app): return geo  # Cross-attention [S1]
def apply_self_attention(features): return features  # Self-attention [S1]
def apply_mlp(features): return features  # MLP [S1]
def predict_gaussian_parameters(features): return features  # Gaussian parameter regression [S1]
def evaluate_spherical_harmonics(direction, degree): return direction  # SH evaluation [S1]
def apply_voxel_merging(gaussians): return gaussians  # Voxel-based merging strategy [S1]
```

**Edge Cases and Pitfalls:**
*   **Single Network Failure:** Using a single neural field to concurrently represent geometric and appearance properties causes consistent degradation across all image quality metrics [S2].
*   **Memory Consumption:** Without the voxel-based merging strategy, memory consumption during training and inference increases significantly due to spatially redundant Gaussians [S1].

## Operating characteristics
*   **Memory Efficiency:** The voxel-based merging strategy reduces memory usage by aggregating redundant Gaussians [S1].
*   **Rendering Quality:** The decoupled approach yields superior visual fidelity compared to single-field baselines, which suffer from geometric inaccuracies [S2].
*   **Training Stability:** Decoupling prevents the interference between geometry and appearance learning, leading to more stable convergence [S2].
*   **Hardware:** Optimized using four NVIDIA RTX H20 GPUs [S1].

## Background
Decoupled Neural Fields were introduced in the context of "WildSplat," a method for feedforward Gaussian splatting from unposed in-the-wild images [S1]. The architecture was designed to address the limitations of conventional single-network approaches in differentiable rendering, where joint optimization of geometry and appearance leads to suboptimal results [S2]. The method builds on the principles of differentiable rendering and neural field representations, specifically leveraging pretrained vision transformers (DINOv2) for robust feature extraction [S1].

## Sources
[S1] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
[S2] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis, https://doi.org/10.52202/085713-0617, fetched 2026-10-30
