# Encoder Architecture for Variational Gaussians

Also called: DINO-Epipolar Gaussian Encoder, Variational Gaussian Encoder

## Overview
This method encodes two reference views into a variational 3D Gaussian representation, predicting geometric parameters and distributions over spherical harmonic coefficients to model view-dependent appearance uncertainty [S1, unofficial]. It distinguishes itself from deterministic encoders by explicitly modeling uncertainty in both 3D location (via depth distributions) and local appearance (via variational parameters), enabling a subsequent decoder to generate plausible details in occluded or empty areas [S1, unofficial].

## How it works
**Inputs:** Two reference views $I_1$ and $I_2$ sampled from a video sequence [S1, unofficial].
**Outputs:** A set of variational 3D Gaussians, each defined by mean position $\mathbf{x}$, opacity $o$, scale $S$, rotation $R$ (quaternion), color $c$, and variational parameters for spherical harmonic coefficients: mean $\mathbf{h}_\mu$ and variance $\mathbf{h}_\sigma$ [S1, unofficial].

**Data Structures:**
*   **Feature Maps:** Pixel-aligned tensors output by the Vision Transformer [S1, unofficial].
*   **Depth Annotations:** Depth values associated with epipolar lines from the opposing view [S1, unofficial].
*   **Gaussian Properties:** For each sampled Gaussian: $\mathbf{x}, o, S, R, c, \mathbf{h}_\mu, \mathbf{h}_\sigma$ [S1, unofficial].

**Steps:**

1.  **Vision Transformer Encoding:**
    Apply a pre-trained DINO ViT-B/8 to both tokenized images $I_1$ and $I_2$ to obtain pixel-aligned feature maps. The ResNet backbone used in prior work is omitted [S1, unofficial].

2.  **Epipolar Annotation:**
    For each feature map, annotate outputs with depth values derived from the epipolar lines of the other view. These depth values are positionally encoded and concatenated to the individual feature maps [S1, unofficial].

3.  **Epipolar Cross-Attention:**
    Compute keys, queries, and values for all locations in the annotated feature maps. Perform cross-attention between each pixel and samples from its corresponding epipolar line in the other view. This communication resolves scale ambiguity between the two views [S1, unofficial].

4.  **Gaussian Sampling Head (Depth Distribution):**
    For each final feature map, predict a discrete distribution over bins along each ray, indicating the probability of a 3D Gaussian lying at a specific depth. For each bin, predict an offset to refine the 3D position [S1, unofficial].

5.  **Gaussian Property Prediction:**
    Sample multiple Gaussians per ray based on the predicted depth distribution. The probability of a sampled Gaussian is used as its opacity $o$. For each sample, predict scale $S$, rotation $R$ (as a quaternion), color $c$, and variational parameters: mean $\mathbf{h}_\mu$ and variance $\mathbf{h}_\sigma$ of spherical harmonic coefficients [S1, unofficial].

**Uncertainty Modeling:**
Uncertainty is modeled in two ways:
1.  **Location Uncertainty:** Gaussian locations are sampled from the predicted distributions over rays [S1, unofficial].
2.  **Appearance Uncertainty:** Local appearance uncertainty is modeled via the prediction of distribution parameters ($\mathbf{h}_\mu, \mathbf{h}_\sigma$) for the variational Gaussians [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_variational_gaussians(I1, I2):
    # 1. Vision Transformer: Apply pre-trained DINO ViT-B/8 to tokenized images I1 and I2. Omit ResNet.
    F1 = apply_dino_vit(I1)  # [G] Standard ViT-B/8 forward pass
    F2 = apply_dino_vit(I2)

    # 2. Epipolar Annotation: Get depth values from epipolar lines of the other view.
    D1 = compute_epipolar_depth(I1, I2)  # [G] Epipolar geometry projection
    D2 = compute_epipolar_depth(I2, I1)
    # Positionally encode and concatenate to individual feature maps.
    F1_annotated = concatenate_positional_encoding(F1, D1)  # [G] Sinusoidal positional encoding
    F2_annotated = concatenate_positional_encoding(F2, D2)

    # 3. Epipolar Cross-Attention: Compute keys, queries, values for all locations.
    K1, Q1, V1 = compute_kvq(F1_annotated)  # [G] Linear projections
    K2, Q2, V2 = compute_kvq(F2_annotated)
    # Perform cross-attention between each pixel and samples from its epipolar line in the other view.
    F1_final = perform_cross_attention(Q1, K2, V2)  # [G] Scaled dot-product attention
    F2_final = perform_cross_attention(Q2, K1, V1)

    # 4. Gaussian Sampling Head
    gaussians = []
    for F in [F1_final, F2_final]:
        # Predict discrete distribution over bins along each ray.
        depth_probs, depth_offsets = predict_depth_distribution(F)  # [G] MLP for bin probabilities and offsets
        # Sample multiple Gaussians per ray based on the predicted depth distribution.
        sampled_indices = sample_from_discrete_distribution(depth_probs)  # [G] Categorical sampling
        for idx in sampled_indices:
            # Calculate 3D position x using bin index and offset.
            x = calculate_3d_position(idx, depth_offsets[idx])  # [G] Ray marching position calculation
            # Opacity o is the probability of the sampled Gaussian.
            o = depth_probs[idx]
            # Predict remaining properties.
            S = predict_scale(F, idx)  # [G] MLP prediction
            R = predict_rotation_quaternion(F, idx)  # [G] MLP prediction
            c = predict_color(F, idx)  # [G] MLP prediction
            h_mu = predict_mean_sh_coefficients(F, idx)  # [G] MLP prediction
            h_sigma = predict_var_sh_coefficients(F, idx)  # [G] MLP prediction
            gaussians.append({'x': x, 'o': o, 'S': S, 'R': R, 'c': c, 'h_mu': h_mu, 'h_sigma': h_sigma})
    return gaussians
```

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Explicitly models uncertainty in both location and appearance, allowing the decoder to generate plausible details in empty areas [S1, unofficial]. Resolves scale ambiguity through epipolar cross-attention [S1, unofficial].
*   **Limitations:** Requires two reference views. Relies on a pre-trained DINO ViT and a separate VAE-based decoder for final rendering [S1, unofficial].

## Background
Originated in the "latentSplat" paper (2024) [S1, unofficial]. It adapts the encoder from pixelSplat to the setting of variational Gaussians, adding the capability to predict means and variances of spherical harmonic coefficients [S1, unofficial]. It builds on the epipolar transformer and vision transformer architectures [S1, unofficial].

## Sources
[S1] latentSplat, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
