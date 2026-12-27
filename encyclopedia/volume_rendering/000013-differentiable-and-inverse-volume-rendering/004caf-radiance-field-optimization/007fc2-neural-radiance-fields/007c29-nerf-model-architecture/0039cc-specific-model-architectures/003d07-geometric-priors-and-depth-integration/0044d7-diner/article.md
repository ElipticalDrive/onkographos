# DINER

Also called: DINER (Depth-aware Image-based NEural Radiance fields), Depth-aware Image-based NEural Radiance fields

## Overview
DINER reconstructs a volumetric scene representation (NeRF) from a sparse set of RGB input views by leveraging predicted dense depth maps to guide implicit geometry estimation and sampling efficiency [S1]. It solves the geometry estimation failures and synthesis artifacts that occur when the distance between source cameras is large, a scenario where implicit correspondence search fails [S1]. Unlike sibling methods that rely on sparse landmarks or implicit correspondence, DINER uses dense depth maps to guide feature fusion and sampling, allowing it to process input views with high relative disparity and generalize across object categories [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of $N$ source RGB images $\{I^{(i)}\}_{i=1}^N$ with known camera intrinsics $K^{(i)}$ and extrinsics $P^{(i)}$ (typically $N=4$) [S1].
- **Outputs:** A rendered color $\hat{C}(\mathbf{r})$ for a target ray $\mathbf{r}$ [S1].

**Data Structures:**
- **Feature Maps ($W^{(i)}$):** 2D convolutional feature maps extracted from source images [S1].
- **Depth Maps ($D^{(i)}$):** Predicted dense depth maps for each source view [S1].
- **NeRF MLP:** Split into two parts, $f_1$ and $f_2$ [S1].
    - $f_1$ input: Concatenation of positional encoding of depth deviation (13 dimensions) and sampled feature vector (512 dimensions) [S1].
    - $f_2$ input: Average-pooled intermediate feature vectors from all views [S1].

**Numbered Steps:**

1.  **Depth Estimation:** Estimate depth maps $D^{(i)}$ for each source view $i$ using a state-of-the-art depth estimation network [S1].
2.  **Source Feature Extrapolation:**
    - Pad each input image $I^{(i)}$ by 64 pixels by repeating border values [S1].
    - Compute positional encoding for normalized pixel $uv$ coordinates (range $[-1, +1]$) using 4 exponentially increasing frequencies starting with 0.5, resulting in an 18-channel map [S1].
    - Set the positional encoding to 0 for all pixels not belonging to the padded region [S1].
    - Concatenate the positional encoding map to the padded image before feature extraction [S1].
3.  **Feature Extraction:** Extract per-view feature maps $W^{(i)}$ using a 2D-convolutional encoding network $E$:
    $$ W^{(i)} = E(I^{(i)}) $$
    [S1]
4.  **Ray Sampling:** For a target ray $\mathbf{r}(t) = \mathbf{o} + t \cdot \mathbf{d}$, generate 1000 candidate samples per ray [S1].
5.  **Depth-Guided Shortlisting:** Shortlist 25 samples from the candidates based on depth guidance [S1].
6.  **Gaussian Boosting:** Add 15 samples during Gaussian boosting, summing to 40 total samples contributing to the final ray color [S1].
7.  **Coordinate Transformation:** For each sample point $\mathbf{x}$ and view direction $\mathbf{d}$, transform into source view coordinates:
    $$ \mathbf{x}^{(i)} = P^{(i)} \circ \mathbf{x} $$
    $$ \mathbf{d}^{(i)} = R^{(i)} \circ \mathbf{d} $$
    [S1]
8.  **Feature Interpolation:** Project $\mathbf{x}^{(i)}$ onto the feature map $W^{(i)}$ to interpolate feature vector $\boldsymbol{\omega}^{(i)}$ via bilinear interpolation:
    $$ \boldsymbol{\omega}^{(i)} = W^{(i)}[K^{(i)} \circ \mathbf{x}^{(i)}] $$
    [S1]
9.  **Depth Deviation Calculation:** Compute the deviation $\Delta z$ between the sample location's z-coordinate in camera coordinates and the projected depth value $D^{(i)}$ [S1].
10. **Positional Encoding of Depth:** Apply positional encoding to $\Delta z$ using 6 frequency channels with a base frequency of 1 meter, resulting in a 13-dimensional vector [S1].
11. **Intermediate Feature Regression:** Process $\mathbf{x}^{(i)}$, $\mathbf{d}^{(i)}$, $\boldsymbol{\omega}^{(i)}$, and the encoded $\Delta z$ through the first MLP part $f_1$ to generate intermediate feature vectors $\mathbf{V}^{(i)}$ for each view independently:
    $$ \mathbf{V}^{(i)} = f_1(\mathbf{x}^{(i)}, \mathbf{d}^{(i)}, \boldsymbol{\omega}^{(i)}, \Delta z) $$
    [S1]
12. **Feature Aggregation:** Average pool intermediate feature vectors across all $N$ views:
    $$ \bar{\mathbf{V}} = \text{mean}_i \mathbf{V}^{(i)} $$
    [S1]
13. **Color and Opacity Regression:** Process the averaged features through the second MLP part $f_2$ to regress final color $\mathbf{c}$ and opacity $\sigma$:
    $$ (\mathbf{c}, \sigma) = f_2(\bar{\mathbf{V}}) $$
    [S1]
14. **Volumetric Rendering:** Render final color $\hat{C}(\mathbf{r})$ using standard volumetric rendering integration:
    $$ \hat{C}(\mathbf{r}) = \sum_{j} T_j (1 - \exp(-\sigma_j \delta_j)) \mathbf{c}_j $$
    where $T_j = \exp\left(-\sum_{k=1}^{j-1} \sigma_k \delta_k\right)$ and $\delta_j = t_{j+1} - t_j$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def diner_render(source_images, K, P, depth_estimator, feature_extractor, mlp_f1, mlp_f2, ray_o, ray_d, t_near, t_far):
    """
    Renders a single ray using the DINER method.
    
    Args:
        source_images: List of N RGB images (H, W, 3).
        K: List of N camera intrinsic matrices (3x3).
        P: List of N camera extrinsic matrices (4x4, world-to-camera).
        depth_estimator: Function predicting depth maps from images.
        feature_extractor: 2D convolutional network E.
        mlp_f1: First part of NeRF MLP.
        mlp_f2: Second part of NeRF MLP.
        ray_o: 3D ray origin vector.
        ray_d: 3D ray direction vector.
        t_near: Near plane distance.
        t_far: Far plane distance.
        
    Returns:
        Rendered color c.
    """
    N = len(source_images)
    
    # Step 1: Estimate depth maps
    depth_maps = [depth_estimator(img) for img in source_images]
    
    # Step 2 & 3: Source Feature Extrapolation and Extraction
    feature_maps = []
    for i in range(N):
        img = source_images[i]
        # Pad by 64 pixels by repeating border values
        padded_img = np.pad(img, ((64, 64), (64, 64), (0, 0)), mode='edge')
        h, w, _ = padded_img.shape
        
        # Compute positional encoding for uv coordinates
        u = np.linspace(-1, 1, w)
        v = np.linspace(-1, 1, h)
        U, V = np.meshgrid(u, v)
        
        # 4 exponentially increasing frequencies starting with 0.5
        freq_bands = 0.5 * (2 ** np.arange(4))
        pe_channels = []
        for freq in freq_bands:
            pe_channels.append(np.sin(2 * np.pi * freq * U))
            pe_channels.append(np.cos(2 * np.pi * freq * U))
            pe_channels.append(np.sin(2 * np.pi * freq * V))
            pe_channels.append(np.cos(2 * np.pi * freq * V))
            
        pos_enc_map = np.stack(pe_channels, axis=-1)  # Shape: (H, W, 16)
        # Add original u, v to reach 18 channels
        pos_enc_map = np.concatenate([pos_enc_map, U[..., None], V[..., None]], axis=-1)
        
        # Set pos_enc to 0 for unpadded regions (original image area)
        mask = np.zeros((h, w), dtype=bool)
        mask[64:-64, 64:-64] = True
        pos_enc_map[~mask] = 0
        
        # Concatenate pos_enc to padded image
        input_to_encoder = np.concatenate([padded_img, pos_enc_map], axis=-1)
        feature_maps.append(feature_extractor(input_to_encoder))
        
    # Step 4: Generate candidate samples
    t_candidates = np.linspace(t_near, t_far, 1000)
    candidate_points = ray_o + t_candidates[:, None] * ray_d
    
    # Step 5 & 6: Depth-Guided Shortlisting and Gaussian Boosting
    deviations = np.zeros(1000)
    for idx, point in enumerate(candidate_points):
        min_dev = np.inf
        for i in range(N):
            x_hom = np.append(point, 1.0)
            x_i = P[i] @ x_hom
            x_i = x_i[:3] / x_i[3]
            x_proj = K[i] @ x_i
            x_proj = x_proj[:2] / x_proj[2]
            u, v = x_proj
            depth_val = bilinear_interpolate(depth_maps[i], u, v)
            dev = abs(x_i[2] - depth_val)
            if dev < min_dev:
                min_dev = dev
        deviations[idx] = min_dev
        
    sorted_indices = np.argsort(deviations)
    selected_indices = np.concatenate([sorted_indices[:25], sorted_indices[25:40]])
    
    # Step 7-13: Process selected samples
    samples = []
    for idx in selected_indices:
        t = t_candidates[idx]
        x = candidate_points[idx]
        
        viewwise_V = []
        for i in range(N):
            # Step 7: Transform coordinates
            x_hom = np.append(x, 1.0)
            x_i = P[i] @ x_hom
            x_i = x_i[:3] / x_i[3]
            R_i = P[i][:3, :3]
            d_i = R_i @ ray_d
            
            # Step 8: Interpolate feature
            x_proj = K[i] @ x_i
            x_proj = x_proj[:2] / x_proj[2]
            u, v = x_proj
            omega_i = bilinear_interpolate(feature_maps[i], u, v)
            
            # Step 9: Depth deviation
            depth_val = bilinear_interpolate(depth_maps[i], u, v)
            delta_z = x_i[2] - depth_val
            
            # Step 10: Positional encoding of delta_z (13-dim)
            freq_bands = 1.0 * (2 ** np.arange(6))
            pe_channels = []
            for freq in freq_bands:
                pe_channels.append(np.sin(2 * np.pi * freq * delta_z))
                pe_channels.append(np.cos(2 * np.pi * freq * delta_z))
            pe_delta_z = np.concatenate([[delta_z], pe_channels])
            
            # Concatenate PE and feature vector
            input_to_f1 = np.concatenate([pe_delta_z, omega_i])
            
            # Step 11: Regress intermediate feature
            V_i = mlp_f1(input_to_f1)
            viewwise_V.append(V_i)
            
        # Step 12: Average pool
        mean_V = np.mean(viewwise_V, axis=0)
        
        # Step 13: Regress color and opacity
        c, sigma = mlp_f2(mean_V)
        samples.append((t, c, sigma))
        
    # Step 14: Volumetric Rendering
    samples.sort(key=lambda s: s[0])
    total_color = np.zeros(3)
    T = 1.0
    for t, c, sigma in samples:
        alpha = 1.0 - np.exp(-sigma)
        weight = T * alpha
        total_color += weight * c
        T *= np.exp(-sigma)
        
    return total_color

def bilinear_interpolate(feature_map, u, v):
    """Performs bilinear interpolation on a feature map."""
    h, w, c = feature_map.shape
    u = np.clip(u, 0, w - 1)
    v = np.clip(v, 0, h - 1)
    u0, v0 = int(np.floor(u)), int(np.floor(v))
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    w_u, w_v = u - u0, v - v0
    q11 = feature_map[v0, u0]
    q12 = feature_map[v0, u1]
    q21 = feature_map[v1, u0]
    q22 = feature_map[v1, u1]
    return (1 - w_u) * (1 - w_v) * q11 + w_u * (1 - w_v) * q12 + (1 - w_u) * w_v * q21 + w_u * w_v * q22
```

**Parameters:**
- $N$: Number of source images. Typical value: 4 [S1].
- $f_1, f_2$: Parts of the NeRF MLP. $f_1$ takes $(\mathbf{x}^{(i)}, \mathbf{d}^{(i)}, \boldsymbol{\omega}^{(i)}, \Delta z)$ as input. $f_2$ takes $\text{mean}_i \mathbf{V}^{(i)}$ as input [S1].
- Loss evaluation patch size: $64 \times 64$ pixels, except for Lab which downsamples patches to $8 \times 8$ pixels through average pooling before evaluating L1 distance [S1].

**Edge Cases and Pitfalls:**
- **Extrapolation:** Extrapolation beyond source image frustums causes artifacts in standard image-based NeRFs. DINER handles this by padding and positionally encoding input images before feature extraction [S1].
- **Implicit Correspondence:** Implicit correspondence search fails when distance between source cameras is large. DINER handles this by using dense depth maps instead of sparse landmarks [S1].
- **Depth Accuracy:** Synthesis quality improves with depth accuracy up to a standard deviation of 1mm noise; higher accuracy yields no further improvement [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Synthesis of a $256 \times 256$ pixel image takes two seconds [S1].
- **Scaling:** Not given in the sources [S1].
- **Strengths:** Higher synthesis quality and ability to process input views with greater disparity compared to previous state of the art [S1]. Depth-guided sampling reduces median Chamfer distance by 33% and maximum Chamfer distance by a factor of 4 compared to coarse-to-fine sampling with the same number of points [S1].
- **Limitations:** Synthesis of a $256 \times 256$ pixel image takes two seconds [S1]. Method relies on the accuracy of the depth prediction network [S1].
- **When to use:** When reconstructing 3D scenes from sparse input views with high relative distances, especially for human heads or general objects where landmarks are not available or reliable [S1].

## Background
DINER was presented by Malte Prinzler, Justus Thies, and Otmar Hilliges from the Max Planck Institute for Intelligent Systems, ETH Zürich, and the Max Planck ETH Center for Learning Systems [S1]. The paper was published in CVPR 2023 [S1]. It builds on the pixelNeRF pipeline [S1]. The method addresses limitations of previous approaches that rely on sparse landmarks or implicit correspondence, which fail for large camera disparities or specific object categories [S1].

## Sources
[S1] DINER: Depth-aware Image-based NEural Radiance fields, https://doi.org/10.1109/cvpr52729.2023.01198, fetched 2026-10-29
