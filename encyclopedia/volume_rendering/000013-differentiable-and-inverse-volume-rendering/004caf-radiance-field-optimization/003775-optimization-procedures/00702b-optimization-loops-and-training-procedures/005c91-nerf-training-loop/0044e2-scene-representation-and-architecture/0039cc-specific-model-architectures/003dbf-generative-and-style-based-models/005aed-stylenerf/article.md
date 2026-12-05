# StyleNeRF

Also called: Style-based 3D-Aware Generator

## Overview
StyleNeRF is a 3D-aware generative model that integrates a neural radiance field (NeRF) into a style-based generator to enable photo-realistic, high-resolution image synthesis with high multi-view consistency [S2, unofficial][S3]. It solves the computational bottleneck of standard NeRF-based generators by performing volume rendering only to produce low-resolution feature maps, which are then upsampled in 2D space, reducing the cost of generating $1024^2$ images by 100–1000 times compared to full NeRF rendering [S2, unofficial]. Unlike siblings that render high-resolution features directly or use complex 3D upsampling, StyleNeRF sacrifices strict 3D consistency in the upsampling step to gain efficiency, requiring specific regularization to mitigate view-inconsistent artifacts [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A latent code $z$ sampled from a spherical Gaussian space $\mathcal{Z}$, and a camera pose $p$ (defined by pitch and yaw on the unit sphere with fixed FOV) [S2, unofficial].
*   **Output:** A rendered RGB image $I \in \mathbb{R}^{H \times W \times 3}$ [S2, unofficial].

**Data Structures:**
*   **Mapping Network ($f$):** Maps $z \in \mathcal{Z}$ to a style vector $w \in \mathcal{W}$ [S2, unofficial].
*   **Style-Conditioned MLPs:**
    *   Shared feature extractor $\phi_w^n(x)$: An $n$-layer MLP where weights are modulated by $w$.
    *   Density head $h_\sigma$: Linear projection or 2-layer MLP predicting $\sigma_w(x)$ [S2, unofficial].
    *   Color head $h_c$: Linear projection or 2-layer MLP predicting $\mathbf{c}_w(\mathbf{x}, \mathbf{d})$ [S2, unofficial].
*   **Fourier Feature Mapping ($\zeta$):** Maps input coordinates to high-frequency features [S2, unofficial].

**Parameters:**
*   $L$: Number of Fourier feature scales [S2, unofficial].
*   $n_\sigma$: Number of layers for density prediction [S2, unofficial].
*   $n_c$: Number of layers for color prediction ($n_c > n_\sigma$) [S2, unofficial].
*   $R_L, R_H$: Rays for low- and high-resolution pixels, respectively [S2, unofficial].

**Step-by-Step Method:**

1.  **Style Encoding:**
    Compute the style vector $w$ from the latent code $z$ using the mapping network:
    $$ w = f(z) $$
    [S2, unofficial]

2.  **Feature Extraction (Low-Resolution):**
    For each pixel in a low-resolution grid, shoot a ray $r(t) = o + td$. Sample points along the ray using stratified and hierarchical sampling [S2, unofficial].
    
    Compute the Fourier features for position $\mathbf{x}$:
    $$ \zeta^L(\mathbf{x}) = [\sin(2^0 \mathbf{x}), \cos(2^0 \mathbf{x}), \dots, \sin(2^{L-1} \mathbf{x}), \cos(2^{L-1} \mathbf{x})] $$
    [S2, unofficial]
    
    Pass $\zeta^L(\mathbf{x})$ through the first $n_\sigma$ layers of the style-modulated MLP to get the feature vector $\phi_w^{n_\sigma}(\mathbf{x})$:
    $$ \phi_w^{n_\sigma}(\mathbf{x}) = g_w^{n_\sigma} \circ g_w^{n_\sigma-1} \circ \dots \circ g_w^1 \circ \zeta^L(\mathbf{x}) $$
    where $g_w^i$ is the $i$-th layer MLP modulated by $w$ [S2, unofficial].

3.  **Early Aggregation (Volume Rendering of Features):**
    Instead of rendering color directly, aggregate the features $\phi_w^{n_\sigma}$ along the ray using the standard NeRF transmittance and density weights. Compute the aggregated feature vector $A(r)$ for the ray:
    $$ A(r) = \int_0^\infty p_w(t) \cdot \phi_w^{n_\sigma}(r(t)) \, dt $$
    where the weight function $p_w(t)$ is:
    $$ p_w(t) = \exp\left(-\int_0^t \sigma_w(r(s)) \, ds\right) \cdot \sigma_w(r(t)) $$
    and the density $\sigma_w(\mathbf{x})$ is predicted by:
    $$ \sigma_w(\mathbf{x}) = h_\sigma \circ \phi_w^{n_\sigma}(\mathbf{x}) $$
    [S2, unofficial]

4.  **2D Upsampling:**
    The aggregated feature map $A(R_L)$ at low resolution is upsampled to high resolution $A(R_H)$ using a 2D upsampling operator (e.g., nearest neighbor or bilinear, though specific artifacts are noted below):
    $$ A(R_H) \approx \text{Upsample}(A(R_L)) $$
    [S2, unofficial]

5.  **High-Resolution Color Prediction:**
    Pass the upsampled high-resolution features $A(R_H)$ through the remaining layers of the network (from $n_\sigma + 1$ to $n_c$) to get the final feature representation for color:
    $$ \phi_w^{n_c, n_\sigma}(A(R_H)) = g_w^{n_c} \circ \dots \circ g_w^{n_\sigma+1} \circ A(R_H) $$
    [S2, unofficial]
    
    Predict the view-dependent color $\mathbf{c}_w(\mathbf{x}, \mathbf{d})$ using the Fourier features of the direction $\mathbf{d}$:
    $$ \mathbf{c}_w(\mathbf{x}, \mathbf{d}) = h_c \circ [\phi_w^{n_c, n_\sigma}(A(R_H)), \zeta^L(\mathbf{d})] $$
    [S2, unofficial]

6.  **Image Assembly:**
    Assemble the predicted colors for all pixels to form the final image $I$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

class StyleNeRF:
    def __init__(self, mapping_net, shared_mlp, density_head, color_head, 
                 n_sigma, n_color, fourier_scales):
        """
        mapping_net: nn.Module, maps z -> w
        shared_mlp: nn.Module, applies style modulation to weights
        density_head: nn.Module, predicts sigma
        color_head: nn.Module, predicts color
        n_sigma: int, number of layers for density
        n_color: int, number of layers for color (n_color > n_sigma)
        fourier_scales: int, L
        """
        self.mapping_net = mapping_net
        self.shared_mlp = shared_mlp
        self.density_head = density_head
        self.color_head = color_head
        self.n_sigma = n_sigma
        self.n_color = n_color
        self.L = fourier_scales

    def fourier_features(self, x):
        """
        Computes Fourier features for input x.
        x shape: (..., 3) for position or (..., 3) for direction
        """
        # z = 2^0 * x, 2^1 * x, ..., 2^(L-1) * x
        # Output is concatenated sin and cos of these scaled inputs
        freq_bands = [2**i for i in range(self.L)]
        features = []
        for freq in freq_bands:
            scaled_x = x * freq
            features.append(torch.sin(scaled_x))
            features.append(torch.cos(scaled_x))
        return torch.cat(features, dim=-1)

    def forward(self, z, camera_poses):
        """
        z: latent codes, shape (B, Z_dim)
        camera_poses: dict containing 'origins' (B, 3) and 'directions' (B, H, W, 3)
        Returns: rendered images (B, H, W, 3)
        """
        # 1. Style Encoding
        w = self.mapping_net(z) # (B, W_dim)
        
        # 2. Low-Resolution Feature Rendering
        # Assume we render at a low resolution H_L, W_L first
        origins = camera_poses['origins'][:, None, None, :] # (B, 1, 1, 3)
        directions = camera_poses['directions'][:, :H_L, :W_L, :] # (B, H_L, W_L, 3)
        
        # Sample points along rays (standard NeRF sampling)
        # t_vals: (B, H_L, W_L, N_samples)
        # ray_points: (B, H_L, W_L, N_samples, 3)
        ray_points, t_vals = sample_rays(origins, directions)
        
        # Compute Fourier features for positions
        pos_feats = self.fourier_features(ray_points) # (B, H_L, W_L, N_samples, D_pos)
        
        # Pass through first n_sigma layers of shared MLP
        # Note: shared_mlp must support style modulation by w
        # phi_w^n_sigma shape: (B, H_L, W_L, N_samples, D_feat)
        phi_sigma = self.shared_mlp(pos_feats, w, num_layers=self.n_sigma)
        
        # Predict density
        # sigma_w shape: (B, H_L, W_L, N_samples, 1)
        sigma_w = self.density_head(phi_sigma)
        
        # Compute weights for aggregation
        # alpha_w = sigma * exp(-sum(sigma))
        # t_diff = t_vals[:, :, :, 1:] - t_vals[:, :, :, :-1]
        # t_diff = torch.cat([t_diff, torch.zeros_like(t_diff[:, :, :, :1])], dim=-1)
        # transmittance T = exp(-sum(sigma * t_diff))
        # weights = sigma * T * t_diff
        # This part follows standard NeRF discretization [S2, unofficial]
        weights = compute_neural_rendering_weights(sigma_w, t_vals)
        
        # Aggregate features: A(r) = sum(weights * phi_sigma)
        # A_low_res shape: (B, H_L, W_L, D_feat)
        A_low_res = torch.sum(weights * phi_sigma, dim=-2)
        
        # 3. 2D Upsampling
        # Upsample feature map to high resolution
        # A_high_res shape: (B, H_H, W_H, D_feat)
        A_high_res = torch.nn.functional.interpolate(
            A_low_res.permute(0, 3, 1, 2), 
            size=(camera_poses['directions'].shape[1], camera_poses['directions'].shape[2]), 
            mode='bilinear', 
            align_corners=False
        ).permute(0, 2, 3, 1)
        
        # 4. High-Resolution Color Prediction
        # Get high-res directions
        directions_hr = camera_poses['directions'] # (B, H_H, W_H, 3)
        dir_feats = self.fourier_features(directions_hr) # (B, H_H, W_H, D_dir)
        
        # Pass upsampled features through remaining layers (n_sigma+1 to n_color)
        # phi_hr shape: (B, H_H, W_H, D_feat)
        phi_hr = self.shared_mlp(A_high_res, w, start_layer=self.n_sigma + 1, end_layer=self.n_color)
        
        # Predict color
        # Concatenate feature and direction features
        input_color = torch.cat([phi_hr, dir_feats], dim=-1)
        # color_hr shape: (B, H_H, W_H, 3)
        color_hr = self.color_head(input_color)
        
        return color_hr
```

**Edge Cases and Pitfalls:**
*   **View Inconsistency:** Early aggregation and 2D upsampling sacrifice the inherent 3D consistency of NeRF. Naive upsampling leads to severe multi-view inconsistent outputs [S2, unofficial].
*   **Upsampling Artifacts:**
    *   Using LIIF (Local Implicit Image Function) causes patterns to stick to the same pixel coordinates when the viewpoint changes [S2, unofficial].
    *   Using bilinear interpolation causes bubble-shape artifacts on feature maps and images [S2, unofficial].
*   **Ambiguity:** In unstructured single-view datasets, nonlinear transformations in 2D space may capture spurious correlations, exacerbating inconsistency [S2, unofficial].

## Operating characteristics
*   **Efficiency:** StyleNeRF is 100–1000 times more efficient than standard NeRF-based models for generating $1024^2$ images. This is because each pixel requires only a single forward pass through the network after feature aggregation, rather than calling the network multiple times for all sampled points on the ray [S2, unofficial].
*   **Memory:** Memory consumption is reduced because high-resolution feature maps have fewer channels, and the expensive volume rendering is only performed at low resolution [S2, unofficial].
*   **Quality vs. Consistency:** While it achieves high resolution and photorealism, it may exhibit view-inconsistent artifacts if regularization is not properly applied, unlike pure NeRF-based models which guarantee 3D consistency at the cost of speed [S2, unofficial].

## Background
StyleNeRF was proposed in January 2022 by Gu et al. [S2, unofficial]. It builds upon the StyleGAN framework [S1, S3] and the Neural Radiance Fields (NeRF) [S2, unofficial]. It addresses the limitations of previous 3D-aware generative models (like GRAF, GIRAFFE, pi-GAN) which either lacked high-resolution quality or required extensive multi-view supervision [S3]. StyleNeRF enables training on unstructured 2D images while maintaining 3D awareness [S2, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
