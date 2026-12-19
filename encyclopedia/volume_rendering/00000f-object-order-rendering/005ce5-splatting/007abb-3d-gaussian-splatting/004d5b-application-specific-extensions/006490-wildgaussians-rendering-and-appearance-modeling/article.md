# WildGaussians Rendering and Appearance Modeling

Also called: 3D Gaussian Splatting in the Wild

## Overview
WildGaussians extends 3D Gaussian Splatting to handle unconstrained image collections with significant appearance variations, such as changing illumination, weather, and transient objects [S1]. It solves the problem of standard 3DGS failing to generalize across images with different appearances by introducing trainable per-image and per-Gaussian embeddings to model complex appearance changes via affine color transformations [S1]. Unlike standard 3DGS which assumes static appearance, WildGaussians decouples geometry and base color from appearance-specific toning, allowing the same 3D structure to be rendered under diverse lighting conditions [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $N$ training images with known camera poses and projection matrices [S1].
*   An initial set of 3D Gaussians (position, covariance, opacity, base color) [S1].
*   Ground truth RGB images $C$ [S1].

**Outputs:**
*   Optimized 3D Gaussian parameters (position, covariance, opacity, base color) [S1].
*   An MLP $f$ for appearance modeling [S1].
*   Per-image embeddings $\{e_j\}_{j=1}^N$ [S1].
*   Per-Gaussian embeddings $\{g_i\}$ [S1].
*   An uncertainty predictor (affine mapping + softplus) [S1].

### Data Structures

**1. 3D Gaussian Representation**
Each Gaussian $i$ stores:
*   $\mu_i \in \mathbb{R}^3$: 3D mean position [S1].
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: 3D covariance matrix (represented as rotation $R_i$ and scale $S_i$) [S1].
*   $\alpha_i \in \mathbb{R}$: Opacity [S1].
*   $\bar{c}_i \in \mathbb{R}^3$: 0-th order Spherical Harmonic (SH) coefficient (base color) used as MLP input [S1].
*   $g_i \in \mathbb{R}^d$: Per-Gaussian appearance embedding vector [S1].

**2. Per-Image Embedding**
*   $e_j \in \mathbb{R}^d$: Trainable embedding vector for training image $j$ [S1]. Initialized to zeros for test-time optimization [S1].

**3. Appearance MLP**
*   $f: \mathbb{R}^{2d + 3} \to \mathbb{R}^6$: A Multi-Layer Perceptron [S1].
    *   Input: Concatenation of $e_j$, $g_i$, and $\bar{c}_i$ [S1].
    *   Output: Affine parameters $(\beta, \gamma) \in \mathbb{R}^6$, where $(\beta, \gamma) = \{\{\beta_k, \gamma_k\}\}_{k=1}^3$ for each color channel $k$ [S1].

**4. Uncertainty Predictor**
*   Input: DINO v2 features (patch-wise, $14 \times 14$) [S1].
*   Operation: Trainable affine mapping followed by softplus activation [S1].
*   Output: Uncertainty score $\sigma$ per patch, upscaled to full resolution via bilinear interpolation, clipped to $[0.1, \infty)$ [S1].

### Initialization

**1. Per-Gaussian Embeddings ($g_i$)**
To enforce locality, $g_i$ is initialized using Fourier features of the Gaussian's 3D position $p_i$:
1.  Center and normalize the point cloud to $[0, 1]$ using the 0.97 quantile of the $L_\infty$ norm [S1].
2.  Compute Fourier features for each coordinate $k \in \{1, 2, 3\}$ and frequency $m \in \{1, \dots, 4\}$:
    $$ \text{features} = [\sin(\pi p_k 2^m), \cos(\pi p_k 2^m)] $$
3.  Concatenate these features to form the initial $g_i$ [S1].

**2. Sky Points**
To handle sky regions:
1.  Sample points on a sphere around the scene using Fibonacci sphere sampling (golden ratio-based spiral) at fixed radius $r_s$ [S1].
2.  Project these points to all training cameras [S1].
3.  Keep points visible from at least one camera [S1].
4.  Add the remaining points to the initialization set for 3D Gaussians [S1].

### Rendering Pipeline

**Step 1: Project Gaussians**
Project each 3D Gaussian $i$ to the 2D image plane using the camera projection matrix $W$ and the Jacobian $J$ of the affine approximation of the projection [S1].
*   Compute 2D mean $\mu'_i$ by projecting $\mu_i$ [S1].
*   Compute 2D covariance $\Sigma'_i = J_{1:2,1:2} \Sigma_i J_{1:2,1:2}^T$ [S1].

**Step 2: Compute Base View-Dependent Color**
For each Gaussian $i$ and ray direction $r$ (corresponding to the pixel), compute the view-dependent color $\hat{c}_i(r)$ using the SH coefficients [S1]. Extract the 0-th order coefficient $\bar{c}_i$ for the appearance model [S1].

**Step 3: Compute Toned Color (Appearance Modeling)**
For each Gaussian $i$ in image $j$:
1.  Input $e_j$, $g_i$, and $\bar{c}_i$ into the MLP $f$ to obtain $(\beta, \gamma)$ [S1].
2.  Compute the toned color $\tilde{c}_i$:
    $$ \tilde{c}_i = \gamma \cdot \hat{c}_i(r) + \beta $$
    where the operation is applied per color channel $k$ [S1].

**Step 4: Rasterization**
Traverse Gaussians for each pixel from front to back (ordered by distance to image plane) [S1].
1.  Compute blending weight $\alpha_i$:
    $$ \alpha_i = e^{-\frac{1}{2}(x-\mu'_i)^T (\Sigma'_i)^{-1} (x-\mu'_i)} $$
    where $x$ is the pixel coordinate [S1].
2.  Alpha-composite the **toned** colors $\tilde{c}_i$ to render the final image $\tilde{C}$ [S1].
3.  Alpha-composite the **base** colors $\hat{c}_i(r)$ to render the image $\hat{C}$ (used for DSSIM loss) [S1].

### Training Objective

The total loss combines color fidelity and uncertainty weighting [S1].

**1. Color Loss**
$$ L_{color} = \lambda_{dssim} DSSIM(\hat{C}, C) + (1 - \lambda_{dssim}) \|\tilde{C} - C\|_1 $$
*   $\hat{C}$: Rendered image using base colors (before toning) [S1].
*   $\tilde{C}$: Rendered image using toned colors (after affine transformation) [S1].
*   $C$: Ground truth image [S1].
*   $\lambda_{dssim} = 0.2$ [S1].

**2. Uncertainty Loss**
To handle transient objects and appearance changes, an uncertainty model is trained using DINO v2 features [S1].
1.  Extract DINO v2 features for the training image [S1].
2.  Predict uncertainty $\sigma$ via affine mapping + softplus [S1].
3.  Compute DINO cosine similarity loss per patch:
    $$ L_{dino}(\tilde{D}, D) = \min\left(1, 2 - \frac{2\tilde{D} \cdot D}{\|\tilde{D}\|_2 \|D\|_2}\right) $$
    where $\tilde{D}$ and $D$ are predicted and ground truth DINO features [S1].
4.  Add log prior:
    $$ L_{uncertainty} = \frac{L_{dino}(\tilde{D}, D)}{2\sigma^2} + \lambda_{prior} \log \sigma $$
    *   Optimize uncertainty predictor only. Gradients do not propagate through the rendering pipeline [S1].

**3. Masked Color Loss**
Convert uncertainty $\sigma$ to a binary mask $M$:
$$ M = \mathbb{1}_{\frac{1}{2\sigma^2} > 1} $$
Apply mask to color loss:
$$ L_{color-masked} = \lambda_{dssim} M DSSIM(\hat{C}, C) + (1 - \lambda_{dssim}) M \|\tilde{C} - C\|_1 $$
*   Note: The primary training objective (Eq. 6) uses the unmasked loss, but the masked variant is described to reduce the influence of transients [S1].

### Test-Time Optimization

To render a new, unseen image:
1.  Initialize the per-image embedding $e_{new}$ as a zero vector [S1].
2.  Freeze all 3DGS parameters, MLP weights, and per-Gaussian embeddings $g_i$ [S1].
3.  Optimize $e_{new}$ using the Adam optimizer with the main training objective (Eq. 6) until convergence [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def project_3d_to_2d(mu_3d, cov_3d, J):
    """Project 3D Gaussian to 2D image plane using affine approximation."""
    # mu_2d is obtained by projecting mu_3d using camera projection matrix W [S1]
    # For this self-contained example, we assume W is applied externally or mu_3d is already in camera space.
    # We compute the 2D covariance using the Jacobian J of the affine approximation [S1].
    cov_2d = J[:2, :2] @ cov_3d @ J[:2, :2].T
    return mu_3d[:2], cov_2d

def get_0th_order_sh(sh_coeffs):
    """Extract 0-th order SH coefficient (base color) from SH coefficients."""
    return sh_coeffs[:, :3]

def compute_dssim(img1, img2):
    """Compute DSSIM metric [S1]."""
    # Standard DSSIM implementation [G]
    window_size = 11
    mu1 = F.avg_pool2d(img1, window_size, 1)
    mu2 = F.avg_pool2d(img2, window_size, 1)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1.pow(2), window_size, 1) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2.pow(2), window_size, 1) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, 1) - mu1_mu2
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1.0 - torch.mean(ssim_map)

def rasterize_alpha_composite(gaussians, colors, image_shape):
    """Front-to-back alpha compositing rasterizer."""
    H, W = image_shape
    out_color = torch.zeros(H, W, 3)
    out_alpha = torch.zeros(H, W)
    # Sort by depth (distance to image plane) [S1]
    gaussians = sorted(gaussians, key=lambda g: g['depth'])
    for g in gaussians:
        mu, sigma, opacity, color = g['mu_2d'], g['sigma_2d'], g['opacity'], color
        # Compute 2D Gaussian weights for pixels within bounding box [S1]
        # Standard rasterization step [G]
        # We assume `x` is a grid of pixel coordinates matching the bounding box
        weights = torch.exp(-0.5 * (x - mu).T @ torch.inverse(sigma) @ (x - mu))
        blend_alpha = opacity * weights
        out_color = out_color * (1 - blend_alpha) + color * blend_alpha
        out_alpha = out_alpha * (1 - blend_alpha) + blend_alpha
    return out_color, out_alpha

class WildGaussiansRenderer:
    def __init__(self, gaussians, mlp, num_images, dino_extractor):
        self.gaussians = gaussians
        self.mlp = mlp
        self.num_images = num_images
        self.dino_extractor = dino_extractor
        self.image_embs = nn.Embedding(num_images, mlp.input_dim)
        self.uncertainty_predictor = nn.Sequential(
            nn.Linear(dino_extractor.feature_dim, 1),
            nn.Softplus()
        )
        self.lambda_dssim = 0.2
        self.lambda_prior = 1.0  # Standard prior weight [S1]

    def init_gaussian_embeddings(self, point_cloud):
        max_val = torch.quantile(torch.norm(point_cloud, dim=1, p=float('inf')), 0.97)
        normalized_points = point_cloud / max_val
        freq_bands = torch.arange(1, 5)
        coords = normalized_points.unsqueeze(2)
        freqs = freq_bands.unsqueeze(0).unsqueeze(0)
        sin_vals = torch.sin(torch.pi * coords * (2 ** freqs))
        cos_vals = torch.cos(torch.pi * coords * (2 ** freqs))
        fourier_features = torch.cat([sin_vals, cos_vals], dim=2).view(normalized_points.shape[0], -1)
        for i, g in enumerate(self.gaussians):
            g.g_emb = fourier_features[i].detach().clone()

    def render_image(self, image_idx, gaussians, camera_params):
        image_emb = self.image_embs(image_idx)
        projected_gaussians = []
        for g in gaussians:
            mu_2d, sigma_2d = project_3d_to_2d(g.pos, g.cov, camera_params.J)
            base_color = get_0th_order_sh(g.sh_coeffs)
            mlp_input = torch.cat([image_emb.unsqueeze(0).expand(len(gaussians), -1),
                                   torch.stack([g.g_emb for g in gaussians]), base_color], dim=1)
            params = self.mlp(mlp_input)
            beta = params[:, :3]
            gamma = params[:, 3:]
            projected_gaussians.append({
                'mu_2d': mu_2d, 'sigma_2d': sigma_2d, 'opacity': g.opacity,
                'sh_coeffs': g.sh_coeffs, 'g_emb': g.g_emb, 'beta': beta, 'gamma': gamma,
                'depth': g.depth
            })

        # Compute view-dependent colors and apply affine toning per pixel [S1]
        C_toned, _ = rasterize_alpha_composite(projected_gaussians,
                                               lambda g, r: g['gamma'] * SH_eval(g['sh_coeffs'], r) + g['beta'],
                                               camera_params.shape)
        C_base, _ = rasterize_alpha_composite(projected_gaussians,
                                              lambda g, r: SH_eval(g['sh_coeffs'], r),
                                              camera_params.shape)

        # Uncertainty prediction [S1]
        dino_features = self.dino_extractor(image_idx)
        uncertainty_flat = self.uncertainty_predictor(dino_features)
        uncertainty_map = F.interpolate(uncertainty_flat, mode='bilinear', align_corners=False)
        uncertainty_map = torch.clamp(uncertainty_map, min=0.1)

        return C_toned, C_base, uncertainty_map

    def compute_loss(self, C_toned, C_base, uncertainty_map, ground_truth):
        dssim_loss = compute_dssim(C_base, ground_truth)
        l1_loss = torch.abs(C_toned - ground_truth).mean()
        L_color = self.lambda_dssim * dssim_loss + (1 - self.lambda_dssim) * l1_loss

        mask = (1.0 / (2.0 * uncertainty_map**2)) > 1.0
        L_color_masked = self.lambda_dssim * mask * dssim_loss + (1 - self.lambda_dssim) * mask * l1_loss

        return L_color, L_color_masked
```

### Edge Cases and Pitfalls
*   **Opacity Reset:** During training, Gaussian opacity is periodically reset to a small value to prevent local minima [S1]. After each reset, renderings are corrupted [S1]. Uncertainty training must be disabled for a few iterations after each reset to prevent corrupted renderings from propagating to the uncertainty predictor [S1].
*   **Precision:** The blending weight $\alpha_i$ involves an exponential of a quadratic form. Ensure numerical stability for large distances or small covariances [G].
*   **Sky Handling:** Points must be visible from at least one camera to be included in the initialization [S1].
*   **Test-Time Optimization:** The per-image embedding must be initialized to zeros [S1]. All other parameters (3DGS, MLP, per-Gaussian embeddings) must be frozen [S1].

## Subtopics

### Normalized 3D Gaussian Function
Defines the mathematical basis for the Gaussian splats [S1]. [Link](1064-normalized-3d-gaussian-function.md)

### Gaussian in the Wild (GS-W)
A sibling method that also handles appearance changes but uses a different approach (likely NeRF-based or different embedding strategy) [S1]. [Link](1386-gaussian-in-the-wild-gs-w.md)

### 3DGUT
Another extension for unconstrained settings [S1]. [Link](1474-3dgut.md)

### CoR-GS
Focuses on consistency and robustness [S1]. [Link](1486-cor-gs.md)

## Operating characteristics

*   **Time Complexity**: Rendering is $O(N)$ per pixel, where $N$ is the number of Gaussians [S1]. The appearance MLP adds a small constant overhead per Gaussian [S1]. Test-time optimization adds $O(I \cdot N)$ where $I$ is the number of optimization iterations [S1].
*   **Memory Complexity**: $O(N \cdot d)$ for per-Gaussian embeddings, where $d$ is the embedding dimension. $O(N)$ for standard 3DGS parameters [S1].
*   **Strengths**: Handles complex appearance changes (illumination, weather) better than standard 3DGS. Robust to transient objects via uncertainty modeling [S1].
*   **Limitations**: Requires test-time optimization for new images (unless pre-computed). More complex training pipeline due to uncertainty and appearance modeling [S1].
*   **When to Use**: When rendering 3DGS from unconstrained image collections with varying appearance [S1].
*   **When Not to Use**: When real-time rendering of many different appearances is required without test-time optimization (use pre-computed affine parameters instead) [S1].

## Background

WildGaussians was introduced in the paper "WildGaussians: 3D Gaussian Splatting in the Wild" [S1]. It builds on the success of 3DGS [Parent] and addresses its limitation in handling appearance variations [S1]. The method is inspired by NeRF-W and NeRF On-the-go for per-image embeddings and uncertainty modeling [S1]. WildGaussians adapts these concepts to the 3DGS framework, using Fourier features for per-Gaussian embeddings to enforce locality [S1]. It is used for novel view synthesis from unconstrained image collections [S1].

## Sources

[S1] WildGaussians: 3D Gaussian Splatting in the Wild, https://arxiv.org/abs/2407.08447, fetched 2026-10-26
