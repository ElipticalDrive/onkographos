# Feed-forward 3D Gaussian Splatting

Also called: 3D Gaussian Splatting (3D-GS), 3D Gaussian Splatting (3DGS) Rendering Pipeline, 3D-GS, Kerbl et al. 2023, Standard 3DGS

## Overview
Feed-forward 3D Gaussian Splatting (3D-GS) is an explicit scene representation technique that models a 3D environment as a collection of anisotropic Gaussian primitives, each defined by spatial mean, covariance, opacity, and view-dependent color [S1, S2, S3, S4, S5, S6, S7, S8]. It solves the problem of real-time novel view synthesis by bypassing the computational cost of evaluating the volume rendering equation via quadrature, which requires querying points outside Gaussian supports [S8]. Unlike iterative optimization-based methods that require per-scene training, feed-forward variants predict these primitives directly from input images using a neural network, enabling instant reconstruction [S6]. It sets itself apart from its siblings by combining the explicit, splat-based rendering of [Gaussian Splatting](946-gaussian-splatting.md) with a transformer-based encoder that maps 2D image features directly to 3D Gaussian parameters without gradient-based optimization [S6].

## How it works
### Inputs and Outputs
**Inputs:**
*   $N$ RGB images of resolution $H \times W$ with known camera intrinsics and extrinsics [S6].
*   (Optional) Depth maps $D(u)$ for initialization in some variants [S2].

**Outputs:**
*   A set of $M$ 3D Gaussian primitives, each parameterized by mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale $\mathbf{s}$ and rotation $\mathbf{q}$), opacity $\alpha$ (or $o$), and spherical harmonics coefficients $\mathbf{c}$ [S1, S2, S3, S4, S6, S7].
*   Rendered image $C(\mathbf{p})$ for a target viewpoint [S6, S7].

### Data Structures
Each 3D Gaussian primitive $i$ is stored with the following fields [S1, S4, S6, S7]:
*   **Mean ($\boldsymbol{\mu}_i$):** Position in world space, $\mathbb{R}^3$.
*   **Scale ($\mathbf{s}_i$):** Anisotropy stretching vector, $\mathbb{R}^3$. Used to construct the scaling matrix $\mathbf{S} = \text{diag}(\mathbf{s})$ [S1, S2, S3].
*   **Rotation ($\mathbf{q}_i$):** Quaternion, $\mathbb{R}^4$. Used to construct the rotation matrix $\mathbf{R}$ [S1, S2, S3].
*   **Opacity ($\alpha_i$ or $o_i$):** Scalar in $[0, 1]$ [S1, S2, S3, S4].
*   **Color ($\mathbf{c}_i$):** Spherical Harmonics (SH) coefficients, $\mathbb{R}^{3 \times (k+1)}$, where $k$ is the SH order [S3, S4, S6].

### Numbered Steps

1.  **Feature Extraction:**
    For each of the $N$ input images, extract per-pixel features by concatenating RGB values with Plücker ray embeddings [S6]. Group these features into non-overlapping $p \times p$ image patches [S6]. Encode each patch using a shallow Convolutional Neural Network (CNN) to obtain patch features of channel dimension $C$ [S6].

2.  **Tokenization:**
    Flatten the patch features from all $N$ views into a sequence of tokens $\{\mathbf{X}\}$ with length $N \times \frac{HW}{p^2}$ [S6].

3.  **Transformer Encoding:**
    Process the token sequence $\{\mathbf{X}\}$ using a multi-view Transformer to jointly model geometric structure and appearance across views, producing latent features $\{\mathbf{Z}\}$ [S6]:
    $$ \{\mathbf{Z}\} = \text{Transformer}_{MV}(\{\mathbf{X}\}) $$

4.  **Gaussian Parameter Prediction:**
    Apply a linear projection to each latent token $\mathbf{Z}_k$ to produce an initial set of Gaussian primitives $\{\mathbf{G}_k\}$ and associated feature vectors $\{\mathbf{F}_k\}$ [S6]:
    $$ \{\mathbf{G}_k, \mathbf{F}_k\} = \text{Linear}(\{\mathbf{Z}\}) $$
    Here, $\mathbf{G}_k$ contains the parameters $\{\boldsymbol{\mu}_k, \mathbf{s}_k, \mathbf{q}_k, \alpha_k, \mathbf{c}_k\}$ [S6].

5.  **Covariance Construction:**
    To ensure the covariance matrix $\boldsymbol{\Sigma}$ remains positive semi-definite during any subsequent optimization or evaluation, decompose it into rotation $\mathbf{R}$ and scale $\mathbf{S}$ [S2, S3, S4, S8]:
    $$ \boldsymbol{\Sigma} = \mathbf{R} \mathbf{S} \mathbf{S}^T \mathbf{R}^T $$
    where $\mathbf{S} = \text{diag}(\mathbf{s})$ and $\mathbf{R}$ is derived from quaternion $\mathbf{q}$ [S2, S3].

6.  **Projection to Screen Space:**
    For a target camera view defined by world-to-camera transform $\mathbf{T}_{Cw} \in SE(3)$ and intrinsic projection $\pi$:
    *   Transform the 3D mean to camera space and project to 2D:
        $$ \boldsymbol{\mu}_{2D} = \pi(\mathbf{T}_{Cw} \boldsymbol{\mu}_{3D}) $$
        [S4, S7]
    *   Compute the Jacobian $\mathbf{J} \in \mathbb{R}^{2 \times 3}$ of the projective transformation $\pi$ [S2, S4, S7, S8].
    *   Compute the 2D covariance matrix $\boldsymbol{\Sigma}_{2D}$ using the viewing transformation matrix $\mathbf{W}$ (often equivalent to the rotation part of $\mathbf{T}_{Cw}$ in local coordinates) and Jacobian $\mathbf{J}$ [S2, S4, S8]:
        $$ \boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W} \boldsymbol{\Sigma}_{3D} \mathbf{W}^T \mathbf{J}^T $$
        [S2, S4, S8]
        *Note: Some formulations use $\mathbf{J} \mathbf{R} \boldsymbol{\Sigma}_{3D} \mathbf{R}^T \mathbf{J}$ where $\mathbf{R}$ is the rotation component of $\mathbf{T}_{Cw}$ [S7]. The resulting $\boldsymbol{\Sigma}_{2D}$ is the upper-left $2 \times 2$ submatrix of the projected $3 \times 3$ covariance [S7].*

7.  **Rasterization (Splatting):**
    Project each 3D Gaussian to a 2D ellipse on the image plane. For each pixel $\mathbf{p}$, identify the $K$ overlapping Gaussians sorted by depth (front-to-back) [S6, S7].

8.  **Alpha Compositing:**
    Compute the final pixel color $C(\mathbf{p})$ using front-to-back alpha blending [S6, S7]:
    $$ C(\mathbf{p}) = \sum_{i=1}^K \mathbf{c}_i \alpha_i \mathcal{G}_i^{2D}(\mathbf{p}) \prod_{j=1}^{i-1} (1 - \alpha_j \mathcal{G}_j^{2D}(\mathbf{p})) $$
    [S6]
    Where:
    *   $\mathbf{c}_i$ is the view-dependent color evaluated from SH coefficients [S6].
    *   $\alpha_i$ is the primitive opacity [S6].
    *   $\mathcal{G}_i^{2D}(\mathbf{p})$ is the 2D Gaussian value at pixel $\mathbf{p}$:
        $$ \mathcal{G}_i^{2D}(\mathbf{p}) = \exp \left( -\frac{1}{2} (\mathbf{p} - \boldsymbol{\mu}_{i,2D})^T \boldsymbol{\Sigma}_{i,2D}^{-1} (\mathbf{p} - \boldsymbol{\mu}_{i,2D}) \right) $$
        [S7]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

def feed_forward_3dgs(input_images, camera_poses, camera_intrinsics):
    """
    Predicts 3D Gaussian primitives from input images and renders them.
    
    Args:
        input_images: Tensor of shape (N, 3, H, W)
        camera_poses: Tensor of shape (N, 4, 4) representing T_wc (world-to-camera)
        camera_intrinsics: Tensor of shape (N, 3, 3)
        
    Returns:
        rendered_images: Tensor of shape (N, 3, H, W)
        gaussians: List of Gaussian parameters
    """
    
    # Step 1: Feature Extraction
    # Concatenate RGB with Plücker ray embeddings
    # Plücker rays can be derived from camera poses and pixel coordinates
    N, C_img, H, W = input_images.shape
    pixel_coords = get_pixel_coordinates(H, W) # Shape (H, W, 2)
    plucker_embeddings = compute_plucker_rays(camera_poses, pixel_coords) # Shape (N, H, W, 6)
    
    # Concatenate features
    pixel_features = torch.cat([input_images, plucker_embeddings.permute(0, 3, 1, 2)], dim=1) # Shape (N, 9, H, W)
    
    # Group into patches and encode with shallow CNN
    patch_size = 16
    patch_features = extract_patches(pixel_features, patch_size) # Shape (N, C_patch, H/p, W/p)
    encoded_patches = shallow_cnn(patch_features) # Shape (N, C, H/p, W/p)
    
    # Step 2: Tokenization
    # Flatten spatial dimensions
    tokens = encoded_patches.flatten(2).transpose(1, 2) # Shape (N, (H/p)*(W/p), C)
    
    # Step 3: Transformer Encoding
    # Multi-view Transformer processes tokens jointly
    # Note: In practice, tokens from all N views are concatenated or processed in a batch
    # Here we assume a simplified batched transformer input
    all_tokens = tokens.flatten(0, 1) # Shape (N * H/p * W/p, C)
    latent_features = multi_view_transformer(all_tokens) # Shape (N * H/p * W/p, C_latent)
    
    # Reshape back to view-patch structure if needed, or keep flat
    # Step 4: Gaussian Parameter Prediction
    # Linear projection to get Gaussian parameters
    linear_layer = nn.Linear(C_latent, 3 + 3 + 4 + 1 + 3*(k+1)) # mu, s, q, alpha, color_coeffs
    predicted_params = linear_layer(latent_features) # Shape (N * H/p * W/p, param_dim)
    
    # Parse parameters
    # mu: 3, s: 3, q: 4, alpha: 1, color: 3*(k+1)
    mu = predicted_params[:, :3]
    s = predicted_params[:, 3:6]
    q = predicted_params[:, 6:10]
    alpha = predicted_params[:, 10:11]
    color_coeffs = predicted_params[:, 11:]
    
    # Ensure valid rotations and scales
    q = q / torch.norm(q, dim=1, keepdim=True) # Normalize quaternion
    s = torch.exp(s) # Ensure positive scale
    
    gaussians = {
        'mu': mu,
        's': s,
        'q': q,
        'alpha': alpha,
        'color_coeffs': color_coeffs
    }
    
    # Step 5-8: Rendering for each view
    rendered_images = []
    for i in range(N):
        # Get Gaussians for this view (assuming one-to-one mapping or global set)
        # In feed-forward, often a global set is predicted, or view-specific
        # Here we assume the tokens correspond to global Gaussians or we iterate
        # For simplicity, assume we render the predicted set for view i
        
        view_mu = gaussians['mu']
        view_s = gaussians['s']
        view_q = gaussians['q']
        view_alpha = gaussians['alpha']
        view_color_coeffs = gaussians['color_coeffs']
        
        # Construct Covariance
        R = quaternion_to_rotation_matrix(view_q)
        S = torch.diag_embed(view_s)
        Sigma_3D = R @ S @ S.transpose(1, 0) @ R.transpose(1, 0)
        
        # Project to 2D
        T_wc = camera_poses[i]
        K = camera_intrinsics[i]
        
        # Transform mean to camera space
        mu_homogeneous = torch.cat([view_mu, torch.ones_like(view_mu[:, :1])], dim=1) # (M, 4)
        mu_cam = (T_wc @ mu_homogeneous.transpose(0, 1)).transpose(0, 1)[:, :3] # (M, 3)
        
        # Project to 2D
        mu_2d_homogeneous = (K @ mu_cam.transpose(0, 1)).transpose(0, 1) # (M, 3)
        mu_2d = mu_2d_homogeneous[:, :2] / mu_2d_homogeneous[:, 2:] # (M, 2)
        
        # Compute Jacobian J (2x3)
        # J is derivative of projection pi with respect to camera space coordinates
        # Approximation for affine projection
        J = compute_jacobian(K, mu_cam[:, 2]) # (M, 2, 3)
        
        # Project Covariance
        # Sigma_2D = J @ Sigma_cam @ J.T
        # Sigma_cam is transformed by rotation of T_wc
        R_wc = T_wc[:3, :3]
        Sigma_cam = R_wc @ Sigma_3D @ R_wc.transpose(1, 0)
        
        # Compute 2D Covariance (upper left 2x2 of J @ Sigma_cam @ J.T)
        # J is (M, 2, 3), Sigma_cam is (M, 3, 3)
        Sigma_2D_full = torch.bmm(torch.bmm(J, Sigma_cam), J.transpose(1, 2)) # (M, 2, 2)
        Sigma_2D = Sigma_2D_full # Already 2x2 if J is 2x3
        
        # Rasterize
        rendered_img = rasterize_gaussians(mu_2d, Sigma_2D, view_alpha, view_color_coeffs, K, H, W)
        rendered_images.append(rendered_img)
        
    return torch.stack(rendered_images), gaussians

def rasterize_gaussians(mu_2d, sigma_2d, alpha, color_coeffs, K, H, W):
    # Tile-based rasterization
    # 1. Sort Gaussians by depth (z-coordinate in camera space)
    # 2. For each tile, find overlapping Gaussians
    # 3. For each pixel in tile, compute Gaussian value and blend
    
    # Simplified implementation for pseudocode
    # In practice, this is done on GPU using shaders or CUDA kernels
    
    # Compute Gaussian values at each pixel
    # This is expensive in pure Python, so we assume a rasterizer function
    # C(p) = sum(c_i * alpha_i * G_i(p) * prod(1 - alpha_j * G_j(p)))
    
    # Placeholder for actual rasterization logic
    # Returns image tensor (3, H, W)
    pass

def compute_plucker_rays(camera_poses, pixel_coords):
    # Extract ray origins and directions from camera poses and pixel coordinates
    # Return Plücker coordinates (origin x direction, direction)
    pass

def extract_patches(features, patch_size):
    # Extract non-overlapping patches
    pass

def shallow_cnn(patch_features):
    # Shallow CNN encoder
    pass

def multi_view_transformer(tokens):
    # Multi-view Transformer
    pass

def quaternion_to_rotation_matrix(q):
    # Convert quaternion to 3x3 rotation matrix
    pass

def compute_jacobian(K, z_depth):
    # Compute Jacobian of perspective projection
    # J = d(pi(x))/dx
    pass
```

### Parameters
*   **Patch Size ($p$):** Size of image patches for feature extraction. Typical value: 16 [S6].
*   **SH Order ($k$):** Order of spherical harmonics for view-dependent color. Typical value: 3 or 4 [S3, S4].
*   **Transformer Layers:** Number of layers in the multi-view Transformer. Not given in the sources.
*   **Channel Dimension ($C$):** Dimension of patch features after CNN encoding. Not given in the sources.

### Edge Cases and Pitfalls
*   **Needle-like Artifacts:** If the feed-forward model predicts Gaussians with low spectral entropy and high condition number, they may become needle-like. These fail to split if they have small positional gradients or remain ill-conditioned [S8].
*   **Semantic Abstraction Gap:** The raw representation is a "sea of points" without high-level structural understanding. Grouping primitives into entities requires sophisticated selection algorithms [S5].
*   **Physical Plausibility:** Direct manipulation or prediction does not inherently respect lighting coherence. Moving a building requires real-time recalculation of shadows [S5].
*   **Structural Coherence:** Primitives are disconnected. Deleting a section may leave hollow voids [S5].

## Operating characteristics
*   **Time Complexity:** The feed-forward prediction is $O(N \cdot H \cdot W \cdot C_{latent})$ for the transformer and linear projection, where $N$ is the number of views. Rendering is $O(M \cdot K)$ per pixel, where $M$ is the number of Gaussians and $K$ is the number of overlapping Gaussians per pixel. This is significantly faster than iterative optimization-based 3DGS, which requires minutes to hours per scene [S6, S8].
*   **Memory Complexity:** Stores $M$ Gaussians, each with $\mathbb{R}^3$ (mean), $\mathbb{R}^3$ (scale), $\mathbb{R}^4$ (rotation), $\mathbb{R}^1$ (opacity), and $\mathbb{R}^{3(k+1)}$ (color). Total memory is $O(M \cdot (11 + 3k))$ [S1, S4].
*   **Performance:** Enables real-time novel view synthesis from sparse views without per-scene optimization [S6].
*   **Strengths:** Instant reconstruction, differentiable rendering, explicit representation [S4, S6].
*   **Limitations:** Quality may be lower than optimized 3DGS due to lack of per-scene optimization. Sensitive to input image quality and camera poses [S5, S8].

## Background
3D Gaussian Splatting (3D-GS) was introduced by Kerbl et al. in 2023 [S1, S6, S7, S8]. It represents a shift from implicit neural representations (like NeRF) to explicit Gaussian primitives for real-time rendering [S4, S8]. Feed-forward variants, such as those based on GS-LRM [S6], extend this by predicting Gaussians directly from images using transformers, eliminating the need for iterative optimization [S6].

## Sources
[S1] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S2] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
[S3] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
[S4] DisC-GS: Discontinuity-aware Gaussian Splatting, https://arxiv.org/abs/2405.15196v2, fetched 2026-10-26
[S5] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S6] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
[S7] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
[S8] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
