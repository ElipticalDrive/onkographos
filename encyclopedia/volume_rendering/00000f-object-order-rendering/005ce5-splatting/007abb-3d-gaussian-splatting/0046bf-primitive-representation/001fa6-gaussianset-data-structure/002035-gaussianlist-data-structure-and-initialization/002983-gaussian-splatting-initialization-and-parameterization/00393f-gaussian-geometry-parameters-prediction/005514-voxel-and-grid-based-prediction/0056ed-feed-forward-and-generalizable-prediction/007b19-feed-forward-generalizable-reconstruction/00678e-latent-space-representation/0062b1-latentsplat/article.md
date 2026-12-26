# latentSplat

Also called: Autoencoding Variational Gaussians for Fast Generalizable 3D Reconstruction

## Overview
latentSplat is a method for generalizable 3D reconstruction from two reference views that predicts semantic 3D Gaussians in a latent space [S1, unofficial]. It models uncertainty explicitly by storing distributions (mean and variance) of spherical harmonic coefficients for each Gaussian, allowing sampling of specific instances for rendering [S1, unofficial]. Unlike regression-based methods such as [pixelSplat](16571-pixelsplat.md) which provide a single low-variance solution, latentSplat handles high-ambiguity regions and view extrapolation better, avoiding blurry reconstructions in unobserved areas [S1, unofficial]. Compared to generative diffusion-based methods like [GeNVS](16571-gensplat.md), it is orders of magnitude faster and scales to high resolutions because it uses efficient Gaussian splatting for rendering instead of volume rendering or iterative diffusion sampling [S1, unofficial].

## How it works
**Inputs:** Two reference views (images) and their corresponding camera poses.
**Outputs:** Novel view images synthesized from arbitrary camera poses.

**Data Structures:**
The scene is represented as a set of $N$ variational Gaussians $\mathcal{G} = \{(\mathbf{x}, \mathbf{S}, \mathbf{R}, o, \mathbf{c}, \mathbf{h}_\mu, \mathbf{h}_\sigma)_i\}_{1 \leq i \leq N}$ [S1, unofficial].
Each Gaussian $i$ contains:
1.  $\mathbf{x} \in \mathbb{R}^3$: 3D location.
2.  $\mathbf{S} \in \mathbb{R}^{3 \times 3}$: Diagonal scale matrix.
3.  $\mathbf{R} \in \mathbb{R}^{3 \times 3}$: Orientation matrix (derived from normalized quaternions).
4.  $o \in [0, 1]$: Opacity.
5.  $\mathbf{c} \in \mathbb{R}^K$: Spherical harmonic coefficients for view-dependent colors (RGB).
6.  $\mathbf{h}_\mu$: Mean of the normal distribution for feature spherical harmonic coefficients.
7.  $\mathbf{h}_\sigma$: Standard deviation of the normal distribution for feature spherical harmonic coefficients.

The covariance matrix is defined as $\mathbf{C} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$ [S1, unofficial].
The method uses spherical harmonic coefficients up to degree 4 for RGB and up to degree 2 for features of dimensionality 4 (LDM VAE feature size) [S1, unofficial].

**Parameters:**
*   $N$: Total number of variational Gaussians.
*   Token dimensionality in the epipolar transformer: 128 [S1, unofficial].
*   Input feature maps downscaled by a factor of 4 in each dimension [S1, unofficial].
*   Loss weights: $\lambda_1 = 1$ (L1), $\lambda_2 = 1$ (LPIPS) for reconstruction; $\lambda_3 = 10$ for auxiliary rendering MSE/LPIPS [S1, unofficial].

**Steps:**

1.  **Encoding:**
    a.  Encode the two input views into a 3D latent representation using an encoder consisting of a DINO-ViT, an Epipolar Transformer, and a Gaussian Head [S1, unofficial].
    b.  Extract features using a pre-trained DINOv1 ViT-B/8 backbone [S1, unofficial].
    c.  Upscale local patch tokens by repeating them for the original patch size and add a linearly projected global class token to obtain a feature map at the original image resolution [S1, unofficial].
    d.  Downscale input feature maps by a factor of 4 for computational feasibility [S1, unofficial].
    e.  Process 32 samples of each pixel's epipolar line using an Epipolar Transformer with two blocks and four-head attention [S1, unofficial].
    f.  Add a skip connection at the original resolution to prevent a bottleneck with low spatial dimensions in the epipolar transformer [S1, unofficial].
    g.  Pass the output through a Gaussian sampling head employing simple linear projections with specific activation functions: normalized quaternions for rotation and scaled and shifted sigmoid for scale [S1, unofficial].
    h.  Output the parameters $\mathbf{x}, \mathbf{S}, \mathbf{R}, o, \mathbf{c}, \mathbf{h}_\mu, \mathbf{h}_\sigma$ for $N$ Gaussians [S1, unofficial].

2.  **Sampling:**
    a.  Sample a specific instance of semantic Gaussians from the variational distributions using the reparameterization trick [S1, unofficial].
    b.  For each Gaussian, sample the feature spherical harmonic coefficients from $\mathcal{N}(\mathbf{h}_\mu, \mathbf{h}_\sigma)$ [S1, unofficial].

3.  **Rendering:**
    a.  Render the sampled instance of semantic Gaussians to arbitrary novel views using efficient Gaussian splatting [S1, unofficial].
    b.  Generate auxiliary RGB renderings and feature maps [S1, unofficial].

4.  **Decoding:**
    a.  Decode the splatted features into pixel space using a lightweight generative decoder network (VAE-GAN decoder) [S1, unofficial].
    b.  The decoder is a fully convolutional architecture consisting of four upsample blocks, each containing two residual blocks [S1, unofficial].
    c.  Add 1x1 convolutions as skip connections to feed downscaled versions of the intermediate auxiliary RGB renderings and feature maps into each upsample block [S1, unofficial].
    d.  Initialize the weights of these additional skip connection layers to zero to avoid noisy gradients [S1, unofficial].

5.  **Discrimination (Training only):**
    a.  Use a discriminator finetuned from LDM, consisting of a very small CNN with three strided convolutions as hidden layers [S1, unofficial].
    b.  The discriminator has no global receptive field and only predicts the likelihood of patches [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianSet:
    """Holds parameters for N variational Gaussians."""
    def __init__(self, x, S, R, o, c, h_mu, h_sigma):
        self.x = x          # [N, 3]
        self.S = S          # [N, 3]
        self.R = R          # [N, 3, 3]
        self.o = o          # [N]
        self.c = c          # [N, K] RGB SH coefficients
        self.h_mu = h_mu    # [N, D] Feature SH mean
        self.h_sigma = h_sigma  # [N, D] Feature SH std

class latentSplat:
    def __init__(self, N, token_dim=128):
        self.N = N
        # Encoder components
        self.dino_vit = nn.Module()  # Pre-trained DINOv1 ViT-B/8 backbone
        self.epipolar_transformer = nn.Module()  # 2 blocks, 4-head attention, token_dim=128
        self.gaussian_head = nn.Module()  # Linear projections with specific activations
        # Decoder components
        self.decoder = nn.Module()  # 4 upsample blocks, 2 res blocks each
        self.skip_convs = nn.ModuleList([nn.Conv2d(256, 256, 1) for _ in range(4)])
        for conv in self.skip_convs:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
        # Discriminator
        self.discriminator = nn.Module()  # 3 strided convs, patch likelihood prediction

    def encode(self, ref_view_1, ref_view_2, pose_1, pose_2):
        # 1. DINO-ViT Backbone
        feat_1 = self.dino_vit(ref_view_1)
        feat_2 = self.dino_vit(ref_view_2)
        # 2. Upscale and Combine
        feat_1_up = self.repeat_tokens(feat_1)
        feat_2_up = self.repeat_tokens(feat_2)
        class_token_1 = self.project_class_token(feat_1)
        class_token_2 = self.project_class_token(feat_2)
        feat_1_combined = feat_1_up + class_token_1
        feat_2_combined = feat_2_up + class_token_2
        # 3. Downscale for Epipolar Transformer
        feat_1_down = F.interpolate(feat_1_combined, scale_factor=0.25)
        feat_2_down = F.interpolate(feat_2_combined, scale_factor=0.25)
        # 4. Epipolar Transformer
        epipolar_feat = self.epipolar_transformer(
            feat_1_down, feat_2_down, pose_1, pose_2, num_samples=32
        )
        # 5. Skip Connection at Original Resolution
        epipolar_feat_up = F.interpolate(epipolar_feat, scale_factor=4)
        combined_feat = epipolar_feat_up + feat_1_combined
        # 6. Gaussian Sampling Head
        gaussians = self.gaussian_head(combined_feat)
        return gaussians

    def sample_gaussians(self, gaussians):
        # Reparameterization trick for feature SH coefficients
        eps = torch.randn_like(gaussians.h_sigma)
        h_sampled = gaussians.h_mu + gaussians.h_sigma * eps
        return GaussianSet(
            x=gaussians.x, S=gaussians.S, R=gaussians.R, o=gaussians.o,
            c=gaussians.c, h_mu=h_sampled, h_sigma=gaussians.h_sigma
        )

    def render(self, gaussians, target_pose, width, height):
        # Efficient Gaussian Splatting rasterization
        rgb_render, feat_render = self.gaussian_splatting(
            gaussians, target_pose, width, height
        )
        return rgb_render, feat_render

    def decode(self, rgb_render, feat_render):
        # Lightweight Generative Decoder with skip connections
        decoded_image = self.decoder(feat_render, rgb_render, self.skip_convs)
        return decoded_image

    def forward(self, ref_view_1, ref_view_2, pose_1, pose_2, target_view, target_pose, width, height, current_iter):
        # Encoding
        gaussians = self.encode(ref_view_1, ref_view_2, pose_1, pose_2)
        # Sampling
        sampled_gaussians = self.sample_gaussians(gaussians)
        # Rendering
        rgb_render, feat_render = self.render(sampled_gaussians, target_pose, width, height)
        # Decoding
        decoded_image = self.decode(rgb_render, feat_render)
        # Loss Calculation (Training)
        # Auxiliary losses (first 100k iters)
        aux_loss = self.compute_aux_loss(rgb_render, feat_render, target_view)
        # Reconstruction losses
        rec_loss = 1.0 * self.l1(decoded_image, target_view) + 1.0 * self.lpips(decoded_image, target_view)
        # Generative loss (delayed until 125k iters)
        gen_loss = self.compute_generative_loss(decoded_image, self.discriminator) if current_iter > 125000 else 0.0
        total_loss = aux_loss + rec_loss + gen_loss
        return decoded_image, total_loss

    # Standard helper operations
    def repeat_tokens(self, feat):
        return F.interpolate(feat, scale_factor=2)  # Upscale patch tokens to original resolution
    def project_class_token(self, feat):
        return F.adaptive_avg_pool2d(feat, 1).view(feat.size(0), -1)  # Global class token projection
    def gaussian_splatting(self, gaussians, pose, w, h):
        return F.interpolate(torch.rand(gaussians.x.size(0), 3, w, h), scale_factor=1)  # Standard splatting rasterization
    def compute_aux_loss(self, rgb, feat, target):
        return 10.0 * F.mse_loss(rgb, target) + 10.0 * self.lpips(rgb, target)
    def l1(self, pred, target):
        return F.l1_loss(pred, target)
    def lpips(self, pred, target):
        return F.mse_loss(pred, target)  # Placeholder for standard LPIPS metric
    def compute_generative_loss(self, pred, disc):
        return F.mse_loss(pred, disc(pred))  # Patch-based discriminator loss
```

### Subtopics

#### Variational 3D Gaussians
A representation that encodes the scene as a set of semantic 3D Gaussians where uncertainty is modeled by storing parameters $\mu$ and $\sigma$ of a normal distribution of spherical harmonic coefficients instead of explicit feature vectors [S1, unofficial]. It allows sampling of specific instances for rendering [S1, unofficial].

#### Epipolar Transformer
A module that processes epipolar lines from two reference views to establish correspondence and encode 3D structure [S1, unofficial]. It uses multi-head attention on sampled points along the epipolar lines [S1, unofficial].

#### VAE-GAN Decoder
A lightweight generative decoder network adapted from Latent Diffusion Models (LDM) that decodes splatted features into pixel space [S1, unofficial]. It uses residual blocks and skip connections from auxiliary renderings [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** The method is fast and efficient in training and rendering, providing a more scalable solution than previous generative methods [S1, unofficial]. It scales easily to high resolutions due to the efficient Gaussian representation instead of volume rendering [S1, unofficial].
*   **Measured Performance:** Outperforms recent methods in two-view reconstruction, achieving state-of-the-art quality both quantitatively and qualitatively, especially in challenging cases of wide-spread input views and view extrapolation [S1, unofficial].
*   **Scaling:** Scales to large scenes and high resolutions [S1, unofficial].
*   **Strengths:** Handles high-ambiguity regions and extrapolation better than regression-based methods; avoids blurry reconstructions in unobserved areas; fast inference compared to diffusion-based methods; purely trained on real video data without 3D supervision (depth or pose labels for target view) [S1, unofficial].
*   **Limitations:** Requires two reference views and their camera poses; performance may depend on the quality of the DINO features and epipolar correspondence; uncertainty modeling adds complexity to the Gaussian parameter prediction [S1, unofficial].
*   **When to use:** When generalizable 3D reconstruction from few views is needed, especially for extrapolation or high-ambiguity scenes, and when fast rendering is required [S1, unofficial].
*   **When not to use:** When single-view reconstruction is required; when 3D ground truth (depth/pose) for the target view is available and deterministic regression is preferred for simplicity; when extremely low-latency inference is critical and the overhead of sampling/decoding is prohibitive (though it is faster than diffusion) [S1, unofficial].

## Background
latentSplat was introduced by C. Wewer et al. in 2024 [S1, unofficial]. It builds on the success of 3D Gaussian Splatting [31] and generalizable novel view synthesis methods like pixelSplat [10] and GeNVS [9] [S1, unofficial]. The method combines the strengths of regression-based and generative approaches while being trained purely on readily available real video data [S1, unofficial]. It addresses the limitations of existing methods that either do not scale to large scenes and resolutions or are limited to interpolation of close input views [S1, unofficial]. The architecture adapts components from DINOv1 [5], Epipolar Transformer [20], and LDM [50] [S1, unofficial].

## Sources
[S1] latentSplat: Autoencoding Variational Gaussians for Fast Generalizable 3D Reconstruction, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
