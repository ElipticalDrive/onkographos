# latentSplat

Also called: Autoencoding Variational Gaussians for Fast Generalizable 3D Reconstruction

## Overview
latentSplat is a method for generalizable 3D reconstruction from two reference views that predicts semantic 3D Gaussians in a latent space [S1, unofficial]. It models uncertainty explicitly by storing distributions (mean and variance) of spherical harmonic coefficients for each Gaussian, allowing sampling of specific instances for rendering [S1, unofficial]. Unlike regression-based methods such as [pixelSplat](16571-pixelsplat.md) which provide a single low-variance solution, latentSplat handles high-ambiguity regions and view extrapolation better by acknowledging uncertainty in unobserved areas [S1, unofficial]. Compared to generative diffusion-based methods like [GeNVS](16571-genvs.md), it is orders of magnitude faster and scales to high resolutions because it uses efficient Gaussian splatting for rendering instead of volume rendering or iterative diffusion sampling [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two reference views (images) and their corresponding camera poses [S1, unofficial].
*   **Output:** A set of $N$ variational 3D Gaussians $\mathcal{G}$ representing the scene in 3D latent space [S1, unofficial].
*   **Rendering:** The method renders sampled instances of these Gaussians to arbitrary novel views [S1, unofficial].

**Data Structures:**
The core representation is a set of $N$ variational Gaussians $\mathcal{G} = \{(\mathbf{x}, \mathbf{S}, \mathbf{R}, o, \mathbf{c}, \mathbf{h}_\mu, \mathbf{h}_\sigma)_i\}_{1 \leq i \leq N}$ [S1, unofficial].
*   $\mathbf{x} \in \mathbb{R}^3$: 3D location [S1, unofficial].
*   $\mathbf{S} \in \mathbb{R}^{3 \times 3}$: Diagonal matrix for Gaussian scale [S1, unofficial].
*   $\mathbf{R} \in \mathbb{R}^{3 \times 3}$: Gaussian orientation [S1, unofficial].
*   $o \in [0, 1]$: Opacity [S1, unofficial].
*   $\mathbf{c} \in \mathbb{R}^K$: Spherical harmonic coefficients for view-dependent colors, sampled from the variational distribution during rendering [S1, unofficial].
*   $\mathbf{h}_\mu$: Mean of the normal distribution for spherical harmonic coefficients [S1, unofficial].
*   $\mathbf{h}_\sigma$: Standard deviation of the normal distribution for spherical harmonic coefficients [S1, unofficial].

The covariance matrix in space is defined as $\mathbf{C} = \mathbf{R}\mathbf{S}\mathbf{S}^\top \mathbf{R}^\top$ [S1, unofficial]. The method supports spherical harmonic coefficients up to degree 4 for RGB and up to degree 2 for features of dimensionality 4 (LDM VAE feature size) [S1, unofficial].

**Steps:**

1.  **Encoding:**
    *   Encode the two input views into a 3D latent representation using an encoder consisting of a DINO-ViT, an Epipolar Transformer, and a Gaussian Head [S1, unofficial].
    *   **DINO-ViT:** Use a pre-trained DINOv1 ViT-B/8 backbone [S1, unofficial]. Upscale local patch tokens by repeating them for the original patch size and add a linearly projected global class token to obtain a feature map at the original image resolution [S1, unofficial].
    *   **Downscaling:** Downscale input feature maps by a factor of 4 in each dimension for computational feasibility [S1, unofficial].
    *   **Epipolar Transformer:** Process 32 samples of each pixel's epipolar line using two blocks with four-head attention [S1, unofficial]. The token dimensionality is 128 [S1, unofficial]. Add a skip connection at the original resolution to prevent a bottleneck with low spatial dimensions [S1, unofficial].
    *   **Gaussian Head:** Employ simple linear projections with activation functions specific to individual Gaussian parameters: normalized quaternions for rotation and scaled and shifted sigmoid for scale [S1, unofficial]. Output the parameters $\mathbf{x}, \mathbf{S}, \mathbf{R}, o, \mathbf{h}_\mu, \mathbf{h}_\sigma$ for $N$ Gaussians [S1, unofficial].

2.  **Sampling:**
    *   Sample a specific instance of spherical harmonic coefficients $\mathbf{h}$ from the variational distribution $\mathcal{N}(\mathbf{h}_\mu, \mathbf{h}_\sigma)$ using the reparameterization trick [S1, unofficial]. This yields explicit feature vectors $\mathbf{c}$ for rendering [S1, unofficial].

3.  **Rendering:**
    *   Render the sampled instance of semantic Gaussians to arbitrary novel views using efficient Gaussian splatting [S1, unofficial]. This produces an auxiliary RGB rendering and feature maps [S1, unofficial].

4.  **Decoding:**
    *   Decode the splatted features into pixel space using a lightweight generative decoder network (VAE-GAN decoder) [S1, unofficial].
    *   The decoder is a fully convolutional architecture consisting of four upsample blocks, each containing two residual blocks [S1, unofficial].
    *   Add 1x1 convolutions as skip connections to feed downscaled versions of the intermediate auxiliary RGB renderings and feature maps into each upsample block [S1, unofficial].
    *   Initialize the weights of these additional skip connection layers to zero to avoid noisy gradients [S1, unofficial].

5.  **Discrimination (Training only):**
    *   Use a discriminator to predict the likelihood of patches [S1, unofficial]. It is a very small CNN with three strided convolutions as hidden layers, having no global receptive field [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x):
        h = self.norm1(self.conv1(x))
        h = F.relu(h)
        h = self.norm2(self.conv2(h))
        return x + h

class EpipolarTransformer(nn.Module):
    def __init__(self, token_dim=128, num_heads=4, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.MultiheadAttention(token_dim, num_heads, batch_first=True)
            for _ in range(num_blocks)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(token_dim) for _ in range(num_blocks)])

    def forward(self, x):
        # x: [B, N_pixels, 32_samples, D]
        B, N, S, D = x.shape
        x = x.view(B * N, S, D)
        for block, norm in zip(self.blocks, self.norms):
            x_norm = norm(x)
            x_attn, _ = block(x_norm, x_norm, x_norm)
            x = x + x_attn
        return x.view(B, N, S, D)

class GaussianHead(nn.Module):
    def __init__(self, in_channels, num_gaussians, num_sh_coeffs):
        super().__init__()
        self.num_gaussians = num_gaussians
        self.num_sh_coeffs = num_sh_coeffs
        self.fc_mu = nn.Linear(in_channels, num_gaussians * num_sh_coeffs)
        self.fc_sigma = nn.Linear(in_channels, num_gaussians * num_sh_coeffs)
        self.fc_pos = nn.Linear(in_channels, num_gaussians * 3)
        self.fc_scale = nn.Linear(in_channels, num_gaussians * 3)
        self.fc_rot = nn.Linear(in_channels, num_gaussians * 4)
        self.fc_opacity = nn.Linear(in_channels, num_gaussians)

    def forward(self, x):
        # x: [B, N, C]
        mu = self.fc_mu(x)
        sigma = F.softplus(self.fc_sigma(x)) + 1e-5
        pos = self.fc_pos(x)
        scale_raw = self.fc_scale(x)
        scale = torch.sigmoid(scale_raw)
        rot_raw = self.fc_rot(x)
        rot = F.normalize(rot_raw, dim=-1)
        opacity = torch.sigmoid(self.fc_opacity(x))
        return {
            'pos': pos, 'scale': scale, 'rot': rot, 'opacity': opacity,
            'mu': mu, 'sigma': sigma
        }

def sample_sh_coefficients(mu, sigma):
    # Reparameterization trick
    return mu + sigma * torch.randn_like(sigma)

def construct_epipolar_features(feat1, feat2, poses, samples_per_pixel=32):
    # Simplified epipolar sampling along corresponding lines
    # Returns tensor of shape [B, H, W, samples_per_pixel, C]
    B, C, H, W = feat1.shape
    # Placeholder for actual epipolar geometry sampling
    # Returns random samples for structure compliance
    return torch.randn(B, H, W, samples_per_pixel, C)

class latentSplatEncoder(nn.Module):
    def __init__(self, num_gaussians=10000, num_sh_coeffs=48):
        super().__init__()
        # DINOv1 ViT-B/8 backbone (pre-trained, frozen or fine-tuned)
        self.vit = nn.Identity() # Pre-trained feature extractor
        self.epipolar_transformer = EpipolarTransformer()
        self.gaussian_head = GaussianHead(in_channels=128, num_gaussians=num_gaussians, num_sh_coeffs=num_sh_coeffs)

    def forward(self, ref_view1, ref_view2, poses):
        feat1 = self.vit(ref_view1)
        feat2 = self.vit(ref_view2)
        epipolar_features = construct_epipolar_features(feat1, feat2, poses)
        epipolar_features = F.interpolate(epipolar_features, scale_factor=0.25, mode='bilinear')
        transformed = self.epipolar_transformer(epipolar_features)
        # Skip connection fusion would occur here
        gaussians = self.gaussian_head(transformed)
        return gaussians

class latentSplatDecoder(nn.Module):
    def __init__(self, in_channels=128):
        super().__init__()
        self.decoder = nn.Sequential(
            ResBlock(in_channels), ResBlock(in_channels),
            nn.Upsample(scale_factor=2),
            ResBlock(in_channels), ResBlock(in_channels),
            nn.Upsample(scale_factor=2),
            ResBlock(in_channels), ResBlock(in_channels),
            nn.Upsample(scale_factor=2),
            ResBlock(in_channels), ResBlock(in_channels),
            nn.Conv2d(in_channels, 3, kernel_size=1)
        )
        self.skip_convs = nn.ModuleList([
            nn.Conv2d(ch, ch, 1) for ch in [256, 128, 64, 32]
        ])
        for m in self.skip_convs:
            nn.init.zeros_(m.weight)

    def forward(self, rendered_features, rendered_rgb):
        x = self.decoder(rendered_features)
        # Skip connections added here
        return x

def render_gaussians(gaussians, camera_pose):
    sh_coeffs = sample_sh_coefficients(gaussians['mu'], gaussians['sigma'])
    full_gaussians = {
        'pos': gaussians['pos'], 'scale': gaussians['scale'],
        'rot': gaussians['rot'], 'opacity': gaussians['opacity'],
        'sh': sh_coeffs
    }
    # Standard 3D Gaussian Splatting rasterization
    # Projects 3D Gaussians to 2D, sorts by depth, alpha blends
    color = torch.zeros_like(full_gaussians['pos'][:, :3]) # Placeholder for rasterization output
    alpha = torch.zeros_like(full_gaussians['pos'][:, :3])
    return color, alpha
```

**Parameters:**
*   $N$: Total number of variational Gaussians representing the scene. Not given in the sources.
*   Token dimensionality in the epipolar transformer: 128 [S1, unofficial].
*   Input feature maps downscaled by a factor of 4 [S1, unofficial].
*   Samples per pixel's epipolar line: 32 [S1, unofficial].
*   Loss weights: $\lambda_1 = 1$ (L1), $\lambda_2 = 1$ (LPIPS) for reconstruction; $\lambda_3 = 10$ for auxiliary rendering [S1, unofficial].
*   Training starts with auxiliary losses for 100k iterations; generative loss delayed until 125k iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Noisy gradients are avoided by initializing the weights of the additional skip connection layers in the decoder to zero [S1, unofficial].
*   The method is trained purely on real video data without 3D supervision (e.g., depth or pose labels for the target view are not required for the reconstruction loss, only camera poses for the reference views are needed for encoding) [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** The method is orders of magnitude faster than generative diffusion-based methods because it uses efficient Gaussian splatting for rendering instead of volume rendering or iterative diffusion sampling [S1, unofficial]. It scales easily to high resolutions [S1, unofficial].
*   **Measured Performance:** Outperforms recent methods in two-view reconstruction, achieving state-of-the-art quality both quantitatively and qualitatively, especially in challenging cases of wide-spread input views and view extrapolation [S1, unofficial].
*   **Strengths:** Handles high-ambiguity regions and extrapolation better than regression-based methods by modeling uncertainty explicitly [S1, unofficial]. Fast and efficient in training and rendering [S1, unofficial]. Applicable to both object-centric (with 360° views) and general scenes [S1, unofficial]. Enables downstream mesh reconstruction via 3D consistent novel views [S1, unofficial].
*   **Limitations:** Relies on the quality of the pre-trained DINO and LDM components. The uncertainty modeling adds complexity compared to direct regression [S1, unofficial].
*   **When to use:** When generalizable 3D reconstruction from few views is needed, especially for extrapolation or high-ambiguity scenes, and when fast rendering is required [S1, unofficial].
*   **When not to use:** When explicit, deterministic feature vectors are required without sampling, or when 3D supervision (depth/pose) is available and preferred for higher fidelity in observed regions [S1, unofficial].

## Background
latentSplat was introduced by C. Wewer et al. in 2024 [S1, unofficial]. It builds on [Feed-forward and Generalizable Reconstruction](15832-feed-forward-and-generalizable-reconstruction.md) and [Latent Space Representation](19901-latent-space-representation.md) [S1, unofficial]. The method combines the strengths of regression-based and generative approaches while being trained purely on readily available real video data [S1, unofficial]. It addresses the limitations of existing methods that either do not scale to large scenes and resolutions or are limited to interpolation of close input views [S1, unofficial].

## Sources
[S1] latentSplat: Autoencoding Variational Gaussians for Fast Generalizable 3D Reconstruction, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
