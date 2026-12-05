# latentSplat

Also called: Autoencoding Variational Gaussians for Fast Generalizable 3D Reconstruction

## Overview
latentSplat is a method for generalizable 3D reconstruction from two reference views that predicts semantic 3D Gaussians in a latent space [S1, unofficial]. It models uncertainty explicitly by storing distributions (mean and variance) of spherical harmonic coefficients for each Gaussian, allowing sampling of specific instances for rendering [S1, unofficial]. Unlike regression-based methods such as [pixelSplat](16424-pixelsplat.md) which provide a single low-variance solution, latentSplat handles high-ambiguity regions and view extrapolation better, avoiding blurry reconstructions in unobserved areas [S1, unofficial]. Compared to generative diffusion-based methods like [GeNVS](16426-genvs.md), it is orders of magnitude faster and scales to high resolutions by using efficient Gaussian splatting for rendering instead of volume rendering or iterative diffusion sampling [S1, unofficial].

## How it works
**Inputs:** Two reference views (RGB images) and their corresponding camera poses [S1, unofficial].
**Outputs:** A synthesized RGB image for an arbitrary novel view [S1, unofficial].

**Data Structures:**
The scene is represented as a set of $N$ variational Gaussians $\mathcal{G} = \{(\mathbf{x}, \mathbf{S}, \mathbf{R}, o, \mathbf{c}, \mathbf{h}_\mu, \mathbf{h}_\sigma)_i\}_{1 \leq i \leq N}$ [S1, unofficial].
*   $\mathbf{x} \in \mathbb{R}^3$: 3D location.
*   $\mathbf{S} \in \mathbb{R}^3$: Scale (diagonal matrix elements).
*   $\mathbf{R} \in \mathbb{R}^3$: Rotation (normalized quaternion) [S1, unofficial].
*   $o \in [0, 1]$: Opacity.
*   $\mathbf{c} \in \mathbb{R}^{K_c}$: Spherical Harmonics (SH) coefficients for view-dependent color.
*   $\mathbf{h}_\mu \in \mathbb{R}^{K_h}$: Mean of the Gaussian distribution for semantic feature SH coefficients.
*   $\mathbf{h}_\sigma \in \mathbb{R}^{K_h}$: Standard deviation of the Gaussian distribution for semantic feature SH coefficients [S1, unofficial].
*   The covariance matrix is $\mathbf{C} = \mathbf{R} \mathbf{S} \mathbf{S}^\top \mathbf{R}^\top$ [S1, unofficial].
*   SH coefficients are computed up to degree 4 for RGB and degree 2 for semantic features (dimensionality 4) [S1, unofficial].

**Parameters:**
*   $N$: Total number of variational Gaussians representing the scene [S1, unofficial].
*   Token dimensionality in the epipolar transformer: 128 [S1, unofficial].
*   Input feature maps downscaled by a factor of 4 in each dimension for computational feasibility [S1, unofficial].
*   Epipolar transformer processes 32 samples of each pixel's epipolar line [S1, unofficial].

**Steps:**
1.  **Feature Encoding:** Encode the two input views using a DINOv1 ViT-B/8 backbone [S1, unofficial]. Upscale local patch tokens by repeating them to the original patch size [S1, unofficial]. Add a linearly projected global class token to obtain a feature map at the original image resolution [S1, unofficial]. Downscale the input feature maps by a factor of 4 in each dimension for computational feasibility [S1, unofficial].
2.  **Epipolar Aggregation:** Process 32 samples of each pixel's epipolar line using an epipolar transformer [S1, unofficial]. The transformer consists of two blocks with four-head attention [S1, unofficial]. Token dimensionality is 128 [S1, unofficial]. Add a skip connection at the original resolution to prevent a bottleneck with low spatial dimensions in the epipolar transformer [S1, unofficial].
3.  **Gaussian Parameter Prediction:** Pass the aggregated features through a Gaussian sampling head [S1, unofficial]. The head employs simple linear projections with specific activation functions: normalized quaternions for rotation $\mathbf{R}$ [S1, unofficial], and scaled and shifted sigmoid for scale $\mathbf{S}$ and opacity $o$ [S1, unofficial]. Predict $\mathbf{h}_\mu$ and $\mathbf{h}_\sigma$ for the semantic feature distributions [S1, unofficial].
4.  **Sampling:** Sample a specific instance of semantic Gaussians from the variational distributions using the reparameterization trick [S1, unofficial]. For each Gaussian $i$, sample feature coefficients $\mathbf{h}_i \sim \mathcal{N}(\mathbf{h}_{\mu,i}, \mathbf{h}_{\sigma,i})$ [S1, unofficial].
5.  **Rendering:** Render the sampled instance of semantic Gaussians to the target novel view using efficient Gaussian splatting [S1, unofficial]. This produces an auxiliary RGB rendering and feature maps [S1, unofficial].
6.  **Decoding:** Decode the splatted features into pixel space using a lightweight generative decoder network (VAE-GAN decoder) [S1, unofficial]. The decoder is a fully convolutional architecture with four upsample blocks, each containing two residual blocks [S1, unofficial]. Add 1x1 convolutions as skip connections to feed downscaled versions of the intermediate auxiliary RGB renderings and feature maps into each upsample block [S1, unofficial]. Initialize the weights of these additional skip connection layers to zero to avoid noisy gradients [S1, unofficial].
7.  **Discrimination (Training Only):** A discriminator (small CNN with three strided convolutions) predicts the likelihood of patches [S1, unofficial]. It has no global receptive field [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class latentSplat:
    def __init__(self, N, token_dim=128):
        self.N = N
        # Encoder components
        self.vit_backbone = nn.Module()  # DINOv1 ViT-B/8 [S1, unofficial]
        self.epipolar_transformer = EpipolarTransformer(
            num_blocks=2, num_heads=4, token_dim=token_dim
        )
        self.gaussian_head = GaussianSamplingHead()
        
        # Decoder components
        self.decoder = VAE_GAN_Decoder()
        self.skip_connections = nn.ModuleList([
            nn.Conv2d(token_dim, token_dim, 1) for _ in range(4)
        ])
        # Initialize skip connection weights to zero to avoid noisy gradients [S1, unofficial]
        for m in self.skip_connections:
            nn.init.zeros_(m.weight)
            
        # Discriminator (for training)
        self.discriminator = Discriminator()

    def encode(self, ref_views, poses):
        # 1. Feature Encoding
        vit_features = self.vit_backbone(ref_views)
        # Upscale local patch tokens by repeating for original patch size
        # Add linearly projected global class token
        feat_map = self._upscale_and_add_class_token(vit_features)
        # Downscale by factor of 4 for computational feasibility
        feat_map_down = F.interpolate(feat_map, scale_factor=0.25, mode='bilinear')
        
        # 2. Epipolar Aggregation
        epipolar_features = self.epipolar_transformer(
            feat_map_down, poses, num_samples=32
        )
        # Skip connection at original resolution
        epipolar_features = self._merge_skip_connection(epipolar_features, feat_map)
        
        # 3. Gaussian Parameter Prediction
        gaussians = self.gaussian_head(epipolar_features)
        return gaussians

    def sample_gaussians(self, gaussians):
        h_mu = gaussians['h_mu']
        h_sigma = gaussians['h_sigma']
        # Reparameterization trick
        eps = torch.randn_like(h_mu)
        h_sampled = h_mu + h_sigma * eps
        sampled_gaussians = {
            'x': gaussians['x'], 'S': gaussians['S'], 'R': gaussians['R'],
            'o': gaussians['o'], 'c': gaussians['c'], 'h': h_sampled
        }
        return sampled_gaussians

    def render(self, gaussians, target_pose):
        # Standard differentiable rasterization of 3D Gaussians [G]
        rgb_render, feat_render = self._differentiable_splatting(gaussians, target_pose)
        return rgb_render, feat_render

    def decode(self, rgb_render, feat_render):
        skip_inputs = []
        for i in range(4):
            skip_inputs.append(self.skip_connections[i](rgb_render))
        output = self.decoder(feat_render, skip_inputs)
        return output

    def forward(self, ref_views, poses, target_pose):
        gaussians = self.encode(ref_views, poses)
        sampled_gaussians = self.sample_gaussians(gaussians)
        rgb_render, feat_render = self.render(sampled_gaussians, target_pose)
        output = self.decode(rgb_render, feat_render)
        return output, rgb_render, feat_render

    def _upscale_and_add_class_token(self, vit_features):
        # Repeat patch tokens to original size and add projected class token [S1, unofficial]
        return vit_features

    def _merge_skip_connection(self, epipolar_features, original_feat):
        # Concatenate or add original resolution features to prevent bottleneck [S1, unofficial]
        return epipolar_features

    def _differentiable_splatting(self, gaussians, camera_pose):
        """Standard 2D projection and alpha compositing for Gaussian splatting [G]."""
        # Project 3D centers to 2D screen space
        # Compute 2D covariance from 3D covariance and view matrix
        # Sort by depth, project to screen, and alpha blend
        return torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 256, 256)

class EpipolarTransformer(nn.Module):
    def __init__(self, num_blocks, num_heads, token_dim):
        super().__init__()
        self.blocks = nn.ModuleList([
            EpipolarAttentionBlock(num_heads, token_dim) for _ in range(num_blocks)
        ])
        self.token_dim = token_dim

    def forward(self, feat_map, poses, num_samples):
        # Process 32 samples of each pixel's epipolar line [S1, unofficial]
        for block in self.blocks:
            feat_map = block(feat_map, poses, num_samples)
        return feat_map

class EpipolarAttentionBlock(nn.Module):
    def __init__(self, num_heads, token_dim):
        super().__init__()
        self.num_heads = num_heads
        self.token_dim = token_dim

    def forward(self, feat_map, poses, num_samples):
        # Standard multi-head attention over epipolar line samples [G]
        return feat_map

class GaussianSamplingHead(nn.Module):
    def __init__(self):
        super().__init__()
        # Linear projections with specific activations [S1, unofficial]
        pass

class VAE_GAN_Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Fully convolutional architecture with 4 upsample blocks, each with 2 residual blocks [S1, unofficial]
        pass

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # Small CNN with 3 strided convolutions [S1, unofficial]
        pass
```

## Operating characteristics
*   **Time Complexity:** Fast rendering due to Gaussian splatting, orders of magnitude faster than diffusion-based methods [S1, unofficial].
*   **Memory Complexity:** Scales to high resolutions due to the efficient Gaussian representation [S1, unofficial].
*   **Performance:** Achieves state-of-the-art quality in two-view reconstruction, especially in challenging cases of wide-spread input views and view extrapolation [S1, unofficial].
*   **Strengths:** Handles high-ambiguity regions, generalizes to interpolated and extrapolated views, purely trained on real video data without 3D supervision (depth/pose labels for target view) [S1, unofficial].
*   **Limitations:** Requires two reference views and their camera poses [S1, unofficial].
*   **When to use:** When fast, generalizable 3D reconstruction from few views is needed, especially for extrapolation or ambiguous scenes [S1, unofficial].
*   **When not to use:** When single-view reconstruction is required or when per-scene optimization is acceptable and higher fidelity is needed [S1, unofficial].

## Background
latentSplat was introduced by C. Wewer et al. in 2024 [S1, unofficial]. It builds on the success of 3D Gaussian Splatting [31] and addresses limitations of previous generalizable methods that either do not scale to large scenes or are limited to interpolation of close input views [S1, unofficial]. It combines regression-based and generative approaches, using variational Gaussians to model uncertainty [S1, unofficial].

## Sources
[S1] latentSplat, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
