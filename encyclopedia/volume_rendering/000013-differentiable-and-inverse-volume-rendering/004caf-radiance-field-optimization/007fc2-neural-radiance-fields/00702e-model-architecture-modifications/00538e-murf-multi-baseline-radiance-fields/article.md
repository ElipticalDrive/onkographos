# MuRF (Multi-Baseline Radiance Fields)

## Overview
MuRF is a feed-forward method for sparse view synthesis that addresses the failure of previous radiance field methods under large camera baselines by constructing a target view frustum volume aligned with the novel view rather than a reference input view [S1]. It differs from sibling methods like MVSNeRF and GeoNeRF, which use reference-view volumes, and from ray-based methods like SRF and IBRNet, by using a 3D context-aware convolutional decoder to regress density and color from a discretized volume [S1].

## How it works
**Inputs:** A set of $K$ input images $\{I_k\}_{k=1}^K$ and a target camera pose for the novel view [S1].
**Outputs:** A rendered target image of resolution $H \times W$ [S1].

**Data Structures:**
1.  **Multi-scale Features:** Extracted from input images using a weight-sharing 2D CNN and a joint multi-view Transformer [S1]. The CNN produces features at $1/2$, $1/4$, and $1/8$ of the original resolution [S1]. The Transformer operates on the $1/8$ resolution features [S1].
2.  **Target View Frustum Volume ($z$):** A 4D tensor with dimensions $8 \times 8 \times D \times C$ [S1].
    *   $8 \times 8$: Spatial subsampling factor applied to the target image resolution $H \times W$ [S1].
    *   $D$: Number of equidistant points sampled along each ray within the frustum [S1].
    *   $C$: Channel dimension containing concatenated sampled colors, features, and cosine similarities [S1].

**Steps:**

1.  **Feature Extraction:**
    For each input image $I_k$, extract features using a weight-sharing 2D CNN followed by a joint multi-view Transformer [S1].
    *   The CNN consists of 6 residual blocks [S1].
    *   A stride-2 convolutional layer is applied every 2 residual blocks, yielding feature maps at $1/2$, $1/4$, and $1/8$ resolutions [S1].
    *   The $1/8$ resolution features from all $K$ views are processed by a joint multi-view Transformer (based on GMFlow's 2-view architecture extended to $K$ views) to produce final multi-view features $\{F_k\}$ at $1/8$ resolution [S1].

2.  **Target View Frustum Volume Construction:**
    Construct a volume aligned with the target view's camera frustum [S1].
    *   Cast rays from the target camera through the target image plane [S1].
    *   Perform $8\times$ subsampling in the spatial dimension (resulting in an $8 \times 8$ grid) [S1].
    *   Uniformly sample $D$ equidistant points along each ray within the frustum [S1].
    *   For each 3D point in the volume, sample color and feature information from the input images and the extracted feature maps $\{F_k\}$ [S1].
    *   Compute cosine similarities between the sampled features from different views to provide multi-view consistency cues [S1].
    *   Concatenate the sampled colors, sampled features, and computed cosine similarities to form the volume elements $z \in \mathbb{R}^{8 \times 8 \times D \times C}$ [S1].

3.  **Radiance Field Regression:**
    Reconstruct the radiance field from the low-resolution volume $z$ using a $(2+1)$D CNN decoder [S1].
    *   The $(2+1)$D CNN factorizes a standard 3D $3\times3\times3$ convolution into:
        *   A 2D $3\times3\times1$ convolution on the spatial dimensions [S1].
        *   A 1D $1\times1\times3$ convolution on the depth dimension [S1].
    *   This produces a low-resolution output of density and color [S1].

4.  **Upsampling:**
    Apply a lightweight $8\times$ upsampler to the low-resolution radiance field output to obtain the full-resolution radiance field at $H \times W$ resolution [S1].

5.  **Rendering:**
    Render the target image using standard volumetric rendering [G] on the full-resolution radiance field [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MuRF:
    def __init__(self, K, D, H, W, C_feat):
        """
        Initialize MuRF components.
        :param K: Number of input views.
        :param D: Number of equidistant points sampled on each ray.
        :param H, W: Target image resolution.
        :param C_feat: Channel dimension of CNN features at 1/8 resolution.
        """
        self.K = K
        self.D = D
        self.spatial_H, self.spatial_W = H // 8, W // 8
        # C is the aggregated channel dimension: colors + features + cosine similarities
        self.C = 3 + K * C_feat + K * (K - 1) // 2
        
        # (2+1)D CNN Decoder: 2D spatial conv (3x3x1) + 1D depth conv (1x1x3)
        self.decoder_2d = nn.Conv3d(self.C, self.C, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.decoder_1d = nn.Conv3d(self.C, 4, kernel_size=(3, 1, 1), padding=(1, 0, 0)) # Outputs 1 density + 3 color
        self.upsampler = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        # Joint multi-view Transformer (extends 2-view cross-attention to K views)
        self.transformer = nn.MultiheadAttention(embed_dim=C_feat, num_heads=4, batch_first=True)

    def extract_features(self, images):
        """
        Extract multi-view features from input images.
        :param images: Tensor of shape (K, H, W, 3)
        :return: List of feature tensors at 1/8 resolution, shape (K, C_feat, H/8, W/8)
        """
        # Per-image 2D CNN: 6 residual blocks, stride-2 conv every 2 blocks
        cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU()
        )
        features_1_8 = [cnn(img.permute(2, 0, 1)).unsqueeze(0) for img in images] # (K, 128, H/8, W/8)
        # Joint multi-view Transformer on 1/8 features
        feats_tensor = torch.stack(features_1_8, dim=1) # (K, 1, 128, H/8, W/8)
        return self.transformer(feats_tensor)

    def construct_volume(self, target_cam, input_images, multi_view_features):
        """
        Construct the target view frustum volume.
        :param target_cam: Camera parameters for the target view
        :param input_images: Original input images (for color sampling)
        :param multi_view_features: Features from Step 1
        :return: Volume z of shape (8, 8, D, C)
        """
        volume = torch.zeros(self.spatial_H, self.spatial_W, self.D, self.C)
        for i in range(self.spatial_H):
            for j in range(self.spatial_W):
                # Cast ray from target camera through subsampled pixel (i*8, j*8)
                ray_o, ray_d = self.cast_ray(target_cam, i * 8, j * 8)
                # Sample D equidistant points along the ray
                points_3d = self.sample_equidistant(ray_o, ray_d, self.D)
                
                colors, feats, sims = [], [], []
                for k in range(self.K):
                    # Project 3D points to view k
                    uv_k = self.project_to_image(points_3d, input_images[k].cam)
                    # Sample color from input image I_k
                    c_k = self.bilinear_sample(input_images[k].color, uv_k)
                    # Sample feature from multi_view_features[k]
                    f_k = self.bilinear_sample(multi_view_features[k], uv_k)
                    colors.append(c_k)
                    feats.append(f_k)
                    # Compute cosine similarity with previous views for consistency
                    for m in range(k):
                        sims.append(self.cosine_similarity(f_k, feats[m]))
                
                # Concatenate sampled colors, features, and cosine similarities
                z_elem = torch.cat([torch.stack(colors), torch.stack(feats), torch.stack(sims)], dim=-1)
                volume[i, j] = z_elem
        return volume # Shape: (8, 8, D, C)

    def cast_ray(self, cam, u, v):
        """Standard pinhole camera ray casting."""
        dx = (u - cam.cx) / cam.fx
        dy = (v - cam.cy) / cam.fy
        return cam.origin, torch.tensor([dx, dy, 1.0])

    def sample_equidistant(self, origin, direction, D):
        """Returns D points along direction from origin."""
        t = torch.linspace(0, 1, D)
        return origin.unsqueeze(0) + t.unsqueeze(1) * direction.unsqueeze(0)

    def project_to_image(self, points_3d, cam):
        """Project 3D points to 2D image coordinates normalized to [-1, 1]."""
        pts = points_3d - cam.origin
        z = pts[:, 2]
        x = pts[:, 0] / z * cam.fx + cam.cx
        y = pts[:, 1] / z * cam.fy + cam.cy
        u_norm = 2 * (x / cam.W) - 1
        v_norm = 2 * (y / cam.H) - 1
        return torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0)

    def bilinear_sample(self, tensor_2d, uv):
        """Sample values from 2D tensor at uv coordinates."""
        return F.grid_sample(tensor_2d.unsqueeze(0), uv, align_corners=False).squeeze(0)

    def cosine_similarity(self, a, b):
        """Compute cosine similarity between vectors."""
        return F.cosine_similarity(a, b, dim=-1)

    def decode_radiance_field(self, volume_z):
        """
        Reconstruct radiance field from volume using (2+1)D CNN.
        :param volume_z: Tensor of shape (8, 8, D, C)
        :return: Low-res density and color tensors
        """
        # Permute to (N, C, D, H, W) for Conv3d
        x = volume_z.permute(3, 2, 0, 1).unsqueeze(0) # (1, C, D, 8, 8)
        # 2D spatial convolution (3x3x1)
        x = self.decoder_2d(x)
        # 1D depth convolution (1x1x3)
        x = self.decoder_1d(x)
        return x.squeeze(0).permute(1, 2, 3, 0) # (D, 8, 8, 4)

    def render(self, target_cam, input_images):
        """Full forward pass."""
        features = self.extract_features(input_images)
        volume_z = self.construct_volume(target_cam, input_images, features)
        low_res_radiance = self.decode_radiance_field(volume_z)
        full_res_radiance = self.upsampler(low_res_radiance.permute(3, 0, 1, 2)).permute(0, 2, 3, 1)
        # Standard volumetric rendering [G]
        return self.volume_render(full_res_radiance, target_cam)

    def volume_render(self, radiance_field, cam):
        """Integrates density and color along rays using standard volume rendering equation [G]."""
        # radiance_field: (D, H, W, 4) -> density, color
        T = torch.ones(radiance_field.shape[0], radiance_field.shape[2], radiance_field.shape[3])
        out_color = torch.zeros(radiance_field.shape[2], radiance_field.shape[3], 3)
        for d in range(radiance_field.shape[0]):
            sigma = radiance_field[d, :, :, 0]
            c = radiance_field[d, :, :, 1:]
            alpha = 1 - torch.exp(-sigma)
            weight = T * alpha
            out_color += weight.unsqueeze(-1) * c
            T *= (1 - alpha)
        return out_color
```

**Parameters:**
*   **Spatial Subsampling Factor:** $8\times$ [S1].
*   **$D$:** Number of equidistant points sampled on each ray [S1].
*   **$H \times W$:** Resolution of the target image [S1].
*   **$K$:** Number of input views. The method supports $K \ge 2$ [S1].

**Edge Cases and Pitfalls:**
*   **Large Baselines:** Using a reference view volume (aligned with an input view) for large baselines causes failure because the overlap between the reference and target view is small, leading to missing information outside the epipolar lines of the reference view [S1]. MuRF constructs a target view frustum volume aligned with the target view to avoid this [S1].
*   **Information Loss:** The $8\times$ spatial subsampling risks losing information if only a single point is sampled per ray; the method mitigates this by sampling $D$ equidistant points and aggregating multi-view cosine similarity cues [S1].

## Operating characteristics
*   **Time and Memory Complexity:** The method uses a $(2+1)$D CNN decoder, which is computationally more efficient than a full 3D CNN [S1]. The $8\times$ spatial subsampling reduces the memory footprint and computational cost of the volume representation, allowing efficient handling of high-resolution images [S1].
*   **Measured Performance:** MuRF achieves state-of-the-art performance across multiple baseline settings on DTU, LLFF, RealEstate10K, and Mip-NeRF 360 datasets [S1]. It outperforms specialized small baseline methods (e.g., ENeRF) and large baseline methods (e.g., AttnRend) [S1].
*   **Strengths:** General applicability to both small and large baselines; zero-shot generalization ability; explicit 3D context modeling via CNN decoder [S1].
*   **Limitations:** Not given in the sources.

## Background
MuRF was introduced by Xu et al. and posted on arXiv in June 2024 [S1]. It addresses the limitations of previous feed-forward NeRF methods that were specialized for either small or large baselines, by introducing a target view frustum volume representation [S1].

## Sources
[S1] MuRF: Multi-Baseline Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.01894, fetched 2026-10-27
