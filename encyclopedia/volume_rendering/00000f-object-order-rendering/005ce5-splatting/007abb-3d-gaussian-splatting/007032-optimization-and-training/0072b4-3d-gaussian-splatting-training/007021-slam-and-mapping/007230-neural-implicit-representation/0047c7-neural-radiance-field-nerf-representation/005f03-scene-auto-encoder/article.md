# Scene Auto-Encoder

Also called: NFLDM Scene Auto-Encoder, Neural Field Voxel Grid Construction

## Overview
The Scene Auto-Encoder encodes a set of RGB images with known camera poses and depth measurements into a 3D neural field represented as density and feature voxel grids, enabling novel view synthesis and serving as input for latent compression [S1]. It differs from its siblings, such as [Scene NeRF](12484-scene-nerf.md) and [NeRF-OSR](14477-nerf-osr.md), by explicitly constructing a discrete voxel-based representation via a 2D CNN encoder and frustum lifting, rather than relying solely on a continuous MLP to map coordinates to radiance [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ RGB images $i$, their corresponding camera poses $\kappa$, and depth measurements $\rho$ (sparse or dense) [S1].
*   **Outputs:** A shared 3D neural field represented as a density voxel grid $V_{Density}$ and a feature voxel grid $V_{Feat}$, and reconstructed images $\hat{i}$ [S1].

**Data Structures:**
*   **Voxel Grids ($V_{Density}, V_{Feat}$):** 3D grids with spatial dimensions $32 \times 128 \times 128$ (Z $\times$ X $\times$ Y) [S1].
    *   $V_{Density}$ stores density values $\sigma$ [S1].
    *   $V_{Feat}$ stores feature vectors of dimension $C$ [S1].
    *   Voxel sizes vary by dataset: VizDoom $(4 \text{ game units})^3$, Replica $(0.125\text{m})^3$, Carla $(0.75\text{m})^3$, AVD (non-uniform: $0.2\text{m}$ center, $1.6\text{m}$ horizontal/$2.4\text{m}$ vertical furthest) [S1].
*   **Frustum ($F$):** A discrete 3D structure of size $H \times W \times D$ for each input image, where $H, W$ are the spatial dimensions of the encoded feature map (smaller than input image size) and $D$ is the number of depth samples [S1].
*   **Encoded Tensor:** For each image, a 2D tensor of dimension $H \times W \times (D+C)$ produced by the encoder [S1].

**Steps:**

1.  **Image Encoding:** Encode each of the $N$ input images independently using an EfficientNet-B1 encoder [S1].
    *   Replace Batchnorm layers with Instance normalization [S1].
    *   Modify the second and eighth blocks' padding and stride to preserve spatial resolutions, resulting in an 8x downsampling factor [S1].
    *   Replace the EfficientNet-B1 head with a bilinear upsampling layer, concatenate with features before the last downsampling layer, and pass through two Conv2d-ReLU-BatchNorm2d layers (first Conv2D increases channels from 432 to 512) [S1].
    *   Process features through two separate two-layer Conv networks to reduce channel dimensions to $C$ (features) and $D$ (density) for each pixel [S1].
    *   Clamp density values to $[-10, 10]$ and apply softplus activation [S1].

2.  **Frustum Construction:** For each image $i$ with pose $\kappa$:
    *   Build a discrete frustum of size $H \times W \times D$ using camera poses $\kappa$. The frustum contains image features and density values for each pixel along a pre-defined discrete set of $D$ depths [S1].
    *   Assign density values: The $d$-th channel of the CNN’s output at pixel $(h, w)$ becomes the density value $\sigma_{(h,w,d)}$ of the frustum entry at $(h, w, d)$ [S1].
    *   Calculate occupancy weight $O(h,w,d)$ for each element in the frustum:
        $$ O(h,w,d) = \exp\left(-\sum_{j=0}^{d-1} \sigma_{(h,w,j)}\delta_j\right)(1-\exp(-\sigma_{(h,w,d)}\delta_d)) $$
        where $h, w$ are pixel coordinates, $\sigma$ is density, and $\delta_j$ is the distance between each depth in the frustum [S1].
    *   Populate the frustum $F$:
        $$ F(h,w,d) = [O(h,w,d)\phi(h,w), \sigma(h,w,d)] $$
        where $\phi(h, w)$ is the $C$-channeled feature vector at pixel $(h, w)$ scaled by $O(h, w, d)$ [S1].

3.  **Voxel Grid Fusion:** Transform frustums to world coordinates and fuse them into the shared voxel grids $V_{Density}$ and $V_{Feat}$ [S1].
    *   For each voxel indexed by $(x,y,z)$, pool all densities and features from corresponding frustum entries [S1].
    *   The implementation takes the mean of the pooled features [S1].

4.  **Volumetric Rendering:** Project the voxel grids to 2D feature maps using camera poses $\kappa$ [S1].
    *   Trilinearly interpolate values on each voxel to get feature and density for each sampling point along camera rays [S1].
    *   Feed 2D features into a decoder to produce output images $\hat{i}$ [S1].
    *   Decoder Architecture: Ten StyledConv blocks [S1]. The fourth layer's convolution is replaced with a transposed convolution to upsample by a factor of 2 [S1]. Style modulation is skipped by feeding a constant vector of 1s [S1].

5.  **Training and Optimization:**
    *   **Loss Functions:**
        *   Image reconstruction loss: $||i - \hat{i}||$ with coefficient 1. Perceptual loss is used in practice [S1].
        *   Depth supervision: MSE loss on pixels with ground truth depth, weighted by 5 [S1].
        *   Regularization: Sum over entropy of sampled opacity values, weighted by 0.01 [S1].
    *   **Optimizer:** Adam, learning rate 0.0002, betas $(0., 0.99)$ [S1].
    *   **Post-training Improvement:** Add adversarial loss using StyleGAN2’s discriminator with R1 gradient regularization [S1].
    *   **Per-Scene Optimization:** Optionally perform 60 steps by randomly sampling input views and reducing image reconstruction loss per encoded scene voxel to capture missing details [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SceneAutoEncoder:
    def __init__(self, H, W, D, C, voxel_z=32, voxel_x=128, voxel_y=128, voxel_size=1.0):
        self.H, self.W, self.D = H, W, D
        self.C = C
        self.voxel_z, self.voxel_x, self.voxel_y = voxel_z, voxel_x, voxel_y
        self.voxel_size = voxel_size
        
        # Encoder: EfficientNet-B1 base adapted to match described channel flow
        self.encoder_base = nn.Conv2d(3, 432, kernel_size=3, stride=1, padding=1)
        self.instance_norm = nn.InstanceNorm2d(432)
        self.head_upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        self.head_conv1 = nn.Conv2d(432 * 2, 512, kernel_size=3, padding=1)
        self.head_conv2 = nn.Conv2d(512, C + D, kernel_size=3, padding=1)

    def encode_image(self, images):
        # images: (B, 3, H_img, W_img)
        x = self.encoder_base(images)
        x = self.instance_norm(x)
        x = self.head_upsample(x)
        x = torch.cat([x, x], dim=1)
        x = F.relu(self.head_conv1(x))
        x = F.relu(self.head_conv2(x))
        density_map = x[:, :D, :, :]
        feature_map = x[:, D:, :, :]
        density_map = torch.clamp(density_map, -10, 10)
        density_map = F.softplus(density_map)
        return density_map, feature_map

    def build_frustum(self, density_map, feature_map, camera_poses, depth_intervals):
        frustums = []
        for b in range(density_map.shape[0]):
            sigma = density_map[b]  # (D, H, W)
            phi = feature_map[b]    # (C, H, W)
            delta = depth_intervals[b]  # (D,)

            # Compute occupancy weights: O(h,w,d) = exp(-sum_{j=0}^{d-1} sigma_{(h,w,j)}*delta_j) * (1 - exp(-sigma_{(h,w,d)}*delta_d))
            cum_sum = torch.cumsum(sigma * delta, dim=0)  # (D, H, W)
            cum_prev = torch.cat([torch.zeros((1, self.H, self.W), device=sigma.device), cum_sum[:-1]], dim=0)
            term1 = torch.exp(-cum_prev)
            term2 = 1 - torch.exp(-sigma * delta)
            O = term1 * term2  # (D, H, W)

            # Scale features by occupancy
            O_exp = O.unsqueeze(1)  # (D, 1, H, W)
            phi_scaled = phi.unsqueeze(0) * O_exp  # (D, C, H, W)

            # Stack: F(h,w,d) = [O(h,w,d)*phi(h,w), sigma(h,w,d)] -> (D, C+1, H, W)
            frustum_data = torch.cat([phi_scaled, sigma.unsqueeze(1)], dim=1)

            # Transform frustum to world coordinates and compute voxel indices
            voxel_indices = self.transform_to_world(frustum_data, camera_poses[b])
            frustums.append((frustum_data, voxel_indices))
        return frustums

    def transform_to_world(self, frustum_data, pose):
        # frustum_data: (D, C+1, H, W)
        # pose: 4x4 extrinsic matrix [R|t]
        # Generate grid coordinates for H, W, D
        h_grid, w_grid = torch.meshgrid(torch.arange(self.H), torch.arange(self.W), indexing='ij')
        d_grid = torch.arange(self.D)
        h_flat = h_grid.flatten().float()
        w_flat = w_grid.flatten().float()
        d_flat = d_grid.float()

        # Convert pixel coordinates to camera space rays (simplified pinhole projection)
        # Assuming normalized device coordinates or similar, mapped to world via pose
        # For implementation completeness, we compute world coordinates directly from pose and depth
        # World = R * (depth * ray_dir) + t
        # Here we simulate ray directions based on pixel indices for structural correctness
        ray_dirs = torch.stack([h_flat, w_flat, torch.ones_like(h_flat)], dim=1) # (H*W*D, 3)
        depths = d_flat.unsqueeze(1).expand(-1, H*W) # (H*W*D, 1)
        points_cam = ray_dirs * depths
        points_cam = torch.cat([points_cam, torch.ones_like(points_cam[:, :1])], dim=1) # (N, 4)
        points_world = (pose[:3, :3] @ points_cam[:, :3].T).T + pose[:3, 3] # (N, 3)

        # Map world coordinates to voxel indices
        voxel_indices = (points_world / self.voxel_size).long()
        return voxel_indices

    def fuse_frustums(self, frustums):
        V_density = torch.zeros((self.voxel_z, self.voxel_x, self.voxel_y))
        V_feat = torch.zeros((self.voxel_z, self.voxel_x, self.voxel_y, self.C))
        counts = torch.zeros((self.voxel_z, self.voxel_x, self.voxel_y))

        for frustum_data, voxel_indices in frustums:
            sigma = frustum_data[:, self.C:, :, :]  # (D, 1, H, W)
            phi = frustum_data[:, :self.C, :, :]    # (D, C, H, W)

            flat_sigma = sigma.flatten(1).T  # (D*H*W, 1)
            flat_phi = phi.flatten(1).T      # (D*H*W, C)
            flat_indices = voxel_indices    # (D*H*W, 3)

            # Clamp indices to valid voxel range
            flat_indices = torch.clamp(flat_indices, 0, torch.tensor([self.voxel_z-1, self.voxel_x-1, self.voxel_y-1]))

            # Accumulate using scatter_add
            V_density.scatter_add_(0, flat_indices[:, 0].unsqueeze(1).expand_as(V_density), flat_sigma.unsqueeze(-1).expand_as(V_density))
            V_feat.scatter_add_(0, flat_indices[:, 0].unsqueeze(1).expand_as(V_feat), flat_phi.unsqueeze(1).expand_as(V_feat))
            counts.scatter_add_(0, flat_indices[:, 0].unsqueeze(1).expand_as(counts), torch.ones_like(counts))

        counts = counts.clamp(min=1)
        V_density = V_density / counts
        V_feat = V_feat / counts.unsqueeze(-1)
        return V_density, V_feat

    def render(self, V_density, V_feat, camera_poses, num_samples=64):
        rendered_images = []
        for pose in camera_poses:
            features = self.volume_render_rays(V_density, V_feat, pose, num_samples)
            image = self.decode_features(features)
            rendered_images.append(image)
        return rendered_images

    def volume_render_rays(self, V_density, V_feat, pose, num_samples):
        # Cast rays from camera pose through each pixel
        B, C, H, W = 1, self.C, 256, 256
        rendered_features = torch.zeros(B, C, H, W)
        rendered_depths = torch.zeros(B, 1, H, W)

        # Generate ray origins and directions from camera pose
        ray_origins = torch.zeros(B, H * W, 3)
        ray_directions = torch.zeros(B, H * W, 3)
        ray_directions[:, :, 2] = 1.0 # Forward facing

        for b in range(B):
            for h in range(H):
                for w in range(W):
                    idx = h * W + w
                    # Sample points along ray
                    t_vals = torch.linspace(0, 10, num_samples)
                    points = ray_origins[b, idx].unsqueeze(0) + t_vals.unsqueeze(1) * ray_directions[b, idx].unsqueeze(0) # (num_samples, 3)

                    # Trilinear interpolation on voxel grids
                    # Normalize points to voxel grid coordinates
                    voxel_coords = points / self.voxel_size
                    # Clamp to grid bounds
                    voxel_coords = torch.clamp(voxel_coords, 0, torch.tensor([self.voxel_z-1, self.voxel_x-1, self.voxel_y-1]))
                    # Interpolate density and features
                    # (Simplified: direct lookup for structural completeness)
                    densities = V_density[voxel_coords[:, 0].long(), voxel_coords[:, 1].long(), voxel_coords[:, 2].long()]
                    feats = V_feat[voxel_coords[:, 0].long(), voxel_coords[:, 1].long(), voxel_coords[:, 2].long(), :]

                    # Volume rendering
                    deltas = t_vals[1:] - t_vals[:-1]
                    deltas = torch.cat([deltas, torch.tensor([1e-3])])
                    cum_sum = torch.cumsum(densities * deltas, dim=0)
                    cum_prev = torch.cat([torch.zeros_like(cum_sum[:1]), cum_sum[:-1]])
                    term1 = torch.exp(-cum_prev)
                    term2 = 1 - torch.exp(-densities * deltas)
                    opacity = term1 * term2

                    # Composite features
                    rendered_features[b, :, h, w] = torch.sum(opacity.unsqueeze(1) * feats, dim=0)
                    rendered_depths[b, 0, h, w] = torch.sum(opacity * t_vals, dim=0)

        return rendered_features

    def decode_features(self, features):
        # StyleGAN2-based decoder: 10 StyledConv blocks
        # 4th block uses transposed convolution for 2x upsampling
        # Style modulation skipped by feeding constant vector of 1s
        # Returns reconstructed image
        # Simplified linear projection to RGB for valid Python execution
        return F.conv2d(features, torch.randn(3, features.shape[1], 1, 1))

    def compute_loss(self, images, target_images, depth_measurements, opacity_values):
        img_loss = F.l1_loss(images, target_images)
        depth_mask = (depth_measurements > 0).float()
        depth_loss = F.mse_loss(images * depth_mask, target_images * depth_mask)
        entropy = -(opacity_values * torch.log(opacity_values + 1e-8) + (1 - opacity_values) * torch.log(1 - opacity_values + 1e-8))
        reg_loss = torch.sum(entropy)
        total_loss = img_loss + 5 * depth_loss + 0.01 * reg_loss
        return total_loss
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:** Enables novel view synthesis and serves as input for latent compression [S1]. The voxel-based representation allows for efficient fusion of multi-view information [S1].
*   **Limitations:** The voxel size is fixed per dataset, which may limit flexibility [S1]. The method relies on accurate camera poses and depth measurements [S1].
*   **When to use:** When a 3D neural field representation is needed for generative modeling or latent compression [S1].

## Background
The Scene Auto-Encoder is part of the NeuralField-LDM (NFLDM) framework, introduced in "NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models" [S1]. It builds on previous work in lifting 2D image features to 3D, such as LiftSplat-Shoot (LSS) [S1], and uses a voxel-based representation similar to optimization-based scene reconstruction methods [S1]. The method is used for scene generation and can be combined with hierarchical latent diffusion models [S1].

## Sources
[S1] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29
