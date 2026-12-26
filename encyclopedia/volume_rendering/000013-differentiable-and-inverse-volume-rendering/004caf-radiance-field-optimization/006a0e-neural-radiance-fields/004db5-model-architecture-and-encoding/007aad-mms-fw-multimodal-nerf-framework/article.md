# MMS-FW Multimodal NeRF Framework

Also called: MMS-FW, MultimodalStudio Framework

## Overview
MMS-FW is a modular framework for training Neural Radiance Fields (NeRF) with multimodal data, supporting radiance modalities with variable channels (e.g., RGB, Multispectral, NIR) and polarization data [S1]. It enables joint training and novel view synthesis across modalities by decoupling density from radiance estimation and using shared implicit representations [S1]. Unlike standard NeRF methods that assume a single modality, MMS-FW handles heterogeneous sensors with independent calibrations and supports raw, mosaicked, and lens-distorted frames directly, allowing the network to learn demosaicking and distortion compensation [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $M$ sensors, each defined by independent intrinsics and extrinsics, and a modality type (radiance or polarization) [S1].
*   For radiance modalities: images with variable channel counts (e.g., RGB, MS, NIR) [S1].
*   For polarization modalities: raw polarization data [S1].
*   Optional: Mosaick patterns for raw sensor data [S1].
*   Optional: Camera distortion parameters [S1].

**Outputs:**
*   Rendered images for any supported modality from novel viewpoints [S1].
*   For polarization: Stokes vectors converted to polarized intensities [S1].

### Data Structures

**Sensor Definition:**
Each sensor $i$ is defined by:
*   Intrinsics matrix $K_i$ (including skew, radial, and tangential distortion parameters) [S1].
*   Extrinsics matrix $T_i$ (world-to-camera transformation) [S1].
*   Modality type $Type_i \in \{\text{Radiance}, \text{Polarization}\}$ [S1].
*   Channel count $C_i$ [S1].
*   Mosaick pattern $P_i$ (if applicable) [S1].

**Implicit Representation (Neuralangelo Hash-Grid):**
*   **Density Module:** Uses a multi-resolution hash-grid to estimate Signed Distance Field (SDF) [S1]. The hash-map associates 3D coordinates to learnable features [S1]. This grid is **shared** across all modalities [S1].
*   **Radiance Module:** Uses a shared multi-resolution hash-grid for radiance estimation [S1]. This grid is also **shared** across all modalities [S1]. Features are concatenated with 3D coordinates and viewing directions [S1].

**Network Architecture:**
1.  **Density Branch:**
    *   Input: 3D coordinate $\mathbf{x}$ [S1].
    *   Hash-grid lookup for features [S1].
    *   Shallow MLP (details not specified in sources, but implied to output SDF) [S1].
    *   Output: SDF value $S(\mathbf{x})$ [S1].
    *   Density $\sigma$ is derived from SDF [S1].
2.  **Radiance Branch:**
    *   Input: Concatenation of Hash-grid features, 3D coordinate $\mathbf{x}$, and viewing direction $\mathbf{d}$ [S1].
    *   Shallow MLP [S1].
    *   Output: Vector of size $\sum_{i=1}^{M} C_i$ containing all channels for all modalities [S1].

### Numbered Steps

1.  **Calibration:** Define intrinsics and extrinsics for each sensor. For polarization, define a fixed reference system [S1].
2.  **Background Model (Optional but recommended for convergence):** Train an independent vanilla NeRF model on all available views (train/test split ignored) to estimate background [S1].
3.  **Mask Creation:** Render the background model for all pixels. Mark a pixel as "background" if all radiance contributions come from the background model; otherwise, mark as "foreground" [S1]. These masks are used to exclude background contributions from evaluation metrics, while the background model itself is employed for training convergence [S1].
4.  **Ray Casting:**
    *   At each iteration, select a batch of rays [S1].
    *   Randomly select an equal number of pixels from each modality [S1].
    *   For each pixel, cast a ray through the camera. If the frame is distorted, use the distortion-aware ray casting procedure from NeRFStudio [S1].
    *   Sample points along the ray (default: 64 points per ray) [S1].
5.  **Density Estimation:**
    *   For each sample point $\mathbf{x}$, query the shared density hash-grid [S1].
    *   Compute SDF and derive volume density $\sigma$ [S1].
6.  **Radiance Estimation:**
    *   For each sample point $\mathbf{x}$ and viewing direction $\mathbf{d}$, query the shared radiance hash-grid [S1].
    *   Concatenate features, $\mathbf{x}$, and $\mathbf{d}$ [S1].
    *   Pass through the radiance MLP to get a vector of all modalities' channels [S1].
7.  **Polarization Handling (if applicable):**
    *   Estimate Stokes vectors in the fixed reference system [S1].
    *   Convert to polarized intensities based on the actual camera orientation [S1].
8.  **Rendering:**
    *   Perform volume rendering (standard NeRF integration) using $\sigma$ and radiance values [S1].
    *   If mosaicked data is used, map rendered pixels to their associated channels using the mosaick pattern [S1].
9.  **Loss Computation:**
    *   For each training ray of a specific modality, supervise **only** the channels associated with that modality [S1].
    *   Use Mean Squared Error (MSE) or similar loss on the supervised channels [S1].
10. **Optimization:**
    *   Update parameters using AdamW [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HashGrid:
    """Simulates a multi-resolution hash-grid lookup for features."""
    def __init__(self, num_features=256):
        self.features = nn.Parameter(torch.randn(100000, num_features))
    def query(self, points):
        # In practice, hashes 3D coordinates to grid indices
        indices = (points[:, 0] * 1000 + points[:, 1] * 100 + points[:, 2]).long() % 100000
        return self.features[indices]

class ShallowMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        return self.layers(x)

class MMSFW:
    def __init__(self, sensors, num_iterations=100000, rays_per_modality=2048, points_per_ray=64):
        self.sensors = sensors
        self.num_iterations = num_iterations
        self.rays_per_modality = rays_per_modality
        self.points_per_ray = points_per_ray

        # Shared implicit representations (Neuralangelo Hash-Grid)
        self.density_grid = HashGrid()
        self.radiance_grid = HashGrid() # Shared across all modalities

        # Density MLP outputs SDF
        self.density_mlp = ShallowMLP(in_dim=256 + 3, out_dim=1)
        # Radiance MLP outputs all channels for all modalities
        total_channels = sum(len(s.channels) for s in sensors)
        self.radiance_mlp = ShallowMLP(in_dim=256 + 3 + 3, out_dim=total_channels)

        self.optimizer = torch.optim.AdamW(
            list(self.density_grid.parameters()) +
            list(self.radiance_grid.parameters()) +
            list(self.density_mlp.parameters()) +
            list(self.radiance_mlp.parameters()),
            lr=1e-3
        )

        self.background_model = None
        self.background_masks = None

    def sdf_to_density(self, sdf, alpha=100.0):
        # Standard conversion from SDF to volume density [G]
        return alpha * torch.exp(-alpha * torch.abs(sdf))

    def compute_transparency_weights(self, sigma, dists):
        # sigma: (B, N), dists: (B, N)
        alpha = 1.0 - torch.exp(-sigma * dists)
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=1)[:, :-1], dim=1)
        return alpha * T

    def compute_composite_color(self, weights, radiance):
        # weights: (B, N), radiance: (B, N, C)
        return torch.sum(weights.unsqueeze(-1) * radiance, dim=1)

    def get_gt_channels(self, sensor, u, v):
        # Returns ground truth channels for the pixel based on modality/mosaick pattern
        return sensor.gt_data[u, v]

    def get_ray(self, sensor_idx, pixel_u, pixel_v):
        sensor = self.sensors[sensor_idx]
        d_cam = torch.tensor([(pixel_u - sensor.cx) / sensor.fx,
                              (pixel_v - sensor.cy) / sensor.fy, 1.0])
        d_world = sensor.R @ d_cam
        o_world = sensor.t
        return o_world, d_world / torch.norm(d_world)

    def sample_points(self, ray_origin, ray_direction, num_samples):
        t_vals = torch.linspace(0.0, 1.0, num_samples) + torch.rand(num_samples) / num_samples
        points = ray_origin.unsqueeze(0) + t_vals.unsqueeze(1) * ray_direction.unsqueeze(0)
        # Compute distances between consecutive samples, padding the last segment to 1.0
        dists = torch.diff(t_vals, dim=-1)
        dists = torch.cat([dists, torch.tensor([1.0 - t_vals[:, -1], device=t_vals.device])], dim=-1)
        return points, dists

    def forward(self, ray_origin, ray_direction, sensor_idx):
        points, dists = self.sample_points(ray_origin, ray_direction, self.points_per_ray)

        # Density Estimation
        density_features = self.density_grid.query(points)
        sdf = self.density_mlp(torch.cat([density_features, points], dim=-1)).squeeze(-1)
        sigma = self.sdf_to_density(sdf)

        # Radiance Estimation
        viewing_directions = ray_direction.unsqueeze(1).expand_as(points)
        radiance_input = torch.cat([self.radiance_grid.query(points), points, viewing_directions], dim=-1)
        all_channels = self.radiance_mlp(radiance_input)

        # Volume Rendering
        weights = self.compute_transparency_weights(sigma, dists)
        color = self.compute_composite_color(weights, all_channels)

        return color, sigma

    def train_step(self, batch):
        self.optimizer.zero_grad()
        total_loss = 0.0
        for sensor_idx, u, v in batch:
            sensor = self.sensors[sensor_idx]
            ray_origin, ray_direction = self.get_ray(sensor_idx, u, v)
            rendered_color, sigma = self.forward(ray_origin, ray_direction, sensor_idx)
            gt_channels = self.get_gt_channels(sensor, u, v)
            # Supervise only channels associated with this modality
            loss = F.mse_loss(rendered_color, gt_channels)
            total_loss += loss
        total_loss.backward()
        self.optimizer.step()
        return total_loss.item()
```

### Parameters
*   **Hardware:** Single Nvidia A6000 GPU [S1].
*   **Iterations:** 100,000 [S1].
*   **Rays per iteration:** 2,048 rays per modality [S1].
*   **Points per ray:** 64 [S1].
*   **Optimizer:** AdamW [S1].
*   **Learning Rate Schedule:** Rising trend until 10% of training, then reduced at 50%, 75%, and 90% of training [S1].
*   **Implicit Representation:** Multi-resolution hash-grid from Neuralangelo [S1].

### Edge Cases and Pitfalls
*   **Background Interference:** An additional vanilla NeRF model is used to estimate background for convergence, but it is excluded from evaluation metrics using precomputed masks [S1].
*   **Mask Creation:** Masks are created by training an independent model on all available views without train/test split. A pixel is marked background if all radiance contributions come from the background model [S1].
*   **Mosaicked Images:** SSIM and LPIPS metrics are excluded for mosaicked images because mosaick patterns interfere with luminance/structure/contrast evaluation and LPIPS is trained on demosaicked RGB data [S1].
*   **Polarization:** Polarized data must be handled separately due to dependency on camera orientation. Stokes vectors are estimated in a fixed reference system and converted to polarized intensities based on camera orientation [S1].
*   **Distortion:** Camera distortion is handled by casting rays from distorted frames using the NeRFStudio procedure, avoiding undistortion to keep mosaick patterns unaltered [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Trained on a single Nvidia A6000 GPU for 100k iterations [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:**
    *   Supports multiple modalities (RGB, MS, NIR, Polarization) with variable channels [S1].
    *   Handles raw, mosaicked, and distorted data directly [S1].
    *   Shared implicit representations promote information transfer between modalities [S1].
    *   Modular architecture allows easy switching of implicit representations [S1].
*   **Limitations:**
    *   SSIM and LPIPS metrics are not applicable for mosaicked images [S1].
    *   Requires precomputed masks for background exclusion in evaluation [S1].
*   **When to use:** When training NeRF with heterogeneous sensor data (e.g., RGB + NIR + Polarization) and raw/distorted inputs are available [S1].
*   **When not to use:** When only single-modality, clean, undistorted data is available and standard NeRF is sufficient [S1].

## Background
MMS-FW was introduced in the MultimodalStudio paper [S1]. It is designed to enable NeRF training with multimodal data, taking inspiration from NeRFStudio and SDFStudio [S1]. The framework addresses the challenge of handling multiple imaging modalities with different characteristics (e.g., polarization, multispectral) and raw data formats (mosaicked, distorted) [S1].

## Sources
[S1] MultimodalStudio: A Heterogeneous Sensor Dataset and Framework for Neural Rendering across Multiple Imaging Modalities, https://doi.org/10.1109/cvpr52734.2025.01024, fetched 2026-10-26
