# SteerNeRF

Also called: SmooTh viEwpoint trajEctoRy

## Overview
SteerNeRF accelerates Neural Radiance Field (NeRF) rendering by exploiting the continuity of smooth viewpoint trajectories to reduce the computational cost of volume rendering [S1, S2]. It renders a low-resolution feature map and depth map via volume rendering, then uses a lightweight 2D neural renderer to reconstruct the high-resolution image by combining the current low-resolution features with reprojected features from preceding frames stored in a rendering buffer [S1, S2]. Unlike methods that rely on precise motion vectors from game engines or those unsuitable for real-time use, SteerNeRF uses noisy depth maps for warping and is optimized for interactive frame rates [S1].

## How it works

### Inputs and Outputs
*   **Inputs:**
    *   Camera pose $\xi_t$ and intrinsics ($K_l$ for low-res, $K_h$ for high-res) at current frame $t$.
    *   Rendering buffer containing low-resolution feature maps $\{F_{t-L}, \dots, F_{t-1}\}$ and depth maps $\{D_{t-L}, \dots, D_{t-1}\}$ from the previous $L$ frames.
    *   Pre-trained neural feature fields parameters $\theta_f$.
    *   2D neural renderer parameters $\theta_g$.
*   **Outputs:**
    *   High-resolution color image $I_t \in \mathbb{R}^{H \times W \times 3}$.

### Data Structures

**1. Neural Feature Fields ($f_\theta$)**
*   **Input:** 3D point $x \in \mathbb{R}^3$, viewing direction $d \in S^2$.
*   **Output:** Density $\sigma \in \mathbb{R}^+$, feature vector $f \in \mathbb{R}^K$.
*   **Implementation:** Based on Instant-NGP multi-resolution hash tables. Table length at each resolution is fixed to $2^{19}$ [S1].

**2. Rendering Buffer**
*   Stores a circular buffer of the last $L$ frames.
*   Each entry $i$ contains:
    *   Low-resolution feature map $F_{t-i} \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4} \times K}$.
    *   Low-resolution depth map $D_{t-i} \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4}}$.
*   Default resolution for buffer maps is $H/4 \times W/4$ [S1].

**3. 2D Neural Renderer ($g_\theta$)**
*   **Input:** Concatenated feature maps: reprojected high-resolution features $\{\hat{F}_{t-L \to t}, \dots, \hat{F}_{t-1 \to t}\}$ and upsampled current feature map $\hat{F}_t$.
*   **Output:** High-resolution image $I_t \in \mathbb{R}^{H \times W \times 3}$.
*   **Architecture:** Modified U-Net. Reduces convolution layers for high-resolution features and increases depth for low-resolution features compared to standard U-Net [S1]. Optimized using NVIDIA TensorRT (FP16/INT8) [S1].

### Numbered Steps

1.  **Buffer-Guided Sampling Range Reduction:**
    *   For each preceding frame $t_0 \in \{t-L, \dots, t-1\}$, unproject the low-resolution depth map $D_{t_0}$ to a 3D point cloud $p$:
        $$ p = \xi_{t_0}^{-1} K_l^{-1} d_{t_0} [u, v, 1]^T $$
        where $d_{t_0}$ is the depth value at pixel $(u,v)$ [S1].
    *   Project these 3D points to the current high-resolution view using current pose $\xi_t$ and high-res intrinsics $K_h$:
        $$ d_{t_0 \to t} [\hat{u}_{t_0 \to t}, \hat{v}_{t_0 \to t}, 1]^T = K_h \xi_t p $$
    *   Create the reprojected depth map $D_{t_0 \to t}$ by assigning the projected depth to the rounded integer coordinates:
        $$ D_{t_0 \to t}(\lfloor \hat{u}_{t_0 \to t} \rfloor, \lfloor \hat{v}_{t_0 \to t} \rfloor) = d_{t_0 \to t} $$
        Rounding has negligible impact on performance [S1].
    *   Limit the sampling range for volume rendering at frame $t$ to the depth interval $[D_{t_0 \to t} - \epsilon, D_{t_0 \to t} + \epsilon]$. This reduces the number of sample points along rays [S1].

2.  **Low-Resolution Volume Rendering:**
    *   Render a low-resolution feature map $F_t \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4} \times K}$ and depth map $D_t \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4}}$ at the current viewpoint $\xi_t$.
    *   For each ray $r$, compute the feature vector $f_r$ and depth $d_r$ via volume rendering integrals:
        $$ f_r = \sum_{i=1}^{N} T_{ri} \alpha_{ri} f_{ri} $$
        $$ d_r = \sum_{i=1}^{N} T_{ri} \alpha_{ri} t_{ri} $$
        where $T_{ri} = \prod_{j=1}^{i-1} (1 - \alpha_{rj})$, $\alpha_{ri} = 1 - \exp(-\sigma_{ri} \delta_{ri})$, $f_{ri}$ is the feature vector at sample $i$, and $t_{ri}$ is the depth [S1].
    *   Store $F_t$ and $D_t$ in the rendering buffer [S1].

3.  **Feature Reprojection to High Resolution:**
    *   For each preceding frame $t_0$, reproject the low-resolution feature map $F_{t_0}$ to high resolution $\hat{F}_{t_0 \to t} \in \mathbb{R}^{H \times W \times K}$ using the high-resolution coordinates $\hat{u}, \hat{v}$ obtained in Step 1:
        $$ \hat{F}_{t_0 \to t}(\lfloor \hat{u}_{t_0 \to t} \rfloor, \lfloor \hat{v}_{t_0 \to t} \rfloor) = F_{t_0}(u, v) $$
    *   This maintains sub-pixel precision relative to the low-res image [S1].

4.  **Upsampling and Concatenation:**
    *   Upsample the current low-resolution feature map $F_t$ to high resolution $\hat{F}_t \in \mathbb{R}^{H \times W \times K}$ (e.g., using bilinear interpolation) [S1].
    *   Concatenate the reprojected high-resolution features $\{\hat{F}_{t-L \to t}, \dots, \hat{F}_{t-1 \to t}\}$ and the upsampled current feature $\hat{F}_t$ along the channel dimension [S1].

5.  **2D Neural Rendering:**
    *   Pass the concatenated feature maps through the 2D neural renderer $g_\theta$ to generate the final output image:
        $$ I_t = g_\theta(\{\hat{F}_{t-L \to t}\}, \hat{F}_t) $$
    *   $I_t \in \mathbb{R}^{H \times W \times 3}$ [S1].

### Training Procedure

1.  **Pre-training:**
    *   Train neural feature fields $f_\theta$ on target resolution $H \times W$.
    *   Render high-resolution feature map $\tilde{F} \in \mathbb{R}^{H \times W \times K}$.
    *   Apply L2 reconstruction loss on the first 3 channels (RGB) supervised by high-resolution ground truth images.
    *   Leave other output channels unsupervised [S1].

2.  **End-to-End Joint Training:**
    *   Train the full model (neural feature fields and 2D neural renderer) jointly.
    *   Apply L2 loss $\mathcal{L}$ on the final output image $I_t$ against ground truth.
    *   Do **not** apply reconstruction loss to the rendered feature map during this phase [S1].
    *   Apply loss to image patches [S1].
    *   **Handling Sparse Training Views:** If training views are few, the renderer may overfit. Mitigate this by distillation: use a pre-trained NeRF to synthesize pseudo ground truth viewpoints by randomly sampling within the available viewing zone. Generate a short sequence of preceding camera poses for each training image to train the buffer-based renderer [S1].

### Parameters
*   $K$: Number of feature channels. Typical value: 3 (RGB) or more [S1].
*   $L$: Number of preceding frames in the buffer. Not given in the sources.
*   $\epsilon$: Depth interval margin for sampling range reduction. Not given in the sources.
*   Hash Table Length: Fixed to $2^{19}$ per resolution (Instant-NGP setting) [S1].

### Edge Cases and Pitfalls
*   **Overfitting:** When training views are small, the 2D neural renderer may overfit. Mitigated by distillation using pseudo ground truth from a pre-trained NeRF [S1].
*   **Rounding Error:** Simply rounding coordinates during reprojection has negligible impact on performance [S1].
*   **Noisy Depth:** Unlike game engines, NeRF does not provide high-precision motion vectors. SteerNeRF uses volume-rendered noisy depth maps for warping, which is less accurate but necessary for the NVS task [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SteerNeRF:
    def __init__(self, H, W, K, L, epsilon, hash_table_size=2**19):
        self.H = H
        self.W = W
        self.K = K
        self.L = L
        self.epsilon = epsilon
        self.f_theta = NeuralFeatureFields(hash_table_size) # Instant-NGP based
        self.g_theta = ModifiedUNet() # 2D Neural Renderer
        self.buffer_features = [] # List of tensors [H/4, W/4, K]
        self.buffer_depths = []   # List of tensors [H/4, W/4]
        
    def render_frame(self, pose_t, K_l, K_h, gt_image=None, training=False):
        """
        Renders a frame at current pose_t.
        Returns: I_t (H, W, 3)
        """
        # 1. Buffer-Guided Sampling Range Reduction
        # Reproject previous depth maps to current view to get depth bounds
        depth_bounds = []
        for i in range(len(self.buffer_depths)):
            D_prev = self.buffer_depths[i]
            # Unproject low-res depth to 3D points
            # D_prev is (H/4, W/4). Get valid pixels.
            # p = xi_prev^-1 * K_l^-1 * d * [u, v, 1]
            # Project to current view: d_proj = K_h * xi_t * p
            # This yields high-res coordinates (u_hat, v_hat) and depth d_proj
            # Create high-res depth map D_prev_to_t
            D_prev_to_t = self.reproject_depth(D_prev, pose_t, K_l, K_h)
            depth_bounds.append(D_prev_to_t)
            
        # 2. Low-Res Volume Rendering
        # Render F_t and D_t at H/4 x W/4
        # Use depth_bounds to limit sampling range [d - eps, d + eps]
        F_t, D_t = self.volume_render_low_res(
            pose_t, K_l, self.f_theta, 
            depth_bounds=depth_bounds, 
            epsilon=self.epsilon
        )
        
        # Update Buffer
        self.buffer_features.append(F_t)
        self.buffer_depths.append(D_t)
        if len(self.buffer_features) > self.L:
            self.buffer_features.pop(0)
            self.buffer_depths.pop(0)
            
        # 3. Feature Reprojection to High Res
        # Reproject previous features to high res
        reprojected_features = []
        for i in range(len(self.buffer_features)):
            F_prev = self.buffer_features[i]
            # Use same reprojection logic as depth but for features
            # F_hat_prev_to_t(u_hat, v_hat) = F_prev(u, v)
            F_hat_prev_to_t = self.reproject_features(F_prev, pose_t, K_l, K_h)
            reprojected_features.append(F_hat_prev_to_t)
            
        # 4. Upsample Current Feature
        F_hat_t = self.upsample(F_t, scale=4) # Bilinear upsample to H x W
        
        # 5. Concatenate and Render
        # Concatenate [F_hat_prev_to_t_1, ..., F_hat_prev_to_t_L, F_hat_t]
        input_features = torch.cat(reprojected_features + [F_hat_t], dim=-1)
        
        I_t = self.g_theta(input_features)
        
        if training and gt_image is not None:
            # Loss calculation
            loss = torch.mean((I_t - gt_image) ** 2)
            return I_t, loss
            
        return I_t

    def reproject_depth(self, D_prev, pose_t, K_l, K_h):
        """
        D_prev: (H/4, W/4)
        Returns: D_prev_to_t (H, W)
        """
        H_low, W_low = D_prev.shape
        H_high, W_high = self.H, self.W
        
        # Create grid for low-res
        u_low, v_low = torch.meshgrid(torch.arange(W_low), torch.arange(H_low))
        u_low = u_low.float()
        v_low = v_low.float()
        d_low = D_prev
        
        # Unproject to 3D
        # p = pose_prev^-1 * K_l^-1 * [u, v, 1] * d
        # Note: pose_prev is not explicitly passed here, assumed to be in buffer or handled externally
        # For the sake of the algorithm description, we assume we have access to previous poses
        # p = inv(pose_prev) @ inv(K_l) @ [u, v, 1] * d
        # Then project: d_proj = K_h @ pose_t @ p
        
        # Simplified: The source describes projecting 3D points.
        # We assume a helper function that handles the matrix math.
        # p_3d = unproject(D_prev, pose_prev, K_l)
        # u_hat, v_hat, d_proj = project(p_3d, pose_t, K_h)
        
        # Return high-res depth map
        return create_high_res_depth_map(u_hat, v_hat, d_proj, H_high, W_high)

    def reproject_features(self, F_prev, pose_t, K_l, K_h):
        """
        F_prev: (H/4, W/4, K)
        Returns: F_hat_prev_to_t (H, W, K)
        """
        # Similar to reproject_depth, but interpolating features
        # F_hat(u_hat, v_hat) = F_prev(u, v)
        return interpolate_features(F_prev, pose_t, K_l, K_h, self.H, self.W)

    def volume_render_low_res(self, pose, K, f_theta, depth_bounds, epsilon):
        """
        Renders low-res feature map and depth map.
        Uses depth_bounds to limit sampling range.
        """
        H_low, W_low = self.H // 4, self.W // 4
        # Initialize rays
        rays = generate_rays(pose, K, H_low, W_low)
        
        # Determine sample points
        # For each ray, find depth bounds from depth_bounds
        # Sample points within [d_min - eps, d_min + eps]
        sample_points, sample_dirs = sample_rays(rays, depth_bounds, epsilon)
        
        # Query NeRF
        sigmas, features = f_theta(sample_points, sample_dirs)
        
        # Volume Render
        F_t, D_t = volume_render_integral(sigmas, features, sample_points, sample_dirs)
        
        return F_t, D_t

    def upsample(self, F, scale):
        return torch.nn.functional.interpolate(F, scale_factor=scale, mode='bilinear')

class NeuralFeatureFields(nn.Module):
    def __init__(self, hash_size):
        super().__init__()
        # Instant-NGP implementation
        pass
    def forward(self, x, d):
        # x: (N, 3), d: (N, 3)
        # Returns sigma: (N,), f: (N, K)
        pass

class ModifiedUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Modified U-Net architecture
        pass
    def forward(self, x):
        # x: (B, C_in, H, W)
        # Returns I: (B, 3, H, W)
        pass
```

## Operating characteristics

*   **Time Complexity:** Rendering speed is nearly 100 FPS at $800 \times 800$ resolution and 30 FPS at $1920 \times 1080$ resolution [S1]. The method is faster than other low-memory NeRF acceleration methods [S1].
*   **Memory Complexity:** Memory usage is less than 20% of KiloNeRF and comparable to Instant-NGP (29.4 MB on Tanks & Temples vs 25.2 MB for Instant-NGP) [S1].
*   **Performance Metrics (Tanks & Temples):** 75.19 FPS, 28.65 PSNR, 0.924 SSIM, 0.121 LPIPS, 29.4 MB memory (FP16) [S1].
*   **Performance Metrics (NeRF-Synthetic):** 30.90 FPS, 31.60 PSNR, 0.954 SSIM, 0.058 LPIPS (FP16) [S1].
*   **Strengths:** High rendering speed with low memory footprint; maintains high fidelity and temporal consistency; suitable for real-time interactive viewpoint control [S1, S2].
*   **Limitations:** Relies on smooth viewpoint trajectories; performance may degrade with large, discontinuous camera jumps (mitigated by buffer management but not explicitly quantified); requires joint training which may be complex to set up [S1].
*   **When to use:** Real-time novel view synthesis with smooth camera motion; applications where memory is constrained but speed is critical [S1, S2].
*   **When not to use:** Scenes with large, abrupt viewpoint changes; scenarios requiring perfect geometry-based motion vectors (though SteerNeRF works without them) [S1].

## Background

SteerNeRF was introduced in 2022/2023 by authors associated with the paper "SteerNeRF: Accelerating NeRF Rendering via Smooth Viewpoint Trajectory" [S1]. It is inspired by super-sampling methods for real-time rendering [50] but adapted for the NeRF novel view synthesis (NVS) task where high-precision motion vectors are unavailable [S1]. It addresses the trade-off between rendering speed and memory consumption, bridging the gap between low-memory and cache-based methods [S1, S2]. The method is implemented using Instant-NGP for neural feature fields and NVIDIA TensorRT for the 2D neural renderer [S1].

## Sources

[S1] SteerNeRF: Accelerating NeRF Rendering via Smooth Viewpoint Trajectory, https://doi.org/10.1109/cvpr52729.2023.01983, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
