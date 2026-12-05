# Splatt3R

Also called: Splatt3R: Zero-Shot Gaussian Splatting from Uncalibrated Image Pairs

## Overview
Splatt3R is a feed-forward model that predicts 3D Gaussian Splat parameters directly from a pair of uncalibrated, unposed RGB images, eliminating the need for camera intrinsics, extrinsics, or depth maps [S1, unofficial]. Unlike generalizable 3D-GS methods that are limited to interpolating views between input cameras, Splatt3R supports extrapolation to viewpoints outside the stereo baseline by employing a novel loss masking strategy based on frustum culling and covisibility testing [S1, unofficial]. It builds on the MASt3R foundation model, extending its point-cloud prediction with a parallel Gaussian head to output geometry and appearance attributes in a single forward pass [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two uncalibrated RGB images $I_1, I_2 \in \mathbb{R}^{H \times W \times 3}$ (typically $512 \times 512$) [S1, unofficial].
*   **Output:** A set of 3D Gaussian primitives $\mathcal{G}$, defined by mean position $\mu$, covariance $\Sigma$, opacity $\alpha$, and color $c$ (or spherical harmonics $S$) [S1, unofficial].

**Data Structures:**
The method predicts per-pixel Gaussian parameters [S1, unofficial]. For each pixel $j$ in the input images, the network outputs:
*   Base 3D point location $x_j \in \mathbb{R}^3$ (from MASt3R backbone) [S1, unofficial].
*   Position offset $\Delta x_j \in \mathbb{R}^3$ [S1, unofficial].
*   Rotation quaternion $q_j \in \mathbb{R}^4$ [S1, unofficial].
*   Scale vector $s_j \in \mathbb{R}^3$ [S1, unofficial].
*   Opacity $\alpha_j \in \mathbb{R}$ [S1, unofficial].
*   Color parameters: Constant view-independent color $c_j \in \mathbb{R}^3$ or spherical harmonics coefficients $S_j$ [S1, unofficial].
*   Confidence maps $C_1, C_2 \in \mathbb{R}^{H \times W}$ (from MASt3R backbone) [S1, unofficial].

**Algorithm Steps:**

1.  **Feature Encoding:** Encode $I_1$ and $I_2$ using a shared Vision Transformer (ViT) encoder and cross-attention transformers [S1, unofficial]. This backbone is based on MASt3R and is frozen during training [S1, unofficial].
2.  **Point Cloud Prediction:** Use the frozen MASt3R backbone to predict 3D point locations $\hat{X}_1, \hat{X}_2$ and confidence maps $C_1, C_2$ in the coordinate frame of the first image [S1, unofficial].
3.  **Gaussian Parameter Prediction:** Pass the encoded features through a parallel "Gaussian head" (using DPT architecture) to predict offsets $\Delta$, rotations $q$, scales $s$, opacities $\alpha$, and spherical harmonics $S$ for each pixel [S1, unofficial].
4.  **Parameterization:**
    *   Compute the final mean position: $\mu_j = x_j + \Delta x_j$ [S1, unofficial].
    *   Compute the covariance matrix $\Sigma_j$ from the rotation $q_j$ and scale $s_j$ to ensure positive semi-definiteness: $\Sigma_j = R(q_j) S(s_j) S(s_j)^T R(q_j)^T$, where $R(q)$ is the rotation matrix derived from quaternion $q$ and $S(s)$ is the diagonal scale matrix [S1, unofficial].
    *   Apply activation functions: normalization for quaternions, exponential for scales and offsets, and sigmoid for opacities [S1, unofficial].
5.  **Primitive Construction:** Construct the final set of Gaussian primitives as the union of primitives predicted from both input images $I_1$ and $I_2$ [S1, unofficial].
6.  **Rendering:** Render the Gaussian set into target views using differentiable rasterization [S1, unofficial].
7.  **Loss Masking (Training Only):** Calculate a loss mask $M$ to restrict supervision to feasibly reconstructed regions [S1, unofficial]:
    *   Unproject target image points into 3D [S1, unofficial].
    *   Reproject them onto context images [S1, unofficial].
    *   Check if the pixel is inside the frustum of at least one context view [S1, unofficial].
    *   Check if the rendered depth matches the ground truth depth within a tolerance [S1, unofficial].
    *   Only pixels satisfying these conditions are included in the mask $M$ [S1, unofficial].
8.  **Loss Calculation:** Compute the total loss $L$ using the mask $M$:
    $$L = \lambda_{MSE} L_{MSE}(M \odot \hat{I}, M \odot I) + \lambda_{LPIPS} L_{LPIPS}(M \odot \hat{I}, M \odot I)$$
    where $\hat{I}$ is the rendered image, $I$ is the ground truth target image, and $\odot$ denotes element-wise multiplication [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Splatt3R(nn.Module):
    def __init__(self):
        super().__init__()
        # Frozen MASt3R backbone placeholder [G]
        self.backbone = nn.Module()
        # Parallel Gaussian head placeholder [G]
        self.gaussian_head = nn.Module()

    def forward(self, I1, I2):
        # 1. Encode and predict base points (Frozen MASt3R)
        # Returns base points X_hat in frame of I1, and confidences
        X_hat_1, X_hat_2, C1, C2 = self.backbone(I1, I2)
        
        # 2. Predict Gaussian attributes using parallel head
        offsets_1 = self.gaussian_head.predict_offsets(X_hat_1)
        quats_1 = self.gaussian_head.predict_quaternions(X_hat_1)
        scales_1 = self.gaussian_head.predict_scales(X_hat_1)
        opacities_1 = self.gaussian_head.predict_opacities(X_hat_1)
        colors_1 = self.gaussian_head.predict_colors(X_hat_1)
        
        offsets_2 = self.gaussian_head.predict_offsets(X_hat_2)
        quats_2 = self.gaussian_head.predict_quaternions(X_hat_2)
        scales_2 = self.gaussian_head.predict_scales(X_hat_2)
        opacities_2 = self.gaussian_head.predict_opacities(X_hat_2)
        colors_2 = self.gaussian_head.predict_colors(X_hat_2)

        # 3. Apply activations [S1, unofficial]
        quats_1 = F.normalize(quats_1, dim=-1)
        scales_1 = torch.exp(scales_1)
        offsets_1 = torch.exp(offsets_1)
        opacities_1 = torch.sigmoid(opacities_1)
        
        quats_2 = F.normalize(quats_2, dim=-1)
        scales_2 = torch.exp(scales_2)
        offsets_2 = torch.exp(offsets_2)
        opacities_2 = torch.sigmoid(opacities_2)

        # 4. Compute Mean and Covariance
        mu_1 = X_hat_1 + offsets_1
        mu_2 = X_hat_2 + offsets_2
        
        R_1 = quaternion_to_rotation_matrix(quats_1)
        S_diag_1 = torch.diag_embed(scales_1)
        Sigma_1 = torch.matmul(torch.matmul(R_1, S_diag_1), torch.matmul(S_diag_1, R_1.transpose(-2, -1)))
        
        R_2 = quaternion_to_rotation_matrix(quats_2)
        S_diag_2 = torch.diag_embed(scales_2)
        Sigma_2 = torch.matmul(torch.matmul(R_2, S_diag_2), torch.matmul(S_diag_2, R_2.transpose(-2, -1)))
        
        # 5. Construct Gaussian Set (Union of I1 and I2)
        all_mu = torch.cat([mu_1, mu_2], dim=0)
        all_Sigma = torch.cat([Sigma_1, Sigma_2], dim=0)
        all_alpha = torch.cat([opacities_1, opacities_2], dim=0)
        all_color = torch.cat([colors_1, colors_2], dim=0)
        
        return all_mu, all_Sigma, all_alpha, all_color

    def compute_loss_mask(self, target_depth, context_depths, context_poses, target_pose):
        """
        Computes mask M for valid pixels in target view [S1, unofficial].
        """
        # Unproject target points to 3D using target_depth and target_pose
        target_points_3d = unproject_depth(target_depth, target_pose)
        
        valid_mask = torch.zeros_like(target_depth, dtype=torch.bool)
        
        for ctx_depth, ctx_pose in zip(context_depths, context_poses):
            # Reproject onto context view
            coords = project_to_image(target_points_3d, ctx_pose, target_pose)
            
            # Check if inside frustum (valid coordinates)
            in_frustum = check_frustum(coords)
            
            # Check depth consistency
            ctx_depth_sample = sample_depth(ctx_depth, coords)
            depth_match = check_depth_consistency(ctx_depth_sample, target_depth)
            
            valid = in_frustum & depth_match
            valid_mask = valid_mask | valid
            
        return valid_mask

def unproject_depth(depth, pose):
    """Standard unprojection to 3D given depth and camera pose [G]."""
    # Returns points in world space
    return depth.unsqueeze(-1) * pose[:3, :3].inverse() @ pose[:3, 3:]

def project_to_image(points_3d, ctx_pose, target_pose):
    """Project 3D points to 2D image coordinates [G]."""
    # Transform to context camera frame
    points_cam = ctx_pose[:3, :3] @ (points_3d - ctx_pose[:3, 3:])
    # Project to 2D (simplified pinhole)
    u = points_cam[:, 0] / (points_cam[:, 2] + 1e-6)
    v = points_cam[:, 1] / (points_cam[:, 2] + 1e-6)
    return torch.stack([u, v], dim=-1)

def check_frustum(coords):
    """Check if 2D coordinates are within image bounds [G]."""
    H, W = 512, 512
    return (coords[..., 0] >= 0) & (coords[..., 0] < W) & \
           (coords[..., 1] >= 0) & (coords[..., 1] < H)

def sample_depth(depth_map, coords):
    """Bilinear sampling of depth at 2D coordinates [G]."""
    coords_norm = (coords / torch.tensor([511, 511], device=coords.device) * 2 - 1)
    coords_norm = coords_norm.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    depth_map = depth_map.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    return F.grid_sample(depth_map, coords_norm, align_corners=True).squeeze()

def check_depth_consistency(ctx_depth_sample, target_depth):
    """Check if sampled depth matches target depth within tolerance [G]."""
    return torch.abs(ctx_depth_sample - target_depth) < 0.1

def quaternion_to_rotation_matrix(q):
    """Converts quaternion [x, y, z, w] to rotation matrix [G]."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    t = torch.tensor(2.0, device=q.device)
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    
    R = torch.stack([
        1 - 2*(yy + zz), 2*(xy - wz), 2*(xz + wy),
        2*(xy + wz), 1 - 2*(xx + zz), 2*(yz - wx),
        2*(xz - wy), 2*(yz + wx), 1 - 2*(xx + yy)
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)
    return R
```

**Parameters:**
*   **Input Resolution:** $512 \times 512$ pixels [S1, unofficial].
*   **Training Dataset:** ScanNet++ [S1, unofficial].
*   **Color Parameterization:** Constant view-independent color $S \in \mathbb{R}^3$ is used in experiments; view-dependent spherical harmonics are ablated [S1, unofficial].
*   **Overlap Thresholds:** Hyperparameters $\phi$ and $\psi$ control context/target selection [S1, unofficial].
    *   Close: $\phi=0.9, \psi=0.9$
    *   Medium: $\phi=0.7, \psi=0.7$
    *   Wide: $\phi=0.5, \psi=0.5$
    *   Very Wide: $\phi=0.3, \psi=0.3$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Extrapolation Loss:** Supervising rendering loss for pixels not visible in context views (obscured or outside frustums) is counterproductive and destructive to performance [S1, unofficial]. This is addressed by the loss masking strategy [S1, unofficial].
*   **Local Minima:** Unlike methods that predict probabilistic depth distributions, Splatt3R directly supervises positions using ground-truth point clouds, providing a monotonic loss path to correct positions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method is a single forward pass, making it significantly faster than iterative per-scene optimization methods like standard 3D-GS [S1, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of pixels in the input images, as it predicts per-pixel Gaussians [G].
*   **Measured Performance:**
    *   On ScanNet++ with 2 views: PSNR 23.30, SSIM 0.823, LPIPS 0.125, Runtime 1.10 s for construction/export [S2].
    *   On ScanNet++ test scenes (Close overlap $\phi=0.9, \psi=0.9$): PSNR 19.66, SSIM 0.757, LPIPS 0.234 [S1, unofficial].
*   **Strengths:**
    *   Pose-free: Does not require camera intrinsics or extrinsics [S1, unofficial].
    *   Generalizable: Trained on ScanNet++, generalizes to uncalibrated in-the-wild images [S1, unofficial].
    *   Extrapolation: Can synthesize views beyond the stereo baseline, unlike many siblings that only interpolate [S1, unofficial].
*   **Limitations:**
    *   Performance drops with wider baselines (lower $\phi, \psi$) [S1, unofficial].
    *   Relies on the quality of the MASt3R backbone for initial point cloud estimation [S1, unofficial].

## Background
Splatt3R was introduced in 2024 by Brandon, Zheng, Iro, and Victor from the University of Oxford [S1, unofficial]. It is based on the MASt3R foundation model for 3D geometry reconstruction [S1, unofficial]. The method was developed to address the limitations of existing generalizable 3D-GS methods that require calibrated cameras and are limited to interpolating between input views [S1, unofficial]. It builds on the observation that MASt3R's architecture is conceptually similar to generalizable 3D-GS models, allowing for the addition of a Gaussian prediction head [S1, unofficial].

## Sources
[S1] Splatt3R: Zero-Shot Gaussian Splatting from Uncalibrated Image Pairs, https://splatt3r.active.vision/, fetched 2026-10-30 (unofficial)
[S2] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
