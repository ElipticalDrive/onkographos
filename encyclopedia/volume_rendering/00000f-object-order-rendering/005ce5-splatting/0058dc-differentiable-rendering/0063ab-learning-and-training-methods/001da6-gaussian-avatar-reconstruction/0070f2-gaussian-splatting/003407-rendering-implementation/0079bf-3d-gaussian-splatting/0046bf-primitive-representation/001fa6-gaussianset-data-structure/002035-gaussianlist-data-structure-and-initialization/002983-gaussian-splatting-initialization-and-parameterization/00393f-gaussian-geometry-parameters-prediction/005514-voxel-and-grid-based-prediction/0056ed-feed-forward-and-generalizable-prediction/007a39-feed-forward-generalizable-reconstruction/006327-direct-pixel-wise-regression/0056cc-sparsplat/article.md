# SparSplat

Also called: Generalizable 2D Gaussian Splatting, SparSplat Model, SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting

## Overview
SparSplat is a generalizable, feed-forward model that maps a sparse set of input images (typically 3) to a pixel-aligned map of 2D Gaussian Splatting (2DGS) parameters in a single forward pass, enabling both fast novel-view synthesis and explicit 3D surface reconstruction [S1, unofficial]. It differs from its sibling [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) and parent [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by specifically utilizing 2D planar Gaussians rather than 3D volumetric primitives, which ensures multi-view depth consistency required for coherent Truncated Signed Distance Function (TSDF) mesh fusion [S1, unofficial]. Unlike prior generalizable Gaussian methods designed primarily for novel-view synthesis, SparSplat is explicitly optimized for feed-forward surface reconstruction while maintaining state-of-the-art rendering quality [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A set of $N$ color images $\{I_i\}_{i=1}^N$ (typically $N=3$), where $I_i \in \mathbb{R}^{H \times W \times 3}$ [S1, unofficial].
*   Camera poses $\{P_i\}_{i=1}^N$ for the input images, where $P_i$ contains rotation and translation [S1, unofficial].
*   A target view pose $P_t$ for which the Gaussian parameter map is predicted [S1, unofficial].

**Outputs:**
*   A pixel-aligned 2D Gaussian Splatting parameter map $O_t$ for the target view:
    $$ O_t = \{s, q, p, \alpha, c\} \in \mathbb{R}^{H \times W \times (2+4+3+1+3)} $$
    Where:
    *   $s \in \mathbb{R}^2$: Scale (2D) [S1, unofficial].
    *   $q \in \mathbb{R}^4$: Rotation (Quaternion) [S1, unofficial].
    *   $p \in \mathbb{R}^3$: Centroid (3D position) [S1, unofficial].
    *   $\alpha \in [0, 1]$: Opacity [S1, unofficial].
    *   $c \in \mathbb{R}^3$: Color (RGB) [S1, unofficial].
*   An explicit 3D triangle mesh $S$ (derived post-processing from splatted depths) [S1, unofficial].

### Data Structures
The core data structure is the Gaussian parameter map $O_t$ [S1, unofficial]. Each pixel $(u, v)$ in the target view's feature space corresponds to a 2D Gaussian primitive [S1, unofficial]. The layout is a dense tensor of shape $H \times W \times 13$ [S1, unofficial].

### Steps
The model $\Phi$ operates in two parallel branches following feature extraction: a deep Multi-View Stereo (MVS) branch for geometry and a pixel-aligned prediction branch for appearance and local geometry [S1, unofficial].

1.  **Feature Extraction:**
    *   Encode each input image $I_i$ into a 2D feature map $f_i$ using a Feature Pyramid Network (FPN) [G].
    *   Extract additional semantic features from foundation models:
        *   Monocular semantic features from DINOv2 [S1, unofficial].
        *   Pairwise dense correspondence features from MASt3R [S1, unofficial].

2.  **Homography Warping:**
    *   Warp the feature maps $f_i$ from source views to the target view $P_t$ using homography based on relative poses $P_t / P_i$. This yields warped features $f_{t,i}$ [S1, unofficial].

3.  **Deep MVS Branch (Geometry):**
    *   Merge the warped features $f_{t,i}$ into a 3D cost volume [S1, unofficial].
    *   Process the cost volume with a 3D convolutional network to produce a probability volume [S1, unofficial].
    *   Integrate the probability volume to predict a depth map $D_{pred}$ [S1, unofficial].
    *   *Implementation Detail:* Sample 64 depth planes for the coarse stage and 8 depth planes for the fine stage [S1, unofficial].
    *   Unproject the predicted depth $D_{pred}$ using the camera intrinsics $K$ and the target pose $P_t$ to obtain the 3D centroid positions $p$ [S1, unofficial].

4.  **Pixel-Aligned Prediction Branch (Appearance & Local Geometry):**
    *   Pool the warped features $f_{t,i}$ into a target feature map $f_t$ [S1, unofficial].
    *   Pass $f_t$ through a 2D convolutional network followed by a Multi-Layer Perceptron (MLP) [S1, unofficial].
    *   The network predicts the remaining Gaussian attributes: scale $s$, rotation $q$, opacity $\alpha$, and color $c$ [S1, unofficial].

5.  **Parameter Assembly:**
    *   Combine the outputs to form the full parameter map $O_t = \{s, q, p, \alpha, c\}$ [S1, unofficial]. The position $p$ comes from the MVS branch, while $s, q, \alpha, c$ come from the MLP branch [S1, unofficial].

6.  **Rendering (Novel View Synthesis):**
    *   Render the scene using perspective-accurate 2D Gaussian Splatting [28] (cited in [S1, unofficial]).
    *   Project the 2D Gaussians to the image plane. The covariance $\Sigma'$ is computed via the Jacobian $J$ and view transformation $W$:
        $$ \Sigma' = J W \Sigma W^T J^T $$
    *   Render color $C(p)$ via alpha blending:
        $$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
        where $N$ is the set of Gaussians sorted by depth [G].

7.  **Mesh Extraction (Surface Reconstruction):**
    *   For test-time reconstruction, render depth maps $D_i$ for all $N$ input views using their respective predicted Gaussian maps $O_i = \Phi(P_i | I_1, \dots, I_N)$ [S1, unofficial].
    *   Perform TSDF fusion on these splatted depths to generate the explicit mesh $S$ [S1, unofficial].
    *   *Implementation Detail:* Set TSDF voxel size to 1.5 [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparSplat(nn.Module):
    """
    Generalizable feed-forward model mapping input images to 2DGS parameters.
    """
    def __init__(self, num_views=3, height=512, width=640):
        super().__init__()
        # Feature extraction backbones
        self.fpn = nn.Sequential(
            nn.Conv2d(3, 64, 7, padding=3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        ) # Predicts 2D feature maps f_i
        self.dinov2 = nn.Identity() # Monocular semantic features (foundation model)
        self.mast3r = nn.Identity() # Pairwise dense correspondence features (foundation model)
        
        # Deep MVS Branch
        self.cost_volume_encoder = nn.Sequential(
            nn.Conv3d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(64, 32, 3, padding=1),
            nn.ReLU()
        )
        self.depth_regression = nn.Sequential(
            nn.Conv3d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 1, 3, padding=1)
        ) # Outputs depth D_pred
        
        # Pixel-Aligned Prediction Branch
        self.feature_aggregator = nn.AdaptiveAvgPool2d((height, width)) # Pools f_t,i into f_t
        # Predicts s(2), q(4), alpha(1), c(3) -> 10 channels total
        self.gaussian_decoder = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(start_dim=2),
            nn.Linear(height*width*64, 10)
        ) 
        
        # Hyperparameters
        self.num_depth_planes_coarse = 64
        self.num_depth_planes_fine = 8
        self.voxel_size_tsdf = 1.5

    def forward(self, images, poses, intrinsics):
        """
        Args:
            images: List of N tensors, shape (H, W, 3)
            poses: List of N camera pose matrices (4x4)
            intrinsics: Camera intrinsic matrix (3x3)
        Returns:
            gaussian_map: Tensor (H, W, 13) for target view
            depth_maps: List of depth maps for TSDF fusion
        """
        N = len(images)
        target_idx = N - 1 
        target_pose = poses[target_idx]
        
        # 1. Feature Extraction
        f_list = []
        for i in range(N):
            f_i = self.fpn(images[i].permute(0, 3, 1, 2))
            # Optional: Concatenate DINOv2 features
            # f_i = torch.cat([f_i, self.dinov2(images[i])], dim=1)
            f_list.append(f_i)
            
        # 2. Homography Warping
        f_warped_list = []
        for i in range(N):
            if i == target_idx:
                f_warped_list.append(f_list[i])
            else:
                # Compute homography matrix H from relative pose and intrinsics [G]
                H = self._compute_homography(poses[i], target_pose, intrinsics)
                f_warped = self._warp_features(f_list[i], H)
                f_warped_list.append(f_warped)
                
        # 3. Deep MVS Branch (for Position p)
        # Merge warped features into cost volume
        cost_volume = self._build_cost_volume(f_warped_list)
        # Process cost volume to probability volume
        prob_volume = self.cost_volume_encoder(cost_volume)
        # Predict depth
        depth_pred = self.depth_regression(prob_volume).squeeze(1) # Shape: (H, W)
        
        # Unproject depth to 3D position p
        p = self._unproject_depth(depth_pred, target_pose, intrinsics) # Shape: (H, W, 3)
        
        # 4. Pixel-Aligned Prediction Branch (for s, q, alpha, c)
        # Pool features into target feature map f_t
        f_target = self.feature_aggregator(torch.cat(f_warped_list, dim=1))
        
        # Predict attributes
        raw_output = self.gaussian_decoder(f_target)
        s = raw_output[:, :, :2]
        q = raw_output[:, :, 2:6]
        alpha = raw_output[:, :, 6:7]
        c = raw_output[:, :, 7:10]
        
        # 5. Assemble Gaussian Map
        gaussian_map = torch.cat([s, q, p, alpha, c], dim=-1)
        
        # 6. Render Depth Maps for TSDF (for all views)
        depth_maps = []
        for i in range(N):
            # In practice, predict for each view or use the same forward pass
            # Here we assume we have predicted maps O_i for all views
            # For simplicity, we just return the target depth map for now
            # To get all depths, the model would be called N times or handle multi-view output.
            pass 
            
        return gaussian_map, depth_maps

    def _compute_homography(self, pose_src, pose_tgt, K):
        # Standard homography computation from camera poses and intrinsics [G]
        # H = K * (R_rel - t_rel * n^T / d) * K^{-1}
        # Exact formulation depends on scene depth/planarity assumptions [G]
        return torch.eye(3)

    def _warp_features(self, features, H):
        # Standard homography warp
        H_inv = H.inverse()
        grid = F.affine_grid(H_inv[:2, :2].unsqueeze(0), features.shape)
        return F.grid_sample(features, grid, align_corners=True)

    def _build_cost_volume(self, warped_features):
        # Standard cost volume construction (e.g., correlation or difference)
        ref_feat = warped_features[0]
        cost_vol = []
        for feat in warped_features[1:]:
            cost_vol.append(torch.sum(ref_feat * feat, dim=1, keepdim=True))
        return torch.cat(cost_vol, dim=1)

    def _unproject_depth(self, depth, pose, K):
        # Standard depth unprojection to 3D points
        H, W = depth.shape
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        ones = torch.ones_like(depth)
        pts_cam = torch.stack([x, y, ones], dim=-1) @ K.inverse().T
        pts_cam = pts_cam * depth.unsqueeze(-1)
        pts_world = (pose[:3, :3] @ pts_cam.view(3, -1).T).T + pose[:3, 3]
        return pts_world.view(H, W, 3)
```

### Parameters
*   **Training Resolution:** $640 \times 512$ [S1, unofficial].
*   **Number of Source Images ($N$):** 3 [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Initial Learning Rate:** $5 \times 10^{-4}$ [S1, unofficial].
*   **Training Steps:** 300,000 [S1, unofficial].
*   **Hardware:** Single RTX A6000 GPU [S1, unofficial].
*   **Depth Planes:** 64 (coarse), 8 (fine) [S1, unofficial].
*   **TSDF Voxel Size:** 1.5 [S1, unofficial].
*   **Loss Weights:** $\lambda_s = 0.1$, $\lambda_p = 0.05$, $\lambda_\alpha = 0.05$, $\lambda_\beta = 0.05$, $\lambda_\gamma = 0.05$, $\lambda_1 = 0.5$, $\lambda_2 = 1$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **3DGS vs 2DGS:** Using 3D Gaussian Splatting (3DGS) instead of 2DGS leads to depth inconsistencies across views. This causes TSDF fusion to produce incorrect, warped, or disconnected surfaces [S1, unofficial].
*   **Feature Selection:** Using only image features or DINOv2 features yields lower performance. MASt3R features provide an 11.11% boost in Chamfer Distance over image-only features, compared to a 0.85% boost from DINOv2 [S1, unofficial].
*   **Depth Loss:** Omitting the depth loss $L_{depth}$ significantly degrades reconstruction quality. Adding it improves mean Chamfer distance by 71.8% (from 4.37 to 1.04) [S1, unofficial].

## Operating characteristics
*   **Inference Speed:** SparSplat is approximately 2 orders of magnitude faster than prior state-of-the-art feed-forward sparse-view reconstruction methods based on implicit volume rendering [S1, unofficial].
    *   SparSplat: ~0.8s (reproduced 0.88s) on RTX A6000 [S1, unofficial].
    *   Comparison: UfoRecon (66s), GeoTransfer (32s) [S1, unofficial].
*   **Performance (DTU Test Set):**
    *   Novel View Synthesis: PSNR 28.33, SSIM 0.938, LPIPS 0.073 [S1, unofficial].
    *   Surface Reconstruction: Mean Chamfer Distance 1.04 (using MASt3R features) [S1, unofficial].
*   **Strengths:**
    *   Fast, feed-forward inference suitable for real-time applications [S1, unofficial].
    *   Simultaneous high-quality novel-view synthesis and explicit mesh reconstruction [S1, unofficial].
    *   Superior generalization on sparse views (3 images) compared to implicit methods [S1, unofficial].
    *   Sharper results in regions with low input view overlap compared to MVSGaussian [S1, unofficial].
*   **Limitations:**
    *   Relies on the quality of foundation model features (DINOv2/MASt3R) [S1, unofficial].
    *   Mesh quality depends on the TSDF fusion of splatted depths; poor depth consistency (if 3DGS were used) breaks this pipeline [S1, unofficial].
*   **When to Use:** When fast, generalizable 3D reconstruction and novel-view synthesis from sparse views (e.g., 3 images) is required, and an explicit mesh is needed [S1, unofficial].
*   **When Not to Use:** When dense multi-view inputs are available and per-scene optimization is acceptable (e.g., standard 3DGS), or when high-fidelity texture is more critical than geometric consistency for meshing [S1, unofficial].

## Background
SparSplat is a generalizable feed-forward model that builds upon the MVSGaussian framework [48] but replaces 3D Gaussians with 2D Gaussian Splatting (2DGS) [28] to improve geometric consistency for surface reconstruction [S1, unofficial]. The method integrates concepts from MVSFormer++ [6], utilizing DINOv2 [59] for monocular features and MASt3R [41] for multi-view correspondences [S1, unofficial]. It addresses the limitation of prior generalizable Gaussian methods which were optimized for novel-view synthesis and failed to produce coherent meshes via TSDF fusion [S1, unofficial]. The method is evaluated on the DTU, BlendedMVS, and Tanks and Temples datasets [S1, unofficial].

## Sources
[S1] SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2505.02175, fetched 2026-10-26 (unofficial)
