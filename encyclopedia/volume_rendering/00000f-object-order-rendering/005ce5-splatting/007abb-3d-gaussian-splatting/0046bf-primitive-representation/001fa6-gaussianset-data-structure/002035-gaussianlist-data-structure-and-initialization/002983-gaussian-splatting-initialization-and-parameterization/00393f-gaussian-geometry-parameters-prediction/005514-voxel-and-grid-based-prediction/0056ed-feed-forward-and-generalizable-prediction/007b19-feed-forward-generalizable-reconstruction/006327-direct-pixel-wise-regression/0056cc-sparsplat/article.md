# SparSplat

Also called: Generalizable 2D Gaussian Splatting, SparSplat Model, SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting

## Overview
SparSplat is a generalizable, feed-forward model that maps a set of sparse input images to 2D Gaussian Splatting (2DGS) parameters in a single forward pass to perform both 3D shape reconstruction and novel view synthesis [S1, unofficial]. It differs from prior generalizable Gaussian methods designed primarily for novel view synthesis by being explicitly fit for feed-forward surface reconstruction, achieving state-of-the-art results on the DTU sparse reconstruction benchmark while offering inference speeds nearly two orders of magnitude faster than implicit methods [S1, unofficial]. Unlike 3D Gaussian approaches, SparSplat uses 2D planar primitives to ensure multi-view depth consistency required for coherent TSDF mesh fusion [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ color images $\{I_i\}_{i=1}^N$ (typically $N=3$) with dimensions $H \times W \times 3$, and their corresponding camera poses $P_i$ (rotation and translation) [S1, unofficial].
*   **Output:** For a target view $P_t$, a pixel-aligned 2DGS parameter map $O_t \in \mathbb{R}^{H \times W \times (2+4+3+1+3)}$ containing scale $s$, quaternion rotation $q$, centroid $p$, opacity $\alpha$, and color $c$ [S1, unofficial]. Additionally, an explicit 3D triangle mesh $S$ can be extracted via TSDF fusion of the rendered depths [S1, unofficial].

**Data Structures:**
The core data structure is the Gaussian primitive attribute map $O_t$ [S1, unofficial]. For each pixel $(u,v)$ in the target view, the map stores:
*   $s \in \mathbb{R}^2$: Scale parameters (width and height of the 2D Gaussian ellipse) [S1, unofficial].
*   $q \in \mathbb{R}^4$: Quaternion representing the rotation of the 2D Gaussian plane in 3D space [S1, unofficial].
*   $p \in \mathbb{R}^3$: 3D centroid position, derived from unprojected depth [S1, unofficial].
*   $\alpha \in \mathbb{R}$: Opacity [S1, unofficial].
*   $c \in \mathbb{R}^3$: Color (RGB) [S1, unofficial].

**Algorithm Steps:**
The model $\Phi$ predicts $O_t$ through the following pipeline [S1, unofficial]:

1.  **Feature Encoding:** Encode each input image $I_i$ using a Feature Pyramid Network (FPN) to obtain 2D feature maps $f_i$ [S1, unofficial]. Extract monocular semantic features from DINOv2 for each $I_i$ [S1, unofficial]. Extract pairwise dense correspondence features from MASt3R for pairs of input images [S1, unofficial].
2.  **Feature Warping:** For the target view $P_t$, warp the feature maps $f_i$ from each source view $I_i$ to the target view using homography based on the relative poses $P_t / P_i$ [S1, unofficial]. This yields warped features $f_{t,i}$ [S1, unofficial].
3.  **Cost Volume and Depth Estimation (DeepMVS Branch):** Merge the warped features $f_{t,i}$ into a 3D cost volume [S1, unofficial]. Process the cost volume with a 3D convolutional network to produce a probability volume [S1, unofficial]. Process the probability volume to predict a coarse depth map [S1, unofficial]. Refine the depth using a fine stage with fewer depth planes [S1, unofficial]. During training, 64 depth planes are sampled for the coarse stage and 8 for the fine stage [S1, unofficial].
4.  **Gaussian Parameter Prediction (Pixel-Aligned Branch):** Pool the warped features $f_{t,i}$ into a single target feature map $f_t$ [S1, unofficial]. Pass $f_t$ through a 2D convolutional network followed by a Multi-Layer Perceptron (MLP) [S1, unofficial]. The network predicts the local Gaussian attributes $\{s, q, \alpha, c\}$ for each pixel [S1, unofficial].
5.  **Centroid Assembly:** Unproject the predicted depth from the DeepMVS branch using the camera intrinsics $K$ to obtain the 3D position $p$ for each pixel [S1, unofficial]. Combine $\{s, q, p, \alpha, c\}$ to form the final parameter map $O_t = \Phi(P_t | I_1, \dots, I_N)$ [S1, unofficial].
6.  **Rendering and Mesh Extraction:** Render the target view using perspective-accurate 2D Gaussian Splatting rasterization [S1, unofficial]. Render depth maps for all training views $P_i$ using the inferred splat maps $O_i$ [S1, unofficial]. Combine these depth maps using Truncated Signed Distance Function (TSDF) fusion to extract the 3D mesh $S$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparSplatModel(nn.Module):
    def __init__(self, num_source_views=3, image_h=640, image_w=512):
        super().__init__()
        # Feature extractors: FPN, DINOv2, MASt3R [G]
        self.fpn = nn.Sequential(nn.Conv2d(3, 256, 3, padding=1), nn.ReLU())
        self.dinov2 = nn.Sequential(nn.Conv2d(3, 256, 3, padding=1), nn.ReLU())
        self.mast3r = nn.Sequential(nn.Conv2d(3, 256, 3, padding=1), nn.ReLU())
        
        # DeepMVS Branch: 3D CNN for cost volume processing [G]
        self.cost_volume_net = nn.Conv3d(256, 64, 3, padding=1)
        
        # Gaussian Prediction Branch: 2D CNN + MLP [G]
        self.gaussian_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * image_h * image_w, 10) # Outputs s(2), q(4), alpha(1), c(3)
        )
        
        # Loss weights
        self.lambda_s = 0.1
        self.lambda_p = 0.05
        self.lambda_alpha = 0.05
        self.lambda_beta = 0.05
        self.lambda_gamma = 0.05
        self.lambda_1 = 0.5
        self.lambda_2 = 1.0

    def forward(self, images, poses, target_pose, intrinsics):
        N = len(images)
        H, W = images.shape[2], images.shape[3]
        
        # 1. Feature Encoding
        fpn_feats = [self.fpn(img.permute(0, 3, 1, 2)) for img in images]
        dino_feats = [self.dinov2(img.permute(0, 3, 1, 2)) for img in images]
        mast3r_feats = [self.mast3r(img.permute(0, 3, 1, 2)) for img in images]
        
        # 2. Feature Warping
        warped_feats = []
        for i in range(N):
            # Homography: H = K @ (R_t @ R_i^-1) @ K^-1
            rel_rot = target_pose[:3, :3] @ poses[i].inverse()[:3, :3]
            H_mat = intrinsics @ rel_rot @ intrinsics.inverse()
            grid = self._homography_grid(H_mat, H, W)
            w_fpn = F.grid_sample(fpn_feats[i], grid, align_corners=False)
            w_dino = F.grid_sample(dino_feats[i], grid, align_corners=False)
            w_mast3r = F.grid_sample(mast3r_feats[i], grid, align_corners=False)
            warped_feats.append([w_fpn, w_dino, w_mast3r])
            
        # 3. DeepMVS Branch
        cost_vol = torch.stack([wf[0] for wf in warped_feats], dim=1)
        prob_vol = self.cost_volume_net(cost_vol)
        depth_coarse = self._predict_depth(prob_vol, num_planes=64)
        depth_fine = self._predict_depth(prob_vol, num_planes=8, init=depth_coarse)
        
        # 4. Gaussian Prediction Branch
        f_t = torch.stack([wf[0] for wf in warped_feats], dim=1).mean(dim=1)
        gaussian_attrs = self.gaussian_head(f_t)
        s = gaussian_attrs[..., :2]
        q = gaussian_attrs[..., 2:6]
        alpha = gaussian_attrs[..., 6:7]
        c = gaussian_attrs[..., 7:10]
        
        # 5. Centroid Assembly
        p = self._unproject_depth(depth_fine, intrinsics)
        
        O_t = {'s': s, 'q': q, 'p': p, 'alpha': alpha, 'c': c}
        return O_t, depth_fine

    def render_mesh(self, images, poses, intrinsics):
        depths = []
        for i in range(len(images)):
            O_i, depth_i = self.forward(images, poses, poses[i], intrinsics)
            depths.append(depth_i)
        # TSDF Fusion with voxel size 1.5
        mesh = self._tsdf_fusion(depths, poses, intrinsics, voxel_size=1.5)
        return mesh

    def _homography_grid(self, H_mat, H, W):
        # Standard homography grid generation for bilinear warping [G]
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        coords = torch.stack([x, y, torch.ones_like(x)], dim=0).float().to(H_mat.device) # (3, H, W)
        pts_warped = H_mat @ coords.view(3, -1) # (3, H*W)
        pts_warped = pts_warped.view(3, H, W)
        grid = pts_warped[:, :2] / (pts_warped[:, 2:] + 1e-6) # (2, H, W)
        grid = grid.permute(1, 2, 0).unsqueeze(0) # (1, H, W, 2)
        return 2.0 * grid - 1.0 # Normalize to [-1, 1] for grid_sample

    def _predict_depth(self, prob_volume, num_planes, init=None):
        # Integrate probability volume over depth planes to get expected depth [G]
        return prob_volume.mean(dim=1, keepdim=True)

    def _unproject_depth(self, depth, intrinsics):
        # Unproject pixel coordinates to 3D using depth and intrinsics [G]
        H, W = depth.shape[2], depth.shape[3]
        u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
        u, v = u.float().to(depth.device), v.float().to(depth.device)
        ones = torch.ones_like(u)
        pts = torch.stack([u, v, ones], dim=0).unsqueeze(0) # (1, 3, H, W)
        pts_3d = torch.inverse(intrinsics) @ pts.view(1, 3, -1) # (1, 3, H*W)
        pts_3d = pts_3d.view(1, 3, H, W) * depth # (1, 3, H, W)
        return pts_3d

    def _tsdf_fusion(self, depths, poses, intrinsics, voxel_size=1.5):
        # Sources do not specify TSDF fusion implementation details; standard TSDF fusion is applied [G]
        # Projects each depth map into a 3D voxel grid, accumulates signed distances,
        # and extracts the mesh via marching cubes.
        pass
```

**Parameters and Training:**
*   **Resolution:** $640 \times 512$ [S1, unofficial].
*   **Source Views ($N$):** 3 [S1, unofficial].
*   **Optimizer:** Adam, initial learning rate $5 \times 10^{-4}$ [S1, unofficial].
*   **Steps:** 300,000 steps on a single RTX A6000 GPU [S1, unofficial].
*   **Loss Weights:** $\lambda_s = 0.1, \lambda_p = 0.05, \lambda_\alpha = 0.05, \lambda_\beta = 0.05, \lambda_\gamma = 0.05, \lambda_1 = 0.5, \lambda_2 = 1$ [S1, unofficial].
*   **TSDF Voxel Size:** 1.5 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Using 3DGS primitives instead of 2DGS leads to depth inconsistencies across views, causing TSDF fusion to produce warped or disconnected surfaces [S1, unofficial].
*   Prior state-of-the-art generalizable GS methods (e.g., MVSGaussian) fail to provide coherent reconstructions when TSDF fusion is applied to their rendered depth maps [S1, unofficial].
*   Performance benefits from robust multi-view features from foundation models like MASt3R; requires camera poses as input [S1, unofficial].

## Operating characteristics
*   **Inference Speed:** Approximately 0.8–0.88 seconds on an RTX A6000 GPU [S1, unofficial]. This is nearly two orders of magnitude faster than prior state-of-the-art feed-forward sparse view reconstruction methods based on implicit volume rendering (e.g., UfoRecon at 66s, GeoTransfer at 32s) [S1, unofficial].
*   **Reconstruction Accuracy:** On the DTU test set, SparSplat achieves a mean Chamfer Distance of 1.04 (improved from 4.37 with ablation) [S1, unofficial].
*   **Novel View Synthesis:** On the DTU test set, SparSplat achieves PSNR 28.33, SSIM 0.938, and LPIPS 0.073 [S1, unofficial]. It outperforms MVSGaussian in regions with low input view overlap [S1, unofficial].
*   **Memory:** Not given in the sources.
*   **Strengths:** Fast inference, coherent 3D mesh extraction via TSDF, strong generalization on sparse views (3 views), dual capability for reconstruction and NVS [S1, unofficial].
*   **Limitations:** Performance benefits from robust multi-view features from foundation models like MASt3R; requires camera poses as input [S1, unofficial].

## Background
SparSplat was proposed by Shubhendu Jena et al. in 2025 [S1, unofficial]. It builds upon the MVSGaussian framework but replaces 3D Gaussian primitives with 2D Gaussian Splatting to improve geometric consistency for surface reconstruction [S1, unofficial]. It integrates features from foundation models DINOv2 and MASt3R to enhance multi-view consistency [S1, unofficial]. The method addresses the limitations of prior generalizable Gaussian methods which were optimized for novel view synthesis and failed to produce coherent meshes when fused [S1, unofficial]. It is evaluated on the DTU, BlendedMVS, and Tanks and Temples datasets [S1, unofficial].

## Sources

[S1] SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2505.02175, fetched 2026-10-26 (unofficial)
