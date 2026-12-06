# Direct Pixel-Wise Regression


## Overview
Direct Pixel-Wise Regression is a feed-forward method that predicts 3D Gaussian parameters directly from image patches, establishing a one-to-one correspondence between 2D pixels and 3D Gaussians [S1]. It differs from non-pixel-aligned methods like Triplane-LRM by using a fixed patch size ($8 \times 8$) to unpatchify features into Gaussians, creating a shortcut for learning accurate per-Gaussian colors directly from input RGB images [S1].

## Shared principles
The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views, bypassing the per-scene optimization loop required by standard 3D Gaussian Splatting [G]. The general pipeline involves:
1. **Feature Extraction:** Encoding input images into feature maps using a neural network backbone [G].
2. **Cross-View Aggregation:** Fusing features from multiple views to establish geometric consistency, often via cost volumes, epipolar transformers, or attention mechanisms [G].
3. **Parameter Prediction:** Decoding the fused features into Gaussian attributes [G].
4. **Rendering:** Differentiable splatting of the predicted Gaussians to render novel views for supervision during training [G].

Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

## Subtopics

### [FineSplat](15257-finesplat.md)
[FineSplat](15257-finesplat.md) is a feed-forward 3D Gaussian Splatting framework that predicts a set of 3D Gaussians from $N$ context views (with or without known poses) using a two-stage dual-grouping strategy. It balances local detail preservation with global multi-view reasoning by encoding high-resolution 4x4 patch tokens and refining them through 3D spatial grouping. Unlike sibling methods like [YoNoSplat](15813-sparsplat.md) and [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) which use coarser 14x14 patches and global or coarser interactions, FineSplat uses fine-grained 4x4 patches to preserve visual information while avoiding the prohibitive cost of global multi-view attention. Choose it when high-frequency detail preservation is prioritized over computational efficiency.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FineSplat:
    def __init__(self, patch_size=4, num_steps=4, num_gaussians_per_token=4, sub_patch_stride=2, token_dim=64, error_dim=64):
        self.p = patch_size
        self.T = num_steps
        self.K = num_gaussians_per_token
        self.s = sub_patch_stride
        self.d = token_dim
        self.de = error_dim
        self.backbone = nn.ModuleList([nn.Conv2d(3, token_dim, 3, padding=1) for _ in range(3)])
        self.fuse_block = nn.Conv2d(token_dim, token_dim, 3, padding=1)
        self.view_encoder = nn.TransformerEncoderLayer(d_model=token_dim, nhead=8)
        self.gaussian_head = nn.Linear(token_dim, token_dim * num_gaussians_per_token * 16)
        self.e_err = nn.Linear(2 * token_dim, token_dim)
        self.e_feat = nn.Linear(token_dim, token_dim)
        self.resnet18 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )
        self.serial_attn_blocks = nn.ModuleList([nn.TransformerEncoderLayer(d_model=token_dim, nhead=8) for _ in range(4)])

    def normalize_scene(self, poses):
        # Not given in the sources. Standard scene normalization procedure.
        return poses

    def extract_features(self, images):
        F = [F.relu(self.backbone[i](images.permute(0, 3, 1, 2))) for i in range(3)]
        return F

    def stage1(self, images):
        N, H, W, _ = images.shape
        F = self.extract_features(images)
        F3_up = F.interpolate(F[2], scale_factor=2, mode='bilinear')
        F2_up = F.interpolate(F[1], scale_factor=2, mode='bilinear')
        F1_up = F.interpolate(F[0], scale_factor=2, mode='bilinear')
        fused = self.fuse_block(F3_up + F2_up)
        fused = self.fuse_block(fused + F1_up)
        M = N * (H // self.p) * (W // self.p)
        z0 = fused.permute(0, 2, 3, 1).reshape(M, -1)
        z0 = self.view_encoder(z0)
        return z0, F[0]

    def predict_gaussians(self, tokens, poses):
        B, D = tokens.shape
        params = self.gaussian_head(tokens).reshape(B, self.K, -1)
        mu = params[..., :3]
        scale = params[..., 3:6]
        rot = params[..., 6:10]
        alpha = params[..., 10:11]
        color = params[..., 11:]
        delta = params[..., 16:18]
        delta_x = 2 * self.s * torch.tanh(delta[..., 0])
        delta_y = 2 * self.s * torch.tanh(delta[..., 1])
        # Not given in the sources. Standard unprojection using camera intrinsics and poses.
        return mu, scale, rot, alpha, color, delta_x, delta_y

    def render(self, gaussians, poses):
        # Not given in the sources. Standard 3DGS tile-based rasterizer required.
        pass

    def compute_error_features(self, images, rendered_images, stage1_features):
        E = rendered_images - images
        phi_I_hat = self.resnet18(rendered_images.permute(0, 3, 1, 2))
        phi_I = self.resnet18(images.permute(0, 3, 1, 2))
        Delta_phi = phi_I_hat - phi_I
        E_err_input = torch.cat([E, Delta_phi], dim=-1)
        E_err_feat = self.e_err(E_err_input)
        F_feat = self.e_feat(stage1_features)
        F_err = torch.cat([E_err_feat, F_feat], dim=-1)
        return F_err

    def stage2(self, z0, images, poses, stage1_features):
        z = z0
        for t in range(self.T):
            mu, scale, rot, alpha, color, delta_x, delta_y = self.predict_gaussians(z, poses)
            rendered_images = self.render((mu, scale, rot, alpha, color), poses)
            F_err = self.compute_error_features(images, rendered_images, stage1_features)
            e_self = F_err
            e_agg = F_err.mean(dim=0, keepdim=True).expand_as(F_err)
            # Not given in the sources. Standard serialized attention implementation.
            for i, block in enumerate(self.serial_attn_blocks):
                z = block(z)
            # Not given in the sources. Standard residual update.
        return z

    def forward(self, images, poses):
        poses = self.normalize_scene(poses)
        z0, stage1_features = self.stage1(images)
        z_final = self.stage2(z0, images, poses, stage1_features)
        mu, scale, rot, alpha, color, _, _ = self.predict_gaussians(z_final, poses)
        return mu, scale, rot, alpha, color
```

### [SparSplat](15813-sparsplat.md)
[SparSplat](15813-sparsplat.md) is a generalizable, feed-forward model that maps a sparse set of input images (typically 3) to a pixel-aligned map of 2D Gaussian Splatting (2DGS) parameters in a single forward pass, enabling both fast novel-view synthesis and explicit 3D surface reconstruction. It differs from its sibling [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) and parent [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by specifically utilizing 2D planar Gaussians rather than 3D volumetric primitives, which ensures multi-view depth consistency required for coherent Truncated Signed Distance Function (TSDF) mesh fusion. Unlike prior generalizable Gaussian methods designed primarily for novel-view synthesis, SparSplat is explicitly optimized for feed-forward surface reconstruction while maintaining state-of-the-art rendering quality. Choose it when explicit 3D surface reconstruction is required alongside novel-view synthesis.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparSplat(nn.Module):
    def __init__(self, num_views=3, height=512, width=640):
        super().__init__()
        self.fpn = nn.Sequential(nn.Conv2d(3, 64, 7, padding=3), nn.ReLU(), nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
        self.cost_volume_encoder = nn.Sequential(nn.Conv3d(128, 64, 3, padding=1), nn.ReLU(), nn.Conv3d(64, 32, 3, padding=1), nn.ReLU())
        self.depth_regression = nn.Sequential(nn.Conv3d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv3d(16, 1, 3, padding=1))
        self.feature_aggregator = nn.AdaptiveAvgPool2d((height, width))
        self.gaussian_decoder = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(), nn.Flatten(start_dim=2), nn.Linear(height*width*64, 10))
        self.num_depth_planes_coarse = 64
        self.num_depth_planes_fine = 8
        self.voxel_size_tsdf = 1.5

    def forward(self, images, poses, intrinsics):
        N = len(images)
        target_idx = N - 1
        target_pose = poses[target_idx]
        f_list = [self.fpn(img.permute(0, 3, 1, 2)) for img in images]
        f_warped_list = []
        for i in range(N):
            if i == target_idx:
                f_warped_list.append(f_list[i])
            else:
                H = self._compute_homography(poses[i], target_pose, intrinsics)
                f_warped = self._warp_features(f_list[i], H)
                f_warped_list.append(f_warped)
        cost_volume = self._build_cost_volume(f_warped_list)
        prob_volume = self.cost_volume_encoder(cost_volume)
        depth_pred = self.depth_regression(prob_volume).squeeze(1)
        p = self._unproject_depth(depth_pred, target_pose, intrinsics)
        f_target = self.feature_aggregator(torch.cat(f_warped_list, dim=1))
        raw_output = self.gaussian_decoder(f_target)
        s = raw_output[:, :, :2]
        q = raw_output[:, :, 2:6]
        alpha = raw_output[:, :, 6:7]
        c = raw_output[:, :, 7:10]
        gaussian_map = torch.cat([s, q, p, alpha, c], dim=-1)
        return gaussian_map

    def _compute_homography(self, pose_src, pose_tgt, K):
        # Standard homography computation from camera poses and intrinsics [G]
        return torch.eye(3)

    def _warp_features(self, features, H):
        H_inv = H.inverse()
        grid = F.affine_grid(H_inv[:2, :2].unsqueeze(0), features.shape)
        return F.grid_sample(features, grid, align_corners=True)

    def _build_cost_volume(self, warped_features):
        ref_feat = warped_features[0]
        cost_vol = [torch.sum(ref_feat * feat, dim=1, keepdim=True) for feat in warped_features[1:]]
        return torch.cat(cost_vol, dim=1)

    def _unproject_depth(self, depth, pose, K):
        H, W = depth.shape
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        ones = torch.ones_like(depth)
        pts_cam = torch.stack([x, y, ones], dim=-1) @ K.inverse().T
        pts_cam = pts_cam * depth.unsqueeze(-1)
        pts_world = (pose[:3, :3] @ pts_cam.view(3, -1).T).T + pose[:3, 3]
        return pts_world.view(H, W, 3)
```

### [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md)
[Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) (GPS-Gaussian) is a feed-forward method for real-time novel view synthesis of humans from sparse camera views. It predicts pixel-wise Gaussian parameter maps (position, color, rotation, scaling, opacity) for selected source views, unprojects them to 3D, aggregates them, and renders the target view using differentiable Gaussian splatting. Unlike original 3D Gaussian Splatting which requires per-subject optimization, or implicit methods like ENeRF that recompute modules per target view, GPS-Gaussian eliminates fine-tuning by regressing parameters directly from source images. It differs from sibling methods [FineSplat](15257-finesplat.md) and [SparSplat](15813-sparsplat.md) by defining Gaussian parameters on 2D image planes of source views rather than unstructured point clouds or sparse grids, enabling efficient 2D convolution networks. Choose it for real-time human novel-view synthesis without per-scene optimization.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gps_gaussian(source_images, camera_poses, target_pose, intrinsics):
    scene_center = torch.mean(torch.stack([p[:3, 3] for p in camera_poses]), dim=0)
    view_vectors = [p[:3, 3] - scene_center for p in camera_poses]
    target_vector = target_pose[:3, 3] - scene_center
    similarities = [torch.dot(v, target_vector) for v in view_vectors]
    idx_l, idx_r = torch.argsort(similarities)[-2:]
    I_l, I_r = source_images[idx_l], source_images[idx_r]
    f_l, f_r = [F.relu(nn.Conv2d(3, 32, 5, padding=2)(img.permute(0, 3, 1, 2))) for img in [I_l, I_r]]
    C = torch.einsum('bijk,bikl->bijlkl', f_l, f_r)
    D_l, D_r = [F.interpolate(c.squeeze(1), scale_factor=2, mode='bilinear') for c in [C[:, :, 0], C[:, :, 1]]]
    M_p_l = torch.stack([D_l, D_l, D_l], dim=-1) @ intrinsics.inverse().T
    M_p_r = torch.stack([D_r, D_r, D_r], dim=-1) @ intrinsics.inverse().T
    Gamma_l = nn.Conv2d(64, 32, 3, padding=1)(torch.cat([f_l, D_l.unsqueeze(1)], dim=1))
    Gamma_r = nn.Conv2d(64, 32, 3, padding=1)(torch.cat([f_r, D_r.unsqueeze(1)], dim=1))
    M_s_l = F.softplus(nn.Conv2d(32, 2, 1)(Gamma_l))
    M_s_r = F.softplus(nn.Conv2d(32, 2, 1)(Gamma_r))
    M_alpha_l = torch.sigmoid(nn.Conv2d(32, 1, 1)(Gamma_l))
    M_alpha_r = torch.sigmoid(nn.Conv2d(32, 1, 1)(Gamma_r))
    M_r_l = F.normalize(nn.Conv2d(32, 4, 1)(Gamma_l), dim=1)
    M_r_r = F.normalize(nn.Conv2d(32, 4, 1)(Gamma_r), dim=1)
    Gaussians_l = torch.cat([M_p_l, I_l, M_r_l, M_s_l, M_alpha_l], dim=-1)
    Gaussians_r = torch.cat([M_p_r, I_r, M_r_r, M_s_r, M_alpha_r], dim=-1)
    All_Gaussians = torch.cat([Gaussians_l, Gaussians_r], dim=0)
    # Not given in the sources. Standard differentiable splatting rasterizer required.
    I_tar = All_Gaussians # Placeholder for rasterized output
    return I_tar
```

### GS-LRM / Pixel-Aligned Gaussian Prediction
**Definition:** A method to predict 3D Gaussians directly from image patches, where each 2D pixel corresponds to one 3D Gaussian, enabling pixel-aligned prediction of per-Gaussian colors [S1].
**Formula:** The Gaussian center is computed as $xyz = rayo + t \cdot rayd$, where $t$ is the ray distance, $rayo$ is the ray origin, and $rayd$ is the ray direction [S1].
**Parameters:** Number of parameters per Gaussian $q=12$, comprising: 3-channel RGB, 3-channel scale, 4-channel rotation quaternion, 1-channel opacity, and 1-channel ray distance [S1]. Patch size $p=8 \times 8$ is used for both patchifying and unpatchifying operations [S1].
**Scale:** The total output Gaussians are $N \cdot HW$ for $N$ input views, where $H$ and $W$ are image height and width. This scales with input resolution, unlike fixed-resolution triplanes [S1].
**Comparison:** Unlike Triplane-LRM which uses non-pixel-aligned prediction making it harder to learn accurate per-Gaussian colors, GS-LRM's pixel-aligned scheme creates a shortcut for learning accurate per-Gaussian colors from input RGB images [S1].

## Background
The method originates from GS-LRM (Large Reconstruction Model for 3D Gaussian Splatting) [S1]. It was developed to address the limitations of non-pixel-aligned predictions in prior works like Triplane-LRM, which tended to blur details and made learning per-Gaussian colors more challenging [S1]. GS-LRM leverages the property that the number of Gaussians scales with input resolution, allowing it to handle high-frequency details and large-scale scene captures better than fixed-resolution representations [S1].

## Sources
[S1] GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72670-5_1, fetched 2026-10-26
