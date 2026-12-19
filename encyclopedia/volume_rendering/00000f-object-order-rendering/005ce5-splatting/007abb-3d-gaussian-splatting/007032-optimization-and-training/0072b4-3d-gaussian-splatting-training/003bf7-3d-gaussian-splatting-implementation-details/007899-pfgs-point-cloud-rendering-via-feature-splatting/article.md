# PFGS (Point Cloud Rendering via Feature Splatting)
Also called: Point Feature Gaussian Splatting

## Overview
PFGS is a two-stage differentiable rendering method that synthesizes high-fidelity images from sparse or unstructured 3D point clouds by combining 3D Gaussian Splatting (3DGS) with a deep feature decoding network [S1]. Unlike standard 3DGS which optimizes Gaussian parameters directly for a specific scene, PFGS learns a generalizable mapping from point cloud geometry to Gaussian properties and features, enabling novel view synthesis on unseen scenes [S1]. It distinguishes itself by decoupling the geometric rasterization (Stage I) from the appearance refinement (Stage II), using a recurrent decoder to map a combined 12-dimensional feature map (3D RGB + 9D auxiliary features) to the final image [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point cloud with color information (RGB) and camera pose (view matrix $V$ and projection matrix $P$) for the target view [S1].
*   **Output:** A rendered RGB image ($H \times W \times 3$) [S1].

**Data Structures:**
1.  **Point Cloud:** Set of points $P = \{p_i\}$, where each $p_i$ has 3D position $\mathbf{x}_i \in \mathbb{R}^3$ and color $\mathbf{c}_i \in \mathbb{R}^3$ [S1].
2.  **Gaussian Properties:** For each point, a Gaussian primitive is defined by rotation quaternion $\mathbf{q}_i \in \mathbb{R}^4$ (normalized), scale factors $\mathbf{s}_i \in \mathbb{R}^3$, and opacity $\alpha_i \in [0, 1]$ [S1].
3.  **Feature Maps (Stage I Output):**
    *   **Gaussian Splatting Image:** A 3-channel image $I_{3D} \in \mathbb{R}^{H \times W \times 3}$ representing the standard 3DGS rasterization of color [S1].
    *   **Feature Splatting Map:** A 9-channel image $I_{feat} \in \mathbb{R}^{H \times W \times 9}$ representing auxiliary features extracted from the point cloud via the multiscale extractor [S1].
    *   **Combined Input to Stage II:** $X_1 = \text{Concat}(I_{3D}, I_{feat}) \in \mathbb{R}^{H \times W \times 12}$ [S1].

**Network Architecture:**
1.  **Multiscale Feature Extraction Module:**
    *   Consists of 4 Set Abstraction (SA) blocks and 4 Feature Propagation (FP) blocks [S1].
    *   **SA Blocks:** Use a Grouper block for local neighborhood aggregation, followed by Point-Voxel Convolution (PVC) and MLP [S1].
    *   **FP Blocks:** Use Nearest-Neighbor-Interpolation for upsampling, followed by PVC and MLP [S1].
    *   This module extracts neural descriptors from the input point cloud at multiple scales [S1].
2.  **Gaussian Regressor:**
    *   Takes the neural descriptors from the feature extraction module [S1].
    *   Contains 3 independent heads (convolutions + activation functions) predicting $\mathbf{q}_i$, $\mathbf{s}_i$, and $\alpha_i$ for each point [S1].
3.  **Multiscale and Progressive Feature Decoding Module (Stage II):**
    *   **Architecture:** 3 Encoder Blocks (EB) and 3 Decoder Blocks (DB) [S1].
    *   **Submodules:** Uses Shallow Convolutional Module (SCM) and Asymmetric Feature Fusion (AFF) from MIMO-UNet [S1].
    *   **Structure:** EB1 and EB2 skip the AFF module, while EB3 uses it [S1].
    *   **Recurrent Decoding:** The decoder network is run twice [S1].
        *   **Run 1:** Input $X_1$ ($12$-D). Output $X_2 \in \mathbb{R}^{H \times W \times 12}$ (12-dimensional features) [S1].
        *   **Run 2:** Input $X_2$. Output $I_{final} \in \mathbb{R}^{H \times W \times 3}$ (the final rendered RGB image) [S1].

**Numbered Steps:**
1.  **Stage I: Feature Extraction and Gaussian Regression (10K iterations):**
    a.  Input the point cloud into the Multiscale Feature Extraction Module to obtain neural descriptors [S1].
    b.  Pass descriptors through the Gaussian Regressor to predict $\mathbf{q}_i, \mathbf{s}_i, \alpha_i$ for all points [S1].
    c.  Rasterize the 3D Gaussians using standard 3DGS rasterization to produce the 3D Gaussian Splatting Image $I_{3D}$ (3 channels) [S1].
    d.  Simultaneously, project the neural descriptors to 9 dimensions and rasterize them to produce the Feature Splatting Map $I_{feat}$ (9 channels) [S1].
    e.  Concatenate $I_{3D}$ and $I_{feat}$ to form $X_1$ ($12$ channels) [S1].
    f.  Optimize the Multiscale Feature Extraction Module and Gaussian Regressor to minimize the difference between $I_{3D}$ and the ground truth image [S1].
2.  **Stage II: Progressive Feature Decoding (60K iterations):**
    a.  Freeze the Stage I modules (Feature Extraction and Gaussian Regressor) [S1].
    b.  Input $X_1$ into the Feature Decoding Module [S1].
    c.  Run the decoder network once to get $X_2$ (12D features) [S1].
    d.  Run the decoder network a second time with $X_2$ as input to get the final rendered image $I_{final}$ (3D) [S1].
    e.  Optimize the Feature Decoding Module to minimize the difference between $I_{final}$ and the ground truth image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PFGS:
    def __init__(self, point_cloud, camera_params):
        self.feature_extractor = MultiscaleFeatureExtractor()
        self.gaussian_regressor = GaussianRegressor()
        self.decoder = FeatureDecodingModule()
        self.optimizer_stage1 = torch.optim.Adam(
            list(self.feature_extractor.parameters()) + list(self.gaussian_regressor.parameters()), lr=0.0001
        )
        self.optimizer_stage2 = torch.optim.Adam(self.decoder.parameters(), lr=0.0001)

    def stage_i_forward(self, point_cloud):
        descriptors = self.feature_extractor(point_cloud)
        R, S, alpha = self.gaussian_regressor(descriptors)
        I_3d = rasterize_3d_gaussians(point_cloud[:, :3], point_cloud[:, 3:6], R, S, alpha)
        descriptors_9d = F.conv2d(descriptors, weight=torch.randn(9, descriptors.shape[1], 1, 1))
        I_feat = splat_features(point_cloud[:, :3], descriptors_9d)
        X1 = torch.cat([I_3d, I_feat], dim=-1)
        return X1, I_3d

    def stage_ii_forward(self, X1):
        X2 = self.decoder(X1)
        I_final = self.decoder(X2)
        return I_final

    def train_stage_i(self, point_cloud, gt_image, iterations=10000):
        self.feature_extractor.train()
        self.gaussian_regressor.train()
        self.decoder.eval()
        for _ in range(iterations):
            self.optimizer_stage1.zero_grad()
            _, I_3d = self.stage_i_forward(point_cloud)
            loss = F.mse_loss(I_3d, gt_image)
            loss.backward()
            self.optimizer_stage1.step()

    def train_stage_ii(self, point_cloud, gt_image, iterations=60000):
        self.feature_extractor.eval()
        self.gaussian_regressor.eval()
        self.decoder.train()
        X1, _ = self.stage_i_forward(point_cloud)
        for _ in range(iterations):
            self.optimizer_stage2.zero_grad()
            I_final = self.stage_ii_forward(X1)
            loss = F.mse_loss(I_final, gt_image)
            loss.backward()
            self.optimizer_stage2.step()

class MultiscaleFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa_blocks = nn.ModuleList([SetAbstractionBlock() for _ in range(4)])
        self.fp_blocks = nn.ModuleList([FeaturePropagationBlock() for _ in range(4)])
    def forward(self, x):
        features = []
        for sa in self.sa_blocks:
            x = sa(x)
            features.append(x)
        for i, fp in enumerate(self.fp_blocks):
            x = fp(x, features[-(i+1)])
        return x

class SetAbstractionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.grouper = GrouperBlock()
        self.pvc = PointVoxelConvolution()
        self.mlp = MLP()
    def forward(self, x):
        x = self.grouper(x)
        x = self.pvc(x)
        return self.mlp(x)

class FeaturePropagationBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.nn_interpolation = NearestNeighborInterpolation()
        self.pvc = PointVoxelConvolution()
        self.mlp = MLP()
    def forward(self, x, skip_features):
        x = self.nn_interpolation(x)
        x = torch.cat([x, skip_features], dim=-1)
        x = self.pvc(x)
        return self.mlp(x)

class GaussianRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_R = ConvHead()
        self.head_S = ConvHead()
        self.head_alpha = ConvHead()
    def forward(self, descriptors):
        return self.head_R(descriptors), self.head_S(descriptors), self.head_alpha(descriptors)

class FeatureDecodingModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = EncoderBlock(use_aff=False)
        self.enc2 = EncoderBlock(use_aff=False)
        self.enc3 = EncoderBlock(use_aff=True)
        self.dec1 = DecoderBlock()
        self.dec2 = DecoderBlock()
        self.dec3 = DecoderBlock()
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d3 = self.dec3(e3)
        d2 = self.dec2(d3, e2)
        return self.dec1(d2, e1)

class EncoderBlock(nn.Module):
    def __init__(self, use_aff=True):
        super().__init__()
        self.scm = ShallowConvolutionalModule()
        self.use_aff = use_aff
        if use_aff:
            self.aff = AsymmetricFeatureFusion()
    def forward(self, x):
        x = self.scm(x)
        if self.use_aff:
            x = self.aff(x)
        return x

class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.scm = ShallowConvolutionalModule()
    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if skip is not None:
            x = torch.cat([x, skip], dim=-1)
        return self.scm(x)

class ShallowConvolutionalModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, kernel_size=3, padding=1)
    def forward(self, x):
        return F.relu(self.conv(x))

class AsymmetricFeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(128, 64, kernel_size=1)
    def forward(self, x):
        return self.conv(x)

class GrouperBlock(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return F.max_pool1d(x, kernel_size=2)

class PointVoxelConvolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, kernel_size=1)
    def forward(self, x):
        return F.relu(self.conv(x))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 64)
    def forward(self, x):
        return F.relu(self.fc(x))

class NearestNeighborInterpolation(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode='nearest')

class ConvHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, kernel_size=1)
    def forward(self, x):
        return self.conv(x)

def rasterize_3d_gaussians(positions, colors, rotations, scales, opacities):
    H, W = 512, 512
    image = torch.zeros(H, W, 3, device=positions.device)
    for i in range(positions.shape[0]):
        x, y = positions[i, :2]
        sigma = scales[i].max()
        alpha = opacities[i]
        color = colors[i]
        for dy in range(-int(sigma*2), int(sigma*2)+1):
            for dx in range(-int(sigma*2), int(sigma*2)+1):
                sx, sy = int(x+dx), int(y+dy)
                if 0 <= sx < W and 0 <= sy < H:
                    weight = alpha * torch.exp(-((dx**2 + dy**2)/(2*sigma**2)))
                    image[sy, sx] = image[sy, sx] + weight * color
    return image.clamp(0, 1)

def splat_features(positions, features):
    H, W = 512, 512
    feat_map = torch.zeros(H, W, features.shape[1], device=positions.device)
    for i in range(positions.shape[0]):
        x, y = positions[i, :2]
        sigma = 1.0
        for dy in range(-int(sigma*2), int(sigma*2)+1):
            for dx in range(-int(sigma*2), int(sigma*2)+1):
                sx, sy = int(x+dx), int(y+dy)
                if 0 <= sx < W and 0 <= sy < H:
                    weight = torch.exp(-((dx**2 + dy**2)/(2*sigma**2)))
                    feat_map[sy, sx] = feat_map[sy, sx] + weight * features[i]
    return feat_map
```

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $0.0001$ [S1].
*   **Hardware:** Single NVIDIA RTX 3090 GPU [S1].
*   **Stage I Iterations:** 10,000 (~5 hours) [S1].
*   **Stage II Iterations:** 60,000 (~36 hours) [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on differentiable rasterization, and precision issues may arise in the Gaussian regression heads if the point cloud is sparse [G].
*   **Boundaries:** The feature extraction module uses Grouper blocks, which may exhibit boundary effects if the point cloud is not well-structured [G].
*   **Degenerate Input:** The method assumes color point clouds, as the 3D Gaussian Splatting Image $I_{3D}$ requires color information for rasterization [S1].

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive, requiring ~5 hours for Stage I and ~36 hours for Stage II on a single RTX 3090 [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:**
    *   **DTU Dataset (Generalization):** PSNR 25.98, SSIM 0.919, LPIPS 0.131, outperforming IBRNet (25.17/0.902/0.181), MVSNeRF (23.50/0.818/0.314), and Trivol (20.02/0.674/0.483) [S1].
    *   **ScanNet Dataset (Generalization):** PSNR 25.44, SSIM 0.901, LPIPS 0.164, outperforming IBRNet (20.72/0.734/0.515) and ENeRF (23.72/0.882/0.374) [S1].
    *   **ScanNet Dataset (Per-scene Optimization):** PSNR 26.90, SSIM 0.851, LPIPS 0.299, outperforming InstantNGP (16.10/0.557/0.684) and 3DGS (24.34/0.796/0.419) [S1].
*   **Strengths:** High fidelity reconstruction, particularly at edges and local details, with generalization to unseen scenes [S1].
*   **Limitations:** Long training time and strict requirement for input point clouds [S1].
*   **When to use:** High-quality novel view synthesis from point clouds when training time is acceptable [S1].
*   **When not to use:** Real-time training scenarios or when only image inputs are available without point clouds [S1].

## Background
PFGS was proposed in the paper "PFGS: High Fidelity Point Cloud Rendering via Feature Splatting" [S1]. It builds on 3D Gaussian Splatting and integrates deep learning modules from MIMO-UNet for feature decoding [S1]. The method aims to improve upon existing neural rendering methods like IBRNet, MVSNeRF, and Trivol by leveraging the efficiency of Gaussian Splatting and the representational power of deep feature networks [S1].

## Sources
[S1] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
