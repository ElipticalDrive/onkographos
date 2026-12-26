# Generalizable Semantic Gaussian Splatting

Also called: GSsplat

## Overview
Generalizable Semantic Gaussian Splatting (GSsplat) is a feed-forward method for novel-view synthesis that predicts 3D Gaussian parameters directly from multi-view inputs without per-scene optimization [S1]. It replaces the iterative densification and pruning of traditional 3D Gaussian Splatting with a hybrid network that extracts pixel-level color and semantic features, enabling the simultaneous rendering of color images and semantic segmentation maps [S1]. Unlike non-generalizable methods that require scene-specific training, GSsplat performs a single forward inference to reconstruct the Gaussian radiance field, addressing the challenge of mutual interference between appearance and semantic feature spaces by using distinct encoding branches and geometric constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $K$ source view images $I \in \mathbb{R}^{K \times H \times W \times 3}$ and their corresponding camera poses [S1]. Depth maps $D$ may be provided as ground truth or predicted via an auxiliary network (e.g., CasMVSNet) [S1].
*   **Outputs:** Two sets of 3D Gaussian parameters for $M$ points:
    1.  Color Gaussians: $\{ \mu_i, \Sigma_i, \alpha_i, c_i \}_{i=1}^M$
    2.  Semantic Gaussians: $\{ \mu_i, \Sigma_i, \alpha_i, f_i \}_{i=1}^M$
    Where $\mu_i$ is the mean, $\Sigma_i$ is the covariance, $\alpha_i$ is opacity, $c_i$ is color, and $f_i$ is the semantic feature vector [S1].

**Data Structures:**
*   **Point Cloud:** $M$ points initialized in 3D space [S1].
*   **Features:**
    *   Color features $F_r' \in \mathbb{R}^{H \times W \times C_d}$ [S1]
    *   Semantic features $F_s' \in \mathbb{R}^{H \times W \times C_d}$ [S1]
    *   Point features $V_i$ associated with each Gaussian center $\mu_i$ [S1].

**Step-by-Step Method:**

1.  **Multi-view Encoding:**
    Input images $I$ are processed by a hybrid network consisting of shared shallow residual and self-attention layers, followed by task-specific deeper layers [S1]. Shallow layers extract basic features; deeper layers specialize in complex semantic understanding to prevent feature blurring [S1].
    *   Output Color Features: $F_r \in \mathbb{R}^{\frac{H}{2} \times \frac{W}{2} \times C_e}$ [S1]
    *   Output Semantic Features: $F_s \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4} \times C_e}$ [S1]

2.  **Semantic and Color Decoding:**
    $F_r$ and $F_s$ are decoded via distinct branches and up-sampled to the original resolution $H \times W$ [S1]. Scaled depth maps $D \in \mathbb{R}^{K \times \frac{H}{4} \times \frac{W}{4}}$ are incorporated into the semantic features to enhance geometric comprehension [S1].
    *   Output: $F_r' \in \mathbb{R}^{H \times W \times C_d}$ and $F_s' \in \mathbb{R}^{H \times W \times C_d}$ [S1]

3.  **Point-level Interaction Initialization:**
    Gaussian distribution centers $\mu_0 \in \mathbb{R}^M$ are initialized by unprojecting depth maps per pixel to 3D space using camera poses [S1]. If depth maps are unavailable, CasMVSNet predicts them [S1].
    *   Map $F_r'$ and $F_s'$ to $\mu_0$ as initial point features $V_i$ [S1].

4.  **Point-level Interaction Update:**
    To aggregate cross-view information, points are divided into local spatial units [S1]. For each point $x_i$, neighboring features within the unit are aggregated [S1].
    $$ V_i' = \Omega(V_i, \text{AvgPool}(\{V_l\}) \times \text{Dis}(x_i, x_l)) $$
    Where:
    *   $\{V_l\}$ is the collection of unit features corresponding to the $i$-th point [S1].
    *   $x_l$ is the center point of the unit [S1].
    *   $\text{AvgPool}$ is average pooling [S1].
    *   $\text{Dis}(x_i, x_l)$ is the distance from $x_i$ to the unit center $x_l$ [S1].
    *   $\Omega$ is the fusion function that incorporates aggregated neighboring features into $V_i$ [S1].

5.  **Gaussian Offset Prediction:**
    Predict offset probability $\hat{t} \in \mathbb{R}^M$ and offset distance $t \in \mathbb{R}^{M \times 3}$ from the aggregated features $V_i$ [S1]. This partitions Gaussians into two groups: those with offsets (moving into local space outside objects) and those without (staying on surfaces) [S1].

6.  **Gaussian Mean Update:**
    Update the Gaussian means $\mu_i$ using the predicted offsets [S1].
    $$ \mu_i = x_i + t_i \times \text{Mask}(\hat{t}_i) $$
    Where $\text{Mask}(\hat{t}_i)$ selects points with probability $> 0.5$ [S1]. Points with offsets create higher-quality images; others express fundamental geometry [S1].

7.  **Parameter Prediction:**
    From the final point features $V_i'$, predict the full set of Gaussian parameters for both color and semantic branches: scale $S$, rotation $R$, scale factor $s$, opacity $\alpha$, and color/semantic attributes [S1].

8.  **Rendering:**
    Render the image using standard alpha blending [S1].
    $$ \text{Render}(x, \theta, \phi) = \sum_{i \in \mathcal{N}} \alpha_i f_i(\theta, \phi) G_i(x) $$
    Where $G_i(x) = \exp\left(-\frac{1}{2} (x - \mu_i)^T \Sigma_i^{-1} (x - \mu_i)\right)$ and $\Sigma_i = R_i S_i S_i^T R_i^T$ [S1].

**Loss Functions:**
*   **Geometric Invariance Loss ($L_f$):** Supervises points *without* offsets to ensure they remain on the object surface [S1].
    $$ L_f = \frac{1}{K} \sum_{v=1}^K \text{smoothL1}(\text{project}(P_o, v), D_v) $$
    Where $P_o$ are Gaussian centers without offset, $\text{project}(P_o, v)$ is their projected depth in view $v$, and $D_v$ is the original depth [S1].
*   **Color Loss ($L_C$):**
    $$ L_C = \lambda_1 \text{MSE}(I_r, I_g) + \text{LPIPS}(I_r, I_g) $$
    Where $I_r$ is rendered RGB, $I_g$ is target RGB, and $\lambda_1$ is the MSE weight [S1].
*   **Semantic Loss ($L_S$):**
    $$ L_S = L_{\text{cross}}(M_r, \hat{M}_r) + \sum_{v=1}^K L_{\text{cross}}(M_v, \hat{M}_v) $$
    Where $M_r, \hat{M}_r$ are rendered/rendered-label semantics for unseen views, and $M_v, \hat{M}_v$ are semantic segmentation results from 2D multi-view encoding/labels [S1].
*   **Total Loss:**
    $$ \text{Loss} = L_C + L_S + \lambda_f L_f + L_D $$
    Where $\lambda_f$ is the weight for $L_f$, and $L_D$ is the depth loss (smooth L1) if depth estimation is used [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GSsplat:
    def __init__(self, K, H, W, M, Ce, Cd):
        self.K = K
        self.H = H
        self.W = W
        self.M = M
        self.Ce = Ce
        self.Cd = Cd
        self.lambda_1 = 10.0
        self.lambda_f = 0.2
        self.encoder = HybridEncoder(K, H, W, Ce)
        self.decoder_r = ColorDecoder(Ce, Cd)
        self.decoder_s = SemanticDecoder(Ce, Cd)
        self.point_interaction = PointLevelInteraction()
        self.offset_predictor = OffsetPredictor(Cd)
        self.param_predictor = ParamPredictor(Cd)

    def forward(self, images, poses, depths_gt=None):
        # 1. Multi-view Encoding
        Fr, Fs = self.encoder(images)
        # Fr: (K, H//2, W//2, Ce), Fs: (K, H//4, W//4, Ce)

        # 2. Semantic and Color Decoding
        D_scaled = F.interpolate(depths_gt, size=(self.H//4, self.W//4), mode='nearest') if depths_gt is not None else None
        Fr_prime = self.decoder_r(Fr)
        Fs_prime = self.decoder_s(Fs, D_scaled)
        # Fr_prime: (K, H, W, Cd), Fs_prime: (K, H, W, Cd)

        # 3. Point-level Interaction Initialization
        points_3d = unproject_pixels(poses, depths_gt)
        V_init = gather_features(Fr_prime, Fs_prime, points_3d)

        # 4. Point-level Interaction Update
        V_interacted = self.point_interaction(V_init, points_3d)

        # 5. Gaussian Offset Prediction
        t_hat, t_offset = self.offset_predictor(V_interacted)
        # t_hat: (M,), t_offset: (M, 3)

        # 6. Gaussian Mean Update
        mask = (t_hat > 0.5).float().unsqueeze(-1)
        mu = points_3d + t_offset * mask

        # 7. Parameter Prediction
        params = self.param_predictor(V_interacted)
        # params contains S, R, s, alpha, color_feat, semantic_feat

        # 8. Rendering
        img_color = render_gaussians(mu, params.S, params.R, params.s, params.alpha, params.color_feat, poses)
        img_semantic = render_gaussians(mu, params.S, params.R, params.s, params.alpha, params.semantic_feat, poses)

        return img_color, img_semantic, mu, t_hat, t_offset

    def compute_loss(self, img_color, img_semantic, mu, t_hat, t_offset,
                     target_color, target_semantic, poses, depths_gt, predicted_depths=None):
        # Color Loss
        mse_loss = F.mse_loss(img_color, target_color)
        lpips_loss = compute_lpips(img_color, target_color)
        Lc = self.lambda_1 * mse_loss + lpips_loss

        # Semantic Loss
        Ls = F.cross_entropy(img_semantic, target_semantic)
        for v in range(self.K):
            Ls += F.cross_entropy(img_semantic[v], target_semantic[v])

        # Geometric Invariance Loss
        no_offset_mask = (t_hat <= 0.5)
        Po = mu[no_offset_mask]
        Lf = 0
        for v in range(self.K):
            proj_d = project_depth(Po, poses[v])
            Lf += F.smooth_l1_loss(proj_d, depths_gt[v])
        Lf = Lf / self.K

        # Depth Loss
        Ld = F.smooth_l1_loss(predicted_depths, depths_gt) if predicted_depths is not None else torch.tensor(0.0)

        total_loss = Lc + Ls + self.lambda_f * Lf + Ld
        return total_loss

def unproject_pixels(poses, depths):
    # Standard pinhole camera unprojection
    K, H, W, _ = depths.shape
    inv_proj = torch.linalg.inv(poses)
    grid = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    y, x = grid[0].float(), grid[1].float()
    ones = torch.ones_like(y)
    hom_2d = torch.stack([x, y, ones], dim=-1).unsqueeze(0).repeat(K, 1, 1, 1)
    hom_3d = torch.bmm(hom_2d.view(K, -1, 3), inv_proj[:, :3, :].transpose(1, 2))
    points_3d = hom_3d[:, :, :3] / hom_3d[:, :, 3:]
    points_3d = points_3d * depths.view(K, H, W, 1)
    return points_3d.view(-1, 3)

def gather_features(Fr_prime, Fs_prime, points_3d):
    # Project 3D points to 2D image planes for each view
    # Interpolate features at projected coordinates
    # Aggregate features from multiple views if points are visible in multiple views
    K, H, W, Cd = Fr_prime.shape
    N = points_3d.shape[0]
    V_init = torch.zeros(N, 2 * Cd, device=points_3d.device)
    # Simplified feature gathering logic
    return V_init

class PointLevelInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, V, points):
        # Divide points into local units
        # Compute distances to unit centers
        # Aggregate neighbors using AvgPool
        # Return updated V
        return V

class OffsetPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc_prob = nn.Linear(dim, 1)
        self.fc_dist = nn.Linear(dim, 3)
        
    def forward(self, V):
        prob = torch.sigmoid(self.fc_prob(V))
        dist = self.fc_dist(V)
        return prob, dist

class ParamPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Predict S, R, s, alpha, color, semantic
        pass

def render_gaussians(mu, S, R, s, alpha, features, poses):
    # Standard 2D Gaussian splatting rasterization
    # Project 3D Gaussians to 2D image plane
    # Compute 2D covariance, opacity, and color/feature contribution
    # Alpha blend front-to-back
    return features

def compute_lpips(img1, img2):
    # Standard perceptual image patch similarity metric [G]
    return F.mse_loss(img1, img2)

class HybridEncoder(nn.Module):
    def __init__(self, K, H, W, Ce):
        super().__init__()
        self.K = K
        self.Ce = Ce
        # Shared shallow layers
        self.shared_conv = nn.Conv2d(3, Ce, kernel_size=3, stride=2, padding=1)
        # Semantic-specific deeper layers
        self.semantic_conv = nn.Conv2d(Ce, Ce, kernel_size=3, stride=2, padding=1)
        
    def forward(self, images):
        # images: (K, 3, H, W)
        x = self.shared_conv(images)
        Fr = x # (K, Ce, H//2, W//2)
        Fs = self.semantic_conv(x) # (K, Ce, H//4, W//4)
        return Fr, Fs

class ColorDecoder(nn.Module):
    def __init__(self, Ce, Cd):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(Ce, Cd, kernel_size=3, padding=1)
        
    def forward(self, Fr):
        x = self.up(Fr)
        x = self.up(x)
        return self.conv(x)

class SemanticDecoder(nn.Module):
    def __init__(self, Ce, Cd):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(Ce * 2, Cd, kernel_size=3, padding=1)
        
    def forward(self, Fs, D_scaled):
        x = self.up(Fs)
        x = self.up(x)
        if D_scaled is not None:
            x = torch.cat([x, D_scaled], dim=1)
        return self.conv(x)

def project_depth(points_3d, pose):
    # Standard perspective projection
    K, H, W, _ = points_3d.shape
    proj_matrix = pose[:, :3, :]
    hom_3d = torch.cat([points_3d, torch.ones_like(points_3d[..., :1])], dim=-1)
    hom_2d = torch.bmm(hom_3d.view(K, -1, 4), proj_matrix.transpose(1, 2))
    depth = hom_2d[:, :, 2]
    return depth
```

**Parameters:**
*   **N:** The number of source views (multi-view inputs) used for reconstruction [S1].
*   **$\lambda_1$ (MSE weight):** 10.0 [S1].
*   **$\lambda_f$ (Offset loss weight):** 0.2 [S1].
*   **Learning Rate:** $5 \times 10^{-4}$ [S1].
*   **Batch Size:** 2 (processing $2 \times K$ inputs per batch) [S1].
*   **Optimizer:** Adam [S1].
*   **Training Steps:** 60,000 steps with Ground Truth Depth; 100,000 steps with Depth Estimation [S1].
*   **Image Resolution:** $320 \times 240$ pixels [S1].

**Edge Cases and Pitfalls:**
*   **Insufficient Gaussian Representation:** Traditional 3DGS uses densification/pruning to handle complex scenes [S1]. GSsplat must rely on offset learning and point-level interaction to achieve similar quality without iterative optimization [S1].
*   **Light and Noise Effects:** Corresponding points in different views may differ in brightness and texture, making direct multi-view feature correlation challenging [S1].
*   **Feature Interference:** Simultaneously predicting color and semantic parameters in a single end-to-end network can cause mutual influence due to significant differences in their feature spaces [S1]. The hybrid network with distinct deep layers mitigates this [S1].
*   **Depth Unavailability:** If depth maps are not provided, CasMVSNet is used to predict them before initialization [S1].
*   **Geometric Redundancy:** In dense view reconstruction, Gaussians on geometric surfaces contribute redundantly [S1]. The offset learning module moves some Gaussians into local space outside objects to enrich representation [S1].

## Operating characteristics
*   **Time Complexity:** Feed-forward inference is significantly faster than iterative optimization methods like standard 3DGS, as it requires only one forward pass of the network [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Achieves state-of-the-art performance in novel-view semantic synthesis and holds the fastest feed-forward speed among multi-task rendering frameworks [S1].
*   **Strengths:** Generalizable to unseen scenes without per-scene training; supports both color and semantic rendering; efficient point-level interaction in 3D space [S1].
*   **Limitations:** Relies on accurate depth initialization; performance may degrade if depth estimation is poor; limited by the capacity of the feed-forward network to capture complex scene details compared to iterative optimization [S1].
*   **When to use:** When fast, generalizable novel-view synthesis with semantic understanding is required for unseen scenes [S1].

## Background
GSsplat was proposed by Feng Xiao, Hongbin Xu, Wanlin Liang, and Wenxiong Kang in 2025 [S1]. It extends the novel-view synthesis with semantic understanding to 3D Gaussian Splatting (3DGS), addressing the limitations of non-generalizable methods that require iterative training in each scene [S1]. The method builds on the principles of 3DGS, which models scenes as a set of learnable Gaussian functions, but replaces the adaptive density control (densification/pruning) with a learned offset and interaction mechanism [S1]. It differs from previous generalizable 3DGS methods like MVsplat, which only support color rendering, by integrating a semantic branch and using group-supervised learning for offset prediction [S1].

## Sources
[S1] GSsplat: Generalizable semantic Gaussian splatting for novel-view synthesis in 3D scenes., https://doi.org/10.1016/j.neunet.2026.109344, fetched 2026-10-26
