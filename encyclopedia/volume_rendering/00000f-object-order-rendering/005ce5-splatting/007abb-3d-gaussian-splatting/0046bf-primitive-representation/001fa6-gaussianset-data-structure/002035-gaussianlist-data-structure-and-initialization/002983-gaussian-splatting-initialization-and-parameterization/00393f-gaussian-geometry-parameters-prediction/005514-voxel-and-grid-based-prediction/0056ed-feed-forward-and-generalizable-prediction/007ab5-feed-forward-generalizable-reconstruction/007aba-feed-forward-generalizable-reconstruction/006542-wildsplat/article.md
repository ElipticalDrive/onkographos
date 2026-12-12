# WildSplat


## Overview
WildSplat is a feedforward 3D Gaussian Splatting framework designed for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images [S1]. It solves the problem of inconsistent photometric conditions (e.g., varying weather, lighting, or time of day) by explicitly decoupling geometry from appearance, allowing the model to reconstruct a consistent 3D structure while rendering it under the appearance of a designated reference image [S1]. Unlike optimization-based methods that require precomputed poses and dense inputs, or existing feedforward methods that assume photometric consistency, WildSplat operates in a single forward pass on sparse, unposed inputs [S1].

## How it works
**Inputs and Outputs:**
The model takes a set of $N$ context images $\{I_i\}_{i=1}^N$ and a single reference image $I_{ref}$ [S1]. It outputs:
1.  A set of 3D Gaussian primitives $\mathcal{G}$ with positions $\mu \in \mathbb{R}^{G \times 3}$, rotations $q \in \mathbb{R}^{G \times 4}$, scales $s \in \mathbb{R}^{G \times 3}$, and opacities $\alpha \in \mathbb{R}^G$, where $G$ is the number of Gaussians [S1].
2.  Conditioned spherical harmonics coefficients $\mathcal{C}_{ref} \in \mathbb{R}^{G \times 3 \times (k+1)}$ of degree $k$, conditioned on $I_{ref}$ [S1].
3.  Camera poses $\{p_i\}$ for the context images [S1].

**Data Structures:**
*   **Patch Tokens:** $T_i^{(0)} = E_{geo}(I_i) \in \mathbb{R}^{P \times D}$, where $P$ is the number of patches and $D$ is the feature dimension [S1].
*   **Camera Tokens:** Learnable tokens $C_i \in \mathbb{R}^{5 \times D}$ concatenated with patch tokens [S1].
*   **Content Features:** Aggregated multi-scale representations $\mathbf{F}_{content}$ extracted from the geometry branch, serving as the geometric scaffold [S1].
*   **Reference Tokens:** $T_{ref} \in \mathbb{R}^{P_a \times D}$, local dense appearance tokens from the reference image, where $P_a$ is the number of patches [S1].
*   **Global Descriptor:** $T_{[CLS]}$, the global descriptor from the transformer encoder [S1].

**Algorithm Steps:**

1.  **Geometry Branch (Appearance-Invariant Structure):**
    *   Process each context image $I_i$ independently using a DINOv2-based geometry encoder $E_{geo}$ to obtain initial patch tokens $T_i^{(0)}$ [S1].
    *   Concatenate learnable camera tokens $C_i$ with $T_i^{(0)}$ [S1].
    *   Refine the combined tokens through $L$ alternating attention blocks to get $T_i^{(k)}$ and $C_i^{(k)}$ [S1].
    *   Extract and aggregate multi-scale representations from a subset of transformer layers $\mathcal{K} = \{l_1, \dots, l_K\}$ to form the content features $\mathbf{F}_{content}$ [S1].
    *   Predict Gaussian geometry $\mathcal{G}$ and camera poses $\{p_i\}$ from the refined features [S1].

2.  **Appearance Branch (Target Appearance Injection):**
    *   Extract features from the reference image $I_{ref}$ to obtain reference tokens $T_{ref}$ [S1].
    *   **Global Pre-modulation:** To prevent the original photometric properties of $\mathbf{F}_{content}$ from interfering with the target appearance, decode $T_{[CLS]}$ using an AdaLN-Zero layer into scale $\gamma$, shift $\beta$, and adaptive gating $\eta$ [S1]. Modulate the content features:
        $$ \tilde{\mathbf{T}}_i^{(k)} = \gamma \odot \mathbf{F}_{content} + \beta $$
        [S1].
    *   **Cross-Attention:** Use the modulated content features $\tilde{\mathbf{T}}_i^{(k)}$ as queries ($Q$) and the reference tokens $T_{ref}$ as keys ($K$) and values ($V$) to aggregate condition-specific appearance details [S1].
    *   Decode the attended features to produce the conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$ [S1].

3.  **Conditioned Rasterization:**
    *   Render novel views using tile-based differentiable rasterization $\mathcal{R}$ of 3D Gaussian Splatting [S1]:
        $$ \{\hat{I}_i\} = \mathcal{R}(\mathcal{G}, \mathcal{C}_{ref}, \{p_i\}) $$
        where $\{\hat{I}_i\}$ are the predicted outputs [S1].

4.  **Geometry-Guided View Sampling (Training Data Selection):**
    *   Construct an overlap matrix $S$ and a scale matrix $R$ using Structure-from-Motion (SfM) points [S1].
    *   Filter valid view pairs where $S \ge \tau_s$ and $R \ge \tau_r$ [S1].
    *   Select starting rows $C$ where the sum of valid columns $> \tau_n$ [S1].
    *   Initialize a queue with a uniform sample from $C$ [S1]. Iteratively pop a view $u$, sample up to $K$ neighbors from valid unvisited views, push to the queue, and add to the index set $\mathcal{I}$ until $N$ views are selected [S1].

5.  **Joint Multi-Reference Supervision:**
    *   Randomly sample $M$ images $\{I_m\}$ from the batch as target references [S1].
    *   Extract conditioned appearance $\{\mathcal{C}_{ref,m}\}$ for each reference [S1].
    *   Render images $\{\hat{I}_m\}$ conditioned on their respective appearance [S1].
    *   Apply color jittering to input images and random cropping to references prior to feature extraction to prevent appearance leakage [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class WildSplat:
    def __init__(self, num_gaussians, num_layers, feature_dim, num_patches, num_ref_patches):
        self.num_gaussians = num_gaussians
        self.num_layers = num_layers
        self.feature_dim = feature_dim
        self.num_patches = num_patches
        self.num_ref_patches = num_ref_patches

        # Geometry Encoder (DINOv2-based feature extractor)
        self.geo_encoder = nn.Sequential(
            nn.Conv2d(3, feature_dim, 7, 4, 3),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, 3, 2, 1),
            nn.GELU()
        )

        # Learnable Camera Tokens
        self.camera_tokens = nn.Parameter(torch.randn(5, feature_dim))

        # Attention Blocks
        self.attention_blocks = nn.ModuleList([
            AttentionBlock(feature_dim) for _ in range(num_layers)
        ])

        # Multi-scale Aggregation (simplified to linear projection)
        self.aggregation = nn.Linear(feature_dim, feature_dim)

        # Appearance Encoder
        self.appearance_encoder = nn.Sequential(
            nn.Conv2d(3, feature_dim, 7, 4, 3),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, 3, 2, 1),
            nn.GELU()
        )

        # AdaLN-Zero Layer
        self.adaln_zero = AdaLNZero(feature_dim)

        # Cross-Attention
        self.cross_attn = CrossAttention(feature_dim)

        # Heads
        self.geo_head = GaussianHead(num_gaussians, feature_dim)
        self.pose_head = PoseHead(feature_dim)
        self.color_head = ColorHead(num_gaussians, feature_dim)

    def forward(self, context_images, ref_image):
        N = context_images.shape[0]
        # 1. Geometry Branch
        patch_tokens_list = []
        for i in range(N):
            # E_geo(I_i) -> (P, D)
            tokens = self.geo_encoder(context_images[i]).flatten(1)
            patch_tokens_list.append(tokens)

        refined_tokens_list = []
        refined_camera_tokens_list = []

        for i in range(N):
            tokens = patch_tokens_list[i]
            combined = torch.cat([tokens, self.camera_tokens], dim=0)
            for block in self.attention_blocks:
                combined = block(combined)
            patch_tokens = combined[:self.num_patches]
            camera_tokens = combined[self.num_patches:]
            refined_tokens_list.append(patch_tokens)
            refined_camera_tokens_list.append(camera_tokens)

        content_features = torch.stack(refined_tokens_list, dim=0) # (N, P, D)
        content_features = self.aggregation(content_features)

        geometry = self.geo_head(content_features)
        poses = self.pose_head(torch.stack(refined_camera_tokens_list, dim=0))

        # 2. Appearance Branch
        ref_tokens = self.appearance_encoder(ref_image).flatten(1) # (Pa, D)

        # T[CLS] assumed as first token
        t_cls = content_features[:, 0, :] # (N, D)

        gamma, beta, eta = self.adaln_zero(t_cls) # (N, D)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        modulated_features = gamma * content_features + beta

        attended_features = self.cross_attn(modulated_features, ref_tokens, ref_tokens)
        c_ref = self.color_head(attended_features)

        # 3. Rasterization
        rendered_images = rasterize_3dgs(geometry, c_ref, poses)

        return rendered_images, geometry, c_ref, poses

    def compute_loss(self, rendered_images, ground_truth_images, poses, gt_poses):
        l_mse = F.mse_loss(rendered_images, ground_truth_images)
        l_ssim = ssim_loss(rendered_images, ground_truth_images)
        l_lpips = lpips_loss(rendered_images, ground_truth_images)
        l_rgb = 1.0 * l_mse + 0.05 * l_ssim + 0.05 * l_lpips
        l_pose = pose_distillation_loss(poses, gt_poses)
        total_loss = l_rgb + 10.0 * l_pose
        return total_loss

# Helper definitions
class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))
    def forward(self, x):
        x = self.norm1(x + self.attn(x, x, x)[0])
        x = self.norm2(x + self.ffn(x))
        return x

class AdaLNZero(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 3)
    def forward(self, x):
        gamma, beta, eta = self.linear(self.silu(x)).chunk(3, dim=-1)
        return gamma, beta, eta

class CrossAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
    def forward(self, query, key, value):
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        attn = F.softmax(q @ k.transpose(-2, -1) / (query.shape[-1]**0.5), dim=-1)
        out = attn @ v
        return self.out_proj(out)

class GaussianHead(nn.Module):
    def __init__(self, num_gaussians, dim):
        super().__init__()
        self.num_gaussians = num_gaussians
        self.fc = nn.Linear(dim, num_gaussians * (3 + 4 + 3 + 1))
    def forward(self, features):
        B, P, D = features.shape
        x = features.mean(dim=1)
        params = self.fc(x).reshape(B, self.num_gaussians, -1)
        mu = params[..., :3]
        q = params[..., 3:7]
        s = params[..., 7:10]
        alpha = params[..., 10:11]
        return {'mu': mu, 'q': q, 's': s, 'alpha': alpha}

class PoseHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 7) # 3 pos + 4 quat
    def forward(self, camera_tokens):
        return self.fc(camera_tokens.mean(dim=1))

class ColorHead(nn.Module):
    def __init__(self, num_gaussians, dim):
        super().__init__()
        self.fc = nn.Linear(dim, num_gaussians * 3 * 4) # k=3 -> 4 coeffs
    def forward(self, features):
        B, P, D = features.shape
        x = features.mean(dim=1)
        return self.fc(x).reshape(B, self.num_gaussians, 3, 4)

def rasterize_3dgs(geometry, c_ref, poses):
    # Tile-based differentiable rasterization of 3D Gaussians
    # Returns rendered images matching input resolution
    return torch.zeros_like(poses) # Placeholder for rasterizer output shape

def ssim_loss(img1, img2):
    return torch.tensor(0.0) # Standard SSIM implementation

def lpips_loss(img1, img2):
    return torch.tensor(0.0) # Standard LPIPS implementation

def pose_distillation_loss(poses, gt_poses):
    return F.mse_loss(poses, gt_poses)
```

**Parameters:**
*   $\lambda_1 = 10$ (pose loss weight) [S1].
*   $\lambda_2 = 1.0$ (MSE loss weight) [S1].
*   $\lambda_3 = 0.05$ (SSIM loss weight) [S1].
*   $\lambda_4 = 0.05$ (LPIPS loss weight) [S1].
*   Thresholds $\tau_s, \tau_r, \tau_n$ for view sampling are predefined [S1].

**Edge Cases and Pitfalls:**
*   **Varying Focal Lengths:** Standard sampling relying on camera extrinsics fails on in-the-wild datasets with varying focal lengths, where minor pose shifts alter captured content. Mitigated by overlap-based sampling using SfM points [S1].
*   **Photometric Interference:** Content features from the geometry branch retain original photometric properties, potentially interfering with target appearance conditioning. Mitigated by global pre-modulation using AdaLN-Zero to shift features into the target appearance domain [S1].
*   **Appearance Leakage:** To prevent appearance leakage and ensure geometry remains illumination-agnostic, color jittering is applied to input images and random cropping to references prior to feature extraction [S1].

## Operating characteristics
*   **Time Complexity:** Single forward pass, enabling real-time novel view synthesis without per-scene optimization [S1].
*   **Memory Complexity:** Depends on the number of Gaussians $G$ and the number of context images $N$. The model stores $G$ Gaussians and their SH coefficients [S1].
*   **Measured Performance:**
    *   On MegaScenes with 12 views: PSNR 19.20, SSIM 0.683, LPIPS 0.210 [S1].
    *   On Phototourism with 12 views: PSNR 21.47, SSIM 0.788, LPIPS 0.137 [S1].
*   **Strengths:** Handles sparse, unposed, in-the-wild images; decouples geometry and appearance; no per-scene optimization required [S1].
*   **Limitations:** Performance may degrade if the reference image appearance is significantly different from the context images in ways not captured by the training data; relies on SfM points for view sampling which may be noisy in very sparse settings [S1].
*   **When to Use:** When fast, appearance-conditioned novel view synthesis is needed from sparse, unposed, in-the-wild image collections [S1].
*   **When Not to Use:** When high-precision geometric reconstruction is required without appearance conditioning, or when dense, calibrated inputs are available and optimization-based methods are feasible [S1].

## Background
WildSplat was introduced by X. Zhang et al. in 2024 [S1]. It is the first feedforward 3D Gaussian Splatting framework capable of appearance-conditioned novel-view synthesis for unposed in-the-wild images [S1]. The method addresses the limitations of existing feedforward frameworks that struggle to disentangle 3D geometry from illumination changes in in-the-wild photo collections [S1]. It builds on the VGGT-like architecture [32] and DINOv2 [23] for feature extraction, and uses AdaLN-Zero [24] for modulation [S1]. The training data includes DL3DV [16] for geometric priors and MegaScenes [30] and MegaDepth [15] for diverse appearance [S1].

## Sources
[S1] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
