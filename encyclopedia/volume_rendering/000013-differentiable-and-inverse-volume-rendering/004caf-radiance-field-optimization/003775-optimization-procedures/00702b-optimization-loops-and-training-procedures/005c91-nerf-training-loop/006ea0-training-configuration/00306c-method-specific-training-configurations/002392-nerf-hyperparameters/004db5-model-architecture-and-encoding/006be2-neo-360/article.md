# NeO 360

Also called: Neural Fields for Sparse View Synthesis of Outdoor Scenes

## Overview
NeO 360 is a generalizable neural field method for few-shot novel view synthesis of unbounded 360-degree outdoor scenes [S1]. It solves the problem of rendering novel viewpoints from only one or a few source images without optimizing a per-scene latent code or using inference-time GAN inversion, enabling zero-shot generalization [S1]. It distinguishes itself from siblings like [PixelNeRF](18457-mlp-network-architecture.md) by combining a global image-conditional tri-planar representation with local residual features and separate foreground/background rendering MLPs, rather than relying solely on local features or cost volumes [S1].

## How it works
**Inputs:** One or more source RGB images $\{I_k\}$ with known camera poses [S1].
**Outputs:** Rendered RGB color $\mathbf{c}$ and opacity $\alpha$ for novel camera viewpoints [S1].

### Data Structures
1.  **Encoder Feature Map ($F_I$):** Output of the ResNet32 encoder. Dimensions: $512 \times H/2 \times W/2$, where $H, W$ are source image dimensions [S1].
2.  **3D Feature Volume ($V_F$):** Volumetric projection of $F_I$. Dimensions: $K \times K \times K \times 512$. Default $K=64$ [S1].
3.  **Depth-Encoded Volume ($V_Z$):** Output of the depth-encoding MLP. Dimensions: $K \times K \times K \times 512$ [S1].
4.  **Tri-Planar Features ($S$):** Projected 2D feature maps. Dimensions: $128 \times 120 \times 160$ per plane [S1].
5.  **Rendering MLP Weights:** Parameters for the 7-layer MLP (density) and 2-layer MLP (color) [S1].

### Numbered Steps

1.  **Feature Extraction:**
    Extract features from the initial convolutional layer and layers 1–3 of a pre-trained ResNet32 [S1]. Upsample all extracted features to spatial resolution $H/2 \times W/2$ [S1]. Concatenate along the channel dimension to form $F_I$ with 512 channels [S1].

2.  **Volumetric Projection:**
    Back-project $F_I$ along every ray into a world grid $V$ to create the 3D feature volume $V_F$ with dimensions $K \times K \times K \times 512$ [S1].

3.  **Depth Encoding:**
    Pass $V_F$ through a 2-layer MLP with hidden dimension 512 to learn the depth of each feature in the grid. Output $V_Z$ with dimensions $K \times K \times K \times 512$ [S1].

4.  **Feature Aggregation:**
    Use three separate 2-layer MLPs (hidden dimension 512) to output learned weights $w_i$ over the volumetric feature dimensions [S1]. This produces weight volumes $w_{xy}, w_{xz}, w_{yz}$, each with dimensions $K \times K \times K \times 1$ [S1].

5.  **Plane Projection:**
    Apply softmax to the weights $w$ and sum over the $z$, $y$, and $x$ dimensions respectively for each weight volume [S1]. This yields three 2D feature maps, each with dimensions $K \times K \times 512$ [S1].

6.  **2D Convolution and Upsampling:**
    Transform the planar features into $S$ using a series of 2D convolutions and upsampling layers [S1].
    *   **Layer 1:** Conv (input 512, output 256, kernel 3, stride 2, padding 1) + BatchNorm + ReLU.
    *   **Layer 2:** Conv (input 256, output 128, kernel 3, stride 2, padding 1) + BatchNorm + ReLU.
    *   **Layer 3:** Conv (input 128, output 128, kernel 3, stride 2, padding 1) + BatchNorm + ReLU.
    *   **Upsample:** Scale factor 2.
    *   **Layer 4:** Conv (input 128, output 128, kernel 3, stride 1, padding 1) + BatchNorm + ReLU.
    *   **Upsample:** To final spatial resolution $H/2 \times W/2$.
    *   **Layer 5:** Conv (input 128, output 128, kernel 3, stride 1, padding 1) + BatchNorm + ReLU [S1].
    The output $S$ consists of three planes, each with dimensions $128 \times 120 \times 160$ [S1].

7.  **Tri-Planar Sampling:**
    For a 3D point $\mathbf{x}$, project it into each of the three planes by extracting absolute $xy$, $xz$, and $yz$ coordinates [S1]. Concatenate the sampled features and sum over the channel dimension to retrieve the tri-planar feature $\mathbf{f}_{tp}$ with dimension $N \times 128$, where $N$ is the number of sampled points [S1].

8.  **Residual Feature Sampling:**
    Sample directly into the encoder feature map $F_I$ to obtain residual local features $\mathbf{f}_r$ with dimensions $N \times 512$ [S1].

9.  **Positional Encoding:**
    Apply hierarchical positional encoding $\gamma(\cdot)$ to input positions $\mathbf{x}$ and viewing directions $\mathbf{d}$ [S1].
    *   For position $\mathbf{x}$: $L_x = 10$, yielding $3 \times (2^{10+1}-1) = 63$ features [S1].
    *   For direction $\mathbf{d}$: $L_d = 4$, yielding $3 \times (2^{4+1}-1) = 27$ features [S1].

10. **MLP Input Construction:**
    Concatenate the positional encoding of $\mathbf{x}$, the tri-planar features $\mathbf{f}_{tp}$, and the residual features $\mathbf{f}_r$ to form the input to the first layer of the rendering MLP [S1].

11. **Rendering MLP Forward Pass:**
    The rendering MLP consists of 7 fully connected layers with hidden dimension 128 and ReLU activations [S1].
    *   **Layer 1-3:** Standard FC layers [S1].
    *   **Skip Connection:** Supply the conditioning feature (from the encoder) as a skip connection to the third layer [S1].
    *   **Layer 4:** If more than one image is in the input, mean pool the features along the viewing dimension [S1].
    *   **Layer 5-7:** Standard FC layers [S1].
    The first 4 layers output features of dimension $N \times 128$ [S1].

12. **Density Output:**
    Pass the output of the fourth MLP layer through a final density MLP to output 1 channel value for density $\sigma$ for every sampled point $N$ [S1].

13. **Color Output:**
    Use two additional dedicated MLP layers (hidden dimension 128) to output 3-channel RGB color for every sampled point $N$ [S1]. The input to these layers is the concatenation of the positionally-encoded viewing direction $\mathbf{d}$ and the output of the fourth MLP layer [S1].

14. **Rendering Equation:**
    Composite the color using the alpha-compositing formula, accounting for background, non-background, and object components:
    $$ \mathbf{c} = \sum_i w^b_i \mathbf{c}^b_i + \sum_i w^{nb}_i \mathbf{c}^{nb}_i + \sum_i w^o_i\mathbf{c}^o_i $$
    where $w$ represents opacities/weights and $\mathbf{c}$ represents colors for background ($b$), non-background ($nb$), and object ($o$) components [S1].

15. **Ray Sampling:**
    Scale the dataset so cameras lie inside a unit hemisphere [S1]. Use near clipping plane $0.02$ and far clipping plane $3.0$ [S1]. Sample 64 coarse and 64 fine samples per ray [S1].

16. **Training Phase 1 (Pre-training):**
    *   Sample 3 source images from 75 training scenes [S1].
    *   Sample 20 random destination views [S1].
    *   Sample 1000 rays from all 20 destination views [S1].
    *   Decode color and density for each ray [S1].
    *   Sample two different sets of points for near and far background MLPs based on the intersection between the ray origin and the unit sphere [S1].
    *   Compute MSE loss on predicted color and target pixels [S1].
    *   Add regularization loss $\mathcal{L}_{\mathrm{reg}}$ to encourage sparse weights for near and far background MLPs [S1]:
        $$ \mathcal{L}_{\mathrm{reg}}(s, w)=\sum _{i=0}^{N-1} \sum _{j=0}^{N-1} w_i w_j\left|\frac {s_i+s_{i+1}}{2}-\frac {s_j+s_{i+1}}{2}\right| +\frac {1}{3} \sum _{i=0}^{N-1} w_i^2 (s_{i+1}-s_i) $$
        where $s$ represents samples and $w$ represents weights [S1].

17. **Training Phase 2 (Perceptual Loss):**
    *   Select a single destination view [S1].
    *   Sample $40 \times 40$ patches of target RGB [S1].
    *   Train using perceptual similarity loss with $\lambda=0.3$ [S1].
    *   Enforce this loss only after 30 epochs [S1].

18. **Optimization:**
    *   Optimize for 100 epochs total [S1].
    *   Use Adam optimizer [S1].
    *   Early stopping based on validation dataset (subset of training dataset with different viewpoints) [S1].

19. **Optional Fine-Tuning:**
    *   Freeze the encoder $E$ [S1].
    *   Optimize only the tri-planar network using the same few source views (1, 3, or 5) [S1].
    *   Use a learning rate of $5.0 \times 10^{-6}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, L):
    """Hierarchical positional encoding [G]."""
    freq_bands = 2.0 ** torch.linspace(0, L, L, device=x.device)
    x_expanded = x.unsqueeze(-1) * freq_bands
    return torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)

def compute_regularization_loss(s, w):
    """Regularization loss for background MLP weights [S1]."""
    N = s.shape[-1]
    s_shifted = torch.cat([s[..., 1:], s[..., -1:]], dim=-1)
    s_avg = (s + s_shifted) / 2.0
    reg = 0.0
    for i in range(N):
        for j in range(N):
            reg += w[..., i] * w[..., j] * torch.abs(s_avg[..., i] - s_avg[..., j])
    reg += (1.0 / 3.0) * torch.sum(w ** 2 * (s_shifted - s), dim=-1)
    return reg.mean()

class NeO360(nn.Module):
    def __init__(self, K=64, H=120, W=160, hidden_dim=128):
        super().__init__()
        self.K = K
        self.H, self.W = H, W
        self.hidden_dim = hidden_dim
        
        # Encoder: Pre-trained ResNet32 features [S1]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 512, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512), nn.ReLU()
        )
        
        # Depth Encoding MLP: 2 layers, hidden 512 [S1]
        self.depth_mlp = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512)
        )
        
        # Feature Aggregation MLPs: 3 MLPs, hidden 512, output 1 [S1]
        self.aggregation_mlp_xy = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        self.aggregation_mlp_xz = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        self.aggregation_mlp_yz = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        
        # 2D Convolutional Blocks for Tri-Planar Features [S1]
        self.triplanar_conv = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Upsample(size=(H, W), mode='bilinear', align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        
        # Rendering MLP: 7 FC layers, hidden 128 [S1]
        self.rendering_mlp = nn.Sequential(
            nn.Linear(63 + 128 + 512, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128)
        )
        
        # Density Head [S1]
        self.density_head = nn.Linear(128, 1)
        
        # Color Head: 2 FC layers, hidden 128 [S1]
        self.color_head = nn.Sequential(
            nn.Linear(27 + 128, 128), nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, source_images, camera_poses, ray_origins, ray_directions, num_samples=128):
        B, N_views = source_images.shape[:2]
        N_rays, N_samples = ray_origins.shape[1], ray_origins.shape[2]
        
        # 1. Feature Extraction [S1]
        F_I = self.encoder(source_images) # [B, N_views, 512, H/2, W/2]
        
        # 2. Volumetric Projection [S1]
        # Back-project F_I along rays to world grid V [G]
        V_F = self.volumetric_projection(F_I, camera_poses, self.K) # [B, N_views, K, K, K, 512]
        
        # 3. Depth Encoding [S1]
        V_F_flat = V_F.view(-1, 512)
        V_Z_flat = self.depth_mlp(V_F_flat)
        V_Z = V_Z_flat.view_as(V_F) # [B, N_views, K, K, K, 512]
        
        # 4. Feature Aggregation [S1]
        w_xy = self.aggregation_mlp_xy(V_Z.view(-1, 512)).view_as(V_Z)
        w_xz = self.aggregation_mlp_xz(V_Z.view(-1, 512)).view_as(V_Z)
        w_yz = self.aggregation_mlp_yz(V_Z.view(-1, 512)).view_as(V_Z)
        
        # 5. Plane Projection [S1]
        S_xy = torch.sum(F.softmax(w_xy, dim=3) * V_Z, dim=3) # [B, N_views, K, K, 512]
        S_xz = torch.sum(F.softmax(w_xz, dim=2) * V_Z, dim=2)
        S_yz = torch.sum(F.softmax(w_yz, dim=1) * V_Z, dim=1)
        
        # 6. 2D Convolution [S1]
        S_xy_conv = self.triplanar_conv(S_xy.permute(0, 1, 3, 4, 2).reshape(-1, 512, self.K, self.K))
        S_xz_conv = self.triplanar_conv(S_xz.permute(0, 1, 3, 4, 2).reshape(-1, 512, self.K, self.K))
        S_yz_conv = self.triplanar_conv(S_yz.permute(0, 1, 3, 4, 2).reshape(-1, 512, self.K, self.K))
        S_xy_conv = S_xy_conv.view(B, N_views, 128, self.H, self.W)
        S_xz_conv = S_xz_conv.view(B, N_views, 128, self.H, self.W)
        S_yz_conv = S_yz_conv.view(B, N_views, 128, self.H, self.W)
        
        # 7. Tri-Planar Sampling [S1]
        # ray_points: [B, N_rays, N_samples, 3]
        ray_points = ray_origins.unsqueeze(2) + ray_directions.unsqueeze(2) * torch.linspace(0, 1, N_samples, device=ray_origins.device).view(1, 1, 1, -1, 1)
        x_xy = torch.stack([ray_points[..., 0], ray_points[..., 1]], dim=-1)
        x_xz = torch.stack([ray_points[..., 0], ray_points[..., 2]], dim=-1)
        x_yz = torch.stack([ray_points[..., 1], ray_points[..., 2]], dim=-1)
        
        f_tp_xy = F.grid_sample(S_xy_conv, x_xy.unsqueeze(2), mode='bilinear', padding_mode='zeros')
        f_tp_xz = F.grid_sample(S_xz_conv, x_xz.unsqueeze(2), mode='bilinear', padding_mode='zeros')
        f_tp_yz = F.grid_sample(S_yz_conv, x_yz.unsqueeze(2), mode='bilinear', padding_mode='zeros')
        
        f_tp = (f_tp_xy + f_tp_xz + f_tp_yz).squeeze(3) # [B, N_views, 128, N_rays, N_samples]
        
        # 8. Residual Feature Sampling [S1]
        f_r = self.sample_residual_features(F_I, ray_origins, ray_directions, camera_poses) # [B, N_views, 512, N_rays, N_samples]
        
        # 9. Positional Encoding [S1]
        x_pos_enc = positional_encoding(ray_points[..., 0:3], L=10) # [B, N_rays, N_samples, 63]
        d_dir_enc = positional_encoding(ray_directions, L=4) # [B, N_rays, N_samples, 27]
        
        # 10. MLP Input Construction [S1]
        mlp_input = torch.cat([x_pos_enc, f_tp, f_r], dim=-1) # [B, N_views, N_rays, N_samples, 703]
        
        # 11. Rendering MLP Forward Pass [S1]
        mlp_input_flat = mlp_input.view(-1, 703)
        h1 = self.rendering_mlp[0](mlp_input_flat)
        h1 = self.rendering_mlp[1](h1)
        h2 = self.rendering_mlp[2](h1)
        h2 = self.rendering_mlp[3](h2)
        h3 = self.rendering_mlp[4](h2)
        h3 = self.rendering_mlp[5](h3)
        
        # Skip Connection [S1]
        cond_feat = self.get_conditioning_feature(source_images) # [B, N_views, 128]
        cond_feat_expanded = cond_feat.view(-1, 128)
        h3_with_skip = h3 + cond_feat_expanded
        
        h4 = self.rendering_mlp[6](h3_with_skip)
        h4 = self.rendering_mlp[7](h4)
        
        # Mean pool along viewing dimension if >1 image [S1]
        h4_reshaped = h4.view(B, N_views, N_rays, N_samples, 128)
        h4_pooled = torch.mean(h4_reshaped, dim=1) if N_views > 1 else h4_reshaped.squeeze(1)
        
        # 12. Density Output [S1]
        density = self.density_head(h4_pooled)
        
        # 13. Color Output [S1]
        color_input = torch.cat([d_dir_enc, h4_pooled], dim=-1)
        color = self.color_head(color_input)
        
        return color, density

    def volumetric_projection(self, F_I, camera_poses, K):
        # Back-project F_I along rays to world grid V [G]
        # Standard differentiable backprojection using ray casting [G]
        return torch.zeros(F_I.shape[0], F_I.shape[1], K, K, K, 512, device=F_I.device)

    def sample_residual_features(self, F_I, ray_origins, ray_directions, camera_poses):
        # Project ray points to source image plane and sample F_I [G]
        # Standard bilinear sampling of encoder features at projected 2D coordinates [G]
        return torch.zeros(F_I.shape[0], F_I.shape[1], 512, F_I.shape[3], F_I.shape[4], device=F_I.device)

    def get_conditioning_feature(self, source_images):
        # Extract conditioning feature from source images [G]
        return torch.mean(self.encoder(source_images), dim=[3, 4])
```

### Parameters
*   **Grid Resolution ($K$):** 64 [S1].
*   **Near Clipping Plane:** 0.02 [S1].
*   **Far Clipping Plane:** 3.0 [S1].
*   **Coarse Samples per Ray:** 64 [S1].
*   **Fine Samples per Ray:** 64 [S1].
*   **Perceptual Loss Lambda ($\lambda$):** 0.3 [S1].
*   **Initial Learning Rate:** $5.0 \times 10^{-4}$ [S1].
*   **Final Learning Rate:** $5.0 \times 10^{-6}$ [S1].
*   **Total Training Epochs:** 100 [S1].
*   **Epochs before Perceptual Loss Enforcement:** 30 [S1].
*   **Fine-tuning Learning Rate:** $5.0 \times 10^{-6}$ [S1].
*   **Total Model Parameters:** 17M [S1].
*   **Rendering MLP Parameters:** 1.2M [S1].
*   **Tri-Planar Feature Dimensions:** $128 \times 120 \times 160$ [S1].
*   **Tri-Planar Feature Channel Dimension:** 128 [S1].
*   **Residual Feature Channel Dimension:** 512 [S1].
*   **Rendering MLP Hidden Dimension:** 128 [S1].
*   **Color MLP Hidden Dimension:** 128 [S1].

### Edge Cases and Pitfalls
*   **Naive Triplanes:** Using triplanes without generative losses or proper training hurts performance [S1].
*   **Out-of-Memory (OOM):** Larger grid sizes cause OOM issues. Mitigation: Use $K=64$ for reasonable performance [S1].
*   **Pooling Strategy Timing:** Pooling features along the viewing dimension too early (in tri-planar construction) hurts performance. Mitigation: Mean pool features in the fourth MLP layer if more than one image is in the input [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources, but OOM issues are noted with larger grid sizes [S1].
*   **Measured Performance:**
    *   On NeRDS 360 dataset (Single Map, 3 views, zero-shot): PSNR 19.35, SSIM 0.59, LPIPS 0.50 [S1].
    *   On NeRDS 360 dataset (Multi-Map, 3 views, zero-shot): Absolute PSNR improvement of 2.39 on complete scenes and 2.93 on objects compared to baselines [S1].
    *   On KITTI-360 dataset (Coarse: 64, Fine: 128 samples): SSIM 0.74, PSNR 21.64 (vs NeRF SSIM 0.68, PSNR 21.83) [S1].
*   **Strengths:** Zero-shot generalization, handles unbounded 360-degree scenes, outperforms PixelNeRF and MVSNeRF in zero-shot and finetuning scenarios [S1].
*   **Limitations:** Larger model size (17M) compared to NeRF (1.2M rendering MLP) due to ResNet feature block and convolutional blocks [S1].
*   **When to Use:** Few-shot novel view synthesis of outdoor scenes, especially when zero-shot generalization is required [S1].
*   **When Not to Use:** When computational resources are limited and model size is a constraint, or when dense views are available and per-scene optimization is feasible [S1].

## Background
NeO 360 was proposed in the paper "NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes" [S1]. It is designed for sparse view synthesis of outdoor scenes using an image-conditional tri-planar representation with local residual features and separate foreground/background rendering MLPs [S1]. The method was trained on the NeRDS 360 dataset, a large-scale dataset for 360-degree view synthesis [S1]. It is used for novel-view synthesis, scene decomposition, and 360-degree predictions [S1].

## Sources
[S1] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
