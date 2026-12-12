# NeO 360

Also called: Neural Fields for Sparse View Synthesis of Outdoor Scenes

## Overview
NeO 360 is a generalizable neural field method designed for few-shot novel view synthesis of unbounded, 360-degree outdoor scenes [S1]. Unlike standard NeRF which optimizes a latent code per scene, NeO 360 operates in a zero-shot manner, taking one or a few input images to render novel viewpoints without inference-time GAN inversion or per-scene latent optimization [S1]. It distinguishes itself by combining image-conditional tri-planar global features with local residual features, enabling strong scene priors for sparse view inputs [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $V$ source images (typically 1, 3, or 5) with known camera poses.
*   **Outputs:** RGB color $\mathbf{c}$ and volume density $\sigma$ for sampled points along rays.

**Data Structures:**
1.  **Encoder Feature Map ($F_I$):** Output of the ResNet32 encoder, dimensions $512 \times H/2 \times W/2$.
2.  **3D Feature Volume ($V_F$):** Volumetric projection of $F_I$, dimensions $K \times K \times K \times 512$. Default $K=64$ [S1].
3.  **Depth-Encoded Volume ($V_Z$):** Output of depth-encoding MLP, dimensions $K \times K \times K \times 512$ [S1].
4.  **Tri-Planar Features ($S$):** Three 2D feature maps, each $128 \times 120 \times 160$ (spatial) $\times 128$ (channels) [S1].
5.  **Rendering MLP:** 7 fully-connected layers, hidden dimension 128 [S1].

**Algorithm Steps:**

1.  **Encoder Feature Extraction:**
    Extract features from the initial convolutional layer and layers 1–3 of a pre-trained ResNet32 [S1]. Upsample all to spatial resolution $H/2 \times W/2$ and concatenate along the channel dimension to form $F_I$ ($512 \times H/2 \times W/2$) [S1].

2.  **Volumetric Projection:**
    Back-project $F_I$ along every ray into a world grid $V$ to create the 3D feature volume $V_F$ with dimensions $K \times K \times K \times 512$ [S1].

3.  **Depth Encoding:**
    Pass $V_F$ through a 2-layer MLP (hidden dim 512) to learn the depth of each feature, outputting $V_Z$ ($K \times K \times K \times 512$) [S1].

4.  **Feature Aggregation (Tri-Planar Construction):**
    Use three separate 2-layer MLPs (hidden dim 512) to output learned weights $w_{xy}, w_{xz}, w_{yz}$, each of size $K \times K \times K \times 1$ [S1].
    Apply softmax and sum over the $z, y,$ and $x$ dimensions respectively to obtain three 2D feature maps of size $K \times K \times 512$ [S1].

5.  **2D Convolutional Refinement:**
    Transform the planar features to spatial resolution $H/2 \times W/2$ and channel dimension 128 using a series of convolutions and upsampling [S1]:
    *   Conv 1: $512 \to 256$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Conv 2: $256 \to 128$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Conv 3: $128 \to 128$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Upsample by scale 2.
    *   Conv 4: $128 \to 128$ channels, kernel 3, stride 1, padding 1, followed by BatchNorm and ReLU.
    *   Upsample to $H/2 \times W/2$.
    *   Conv 5: $128 \to 128$ channels, kernel 3, stride 1, padding 1, followed by BatchNorm and ReLU.
    The output is the tri-planar feature set $S$ [S1].

6.  **Tri-Planar and Residual Sampling:**
    For a 3D point $\mathbf{x}$:
    *   Project $\mathbf{x}$ onto the three planes (absolute $xy, xz, yz$ coordinates).
    *   Concatenate and sum over the channel dimension to retrieve tri-planar feature $\mathbf{f}_{tp}$ ($N \times 128$) [S1].
    *   Sample into $F_I$ to get residual local feature $\mathbf{f}_r$ ($N \times 512$) [S1].

7.  **Rendering MLP Forward Pass:**
    *   Apply hierarchical positional encoding $\gamma(\cdot)$ to position $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].
    *   Concatenate $\mathbf{x}$, $\mathbf{f}_{tp}$, and $\mathbf{f}_r$ as input to the first layer of the Rendering MLP [S1].
    *   Supply the conditioning feature (from the encoder) as a skip connection to the third layer [S1].
    *   If multiple images are input, mean pool features along the viewing dimension in the fourth MLP layer [S1].
    *   The first 4 layers output features of size $N \times 128$ [S1].
    *   **Density:** A final density MLP outputs 1 channel value for each point [S1].
    *   **Color:** Two additional dedicated MLP layers (hidden dim 128) output 3-channel color $\mathbf{c}$, conditioned on $\gamma(\mathbf{d})$ and the output of the fourth MLP layer [S1].

8.  **Ray Sampling:**
    Scale dataset so cameras lie inside a unit hemisphere. Use near plane $0.02$ and far plane $3.0$ [S1]. Sample 64 coarse and 64 fine samples per ray [S1].

9.  **Background Modeling:**
    Sample two different sets of points for near and far background MLPs based on the intersection between the ray origin and the unit sphere [S1].

10. **Rendering Equation:**
    Composite color using:
    $$
    \mathbf{c} = \sum_i w^b_i \mathbf{c}^b_i + \sum_i w^{nb}_i \mathbf{c}^{nb}_i + \sum_i w^o_i\mathbf{c}^o_i
    $$
    where $b$ denotes background, $nb$ denotes near-background, and $o$ denotes object/foreground [S1].

11. **Regularization Loss:**
    Apply regularization to encourage sparse weights for near and far background MLPs:
    $$
    \mathcal{L}_{\mathrm{reg}}(s, w)=\sum _{i=0}^{N-1} \sum _{j=0}^{N-1} w_i w_j\left|\frac {s_i+s_{i+1}}{2}-\frac {s_j+s_{i+1}}{2}\right| +\frac {1}{3} \sum _{i=0}^{N-1} w_i^2 (s_{i+1}-s_i)
    $$
    where $s$ represents samples and $w$ represents weights [S1].

**Training Procedure:**
1.  **Phase 1:** Sample 3 source images from training scenes. Sample 20 random destination views. Sample 1000 rays from these views. Decode color and density. Optimize using MSE loss on predicted color and target pixels, plus $\mathcal{L}_{\mathrm{reg}}$ [S1].
2.  **Phase 2:** Select a single destination view. Sample $40 \times 40$ patches of target RGB. Train using perceptual similarity loss with $\lambda=0.3$. Enforce only after 30 epochs [S1].
3.  **Optimization:** Optimize for 100 epochs total. Use Adam optimizer. Initial LR $5.0 \times 10^{-4}$. Ramp-up from $5.0 \times 10^{-5}$ to $5.0 \times 10^{-4}$, then exponential decrease to final LR $5.0 \times 10^{-6}$ [S1].
4.  **Optional Fine-Tuning:** Freeze encoder $E$. Optimize only the tri-planar network using source views (1, 3, or 5) with LR $5.0 \times 10^{-6}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NeO360:
    def __init__(self, K=64, H=240, W=320):
        # Encoder: ResNet32 features
        self.encoder = ResNet32Encoder()
        
        # Volumetric Projection: Back-project FI to VF
        # Dimensions: K x K x K x 512
        self.K = K
        
        # Depth Encoding MLP
        self.depth_mlp = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )
        
        # Feature Aggregation MLPs (3 planes)
        self.weight_mlp_xy = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        self.weight_mlp_xz = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        self.weight_mlp_yz = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        
        # 2D Convolutional Blocks for Tri-Planar Features
        # Input: 512 channels, Output: 128 channels, Spatial: H/2 x W/2
        self.conv_block = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(size=(H//2, W//2), mode='bilinear', align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        # Rendering MLP
        self.rendering_mlp = nn.Sequential(
            nn.Linear(128 + 512 + 63, 128), # x(63) + ftp(128) + fr(512)
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Density MLP
        self.density_mlp = nn.Linear(128, 1)
        
        # Color MLP
        self.color_mlp = nn.Sequential(
            nn.Linear(128 + 27, 128), # h4(128) + gamma(d)(27)
            nn.ReLU(),
            nn.Linear(128, 3)
        )
        
        # Background MLPs (Near/Far)
        self.near_mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.far_mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, source_images, camera_poses, ray_origins, ray_directions):
        # 1. Encoder
        # FI: B x 512 x H/2 x W/2
        FI = self.encoder(source_images)
        
        # 2. Volumetric Projection
        # VF: B x K x K x K x 512
        # Note: Implementation of back-projection depends on specific grid coordinates
        VF = back_project(FI, self.K) 
        
        # 3. Depth Encoding
        # Reshape VF for MLP: (B*K*K*K) x 512
        VF_flat = VF.view(-1, 512)
        VZ_flat = self.depth_mlp(VF_flat)
        VZ = VZ_flat.view_as(VF)
        
        # 4. Feature Aggregation
        # Weights: B x K x K x K x 1
        W_xy = self.weight_mlp_xy(VZ_flat).view_as(VF)
        W_xz = self.weight_mlp_xz(VZ_flat).view_as(VF)
        W_yz = self.weight_mlp_yz(VZ_flat).view_as(VF)
        
        # Softmax and Sum
        # Plane XY: sum over z (dim 2)
        P_xy = F.softmax(W_xy, dim=2).sum(dim=2) # B x K x K x 512
        # Plane XZ: sum over y (dim 1)
        P_xz = F.softmax(W_xz, dim=1).sum(dim=1) # B x K x K x 512
        # Plane YZ: sum over x (dim 0)
        P_yz = F.softmax(W_yz, dim=0).sum(dim=0) # B x K x K x 512
        
        # 5. 2D Convolution
        # S_xy, S_xz, S_yz: B x 128 x H/2 x W/2
        S_xy = self.conv_block(P_xy)
        S_xz = self.conv_block(P_xz)
        S_yz = self.conv_block(P_yz)
        
        # 6. Sampling
        # N: number of sampled points
        # ftp: N x 128
        # fr: N x 512
        ftp = sample_triplanar(S_xy, S_xz, S_yz, ray_origins, ray_directions)
        fr = sample_residual(FI, ray_origins, ray_directions)
        
        # 7. Rendering
        # Positional Encoding
        x_enc = positional_encoding(ray_origins, L=10) # N x 63
        d_enc = positional_encoding(ray_directions, L=4) # N x 27
        
        # Concatenate inputs
        input_features = torch.cat([x_enc, ftp, fr], dim=1) # N x (63+128+512)
        
        # Pass through Rendering MLP
        h = self.rendering_mlp(input_features) # N x 128
        
        # Density
        sigma = self.density_mlp(h) # N x 1
        
        # Color
        color_input = torch.cat([h, d_enc], dim=1) # N x (128+27)
        color = self.color_mlp(color_input) # N x 3
        
        # Background Modeling (Simplified)
        # Determine if point is near or far based on intersection with unit sphere
        # This part requires specific geometry logic not fully detailed in pseudocode
        # Assuming bg_mask is computed
        bg_features = h
        near_sigma = self.near_mlp(bg_features)
        far_sigma = self.far_mlp(bg_features)
        
        return color, sigma, near_sigma, far_sigma
```

## Operating characteristics
*   **Time Complexity:** Training requires approximately 1 day on 8 A-100 GPUs [S1].
*   **Memory Complexity:** Model size is 17M parameters. The ResNet feature block accounts for ~10M, and the convolutional blocks add significant memory overhead compared to vanilla NeRF [S1]. The 3D feature grid ($K=64$) is a trade-off between expressivity and OOM risks [S1].
*   **Performance:** On the NeRDS 360 dataset (Single Map, 3 views, zero-shot), NeO 360 achieves PSNR 19.35, SSIM 0.59, LPIPS 0.50 [S1]. It outperforms PixelNeRF and MVSNeRF in zero-shot and fine-tuning scenarios [S1].
*   **Strengths:** Zero-shot generalization to novel scenes; effective combination of local and global features; handles unbounded 360-degree scenes [S1].
*   **Limitations:** Larger model size than NeRF; naive use of triplanes without generative losses hurts performance; pooling strategy timing is critical (mean pool in 4th MLP layer, not earlier) [S1].

## Background
NeO 360 was introduced in 2023 as a generalizable extension to NeRF for unbounded 360-degree scenes [S1]. It was developed to address the challenges of few-shot novel view synthesis in outdoor environments, leveraging a large-scale dataset called NeRDS 360 [S1]. The method builds on the principles of generalizable NeRF variants like PixelNeRF but introduces image-conditional tri-planar representations and local residual features to improve zero-shot performance [S1].

## Sources

[S1] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
