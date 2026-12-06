# ColNeRF

Also called: Collaboration for Generalizable Sparse Input Neural Radiance Field, Collaborative Neural Radiance Fields

## Overview
ColNeRF is a generalizable sparse-input neural radiance field method that achieves accurate 3D modeling with color and geometric consistency without auxiliary supervision [S1]. It differs from sibling methods like PixelNeRF by using Collaborative Cross-View Volume Integration (CCVI) to implicitly determine spatial locations and correct occluded regions, rather than directly averaging pixel features which introduces negative biases [S1]. Unlike methods relying on external depth or semantic cues (e.g., DS-NeRF), ColNeRF employs self-supervised ray regularization to enforce multi-view consistency [S1].

## How it works
**Inputs:** A sparse set of source images $I_i \in \mathbb{R}^{H \times W \times 3}$ and corresponding camera extrinsics $P_i \in \mathbb{R}^{3 \times 4}$ for $i=1 \dots N$ [S1].
**Outputs:** Predicted radiance values (color $c$ and density $\sigma$) for sampled points, rendered into novel view RGB images [S1].

**Data Structures and Layouts:**
1.  **Feature Volumes ($F_v$):** Extracted from source views using a pre-trained encoder [S1]. Dimensions $H_v \times W_v \times d$ [S1]. For DTU, $H_v=H/2, W_v=W/2, d=512$ [S1].
2.  **Affined Feature Volumes ($F_f$):** Output of CCVI [S1]. Dimensions $H_v \times W_v \times d$ [S1].
3.  **Local Features ($f_p$):** Extracted via bilinear interpolation from $F_f$ [S1]. Dimension $d$ [S1].
4.  **Position Encoding:** Applied only to 3D spatial coordinates $\mathbf{x}=(x,y,z)$ [S1]. Output is a 39-dimensional vector [S1]. View direction $\mathbf{d}$ is not position encoded [S1].
5.  **Neural Radiance Network:** Fully connected ResNet architecture with 5 blocks, width 512 [S1].

**Position Encoding Formula:**
$$ \gamma(\mathbf{x}) = (\sin(2^0 \omega \mathbf{x}), \cos(2^0 \omega \mathbf{x}), \dots, \sin(2^{L-1} \omega \mathbf{x}), \cos(2^{L-1} \omega \mathbf{x})) $$
where $L=6$ and $\omega=1.5$ [S1].

**Parameters:**
*   **CCVI Patch Size ($s$):** 5 for DTU, 9 for LLFF [S1].
*   **CCVI Band Width ($a$):** 3 for both DTU and LLFF [S1].
*   **Density Threshold ($\tau$):** 0.1 [S1].
*   **Loss Weights:** $\lambda_1 = 10^{-4}$ (geometry), $\lambda_2 = 2 \times 10^{-4}$ (appearance) [S1].
*   **Learning Rate:** Fixed at $10^{-4}$ [S1].
*   **Samples per Ray:** 128 rays per iteration [S1].

**Algorithm Steps:**

1.  **Feature Extraction:** Use a pre-trained ResNet34 encoder to extract feature volumes $F_v \in \mathbb{R}^{H_v \times W_v \times d}$ from source views [S1]. The encoder uses a feature pyramid: feature maps before the first pooling operation and after the first three ResNet stages are upsampled to $H/2 \times W/2$ and concatenated to form the 512-channel volume [S1].

2.  **Collaborative Cross-View Volume Integration (CCVI):** For each anchor view $i$:
    a. Define anchor feature volume $F_{anc} = F_{iv}$ and auxiliary feature volume $F_{aux} = \sum_{j \neq i} F_{jv}$ [S1].
    b. Concatenate $[F_{anc}, F_{aux}]$ (dimension $2d$) and apply a convolutional layer to reduce dimension to $d$ (512), yielding $\hat{F}_{aux}$ [S1].
    c. Define Query $Q = W_Q(\hat{F}_{aux})$, Key $K = W_K(\hat{F}_{aux})$, Value $V = W_V(F_{anc})$, where $W_Q, W_K, W_V$ are learnable linear transformations and $d_k$ is the feature channel dimension [S1].
    d. **Patch Expansion:** To allow information exchange between adjacent blocks, expand each patch in $Q$ and $K$ by a band of width $a$ [S1]. Block size becomes $(s + 2a) \times (s + 2a)$ [S1]. Band pixels are copied from neighboring blocks if they exist, otherwise zero-padded [S1]. This expansion is applied *only* to $Q$ and $K$ [S1].
    e. Compute attention: $\text{AVGI}(F_{anc}, \hat{F}_{aux}) = \text{Softmax}(\frac{Q K^T}{\sqrt{d_k}}) V$ [S1].
    f. Compute residual: $\hat{F}_{ref} = \text{AVGI}(F_{anc}, \hat{F}_{aux}) + F_{anc}$ [S1].
    g. Apply Feed-Forward Network (FFN) consisting of two convolutional layers: $F_{if} = \text{FFN}(\hat{F}_{ref}) + \hat{F}_{ref}$ [S1].
    h. The result $F_{if}$ is the affined feature volume for view $i$ [S1].

3.  **Ray Sampling:**
    a. Randomly select a scene and emit rays with a scattered pattern to prevent overfitting [S1].
    b. Sample $N_r$ target rays per iteration [S1]. Specifically, 112 randomly emitted rays, 16 reference rays, and 16 adjacent rays (offset up to 7 pixels) [S1].
    c. **Coarse Sampling:** Partition $[t_n, t_f]$ into 64 evenly-spaced bins [S1]. Draw one sample uniformly at random from within each bin: $t_n + \frac{i}{N}(t_f - t_n)$ [S1].
    d. **Fine Sampling:** Use the outcomes of the coarse network to determine sampling probability density for refinement [S1].

4.  **Feature Interpolation and Network Input:**
    a. Sample $N_p$ points on each target ray [S1].
    b. Project points $\mathbf{x}$ onto affined feature volumes $F_f$ using camera parameters $\Pi(\mathbf{x})$ [S1].
    c. Extract local pixel features $f_{pi}$ using bilinear interpolation: $f_{pi} = \text{Interpolate}(F_{if}(\Pi(\mathbf{x})))$ [S1].
    d. Average local features across $N$ views: $\rho(\{f_{pi}\}_{i=1}^N)$ [S1].
    e. Input $\gamma(\mathbf{x})$, $\mathbf{d}$, and averaged features into the Neural Radiance Network $F_\theta$ to predict color $c$ and density $\sigma$ [S1].
    f. The network fuses pixel features with coordinate/direction vectors in the first three ResNet blocks, averages results across the $N$-dimension after the third block, and fuses further in the final two blocks [S1].

5.  **Ray Regularization (Self-Supervised Loss):**
    a. **Geometry Regularization:** Pair adjacent target rays $r_i$ and $\hat{r}_i$ [S1]. Compute predicted depth $D(r_i) = \int_{t_n}^{t_f} T(t)\sigma(r_i(t))t dt$ [S1].
    b. Define mask $M(r_i)$: 0 if cumulative ray density $Q(r_i) < \tau$ or $Q(\hat{r}_i) < \tau$, else 1 [S1]. $Q(r) = \sum_{i=1}^N (1 - \exp(-\sigma_i \delta_i))$ [S1].
    c. Loss: $L_{geo} = \sum_{i=1}^{N_{pairs}} M(r_i) \odot (D(r_i) - D(\hat{r}_i))$ [S1].
    d. **Appearance Regularization:** Define pseudo-label ray $\hat{r}_i$ derived from averaging color of target ray's corresponding epipolar lines across source views [S1].
    e. Compute KL-divergence between color distributions $P_c$ of target ray $r_i$ and pseudo-label $\hat{r}_i$:
       $$ L_{app} = \sum_{i=1}^{N_r} \sum_{j=1}^{N_p} \frac{p_c(M'(c(r_{i,j})))}{p_c(M(c(r_{i,j})))} \log \frac{p_c(M'(c(r_{i,j})))}{p_c(M'(c(\hat{r}_{i,j})))} $$
       where $M'$ masks points where homography-transformed pixel coordinate $\epsilon(r_{i,j}) > \epsilon_{max}$ [S1].

6.  **Rendering and Loss:**
    a. Aggregate final RGB values $C(r)$ using classical volume rendering [S1].
    b. Total Loss: $L_{total} = L_{rec} + \lambda_1 L_{geo} + \lambda_2 L_{app}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ColNeRF:
    def __init__(self, num_views, patch_size_s, band_width_a, tau=0.1, lambda_geo=1e-4, lambda_app=2e-4):
        self.num_views = num_views
        self.s = patch_size_s
        self.a = band_width_a
        self.tau = tau
        self.lambda_geo = lambda_geo
        self.lambda_app = lambda_app
        
        # Encoder: ResNet34 feature pyramid.
        # Extracts feature maps before first pooling and after first three stages,
        # upsamples to H/2 x W/2, concatenates to 512 channels.
        # Not given in the sources; implement standard ResNet34 feature extraction.
        self.encoder = None  # Placeholder for ResNet34FeaturePyramid
        
        # CCVI Components
        self.conv_reduce = nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=1)
        self.W_Q = nn.Linear(512, 512)
        self.W_K = nn.Linear(512, 512)
        self.W_V = nn.Linear(512, 512)
        self.ffn_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.ffn_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        
        # Neural Radiance Network: Fully connected ResNet with 5 blocks, width 512.
        # Inputs: 39-dim coord, 3-dim direction, 512-dim pixel features.
        # Not given in the sources; implement standard 5-block ResNet architecture.
        self.nerf_net = None  # Placeholder for NeuralRadianceResNet
        
        self.L = 6
        self.omega = 1.5

    def positional_encoding(self, x):
        # x: (B, 3) spatial coordinates
        # Returns: (B, 39) encoded vector (36 from PE + 3 original coordinates)
        freq_bands = 2.0 ** torch.arange(self.L, device=x.device).float() * self.omega
        x_exp = x.unsqueeze(-1) * freq_bands.unsqueeze(0).unsqueeze(0)
        sin_vals = torch.sin(x_exp)
        cos_vals = torch.cos(x_exp)
        encoded = torch.cat([sin_vals, cos_vals], dim=-1) # (B, 3, 2L) -> (B, 36)
        return torch.cat([encoded.view(x.shape[0], -1), x], dim=-1)

    def ccvi(self, anchor_features, aux_features):
        # anchor_features: (B, 512, H, W)
        # aux_features: (B, 512, H, W) summed from other views
        # Returns: affined_features (B, 512, H, W)
        concat = torch.cat([anchor_features, aux_features], dim=1) # (B, 1024, H, W)
        aux_reduced = self.conv_reduce(concat) # (B, 512, H, W)
        
        B, C, H, W = aux_reduced.shape
        aux_flat = aux_reduced.view(B, C, -1).transpose(1, 2) # (B, H*W, 512)
        anchor_flat = anchor_features.view(B, C, -1).transpose(1, 2) # (B, H*W, 512)
        
        Q = self.W_Q(aux_flat)
        K = self.W_K(aux_flat)
        V = self.W_V(anchor_flat)
        
        # Patch Expansion for Q and K only
        Q_grid = Q.view(B, H, W, C)
        K_grid = K.view(B, H, W, C)
        pad = self.a
        Q_padded = F.pad(Q_grid, (pad, pad, pad, pad, 0, 0), mode='constant', value=0)
        K_padded = F.pad(K_grid, (pad, pad, pad, pad, 0, 0), mode='constant', value=0)
        
        H_new, W_new = H + 2*pad, W + 2*pad
        Q_expanded = Q_padded.view(B, H_new, W_new, C).view(B, -1, C)
        K_expanded = K_padded.view(B, H_new, W_new, C).view(B, -1, C)
        # V is not expanded per source; attention computed on expanded Q/K grid
        V_expanded = V.view(B, H, W, C).expand(-1, H_new, W_new, -1).contiguous().view(B, -1, C)
        
        d_k = 512
        scores = torch.matmul(Q_expanded, K_expanded.transpose(-2, -1)) / (d_k ** 0.5)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V_expanded)
        
        out_grid = out.view(B, H_new, W_new, C)
        out_cropped = out_grid[:, pad:-pad, pad:-pad, :]
        out_tensor = out_cropped.permute(0, 3, 1, 2)
        
        F_hat_ref = out_tensor + anchor_features
        ff_out = self.ffn_conv2(F.relu(self.ffn_conv1(F_hat_ref)))
        affined = ff_out + F_hat_ref
        return affined

    def forward(self, source_images, extrinsics, target_origins, target_directions):
        # source_images: (N, 3, H, W)
        # extrinsics: (N, 3, 4)
        # target_origins: (B, 3)
        # target_directions: (B, 3)
        
        # 1. Extract Features
        feature_volumes = self.encoder(source_images) # (N, 512, H//2, W//2)
        
        # 2. CCVI
        affined_volumes = []
        for i in range(self.num_views):
            anchor = feature_volumes[i]
            aux = torch.stack([feature_volumes[j] for j in range(self.num_views) if j != i]).sum(dim=0)
            affined = self.ccvi(anchor, aux)
            affined_volumes.append(affined)
            
        # 3. Sample Points along rays
        # Stratified sampling: 64 bins in [tn, tf], 1 sample per bin -> 64 points per ray
        N_samples = 64
        ts = torch.linspace(0, 1, N_samples, device=source_images.device)
        offsets = torch.rand_like(ts) / N_samples
        ts = ts + offsets
        points = target_origins.unsqueeze(1) + ts.unsqueeze(2) * target_directions.unsqueeze(1) # (B, N_samples, 3)
        
        # 4. Interpolate features
        local_features = []
        for i in range(self.num_views):
            # Project points to view i using extrinsics[i]
            # Not given in the sources; implement camera projection and bilinear interpolation
            fp = torch.randn(points.shape[0], points.shape[1], 512, device=source_images.device)
            local_features.append(fp)
            
        avg_features = torch.mean(torch.stack(local_features, dim=1), dim=1) # (B, 512)
        
        # 5. NeRF Network
        x_enc = self.positional_encoding(points) # (B, N_samples, 39)
        d_enc = target_directions.unsqueeze(1).expand_as(points) # (B, N_samples, 3)
        
        input_vec = torch.cat([x_enc, d_enc, avg_features.unsqueeze(1).expand_as(points)], dim=-1) # (B, N_samples, 554)
        c, sigma = self.nerf_net(input_vec) # (B, N_samples, 3), (B, N_samples, 1)
        
        # 6. Loss computation stubs
        # L_rec, L_geo, L_app would be computed here based on rendered colors and depths
        return c, sigma
```

## Operating characteristics
*   **Time Complexity:** Training requires significantly fewer iterations than per-scene optimization methods [S1]. ColNeRF requires no more than 15K fine-tuning iterations per scene, compared to FreeNeRF's 250K iterations [S1].
*   **Memory Complexity:** Uses a single model for all scenes, reducing memory overhead compared to maintaining separate models per scene [S1].
*   **Performance:** On DTU 3-view, ColNeRF achieves PSNR 19.55, SSIM 0.716, LPIPS 0.362 [S1]. On LLFF 3-view, it achieves PSNR 20.97, SSIM 0.587, LPIPS 0.447 [S1].
*   **Data Efficiency:** Requires 51% fewer images than NeRF and 35% fewer images than PixelNeRF to achieve similar performance on DTU [S1].
*   **Strengths:** Handles sparse inputs effectively; corrects blurriness and shape distortion common in direct feature averaging methods; ensures geometric and appearance consistency without auxiliary supervision [S1].
*   **Limitations:** Performance may degrade if ray casting is too concentrated, leading to overfitting (mitigated by random sampling) [S1].

## Background
ColNeRF was introduced as a generalizable sparse input neural radiance field method [S1]. It is based on experimental settings of PixelNeRF (Yu et al. 2021) [S1]. The DTU dataset is from Jensen et al. 2014 [S1]. LLFF scenes are from Mildenhall et al. 2019 and Mildenhall et al. 2021 [S1]. RegNeRF is from Niemeyer et al. 2022 [S1]. It is used on DTU and LLFF datasets [S1].

## Sources
[S1] ColNeRF: Collaboration for Generalizable Sparse Input Neural Radiance Field, https://doi.org/10.48550/arXiv.2312.09095, fetched 2026-10-29
