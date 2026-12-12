# ColNeRF

Also called: Collaboration for Generalizable Sparse Input Neural Radiance Field, Collaborative Neural Radiance Fields

## Overview
ColNeRF is a generalizable sparse-input neural radiance field method that achieves accurate 3D modeling with color and geometric consistency without auxiliary supervision [S1]. It distinguishes itself from siblings like [PixelNeRF](15532-rip-nerf.md) by replacing direct pixel feature averaging with a Collaborative Cross-View Volume Integration (CCVI) module that uses attention to implicitly determine spatial locations and correct occluded regions, thereby avoiding the blurriness and shape distortion inherent in direct averaging [S1]. Unlike methods relying on external depth or semantic cues, ColNeRF employs self-supervised ray regularization to enforce multi-view consistency [S1].

## How it works
**Inputs:** A sparse set of source images $I_i \in \mathbb{R}^{H \times W \times 3}$ and their corresponding camera extrinsics $P_i \in \mathbb{R}^{3 \times 4}$ for $i=1,\dots,N$ [S1].
**Outputs:** Predicted volume density $\sigma$ and RGB color $\mathbf{c}$ for queried 3D points and viewing directions [S1].

**Data Structures and Layout:**
1.  **Feature Volumes ($F_v$):** Extracted from source views using a pre-trained ResNet34 encoder [S1]. Dimensions $H_v \times W_v \times d$, where $d=512$ [S1]. For DTU, input images are downsized to $400 \times 300$, and feature maps are extracted before the first pooling operation and after the first three ResNet stages, upsampled to $H/2 \times W/2$, and concatenated to form $F_v$ [S1].
2.  **Affined Feature Volumes ($F_f$):** Output of CCVI, dimensions $H_v \times W_v \times 512$ [S1].
3.  **Neural Radiance Network:** A fully connected ResNet architecture with 5 blocks and width 512 [S1]. Input: concatenation of encoded position $\gamma(\mathbf{x})$ (39 dims), viewing direction $\mathbf{d}$ (3 dims), and averaged local features $\rho(\{f_p^i\}_{i=1}^N)$ (512 dims) [S1]. Architecture: Blocks 1-3 fuse coordinate, direction, and pixel features [S1]. After Block 3, features are averaged across the $N$ source views dimension [S1]. Blocks 4-5 further fuse the averaged features [S1]. Output: $\sigma$ and $\mathbf{c}$ [S1].
4.  **Position Encoding:** Applied only to 3D spatial coordinates $\mathbf{x}=(x,y,z)$, not direction $\mathbf{d}$ [S1]. Formula: $\gamma(\mathbf{x}) = (\sin(2^0 \omega \mathbf{x}), \cos(2^0 \omega \mathbf{x}), \dots, \sin(2^{L-1} \omega \mathbf{x}), \cos(2^{L-1} \omega \mathbf{x}))$ [S1]. Parameters: $L=6$, $\omega=1.5$ [S1]. Output size: 39 dimensions as stated in the source [S1].

**Numbered Steps:**

1.  **Feature Extraction:** Use a pre-trained ResNet34 encoder to extract feature volumes $F_v \in \mathbb{R}^{H_v \times W_v \times d}$ from source views [S1]. Extract feature maps before the first pooling operation and after the first three ResNet stages, upsample to $H/2 \times W/2$, and concatenate to form the 512-channel volume [S1].

2.  **Collaborative Cross-View Volume Integration (CCVI):** For each anchor view $i$, compute the affined feature volume $F_f^i$ [S1].
    *   Define Anchor $F_{anc}^i = F_v^i$ and Auxiliary $F_{aux} = \sum_{j \neq i} F_v^j$ [S1].
    *   Concatenate $[F_{anc}^i, F_{aux}]$ (dimension $2d = 1024$) and apply a convolutional layer to reduce dimension to $d=512$, yielding $\hat{F}_{aux}$ [S1].
    *   Compute Attention (AVGI):
        *   $Q = W_Q(\hat{F}_{aux})$, $K = W_K(\hat{F}_{aux})$, $V = W_V(F_{anc}^i)$ [S1].
        *   $W_Q, W_K, W_V$ are learnable transformations [S1]. $d_k$ is the feature channel dimension of $Q$ and $K$ [S1].
        *   Attention is computed at the patch level [S1].
    *   **Patch Expansion:** To allow information exchange between adjacent blocks, expand each patch by a band of pixels [S1]. Block size becomes $(s + 2a) \times (s + 2a)$ [S1]. Band pixels are copied from neighboring blocks if they exist, otherwise zero-padded [S1]. Expansion is applied only to $Q$ and $K$ volumes [S1]. Parameters: DTU uses $s=5, a=3$; LLFF uses $s=9, a=3$ [S1].
    *   Compute Attention Output:
        $$ \text{AVGI}(F_{anc}^i, \hat{F}_{aux}) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V $$
        [S1]
    *   Combine with residual: $\hat{F}_{ref} = \text{AVGI}(F_{anc}^i, \hat{F}_{aux}) + F_{anc}^i$ [S1].
    *   Process through Feed-Forward Network (FFN): Two convolutional layers [S1].
    *   Final Affined Volume: $F_f^i = \text{FFN}(\hat{F}_{ref}) + \hat{F}_{ref}$ [S1].

3.  **Ray Sampling and Point Projection:**
    *   Sample $N_r$ target rays by randomly selecting a scene and emitting rays with a scattered pattern [S1].
    *   For each ray, sample $N_p$ points [S1].
    *   Project 3D points $\mathbf{x}$ onto each source image using camera parameters $\Pi$ [S1].
    *   Extract local pixel features $f_p^i$ from $F_f^i$ using bilinear interpolation:
        $$ f_p^i = \text{Interpolate}(F_f^i(\Pi(\mathbf{x}))) \in \mathbb{R}^d $$
        [S1]

4.  **Radiance Prediction:**
    *   Average local features across $N$ views: $\rho(\{f_p^i\}_{i=1}^N) = \frac{1}{N} \sum_{i=1}^N f_p^i$ [S1].
    *   Input $\gamma(\mathbf{x})$, $\mathbf{d}$, and $\rho(\{f_p^i\})$ into the Neural Radiance Network $F_\theta$ [S1].
    *   Output: $(\mathbf{c}, \sigma)$ [S1].

5.  **Ray Regularization (Self-Supervised Loss):**
    *   **Geometry Regularization ($L_{geo}$):** Pair adjacent target rays $r_i$ and $\hat{r}_i$ (offset up to 7 pixels) [S1].
        *   Compute predicted depth $D(r_i) = \int_{t_n}^{t_f} t \sigma(r_i(t)) dt$ [S1].
        *   Compute cumulative density $Q(r_i) = \sum_{j=1}^{N_p} 1 - \exp(-\sigma_j \delta_j)$ [S1].
        *   Mask $M(r_i)$: $0$ if $Q(r_i) < \tau$ or $Q(\hat{r}_i) < \tau$, else $1$. $\tau = 0.1$ [S1].
        *   Loss: $L_{geo} = \sum_{i=1}^{N_{pairs}} M(r_i) \odot |D(r_i) - D(\hat{r}_i)|$ [S1].
    *   **Appearance Regularization ($L_{app}$):**
        *   Define pseudo-label ray $\hat{r}_i$ derived from averaging color of target ray's corresponding epipolar lines across source views [S1].
        *   Compute pixel coordinate $\epsilon(r_{i,j})$ in source image via homography transformation [S1].
        *   Mask $M'(r_{i,j})$: $false$ if $\epsilon(r_{i,j}) > \epsilon_{max}$, else $true$ [S1].
        *   Loss: Minimize KL-divergence between color distributions $P_c$ of target rays and pseudo-labels:
            $$ L_{app} = \sum_{i=1}^{N_r} \sum_{j=1}^{N_p} \frac{p_c(M'(c(r_{i,j})))}{p_c(M(c(r_{i,j})))} \log \frac{p_c(M'(c(r_{i,j})))}{p_c(M'(c(\hat{r}_{i,j})))} $$
            [S1]

6.  **Volume Rendering:**
    *   Aggregate final RGB values $C(r)$ using classical volume rendering principles [S1].

7.  **Optimization:**
    *   Total Loss: $L_{total} = L_{rec} + \lambda_1 L_{geo} + \lambda_2 L_{app}$ [S1].
    *   Weights: $\lambda_1 = 10^{-4}$, $\lambda_2 = 2 \times 10^{-4}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, L=6, omega=1.5):
    """
    x: (..., 3) - 3D coordinates
    Returns: (..., 36) tensor based on formula. Source claims 39 dims.
    """
    freq_bands = 2.0 ** torch.arange(L).float() * omega
    x = x.unsqueeze(-1) * freq_bands.unsqueeze(0)  # (..., 3, L)
    pe = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)  # (..., 3, 2L)
    return pe.reshape(*x.shape[:-1], -1)  # (..., 6L) -> (..., 36)

def project_to_image(points, extrinsics, intrinsics):
    """
    points: (B, 3) in world space
    extrinsics: (3, 4) [R|t]
    intrinsics: (3, 3)
    Returns: (B, 2) normalized image coordinates
    """
    # World to Camera: P_cam = R @ P_world + t
    P_cam = (extrinsics[:, :3] @ points.T).T + extrinsics[:, 3]
    # Camera to Normalized: P_norm = K_inv @ P_cam
    P_norm = torch.inverse(intrinsics) @ P_cam.T
    # Normalize by depth
    P_norm = P_norm.T
    P_norm[:, :2] /= P_norm[:, 2:3] + 1e-8
    return P_norm[:, :2]

class ColNeRF:
    def __init__(self, num_views, patch_size_s, band_width_a, dtu_mode=True):
        self.num_views = num_views
        self.s = patch_size_s
        self.a = band_width_a
        self.d = 512
        self.dk = 512
        self.tau = 0.1
        self.lambda_geo = 1e-4
        self.lambda_app = 2e-4
        
        # Encoder: ResNet34 feature pyramid (conceptual)
        self.encoder = nn.Sequential(
            # Placeholder for ResNet34 backbone + feature pyramid extraction
            # Outputs (N, 512, H/2, W/2)
        )
        
        # CCVI Components
        self.conv_reduce = nn.Conv2d(2 * self.d, self.d, kernel_size=1)
        self.W_Q = nn.Conv2d(self.d, self.d, kernel_size=1)
        self.W_K = nn.Conv2d(self.d, self.d, kernel_size=1)
        self.W_V = nn.Conv2d(self.d, self.d, kernel_size=1)
        
        # FFN in CCVI (two conv layers)
        self.ffn_conv1 = nn.Conv2d(self.d, self.d, kernel_size=3, padding=1)
        self.ffn_conv2 = nn.Conv2d(self.d, self.d, kernel_size=3, padding=1)
        
        # Neural Radiance Network (PixelNeRF style MLP)
        self.nerf_net = nn.Sequential(
            nn.Linear(39 + 3 + 512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 4)  # sigma + RGB
        )

    def ccvi(self, anchor_volume, auxiliary_volume):
        """
        anchor_volume: (B, C, H, W)
        auxiliary_volume: (B, C, H, W)
        """
        # Concatenate and reduce
        concat = torch.cat([anchor_volume, auxiliary_volume], dim=1)  # (B, 2C, H, W)
        aux_reduced = self.conv_reduce(concat)  # (B, C, H, W)
        
        # Q, K from aux_reduced, V from anchor
        Q = self.W_Q(aux_reduced)
        K = self.W_K(aux_reduced)
        V = self.W_V(anchor_volume)
        
        # Patch expansion for Q and K (simplified to global for pseudocode clarity)
        # In practice: pad Q, K by 'a' pixels, then unfold into patches of size (s+2a)
        
        # Flatten spatial dims for attention
        B, C, H, W = Q.shape
        Q_flat = Q.view(B, C, -1).transpose(1, 2)  # (B, HW, C)
        K_flat = K.view(B, C, -1)  # (B, C, HW)
        V_flat = V.view(B, C, -1).transpose(1, 2)  # (B, HW, C)
        
        # Attention
        attn = torch.softmax(torch.matmul(Q_flat, K_flat) / (self.dk ** 0.5), dim=-1)
        attn_out = torch.matmul(attn, V_flat)  # (B, HW, C)
        
        # Reshape back
        attn_out = attn_out.transpose(1, 2).view(B, C, H, W)
        
        # Residual connection
        F_hat_ref = attn_out + anchor_volume
        
        # FFN
        F_hat_ref = F.relu(self.ffn_conv1(F_hat_ref))
        F_hat_ref = self.ffn_conv2(F_hat_ref)
        
        # Final residual
        affined_volume = F_hat_ref + F_hat_ref
        
        return affined_volume

    def forward(self, source_images, camera_extrinsics, camera_intrinsics, query_points, query_directions):
        """
        source_images: (N, 3, H, W)
        camera_extrinsics: (N, 3, 4)
        camera_intrinsics: (N, 3, 3)
        query_points: (B, 3)
        query_directions: (B, 3)
        """
        N = source_images.shape[0]
        
        # 1. Feature Extraction
        feature_volumes = self.encoder(source_images)  # (N, 512, H/2, W/2)
        
        # 2. CCVI
        affined_volumes = []
        for i in range(N):
            anchor = feature_volumes[i:i+1]
            others = torch.cat([feature_volumes[:i], feature_volumes[i+1:]], dim=0)
            aux_sum = others.sum(dim=0, keepdim=True)
            affined = self.ccvi(anchor, aux_sum)
            affined_volumes.append(affined)
        
        affined_volumes = torch.cat(affined_volumes, dim=0)  # (N, 512, H/2, W/2)
        
        # 3. Project and Interpolate
        projected_coords = []
        for i in range(N):
            coords = project_to_image(query_points, camera_extrinsics[i], camera_intrinsics[i])
            projected_coords.append(coords)
        projected_coords = torch.stack(projected_coords, dim=0)  # (N, B, 2)
        
        local_features = []
        for i in range(N):
            feat = F.grid_sample(
                affined_volumes[i:i+1], 
                projected_coords[i].unsqueeze(1).unsqueeze(1),  # (1, B, 1, 2)
                mode='bilinear', 
                padding_mode='zeros',
                align_corners=True
            )
            local_features.append(feat.squeeze(2).squeeze(2))  # (B, 512)
            
        local_features = torch.stack(local_features, dim=1)  # (B, N, 512)
        avg_features = local_features.mean(dim=1)  # (B, 512)
        
        # 4. Position Encoding
        pe_coords = positional_encoding(query_points)  # (B, 36)
        # Note: Source claims 39 dims. Implementation yields 36 per formula.
        
        # 5. Nerf Network
        nerf_input = torch.cat([pe_coords, query_directions, avg_features], dim=-1)
        out = self.nerf_net(nerf_input)
        sigma = out[:, :1]
        color = out[:, 1:]
        
        return sigma, color
```

## Operating characteristics
*   **Time Complexity:** Training requires significantly fewer iterations than per-scene optimization methods [S1]. ColNeRF requires no more than 15K fine-tuning iterations per scene, compared to FreeNeRF's 250K iterations [S1].
*   **Memory Complexity:** Uses a single model for all scenes, reducing memory overhead compared to maintaining separate models per scene [S1]. The CCVI module adds memory overhead for storing feature volumes and attention maps, but the patch-level attention limits this compared to global attention [S1].
*   **Measured Performance:**
    *   **DTU 3-view:** PSNR 19.55, SSIM 0.716, LPIPS 0.362 [S1].
    *   **LLFF 3-view:** PSNR 20.97, SSIM 0.587, LPIPS 0.447 [S1].
*   **Data Efficiency:** Requires 51% fewer images than NeRF and 35% fewer images than PixelNeRF to achieve similar test set performance on DTU [S1].
*   **Strengths:** Generalizes across scenes without auxiliary supervision; corrects occlusion biases better than direct averaging; smooth geometric depiction [S1].
*   **Limitations:** Relies on pre-training on diverse scenes (DTU) to generalize to others (LLFF); performance may degrade if the sparse input is extremely limited or if the scene distribution differs significantly from the pre-training set [S1].

## Background
ColNeRF was introduced as a generalizable sparse input neural radiance field method [S1]. It is based on experimental settings of PixelNeRF (Yu et al. 2021) [S1]. The method addresses the limitations of previous approaches that either rely on inaccurate auxiliary supervision (depth, semantic) or suffer from blurriness due to direct feature averaging [S1]. It is pre-trained on the DTU dataset (Jensen et al. 2014) and generalized to the LLFF dataset (Mildenhall et al. 2019, 2021) for out-of-distribution testing [S1].

## Sources
[S1] ColNeRF: Collaboration for Generalizable Sparse Input Neural Radiance Field, https://doi.org/10.48550/arXiv.2312.09095, fetched 2026-10-29
