# NeO 360

Also called: Neural Fields for Sparse View Synthesis of Outdoor Scenes

## Overview
NeO 360 is a generalizable neural field method for few-shot novel view synthesis of unbounded 360-degree outdoor scenes [S1]. It solves the problem of rendering novel viewpoints from only one or a few source images without optimizing a per-scene latent code or using inference-time GAN inversion, enabling true zero-shot performance [S1]. Unlike [Parent](13550-model-architecture-and-encoding.md) which focuses on the canonical MLP architecture, NeO 360 introduces an image-conditional tri-planar representation combined with local residual features and separate foreground/background rendering MLPs to capture global scene priors and local details simultaneously [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N_{src}$ source images (typically 1, 3, or 5) with known camera poses [S1].
*   **Outputs:** Rendered RGB color $\mathbf{c}$ and density $\sigma$ for query points along rays from novel camera viewpoints [S1].

**Data Structures:**
1.  **Feature Map ($F_I$):** Output of the encoder [S1]. Dimensions: $512 \times H/2 \times W/2$, where $H, W$ are input image dimensions [S1].
2.  **3D Feature Volume ($V_F$):** Volumetric projection of $F_I$ [S1]. Dimensions: $K \times K \times K \times 512$, where $K=64$ [S1].
3.  **Depth-Encoded Features ($V_Z$):** Output of the depth encoding MLP [S1]. Dimensions: $K \times K \times K \times 512$ [S1].
4.  **Aggregation Weights ($w_{xy}, w_{xz}, w_{yz}$):** Learned weights for plane projection [S1]. Dimensions: $K \times K \times K \times 1$ each [S1].
5.  **Tri-Planar Features ($S$):** Final global features [S1]. Dimensions: $128 \times 120 \times 160$ per plane [S1].
6.  **Rendering MLP:** 7 fully connected layers with hidden dimension 128 [S1].
7.  **Density MLP:** Final layer of the rendering network [S1].
8.  **Color MLP:** 2 dedicated layers with hidden dimension 128 [S1].

**Numbered Steps:**

1.  **Encoder Feature Extraction:**
    Pass source images through a pre-trained ResNet32 backbone [S1]. Extract features from the initial convolutional layer and layers 1–3 [S1]. Upsample all extracted features to spatial resolution $H/2 \times W/2$ [S1]. Concatenate along the feature dimension to produce $F_I$ with channel dimension 512 [S1].

2.  **Volumetric Projection:**
    Back-project $F_I$ along every ray into a 3D world grid $V$ to create the 3D feature volume $V_F$ with dimensions $K \times K \times K \times 512$ [S1]. The grid resolution $K$ is set to 64 to balance expressivity and memory [S1].

3.  **Depth Encoding:**
    Pass $V_F$ through a 2-layer MLP with hidden dimension 512 [S1]. This network learns the depth of each feature in the grid [S1]. The output is the depth-encoded feature volume $V_Z$ with dimensions $K \times K \times K \times 512$ [S1].

4.  **Feature Aggregation:**
    Pass $V_Z$ through three separate 2-layer MLPs (one for each plane orientation: xy, xz, yz), each with hidden dimension 512 [S1]. These MLPs output learned weights $w_{xy}, w_{xz}, w_{yz}$ with dimensions $K \times K \times K \times 1$ [S1].

5.  **Plane Projection:**
    Apply softmax to the weights $w$ along the respective depth dimensions (z for xy, y for xz, x for yz) [S1]. Sum the weighted features over these dimensions to obtain 2D feature maps for each of the three planes [S1]. The resulting planar features have dimensions $K \times K \times 512$ [S1].

6.  **2D Convolutional Refinement:**
    Transform the planar features into the final tri-planar features $S$ using a series of 2D convolutions and upsampling layers [S1]. The architecture is:
    *   Conv 1: Input 512 $\to$ Output 256, Kernel 3, Stride 2, Padding 1. Followed by BatchNorm and ReLU [S1].
    *   Conv 2: Input 256 $\to$ Output 128, Kernel 3, Stride 2, Padding 1. Followed by BatchNorm and ReLU [S1].
    *   Upsample: Scale factor 2 [S1].
    *   Conv 3: Input 128 $\to$ Output 128, Kernel 3, Stride 1, Padding 1. Followed by BatchNorm and ReLU [S1].
    *   Upsample: To final spatial resolution $H/2 \times W/2$ [S1].
    *   Conv 4: Input 128 $\to$ Output 128. Followed by BatchNorm and ReLU [S1].
    The output $S$ has dimensions $128 \times 120 \times 160$ [S1].

7.  **Tri-Planar Sampling:**
    For a 3D query point $\mathbf{x}$, project it onto the three planes by extracting absolute coordinates $(x,y)$, $(x,z)$, and $(y,z)$ [S1]. Sample the feature values from $S$ at these coordinates [S1]. Concatenate the sampled features and sum them over the channel dimension to retrieve the global tri-planar feature $f_{tp}$ with dimension $N \times 128$ (where $N$ is the number of sampled points) [S1].

8.  **Residual Feature Sampling:**
    Sample the initial encoder feature map $F_I$ at the projected 2D coordinates of $\mathbf{x}$ to retrieve the local residual feature $f_r$ with dimension $N \times 512$ [S1].

9.  **Positional Encoding:**
    Apply hierarchical positional encoding $\gamma(\cdot)$ to the input positions $\mathbf{x}$ and viewing directions $\mathbf{d}$ as defined in [Parent](13550-model-architecture-and-encoding.md). $\gamma(\mathbf{x})$ has dimension 63 and $\gamma(\mathbf{d})$ has dimension 27 [S1, Parent].

10. **Rendering MLP Forward Pass:**
    *   **Input Construction:** Concatenate $\mathbf{x}$, $f_{tp}$, and $f_r$ to form the input vector for the first layer of the Rendering MLP [S1].
    *   **Skip Connection:** Supply the conditioning feature (derived from source images) as a skip connection to the third layer of the MLP [S1].
    *   **Multi-View Aggregation:** If more than one source image is provided, mean pool the features along the viewing dimension in the fourth MLP layer [S1].
    *   **Feature Output:** The first 4 layers of the Rendering MLP output features of dimension $N \times 128$ [S1].

11. **Density Prediction:**
    Pass the output of the fourth MLP layer through a final density MLP to output a single scalar density value $\sigma$ for every sampled point $N$ [S1].

12. **Color Prediction:**
    Pass the output of the fourth MLP layer and the positionally encoded viewing direction $\gamma(\mathbf{d})$ through two dedicated Color MLP layers (hidden dimension 128) to output a 3-channel RGB color value $\mathbf{c}$ for every sampled point $N$ [S1].

13. **Volume Rendering:**
    Render the composited color $\mathbf{c}$ along the ray using alpha compositing [S1]. The method distinguishes between near and far background components. The final color is computed as:
    $$ \mathbf{c} = \sum_i w^b_i \mathbf{c}^b_i + \sum_i w^{nb}_i \mathbf{c}^{nb}_i + \sum_i w^o_i\mathbf{c}^o_i $$
    where $w^b_i, w^{nb}_i, w^o_i$ are the transmittance/opacity weights for the background, near-background, and object components respectively, and $\mathbf{c}^b_i, \mathbf{c}^{nb}_i, \mathbf{c}^o_i$ are their corresponding colors [S1].

14. **Regularization Loss:**
    Apply a regularization penalty to encourage sparse weights for the near and far background MLPs. The loss is defined as:
    $$ \mathcal{L}_{\mathrm{reg}}(s, w)=\sum _{i=0}^{N-1} \sum _{j=0}^{N-1} w_i w_j\left|\frac {s_i+s_{i+1}}{2}-\frac {s_j+s_{j+1}}{2}\right| +\frac {1}{3} \sum _{i=0}^{N-1} w_i^2 (s_{i+1}-s_i) $$
    where $s$ represents the sample positions along the ray and $w$ represents the weights [S1].

**Parameters:**
*   Grid Resolution $K$: 64 [S1].
*   Near Clipping Plane: 0.02 [S1].
*   Far Clipping Plane: 3.0 [S1].
*   Coarse Samples per Ray: 64 [S1].
*   Fine Samples per Ray: 64 [S1].
*   Perceptual Loss Weight ($\lambda$): 0.3 [S1].
*   Initial Learning Rate: $5.0 \times 10^{-4}$ [S1].
*   Final Learning Rate: $5.0 \times 10^{-6}$ [S1].
*   Total Training Epochs: 100 [S1].
*   Epochs before Perceptual Loss: 30 [S1].
*   Fine-tuning Learning Rate: $5.0 \times 10^{-6}$ [S1].

**Edge Cases and Pitfalls:**
*   **Naive Triplanes:** Using triplanes without generative losses or proper training hurts performance [S1].
*   **Out-of-Memory (OOM):** Larger grid sizes cause OOM issues. Mitigation: Use $K=64$ [S1].
*   **Pooling Strategy:** Mean pooling features along the viewing dimension must occur in the fourth MLP layer if multiple images are used. Pooling earlier (during tri-planar construction) degrades performance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, L=10):
    """Standard NeRF positional encoding [G]."""
    freq_bands = 2.0 ** torch.linspace(0, L-1, L, device=x.device)
    x_expanded = x.unsqueeze(-1) * freq_bands
    return torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)

def sample_3d(volume, coords):
    """Bilinear sampling from 3D volume (B, C, D, H, W) at coords (B, N, 3) in [-1, 1]."""
    coords = coords.unsqueeze(2).unsqueeze(2)
    return F.grid_sample(volume, coords, align_corners=False).squeeze(3).squeeze(3)

def sample_2d(feature_map, coords):
    """Bilinear sampling from 2D feature map (B, C, H, W) at coords (B, N, 2) in [-1, 1]."""
    coords = coords.unsqueeze(2).unsqueeze(2)
    return F.grid_sample(feature_map, coords, align_corners=False).squeeze(3).squeeze(2)

def back_project_features(F_I, rays_o, rays_d, K):
    """Back-project 2D features to 3D grid along rays [G].
    Projects grid points to 2D image coordinates and samples F_I."""
    B, C, H, W = F_I.shape
    z = torch.linspace(-1, 1, K, device=F_I.device)
    y = torch.linspace(-1, 1, K, device=F_I.device)
    x = torch.linspace(-1, 1, K, device=F_I.device)
    grid_x, grid_y, grid_z = torch.meshgrid(x, y, z, indexing='ij')
    grid_coords = torch.stack([grid_x, grid_y, grid_z], dim=-1).view(1, -1, 3)
    # Simplified projection: assumes uniform coverage for demonstration
    # In practice, inverse camera projection maps grid_z to 2D coordinates
    projected_coords = grid_coords[:, :, :2] 
    return sample_2d(F_I, projected_coords).view(B, C, K, K, K).permute(0, 1, 4, 2, 3)

def volume_render(density, color, t_vals):
    """Standard alpha compositing [G]."""
    dists = t_vals[:, 1:] - t_vals[:, :-1]
    alpha = 1.0 - torch.exp(-dists * torch.sigmoid(density))
    transmittance = torch.cumprod(1.0 - alpha + 1e-10, dim=1)
    weights = alpha * transmittance[:, :-1]
    return torch.sum(weights.unsqueeze(-1) * color, dim=1)

class NeO360:
    def __init__(self, H, W, K=64):
        self.K = K
        self.depth_mlp = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512)
        )
        self.weight_mlp_xy = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        self.weight_mlp_xz = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        self.weight_mlp_yz = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        
        self.conv1 = nn.Conv2d(512, 256, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 128, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        self.render_mlp_layers = nn.ModuleList([
            nn.Linear(128 + 63 + 512, 128),
            nn.Linear(128, 128),
            nn.Linear(128, 128),
            nn.Linear(128, 128)
        ])
        self.density_mlp = nn.Linear(128, 1)
        self.color_mlp1 = nn.Linear(128 + 27, 128)
        self.color_mlp2 = nn.Linear(128, 3)
        self.relu = nn.ReLU()

    def forward(self, source_images, rays_o, rays_d, num_samples=128):
        B, _, H, W = source_images.shape
        target_size = (H // 2, W // 2)
        
        # 1. Encoder Feature Extraction
        feat_l0 = source_images # Simplified: assume conv1 output
        feat_l1 = F.relu(self.bn1(self.conv1(feat_l0))) # Placeholder for ResNet layers
        feat_l2 = F.interpolate(feat_l1, size=target_size, mode='bilinear')
        feat_l3 = F.interpolate(feat_l2, size=target_size, mode='bilinear')
        F_I = torch.cat([feat_l0, feat_l1, feat_l2, feat_l3], dim=1)
        
        # 2. Volumetric Projection
        V_F = back_project_features(F_I, rays_o, rays_d, self.K)
        
        # 3. Depth Encoding
        V_F_flat = V_F.view(B, 512, -1).permute(0, 2, 1)
        V_Z_flat = self.depth_mlp(V_F_flat)
        V_Z = V_Z_flat.view(B, self.K, self.K, self.K, 512).permute(0, 4, 1, 2, 3)
        
        # 4. Feature Aggregation
        w_xy_flat = self.weight_mlp_xy(V_Z_flat).view(B, 1, self.K, self.K, self.K)
        w_xz_flat = self.weight_mlp_xz(V_Z_flat).view(B, 1, self.K, self.K, self.K)
        w_yz_flat = self.weight_mlp_yz(V_Z_flat).view(B, 1, self.K, self.K, self.K)
        
        # 5. Plane Projection
        S_xy = torch.sum(V_Z * F.softmax(w_xy_flat, dim=2), dim=2)
        S_xz = torch.sum(V_Z * F.softmax(w_xz_flat, dim=1), dim=1)
        S_yz = torch.sum(V_Z * F.softmax(w_yz_flat, dim=0), dim=0)
        
        # 6. 2D Convolutional Refinement
        S_xy = self.refine_plane(S_xy)
        S_xz = self.refine_plane(S_xz)
        S_yz = self.refine_plane(S_yz)
        
        # 7 & 8. Sampling
        t = torch.linspace(0.02, 3.0, num_samples, device=source_images.device)
        x = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t.unsqueeze(0)
        d = rays_d.unsqueeze(1).expand(-1, num_samples, -1)
        
        x_xy = x[:, :, [0, 1]]
        x_xz = x[:, :, [0, 2]]
        x_yz = x[:, :, [1, 2]]
        
        ftp_xy = sample_3d(S_xy.permute(0, 2, 3, 4, 1), x_xy)
        ftp_xz = sample_3d(S_xz.permute(0, 2, 3, 4, 1), x_xz)
        ftp_yz = sample_3d(S_yz.permute(0, 2, 3, 4, 1), x_yz)
        ftp = ftp_xy + ftp_xz + ftp_yz
        
        fr = sample_2d(F_I.permute(0, 2, 3, 1), x_xy)
        
        # 9. Positional Encoding
        x_enc = positional_encoding(x, L=10)
        d_enc = positional_encoding(d, L=4)
        
        # 10. Rendering MLP
        input_feat = torch.cat([ftp, x_enc, fr], dim=2)
        h = input_feat
        cond_feat = torch.mean(F_I, dim=[2, 3], keepdim=True).expand(-1, -1, num_samples, -1)
        
        for i, layer in enumerate(self.render_mlp_layers):
            h = self.relu(layer(h))
            if i == 1:
                h = h + cond_feat
            if i == 2 and B > 1:
                h = torch.mean(h, dim=0, keepdim=True)
        
        # 11 & 12. Density & Color
        density = self.density_mlp(h)
        color_input = torch.cat([h, d_enc], dim=2)
        color = self.color_mlp2(self.relu(self.color_mlp1(color_input)))
        
        # 13. Volume Rendering
        rendered_color = volume_render(density, color, t)
        return rendered_color

    def refine_plane(self, S):
        x = self.relu(self.bn1(self.conv1(S)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = F.interpolate(x, scale_factor=2, mode='bilinear')
        x = self.relu(self.bn3(self.conv3(x)))
        x = F.interpolate(x, size=(120, 160), mode='bilinear')
        x = self.relu(self.bn4(self.conv4(x)))
        return x
```

## Operating characteristics
*   **Time Complexity:** Training requires approximately 1 day on 8 A-100 GPUs [S1]. Inference is fast as it does not optimize per-scene latents [S1].
*   **Memory Complexity:** The model has 17M parameters, significantly larger than vanilla NeRF (1.2M rendering MLP) due to the ResNet encoder (~10M) and convolutional blocks [S1]. The 3D feature grid ($K=64$) is a key memory consumer; larger grids cause OOM [S1].
*   **Performance:** On the NeRDS 360 dataset (Single Map, 3 views, zero-shot), NeO 360 achieves PSNR 19.35, SSIM 0.59, LPIPS 0.50 [S1]. It outperforms PixelNeRF and MVSNeRF in zero-shot and finetuning scenarios [S1].
*   **Strengths:** Zero-shot generalization to novel scenes; handles unbounded 360-degree outdoor scenes; effective scene decomposition [S1].
*   **Limitations:** Larger model size; requires careful tuning of grid resolution $K$ to avoid OOM; naive use of triplanes without proper training hurts performance [S1].
*   **When to use:** Few-shot novel view synthesis of outdoor scenes where zero-shot generalization is required [S1].
*   **When not to use:** When memory is extremely constrained; when per-scene optimization is acceptable and fewer parameters are desired [S1].

## Background
NeO 360 was introduced in 2023 by the authors of the paper "NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes" [S1]. It was developed to address the limitations of existing generalizable NeRF variants (like PixelNeRF and MVSNeRF) in handling unbounded 360-degree outdoor scenes with sparse views. The method leverages a large-scale dataset, NeRDS 360, to learn strong scene priors [S1]. It is used for novel-view synthesis, scene decomposition, and 360-degree predictions [S1].

## Sources
[S1] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
