# GIRAFFE

Also called: Compositional Generative Neural Feature Fields, GIRAFFE Object Representation, GIRAFFE Scene Composition, Generative Inverse Radiance Fields, Generative Neural Feature Fields

## Overview
GIRAFFE represents scenes as compositions of $N$ entities (foreground objects and a background), where each entity has a separate generative neural feature field and an affine transformation, allowing independent control over pose, shape, and appearance [S1]. It disentangles individual objects' shapes and appearances from backgrounds without explicit supervision [S4]. Scenes are parameterized as a composition of several foreground object NeRFs and a single background NeRF [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera pose $\xi$, number of entities $N$, shape latent codes $\mathbf{z}_s^i$ and appearance latent codes $\mathbf{z}_a^i$ for each entity $i \in \{1, \dots, N\}$, and transformation parameters $\mathbf{T}_i = \{\mathbf{s}_i, \mathbf{t}_i, \mathbf{R}_i\}$ [S1].
- **Outputs:** A synthesized RGB image $\hat{\mathbf{I}} \in \mathbb{R}^{H \times W \times 3}$ [S1].

**Data Structures:**
1. **Entity Feature Field ($h_\theta$):** Shared-weight MLP for all foreground objects [S1].
    - **Input:** Encoded canonical position $\gamma(k^{-1}(\mathbf{x}))$, encoded canonical direction $\gamma(k^{-1}(\mathbf{d}))$, shape latent $\mathbf{z}_s$, appearance latent $\mathbf{z}_a$ [S1].
    - **Architecture:** 8 hidden layers, hidden dimension 128, ReLU activations [S1].
    - **Heads:** Density head (dim 1), Feature head (dim $M_f$) [S1].
    - **Positional Encoding:** $L_x = 2 \cdot 3 \cdot 10$ dimensions for position, $L_d = 2 \cdot 3 \cdot 4$ dimensions for direction [S1].
2. **Background Feature Field ($h_\theta^N$):** MLP for the background entity [S1].
    - **Architecture:** Half the layers and hidden dimension of the foreground field (4 layers, dim 64) [S1].
    - **Transformations:** Scale $\mathbf{s}_N$ and translation $\mathbf{t}_N$ are fixed to span the entire scene and center at the origin [S1].
3. **Feature Image ($I_V$):** Low-resolution feature map $\mathbb{R}^{H_V \times W_V \times M_f}$ [S1].
    - **Resolution:** $16 \times 16$ pixels [S1].
    - **Dimensionality $M_f$:** 128 for $64 \times 64$ output, 256 for $256 \times 256$ output [S1].
4. **2D Neural Renderer ($\pi_\theta^{\text{neural}}$):** CNN mapping $I_V$ to RGB [S1].
    - **Architecture:** 2D CNN with Leaky ReLU. Combines nearest neighbor upsampling with $3 \times 3$ convolutions [S1]. Maps feature image to RGB at every spatial resolution via $3 \times 3$ conv, adds to previous output via bilinear upsampling (skip connections) [S1]. Final layer applies sigmoid [S1].

**Numbered Steps:**

1. **Sample Latents and Transforms:** For each entity $i \in \{1, \dots, N\}$, sample shape latent $\mathbf{z}_s^i \sim \mathcal{N}(0, I)$ and appearance latent $\mathbf{z}_a^i \sim \mathcal{N}(0, I)$ [S1]. Sample transformation $\mathbf{T}_i = \{\mathbf{s}_i, \mathbf{t}_i, \mathbf{R}_i\}$ from distribution $p_T$ [S1]. For the background ($i=N$), fix $\mathbf{s}_N, \mathbf{t}_N$ [S1].
2. **Transform Coordinates:** For a point $\mathbf{x}$ and direction $\mathbf{d}$ in scene space, compute canonical object space coordinates for entity $i$: $k_i^{-1}(\mathbf{x}) = \mathbf{R}_i^{-1} (\mathbf{x} - \mathbf{t}_i) / \mathbf{s}_i$ and $k_i^{-1}(\mathbf{d}) = \mathbf{R}_i^{-1} \mathbf{d} / \mathbf{s}_i$ [S1]. The forward transformation uses a diagonal scale matrix $\text{diag}(s_1, s_2, s_3, s_3)$ for homogeneous coordinates [S1].
3. **Evaluate Feature Fields:** For each entity $i$, query the feature field $h_\theta$ (or $h_\theta^N$ for background) with encoded canonical coordinates and latents: $(\sigma_i, \mathbf{f}_i) = h_\theta(\gamma(k_i^{-1}(\mathbf{x})), \gamma(k_i^{-1}(\mathbf{d})), \mathbf{z}_s^i, \mathbf{z}_a^i)$, where $\sigma_i \in \mathbb{R}^+$ is density and $\mathbf{f}_i \in \mathbb{R}^{M_f}$ is the feature vector [S1].
4. **Compose Entities:** Combine densities and features from all $N$ entities at point $\mathbf{x}$ using the composition operator $C$: $\sigma(\mathbf{x}, \mathbf{d}) = \sum_{i=1}^N \sigma_i$ and $\mathbf{f}(\mathbf{x}, \mathbf{d}) = \frac{1}{\sigma(\mathbf{x}, \mathbf{d})} \sum_{i=1}^N \sigma_i \mathbf{f}_i$ [S1]. If $\sigma = 0$, $\mathbf{f}$ is undefined [S1].
5. **Volume Render Feature Image:** For each pixel, sample $N_s = 64$ points $\mathbf{x}_j$ along the ray $\mathbf{d}$ [S1]. Compute transmittance $\tau_j$, alpha $\alpha_j$, and distance $\delta_j$: $\alpha_j = 1 - e^{-\sigma_j \delta_j}$, $\tau_j = \prod_{k=1}^{j-1} (1 - \alpha_k)$, $\delta_j = \|\mathbf{x}_{j+1} - \mathbf{x}_j\|_2$ [S1]. Render the feature vector $\mathbf{f}$ for the pixel: $\mathbf{f}_{\text{pixel}} = \sum_{j=1}^{N_s} \tau_j \alpha_j \mathbf{f}_j$ [S1]. Assemble these into the low-resolution feature image $I_V$ ($16 \times 16$) [S1].
6. **2D Neural Rendering:** Upsample $I_V$ to final resolution ($64 \times 64$ or $256 \times 256$) using $\pi_\theta^{\text{neural}}$ to produce $\hat{\mathbf{I}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GIRAFFE:
    def __init__(self, N_entities, M_f, H_out, W_out, H_v=16, W_v=16, N_s=64):
        self.N = N_entities
        self.M_f = M_f
        self.H_out, self.W_out = H_out, W_out
        self.H_v, self.W_v = H_v, W_v
        self.N_s = N_s

        # Shared foreground feature field MLP
        self.feature_field = nn.Sequential(
            nn.Linear(60 + 24 + 512, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU()
        )
        self.density_head = nn.Linear(128, 1)
        self.feature_head = nn.Linear(128, M_f)

        # Background feature field (half size)
        self.bg_feature_field = nn.Sequential(
            nn.Linear(60 + 24 + 512, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU()
        )
        self.bg_density_head = nn.Linear(64, 1)
        self.bg_feature_head = nn.Linear(64, M_f)

        # 2D Neural Renderer
        self.neural_renderer = NeuralRenderer2D(H_v, W_v, M_f, H_out, W_out)

    def positional_encoding(self, x, L):
        freq_bands = 2.0 ** torch.linspace(0, L-1, L).to(x.device) * torch.pi
        x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
        return torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)

    def transform_to_canonical(self, x, d, s, t, R):
        x_canonical = torch.matmul(R.transpose(-2, -1), (x - t).unsqueeze(-1)).squeeze(-1) / s
        d_canonical = torch.matmul(R.transpose(-2, -1), d.unsqueeze(-1)).squeeze(-1) / s
        return x_canonical, d_canonical

    def query_field(self, x, d, z_s, z_a, is_bg=False):
        pos_enc = self.positional_encoding(x, 10)
        dir_enc = self.positional_encoding(d, 4)
        latents = torch.cat([z_s, z_a], dim=-1)
        input_feat = torch.cat([pos_enc, dir_enc, latents], dim=-1)

        if is_bg:
            h = self.bg_feature_field(input_feat)
            sigma = self.bg_density_head(h)
            f = self.bg_feature_head(h)
        else:
            h = self.feature_field(input_feat)
            sigma = self.density_head(h)
            f = self.feature_head(h)
        return sigma, f

    def forward(self, camera_poses, entity_transforms, z_s, z_a):
        B = camera_poses.shape[0]
        N = self.N

        # Ray sampling: camera_poses is (B, 4, 4) extrinsics
        ray_origins, ray_directions = self.sample_rays(camera_poses, self.H_v, self.W_v)

        # Sample points along rays: (B, H_v, W_v, N_s, 3)
        t_vals = torch.linspace(0, 1, self.N_s, device=camera_poses.device).view(1, 1, 1, -1)
        x_samples = ray_origins.unsqueeze(-2) + t_vals.unsqueeze(-1) * ray_directions.unsqueeze(-2)
        d_samples = ray_directions.unsqueeze(-2).expand_as(x_samples)
        delta = torch.diff(x_samples, dim=-2).norm(dim=-1) # (B, H_v, W_v, N_s-1)
        # Pad delta to match N_s
        delta = torch.cat([delta, delta[..., -1:].expand(-1,-1,-1,1)], dim=-2)

        all_sigmas = []
        all_features = []

        for i in range(N):
            is_bg = (i == N - 1)
            s = entity_transforms[i]['s']
            t = entity_transforms[i]['t']
            R = entity_transforms[i]['R']

            x_can, d_can = self.transform_to_canonical(x_samples, d_samples, s, t, R)
            sigma_i, f_i = self.query_field(x_can, d_can, z_s[:, i, :], z_a[:, i, :], is_bg=is_bg)
            all_sigmas.append(sigma_i)
            all_features.append(f_i)

        sigmas = torch.stack(all_sigmas, dim=-1) # (B, H_v, W_v, N_s, N)
        features = torch.stack(all_features, dim=-1) # (B, H_v, W_v, N_s, N)

        # Composition per sample point
        sigma_total = sigmas.sum(dim=-1) # (B, H_v, W_v, N_s)
        # Avoid division by zero
        sigma_safe = torch.clamp(sigma_total, min=1e-5)
        f_composed = (features * sigma_total.unsqueeze(-1)).sum(dim=-1) / sigma_safe.unsqueeze(-1)

        # Volume Rendering
        alpha = 1.0 - torch.exp(-sigma_total * delta) # (B, H_v, W_v, N_s)
        one_minus_alpha = 1.0 - alpha
        # Transmittance: tau_j = prod_{k=1}^{j-1} (1 - alpha_k)
        # Cumprod along N_s dimension. Add 1.0 at start.
        cum_prod = torch.cat([torch.ones(B, self.H_v, self.W_v, 1, device=camera_poses.device),
                              torch.cumprod(one_minus_alpha[:, :, :, :-1], dim=-1)], dim=-1)
        tau = cum_prod

        # Render feature image
        f_pixel = (tau * alpha.unsqueeze(-1) * f_composed).sum(dim=-2) # Sum over N_s
        feature_image = f_pixel.permute(0, 2, 3, 1) # (B, H_v, W_v, M_f) -> (B, M_f, H_v, W_v) for CNN

        # 2D Neural Rendering
        rgb_image = self.neural_renderer(feature_image)
        return rgb_image

    def sample_rays(self, camera_poses, H, W):
        # Simplified ray sampling from camera extrinsics
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        x_ndc = (2.0 * x / W - 1.0).view(1, H, W, 1)
        y_ndc = (2.0 * y / H - 1.0).view(1, H, W, 1)
        z_ndc = torch.ones_like(x_ndc)
        dirs_ndc = torch.cat([x_ndc, y_ndc, z_ndc], dim=-1)

        inv_extr = torch.inverse(camera_poses)
        dirs_cam = torch.matmul(inv_extr[:, :3, :3], dirs_ndc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        dirs_cam = F.normalize(dirs_cam, dim=-1)
        origins = inv_extr[:, :3, 3].unsqueeze(1).unsqueeze(1).expand(-1, H, W, 3)
        return origins, dirs_cam

class NeuralRenderer2D(nn.Module):
    def __init__(self, H_v, W_v, M_f, H_out, W_out):
        super().__init__()
        self.H_v, self.W_v = H_v, W_v
        self.H_out, self.W_out = H_out, W_out
        self.conv1 = nn.Conv2d(M_f, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, size=(self.H_out, self.W_out), mode='nearest')
        x = F.leaky_relu(self.conv1(x))
        x = F.leaky_relu(self.conv2(x))
        x = self.conv3(x)
        x = torch.sigmoid(x)
        return x.permute(0, 2, 3, 1)
```

**Parameters:**
- $N$: Number of entities. Fixed or varied per dataset [S1].
- $M_f$: Feature vector dimension. 128 for $64 \times 64$ output, 256 for $256 \times 256$ output [S1].
- $N_s$: Number of sample points per ray. 64 [S1].
- Feature Image Resolution: $16 \times 16$ [S1].
- Generator MLP: 8 layers, hidden dim 128, ReLU [S1].
- Positional Encoding: $L_x = 60$ dims, $L_d = 24$ dims [S1].
- Optimizer: RMSprop. Generator LR: $1 \times 10^{-4}$ ($2.5 \times 10^{-4}$ for 256x256) [S1]. Discriminator LR: $5 \times 10^{-4}$. Batch size: 32. EMA decay: 0.999 [S1].
- GAN Penalty: $\lambda = 10$ [S1].

**Edge Cases and Pitfalls:**
- **Empty Rays:** If $\sigma = 0$ for all entities at a point, the feature vector is undefined [S1]. The composition operator assumes $\sigma > 0$ [S1].
- **Computational Cost:** Requires considerable computational power to train and render at high resolutions, though less memory than voxel-based techniques [S4].
- **Background Handling:** The background entity has fixed transformations [S1]. If the scene does not span the entire canonical space, artifacts may occur [S1].

## Subtopics

### Generative Latent Optimization
Optimizes latent codes for a single image [G]. GIRAFFE uses sampled latents for generation [S1].

### Adversarial Training (GAN)
GIRAFFE uses a non-saturating GAN objective with R1 gradient penalty [S1].

### StyleNeRF
Uses style-based generation for the whole scene [S1]. GIRAFFE uses compositional fields [S1].

### HyperNeRFGAN
Uses hypernetworks for dynamic scenes. GIRAFFE uses static latent codes per entity [S2, unofficial].

### Latent-NeRF
Uses a single latent code for the scene. GIRAFFE uses multiple codes [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Rendering involves $N$ MLP queries per sample point, $N_s$ samples per pixel, and $H \times W$ pixels [S1]. Complexity is $O(N \cdot N_s \cdot H \cdot W)$ [G]. The 2D neural renderer adds $O(H \cdot W)$ convolutional cost [S1].
- **Memory Complexity:** Stores $N$ feature fields (shared weights for foregrounds) and the feature image $I_V$ [S1]. Memory usage is lower than voxel-based techniques [S4].
- **Performance:** Trained on datasets like Chairs, Cats, CelebA. Renders at $64 \times 64$ or $256 \times 256$ [S1].
- **Strengths:** Disentangles objects and background without supervision. Allows independent control of pose, shape, and appearance [S1].
- **Limitations:** High computational cost for training and high-resolution rendering [S4].

## Background
GIRAFFE was introduced by Nagano et al. in 2021 [S1]. It builds on GRAF by extending it to compositional scenes [S4]. It is used for generative modeling of scenes with multiple objects [S2, unofficial].

## Sources
[S1] GIRAFFE: Representing Scenes as Compositional Generative Neural Feature Fields, https://github.com/chaerinkong/paper-reviews/issues/63, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
