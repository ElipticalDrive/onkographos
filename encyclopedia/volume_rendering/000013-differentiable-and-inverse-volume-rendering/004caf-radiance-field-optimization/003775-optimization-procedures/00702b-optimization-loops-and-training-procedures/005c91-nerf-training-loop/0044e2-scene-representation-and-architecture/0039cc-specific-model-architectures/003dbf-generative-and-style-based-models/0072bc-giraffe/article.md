# GIRAFFE

Also called: Compositional Generative Neural Feature Fields, GIRAFFE Object Representation, GIRAFFE Scene Composition, Generative Inverse Radiance Fields, Generative Neural Feature Fields

## Overview
GIRAFFE represents scenes as compositions of $N$ entities (typically $N-1$ foreground objects and 1 background), where each entity is modeled by a separate generative neural feature field and an affine transformation [S1]. This architecture allows for the disentanglement of individual objects' shapes, appearances, and poses from the background without explicit supervision [S4]. It sets itself apart from single-field generative models like [GRAF](8658-graf.md) by enabling the synthesis of complex scenes with multiple distinct entities that can be controlled independently, while distinguishing itself from [StyleNeRF](8659-stylenerf.md) by using a 2D neural renderer to upsample low-resolution features rather than a StyleGAN-based 3D architecture [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera pose $\xi$ (extrinsics), number of entities $N$, shape latent codes $\mathbf{z}_s^i$, appearance latent codes $\mathbf{z}_a^i$ for each entity $i \in \{1, \dots, N\}$, and transformation parameters $\mathbf{T}_i = \{\mathbf{s}_i, \mathbf{t}_i, \mathbf{R}_i\}$ for each entity [S1].
*   **Outputs:** A synthesized RGB image $\hat{\mathbf{I}} \in \mathbb{R}^{H \times W \times 3}$ (typically $64 \times 64$ or $256 \times 256$) [S1].

**Data Structures:**
1.  **Feature Field ($h_\theta$):** An MLP parameterized by $\theta$ [S1].
    *   **Input:** Positional encoded position $\gamma(k^{-1}(\mathbf{x}))$, positional encoded direction $\gamma(k^{-1}(\mathbf{d}))$, shape latent $\mathbf{z}_s$, appearance latent $\mathbf{z}_a$ [S1].
    *   **Output:** Density $\sigma \in \mathbb{R}$ and feature vector $\mathbf{f} \in \mathbb{R}^{M_f}$ [S1].
    *   **Architecture:** 8 layers, hidden dimension 128, ReLU activations. Density head dim 1, feature head dim $M_f$ [S1]. Positional encoding dimensions: $L_x = 2 \cdot 3 \cdot 10$ for position, $L_d = 2 \cdot 3 \cdot 4$ for direction [S1].
2.  **Background Field ($h_N$):** Same architecture as object fields but with half the layers and half the hidden dimension [S1].
3.  **2D Neural Renderer ($\pi_\theta^{\text{neural}}$):** A 2D CNN mapping low-res feature maps to high-res RGB [S1].
    *   **Input:** Feature image $I_V \in \mathbb{R}^{H_V \times W_V \times M_f}$ (typically $16 \times 16$) [S1].
    *   **Output:** RGB image $\hat{\mathbf{I}} \in \mathbb{R}^{H \times W \times 3}$ (typically $64 \times 64$ or $256 \times 256$) [S1].
    *   **Architecture:** Leaky ReLU activations. Combines nearest neighbor upsampling with $3 \times 3$ convolutions. Maps features to RGB at every spatial resolution via $3 \times 3$ conv, adds to previous output via bilinear upsampling (skip connections). Final layer applies sigmoid [S1].
4.  **Discriminator ($D_\phi$):** A CNN with Leaky ReLU activations [S1].

**Parameters:**
*   $N$: Number of entities. Fixed or varied per dataset [S1].
*   $M_f$: Feature vector dimension. 128 for $64 \times 64$ output, 256 for $256 \times 256$ output [S1].
*   $N_s$: Number of sample points per ray. Value: 64 [S1].
*   $H_V, W_V$: Resolution of intermediate feature image. Value: 16 [S1].
*   $\lambda$: R1 penalty weight. Value: 10 [S1].
*   Optimizer: RMSprop [S1].
*   Learning Rates: Generator $1 \times 10^{-4}$ (or $2.5 \times 10^{-4}$ for 256px), Discriminator $5 \times 10^{-4}$ [S1].
*   Batch Size: 32 [S1].
*   EMA Decay: 0.999 for generator weights [S1].

**Steps:**

1.  **Sample Inputs:** Sample $N \sim p_N$, latent codes $\mathbf{z}_s^i, \mathbf{z}_a^i \sim \mathcal{N}(0, I)$, camera pose $\xi \sim p_\xi$, and transformations $\mathbf{T}_i \sim p_T$ for each entity $i$ [S1].
2.  **Define Transformations:** For each entity $i$, define the transformation from object space to scene space $k_i(\mathbf{x})$ [S1].
    *   For background ($i=N$): Fix scale $\mathbf{s}_N$ and translation $\mathbf{t}_N$ to span the entire scene and center at the origin [S1].
    *   For objects ($i < N$): Use learnable $\mathbf{s}_i, \mathbf{t}_i, \mathbf{R}_i$ [S1].
    *   The transformation is defined as:
        $$ k_i(\mathbf{x}) = \mathbf{R}_i \begin{bmatrix} s_{i,1} & 0 & 0 & 0 \\ 0 & s_{i,2} & 0 & 0 \\ 0 & 0 & s_{i,3} & 0 \\ 0 & 0 & 0 & s_{i,3} \end{bmatrix} \mathbf{x} + \mathbf{t}_i $$
        Note: The source matrix uses $s_3$ for the last diagonal element, implying anisotropic scaling where the homogeneous coordinate is scaled by $s_3$ [S1].
3.  **Ray Sampling:** For each pixel in the image defined by camera pose $\xi$, generate a ray $\mathbf{d}$. Sample $N_s=64$ points $\{\mathbf{x}_j\}_{j=1}^{N_s}$ along the ray [S1].
4.  **Evaluate Feature Fields:** For each sample point $\mathbf{x}_j$ and direction $\mathbf{d}$:
    *   Transform point and direction to canonical object space for each entity $i$: $\mathbf{x}'_j = k_i^{-1}(\mathbf{x}_j)$, $\mathbf{d}'_j = k_i^{-1}(\mathbf{d})$ [S1].
    *   Query the shared feature field $h_\theta$ (or background field for $i=N$) with inputs $\gamma(\mathbf{x}'_j)$, $\gamma(\mathbf{d}'_j)$, $\mathbf{z}_s^i$, $\mathbf{z}_a^i$ to get $(\sigma_{i,j}, \mathbf{f}_{i,j})$ [S1].
5.  **Compose Entities (Composition Operator):** Combine the outputs from all $N$ entities at point $\mathbf{x}_j$ using the composition operator $C$:
    $$ \sigma_j = \sum_{i=1}^N \sigma_{i,j} $$
    $$ \mathbf{f}_j = \frac{1}{\sigma_j} \sum_{i=1}^N \sigma_{i,j} \mathbf{f}_{i,j} $$
    This ensures gradient flow to all entities with a density greater than 0 [S1].
6.  **Volume Render Features:** Compute the final feature vector $\mathbf{f}$ for the ray using numerical integration:
    $$ \mathbf{f} = \sum_{j=1}^{N_s} \tau_j \alpha_j \mathbf{f}_j $$
    where:
    $$ \alpha_j = 1 - e^{-\sigma_j \delta_j} $$
    $$ \tau_j = \prod_{k=1}^{j-1} (1 - \alpha_k) $$
    $$ \delta_j = \|\mathbf{x}_{j+1} - \mathbf{x}_j\|_2 $$
    This produces a low-resolution feature image $I_V \in \mathbb{R}^{16 \times 16 \times M_f}$ [S1].
7.  **2D Neural Rendering:** Upsample $I_V$ to the final high-resolution RGB image $\hat{\mathbf{I}}$ using the 2D CNN $\pi_\theta^{\text{neural}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureFieldMLP(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=8, out_dim_f=128):
        super().__init__()
        # Input: pos_enc (60) + dir_enc (24) + z_s (128) + z_a (128) = 320
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(320, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, 1 + out_dim_f))
        self.relu = nn.ReLU()

    def forward(self, pos_enc, dir_enc, z_s, z_a):
        x = torch.cat([pos_enc, dir_enc, z_s, z_a], dim=-1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.relu(x)
        density, feature = torch.split(x, [1, x.shape[-1]-1], dim=-1)
        return density.squeeze(-1), feature

class NeuralRenderer(nn.Module):
    def __init__(self, in_ch, out_ch=3, base_res=16, target_res=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 3, 3, padding=1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.base_res = base_res
        self.target_res = target_res

    def forward(self, feature_map):
        # feature_map: (B, H_V, W_V, M_f) -> (B, M_f, H_V, W_V)
        x = feature_map.permute(0, 3, 1, 2)
        # Nearest neighbor upsampling to intermediate resolution
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.leaky_relu(self.conv1(x))
        # Further upsampling and convolution
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.leaky_relu(self.conv2(x))
        # Final RGB output
        rgb = torch.sigmoid(self.conv3(x))
        return rgb

def positional_encoding(position, num_freqs=10, include_input=True):
    scales = torch.tensor([2**i for i in range(num_freqs)])
    scaled_position = position.unsqueeze(-1) * scales
    encoded = torch.cat([torch.sin(scaled_position), torch.cos(scaled_position)], dim=-1)
    if include_input:
        encoded = torch.cat([position, encoded], dim=-1)
    return encoded

def compose_entities(densities, features):
    """
    densities: (N, Ns)
    features: (N, Ns, Mf)
    """
    sigma_total = densities.sum(dim=0) # (Ns,)
    # Avoid division by zero
    sigma_total = torch.clamp(sigma_total, min=1e-6)
    f_composed = (densities.unsqueeze(-1) * features).sum(dim=0) / sigma_total.unsqueeze(-1)
    return sigma_total, f_composed

def volume_render(densities, features, deltas):
    """
    densities: (Ns,)
    features: (Ns, Mf)
    deltas: (Ns,) distance between samples
    """
    alphas = 1.0 - torch.exp(-densities * deltas)
    transmittances = torch.cumprod(1.0 - alphas + 1e-10, dim=0)
    transmittances = torch.cat([torch.ones_like(transmittances[:1]), transmittances[:-1]], dim=0)
    weights = alphas * transmittances
    feature = (weights.unsqueeze(-1) * features).sum(dim=0)
    return feature

def transform_to_object_space(rays_o, rays_d, s, t, R):
    # k(x) = R * diag(s) * x + t
    # k^{-1}(x) = diag(1/s) * R^T * (x - t)
    x_obj = (rays_o - t) @ R.T / s
    d_obj = rays_d @ R.T / s
    return x_obj, d_obj

def render_giraffe(rays_o, rays_d, z_s_list, z_a_list, T_list, N, Mf, feature_field, neural_renderer):
    # 1. Sample points along rays for all pixels
    # rays_o, rays_d: (H, W, 3)
    t_vals = torch.linspace(0, 1, 64)
    z_vals = rays_o[..., :1] + rays_d[..., :1] * t_vals.unsqueeze(-1)
    
    # 2. Evaluate Feature Fields
    all_densities = []
    all_features = []
    
    for i in range(N):
        # Get transformation for entity i
        s, t, R = T_list[i]
        
        # Transform points to object space
        x_obj, d_obj = transform_to_object_space(rays_o, rays_d, s, t, R)
        
        # Positional Encoding
        pos_enc = positional_encoding(x_obj, num_freqs=10) # 2*3*10 = 60 dims
        dir_enc = positional_encoding(d_obj, num_freqs=4) # 2*3*4 = 24 dims
        
        # Query MLP
        density, feature = feature_field(pos_enc, dir_enc, z_s_list[i], z_a_list[i])
        
        all_densities.append(density)
        all_features.append(feature)
        
    # Stack entities
    densities = torch.stack(all_densities, dim=0) # (N, Ns)
    features = torch.stack(all_features, dim=0) # (N, Ns, Mf)
    
    # 3. Compose
    sigma_total, f_composed = compose_entities(densities, features) # (Ns,), (Ns, Mf)
    
    # 4. Volume Render
    # Compute deltas
    deltas = torch.cat([z_vals[..., 1:] - z_vals[..., :-1], torch.zeros_like(z_vals[..., -1:])], dim=-1)
    
    f_final = volume_render(sigma_total, f_composed, deltas) # (H, W, Mf)
    
    # 5. 2D Neural Rendering
    # f_final is (H, W, Mf). Reshape to (1, Mf, H, W) for CNN
    feature_map = f_final.unsqueeze(0)
    rgb_image = neural_renderer(feature_map)
    
    return rgb_image
```

**Subtopics:**
*   **GIRAFFE HD:** An extension that retains 3D controllability while generating images of much higher quality and resolution (exceeding 512x512) using a StyleGAN2-based architecture [S4]. [Link](9573-giraffe-hd.md) (Hypothetical link based on sibling structure).
*   **UrbanGIRAFFE:** Extends the concept by using coarse panoptic priors in the form of semantic voxel grids and object layouts to enhance scene understanding [S4]. [Link](9574-urban-giraffe.md) (Hypothetical link).

## Operating characteristics
*   **Time Complexity:** Rendering involves querying $N$ MLPs for $N_s$ points per pixel, followed by a 2D CNN. The 2D upsampling from $16 \times 16$ to $64 \times 64$ or $256 \times 256$ is significantly faster than full 3D high-resolution rendering [S1].
*   **Memory Complexity:** Less demanding on memory when scaling up to higher resolutions compared to voxel-based techniques, though it still requires considerable computational power to train and render at high resolutions [S4].
*   **Strengths:** Disentangles object shape, appearance, and pose from the background without explicit supervision [S4]. Allows independent control over individual entities in a scene [S1].
*   **Limitations:** Requires considerable computational power to train and render at high resolutions [S4]. The composition operator assumes non-solid objects (alpha blending), which may not handle occlusion perfectly for solid objects [S1].
*   **When to use:** When generating scenes with multiple distinct, controllable objects is required, and explicit segmentation labels are not available [S4].
*   **When not to use:** For scenes with a single dominant object where simpler models like [GRAF](8658-graf.md) suffice, or when real-time rendering is critical without the 2D upsampling step [S4].

## Background
GIRAFFE was introduced by Nagano et al. in 2021 [S1]. It builds upon [GRAF](8658-graf.md) by enhancing the approach to represent scenes through compositional generative neural feature fields, allowing for the disentanglement of individual objects' shapes and appearances from backgrounds [S4]. It is used for synthesizing novel views of complex scenes composed of multiple entities, such as chairs, cats, and human faces, from unposed images [S1].

## Sources
[S1] GIRAFFE: Representing Scenes as Compositional Generative Neural Feature Fields, https://github.com/chaerinkong/paper-reviews/issues/63, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
