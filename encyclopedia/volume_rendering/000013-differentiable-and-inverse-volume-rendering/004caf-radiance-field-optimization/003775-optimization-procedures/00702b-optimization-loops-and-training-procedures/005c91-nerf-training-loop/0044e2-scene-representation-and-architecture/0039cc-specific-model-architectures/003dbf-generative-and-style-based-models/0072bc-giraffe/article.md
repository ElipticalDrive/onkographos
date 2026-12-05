# GIRAFFE

Also called: Compositional Generative Neural Feature Fields, GIRAFFE Object Representation, GIRAFFE Scene Composition, Generative Inverse Radiance Fields, Generative Neural Feature Fields

## Overview
GIRAFFE represents scenes as a composition of $N$ distinct entities (foreground objects and a background), where each entity is modeled by a separate generative neural feature field conditioned on its own latent code [S1][S2, unofficial]. This approach disentangles the shape and appearance of individual objects from the background without explicit supervision, allowing for independent control over pose, shape, and appearance of each entity [S1, S4]. Unlike single-field generative models like [GRAF](link) or [pi-GAN](10298-pi-gan.md) which synthesize simple, often single-object scenes, GIRAFFE explicitly models scene compositionality, enabling the generation of complex multi-object scenes [S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera pose $\xi$, number of entities $N$, latent codes for shape $\mathbf{z}_s^i$ and appearance $\mathbf{z}_a^i$ for each entity $i \in \{1, \dots, N\}$, and transformation parameters $\mathbf{T}_i = \{\mathbf{s}_i, \mathbf{t}_i, \mathbf{R}_i\}$ for each entity.
*   **Outputs:** A synthesized RGB image $\hat{\mathbf{I}} \in \mathbb{R}^{H \times W \times 3}$.

**Data Structures:**
1.  **Feature Field MLP ($h_\theta$):**
    *   **Architecture:** 8-layer MLP with ReLU activations. Hidden dimension: 128.
    *   **Input:** Concatenated positional encoding of transformed position $\gamma(k^{-1}(\mathbf{x}))$, directional encoding $\gamma(k^{-1}(\mathbf{d}))$, and latent codes $[\mathbf{z}_s^i, \mathbf{z}_a^i]$.
    *   **Output Heads:**
        *   Density head: scalar $\sigma \in \mathbb{R}^+$.
        *   Feature head: vector $\mathbf{f} \in \mathbb{R}^{M_f}$.
    *   **Note:** All foreground object fields share weights $\theta$. The background field ($i=N$) uses half the layers and hidden dimension [S1].
2.  **Positional Encoding:**
    *   Position $\mathbf{x}$: $L_x = 2 \cdot 3 \cdot 10 = 60$ dimensions.
    *   Direction $\mathbf{d}$: $L_d = 2 \cdot 3 \cdot 4 = 24$ dimensions [S1].
3.  **Transformation Parameters $\mathbf{T}_i$:**
    *   Scale $\mathbf{s}_i \in \mathbb{R}^3$, Translation $\mathbf{t}_i \in \mathbb{R}^3$, Rotation $\mathbf{R}_i \in SO(3)$ [S1].
    *   Background ($i=N$): $\mathbf{s}_N$ and $\mathbf{t}_N$ are fixed to span the scene and center at the origin. Foreground $\mathbf{T}_i$ are learnable or sampled [S1].
4.  **2D Neural Renderer ($\pi_\theta^{\text{neural}}$):**
    *   **Input:** Low-resolution feature image $\mathbf{I}_V \in \mathbb{R}^{H_V \times W_V \times M_f}$ (typically $16 \times 16$).
    *   **Output:** High-resolution RGB image $\hat{\mathbf{I}} \in \mathbb{R}^{H \times W \times 3}$ (typically $64 \times 64$ or $256 \times 256$).
    *   **Architecture:** 2D CNN with Leaky ReLU. Uses nearest-neighbor upsampling combined with $3 \times 3$ convolutions. Skip connections add bilinearly upsampled previous outputs to the current convolutional output. Final layer applies sigmoid [S1].

**Numbered Steps:**

1.  **Sample Inputs:** Sample $N \sim p_N$, latent codes $\mathbf{z}_s^i, \mathbf{z}_a^i \sim \mathcal{N}(0, I)$, camera pose $\xi \sim p_\xi$, and transformations $\mathbf{T}_i \sim p_T$ for each entity $i=1 \dots N$ [S1].
2.  **Define Transformations:** For each entity $i$, define the transformation $k_i(\mathbf{x})$ mapping object space to scene space:
    $$ k_i(\mathbf{x}) = \mathbf{R}_i \begin{bmatrix} s_{i,1} & 0 & 0 & 0 \\ 0 & s_{i,2} & 0 & 0 \\ 0 & 0 & s_{i,3} & 0 \\ 0 & 0 & 0 & s_{i,3} \end{bmatrix} \mathbf{x} + \mathbf{t}_i $$
    where $\mathbf{x}$ is a homogeneous coordinate in object space [S1].
3.  **Ray Casting:** For each pixel in the image defined by camera pose $\xi$, generate a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$. Sample $N_s = 64$ points $\{\mathbf{x}_j\}_{j=1}^{N_s}$ along the ray [S1].
4.  **Evaluate Feature Fields:** For each sample point $\mathbf{x}_j$ and ray direction $\mathbf{d}$, and for each entity $i$:
    a. Compute inverse transformed position and direction: $\mathbf{x}'_j = k_i^{-1}(\mathbf{x}_j)$, $\mathbf{d}'_j = k_i^{-1}(\mathbf{d})$.
    b. Apply positional encoding $\gamma$.
    c. Concatenate encoded position, direction, and latent codes $[\mathbf{z}_s^i, \mathbf{z}_a^i]$.
    d. Pass through shared MLP $h_\theta$ to get density $\sigma_{i,j}$ and feature vector $\mathbf{f}_{i,j}$ [S1].
5.  **Compose Entities (Composition Operator):** For each sample point $\mathbf{x}_j$, compute the total density and weighted feature vector from all $N$ entities:
    $$ \sigma_j = \sum_{i=1}^N \sigma_{i,j} $$
    $$ \mathbf{f}_j = \frac{1}{\sigma_j} \sum_{i=1}^N \sigma_{i,j} \mathbf{f}_{i,j} \quad \text{if } \sigma_j > 0, \text{ else } \mathbf{0} $$
    This ensures gradient flow to all entities with non-zero density [S1].
6.  **Volume Render Features:** Compute the final feature vector $\mathbf{f}$ for the pixel by integrating along the ray:
    $$ \mathbf{f} = \sum_{j=1}^{N_s} \tau_j \alpha_j \mathbf{f}_j $$
    where $\alpha_j = 1 - e^{-\sigma_j \delta_j}$, $\tau_j = \prod_{k=1}^{j-1} (1 - \alpha_k)$, and $\delta_j = \|\mathbf{x}_{j+1} - \mathbf{x}_j\|_2$ [S1].
7.  **Render Feature Image:** Repeat steps 3-6 for all pixels to generate the low-resolution feature image $\mathbf{I}_V \in \mathbb{R}^{H_V \times W_V \times M_f}$ [S1].
8.  **2D Neural Rendering:** Upsample $\mathbf{I}_V$ to the final high-resolution RGB image $\hat{\mathbf{I}}$ using the 2D CNN $\pi_\theta^{\text{neural}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, L_x, L_d):
        super().__init__()
        self.L_x = L_x
        self.L_d = L_d

    def forward(self, x, d):
        # x: (..., 3), d: (..., 3)
        # Standard positional encoding implementation assumed
        # Returns concatenated encodings
        pass

class FeatureFieldMLP(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=8, M_f=128):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.relu = nn.ReLU()
        self.density_head = nn.Linear(hidden_dim, 1)
        self.feature_head = nn.Linear(hidden_dim, M_f)
        # Initialize weights appropriately

    def forward(self, x_enc, d_enc, z_s, z_a):
        # x_enc: (..., L_x), d_enc: (..., L_d), z_s, z_a: (..., latent_dim)
        input_vec = torch.cat([x_enc, d_enc, z_s, z_a], dim=-1)
        h = input_vec
        for layer in self.layers:
            h = self.relu(layer(h))
        sigma = torch.relu(self.density_head(h)) # Ensure positive density
        f = self.feature_head(h)
        return sigma, f

class NeuralRenderer(nn.Module):
    def __init__(self, H_in, W_in, M_f, H_out, W_out):
        super().__init__()
        self.H_in, self.W_in = H_in, W_in
        self.H_out, self.W_out = H_out, W_out
        # Simple CNN for upsampling and RGB conversion
        # Using nearest neighbor + conv + skip connections as described
        self.conv1 = nn.Conv2d(M_f, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 3, 3, padding=1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, I_V):
        # I_V: (B, M_f, H_in, W_in)
        x = self.leaky_relu(self.conv1(I_V))
        x_up = F.interpolate(x, scale_factor=2, mode='nearest')
        x_skip = F.interpolate(x_up, scale_factor=2, mode='bilinear') # Approximation of skip logic
        # Note: Exact skip connection logic from paper: "add to previous output via bilinear upsampling"
        # Simplified for clarity:
        x = self.leaky_relu(self.conv2(x_up))
        x_up2 = F.interpolate(x, scale_factor=2, mode='nearest')
        x_final = self.sigmoid(self.conv3(x_up2))
        return x_final

def transform_point(x, s, t, R):
    # x: (..., 3)
    # s: (3,), t: (3,), R: (3,3)
    # Homogeneous transform matrix construction
    S = torch.diag(s)
    # x is treated as homogeneous (x, 1) implicitly in the formula
    # k(x) = R * diag(s) * x + t
    x_homo = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1) # (..., 4)
    # Note: The matrix in paper has s3 in the last diagonal element for homogeneous coord
    # M = [[s1, 0, 0, 0], [0, s2, 0, 0], [0, 0, s3, 0], [0, 0, 0, s3]]
    M = torch.zeros_like(x_homo)
    M[..., 0, 0] = s[0]
    M[..., 1, 1] = s[1]
    M[..., 2, 2] = s[2]
    M[..., 3, 3] = s[2] # s3
    
    # Apply rotation and scaling
    # R is (3,3), M is (4,4)
    # We need to handle batch dimensions
    # Simplified: assume R, s, t are broadcastable
    x_transformed = torch.matmul(R, x_homo[..., :3].T).T + t # (..., 3)
    # Wait, the formula is R * S * x + t. 
    # Let's stick to the explicit matrix multiplication for correctness
    # x_homo: (..., 4)
    # M: (4, 4)
    # R_pad: (4, 4) with R in top-left, 1 at bottom-right
    R_pad = torch.eye(4)
    R_pad[:3, :3] = R
    M_mat = torch.zeros(4, 4)
    M_mat[0, 0] = s[0]
    M_mat[1, 1] = s[1]
    M_mat[2, 2] = s[2]
    M_mat[3, 3] = s[2]
    
    # Combined transform
    T_mat = R_pad @ M_mat
    # T_mat @ x_homo.T
    x_out = torch.matmul(T_mat, x_homo.T).T[..., :3]
    return x_out

def inverse_transform(x, s, t, R):
    # k(x) = R * S * x + t => x = S^-1 * R^T * (x - t)
    # R is orthogonal, R^-1 = R^T
    x_centered = x - t
    x_rotated = torch.matmul(R.transpose(-2, -1), x_centered.transpose(-2, -1)).transpose(-2, -1)
    x_scaled = x_rotated / s
    return x_scaled

def volume_render_features(sigma, f, delta):
    # sigma: (N_s,), f: (N_s, M_f), delta: (N_s,)
    alpha = 1 - torch.exp(-sigma * delta)
    transmittance = torch.cat([torch.ones_like(alpha[..., :1]), torch.cumprod(1 - alpha[:-1], dim=0)], dim=0)
    weights = transmittance * alpha
    f_rendered = torch.sum(weights.unsqueeze(-1) * f, dim=0)
    return f_rendered

def render_scene(camera_pose, N, latent_codes, transformations, feature_field, renderer, N_s=64, H_V=16, W_V=16, H=64, W=64):
    # camera_pose: extrinsics
    # latent_codes: list of (z_s, z_a) for N entities
    # transformations: list of (s, t, R) for N entities
    
    # Generate rays
    rays_o, rays_d = generate_rays(camera_pose, H, W) # (H*W, 3)
    
    # Sample points
    t_vals = torch.linspace(0, 1, N_s)
    points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(2) # (H*W, N_s, 3)
    
    # Evaluate feature fields for all entities
    all_sigmas = []
    all_features = []
    
    for i in range(N):
        z_s, z_a = latent_codes[i]
        s, t, R = transformations[i]
        
        # Inverse transform points and directions
        # Directions are unit vectors, translation doesn't affect them, but rotation does
        # k^-1(d) = R^T * d (assuming d is in scene space, we want object space)
        # Actually, the paper says evaluate in canonical object space.
        # x_obj = k^-1(x_scene)
        # d_obj = k^-1(d_scene) -> R^T * d_scene (since translation doesn't rotate direction)
        
        x_obj = inverse_transform(points, s, t, R) # (H*W, N_s, 3)
        d_obj = torch.matmul(R.transpose(-2, -1), rays_d.unsqueeze(1).transpose(-2, -1)).transpose(-2, -1) # (H*W, 1, 3) -> broadcast
        
        # Get encodings
        # Assuming positional encoding function handles batching
        x_enc = positional_encoding(x_obj, L_x=60)
        d_enc = positional_encoding(d_obj, L_d=24)
        
        # Forward pass
        sigma, f = feature_field(x_enc, d_enc, z_s, z_a)
        
        all_sigmas.append(sigma) # (H*W, N_s)
        all_features.append(f)   # (H*W, N_s, M_f)
        
    # Compose
    sigmas = torch.stack(all_sigmas, dim=0) # (N, H*W, N_s)
    features = torch.stack(all_features, dim=0) # (N, H*W, N_s, M_f)
    
    total_sigma = torch.sum(sigmas, dim=0) # (H*W, N_s)
    weighted_features = torch.sum(sigmas.unsqueeze(-1) * features, dim=0) # (H*W, N_s, M_f)
    
    # Avoid division by zero
    mask = total_sigma > 1e-5
    f_composed = torch.where(mask.unsqueeze(-1), weighted_features / total_sigma.unsqueeze(-1), torch.zeros_like(weighted_features))
    
    # Volume render
    # Compute delta
    # Assuming uniform sampling for simplicity, delta = t[i+1] - t[i]
    # Or use actual distances
    deltas = torch.diff(torch.cat([torch.zeros_like(t_vals[:1]), t_vals], dim=0), dim=0)
    
    f_rendered = volume_render_features(total_sigma, f_composed, deltas) # (H*W, M_f)
    
    # Reshape to image
    I_V = f_rendered.view(H, W, M_f).permute(2, 0, 1).unsqueeze(0) # (1, M_f, H, W)
    
    # 2D Neural Rendering
    # Upsample to target resolution
    I_V_up = F.interpolate(I_V, size=(H_V, W_V), mode='bilinear') # Wait, paper says render at 16x16 first
    # Correction: Render feature image at 16x16
    I_V_small = f_rendered.view(H_V, W_V, M_f).permute(2, 0, 1).unsqueeze(0)
    
    I_RGB = renderer(I_V_small)
    
    return I_RGB
```

**Parameters:**
*   $N$: Number of entities. Can be fixed or varied [S1].
*   $M_f$: Feature dimension. 128 for $64 \times 64$ output, 256 for $256 \times 256$ output [S1].
*   $N_s$: Number of sample points per ray. 64 [S1].
*   Feature Image Resolution ($H_V, W_V$): $16 \times 16$ [S1].
*   Generator MLP: 8 layers, hidden dim 128, ReLU [S1].
*   Positional Encoding: $L_x=60$, $L_d=24$ [S1].
*   Optimizer: RMSprop. Generator LR: $1 \times 10^{-4}$ ($2.5 \times 10^{-4}$ for $256 \times 256$). Discriminator LR: $5 \times 10^{-4}$. Batch size: 32. EMA decay: 0.999 [S1].
*   GAN Penalty: $\lambda = 10$ [S1].

**Edge Cases and Pitfalls:**
*   **Background Handling:** The background entity ($i=N$) has fixed scale and translation to span the scene. Incorrectly treating it as a movable object will break scene composition [S1].
*   **Density Summation:** The composition operator sums densities. If densities are not properly normalized or if the MLP outputs negative values before clamping, the alpha compositing may fail [S1].
*   **Computational Cost:** Training and rendering at high resolutions ($256 \times 256$) requires considerable computational power, although it uses less memory than voxel-based techniques [S4].

## Subtopics

### [StyleNeRF](8659-stylenerf.md)
Extends GIRAFFE's controllability to higher resolutions ($>512 \times 512$) using StyleGAN2 architecture, retaining 3D controllability.

### [UrbanGIRAFFE](link)
Extends GIRAFFE by incorporating coarse panoptic priors (semantic voxel grids and object layouts) to enhance scene understanding and composition [S4].

### [GIRAFFE HD](link)
Aims to generate higher quality and resolution images while retaining 3D controllability, building on GIRAFFE's compositional approach [S4].

## Operating characteristics
*   **Time Complexity:** Rendering involves evaluating $N$ MLPs per sample point per pixel, followed by a 2D CNN. The use of low-resolution feature rendering ($16 \times 16$) reduces the cost of the 3D volume rendering step, shifting complexity to the 2D upsampling.
*   **Memory Complexity:** Lower than voxel-based techniques due to the implicit representation, but higher than single-field NeRFs due to the need to store and evaluate multiple feature fields and latent codes [S4].
*   **Strengths:** Disentangles object shape, appearance, and pose from the background without explicit supervision. Allows for flexible scene composition [S1, S4].
*   **Limitations:** Requires significant computational resources for training and high-resolution rendering. Performance depends on the distribution of camera poses and object transformations [S1, S4].
*   **When to Use:** When generating scenes with multiple distinct, controllable objects is required, and explicit segmentation masks are not available.
*   **When Not to Use:** For simple single-object generation where [GRAF](link) or [pi-GAN](10298-pi-gan.md) are sufficient, or when computational resources are severely limited.

## Background
GIRAFFE was introduced by Nagano et al. in 2021 as an extension of GRAF [S1, S4]. It addresses the limitation of previous generative radiance field models that struggled with complex, multi-object scenes. By representing scenes as compositions of generative neural feature fields, it enables the disentanglement of individual objects' shapes and appearances from backgrounds [S1, S4]. It is trained on datasets like Chairs, Cats, CelebA, and CelebA-HQ [S1].

## Sources
[S1] GIRAFFE: Representing Scenes as Compositional Generative Neural Feature Fields, https://github.com/chaerinkong/paper-reviews/issues/63, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
