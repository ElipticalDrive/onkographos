# Coarse-Fine Dynamic Radiance Field

Also called: Compositional Radiance Field with Coarse Voxel and Fine MLP, Hybrid Encoder-Decoder Radiance Field

## Overview
The Coarse-Fine Dynamic Radiance Field is a method for novel view synthesis of dynamic human heads that combines a discrete 3D voxel grid for efficient geometry estimation with a continuous MLP for high-frequency radiance modeling [S1]. It differs from standard NeRF by conditioning the continuous scene function on spatially-varying local animation codes retrieved from the voxel grid, and from Neural Volumes by using a hybrid coarse-fine representation to avoid the cubic memory complexity of a single high-resolution warped voxel grid [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse set of camera views (typically 3 concatenated RGB images) and camera parameters [S1].
*   **Output:** A rendered RGB image $I_r$ and accumulated opacity $A_r$ for a given viewpoint [S1].

**Data Structures:**
1.  **Global Animation Code ($z$):** A latent vector $z \in \mathbb{R}^{256}$ sampled from a Gaussian distribution [S1].
2.  **Coarse Voxel Grid ($G$):** A discrete 3D grid of dimensions $D \times D \times D \times F$, where $D=64$ and $F=68$ [S1]. Each voxel at position $p$ stores: coarse color $e_{cp} \in \mathbb{R}^3$, differential opacity $\sigma_{ep} \in \mathbb{R}$, view-independent local animation code $f_p \in \mathbb{R}^{32}$, and view-dependent local animation code $f_{vp} \in \mathbb{R}^{32}$ [S1]. Values at continuous locations are obtained via trilinear interpolation [S1].
3.  **Continuous Scene Function ($f$):** An MLP that takes positional encoded coordinates, view vector, and local animation codes to output fine color $c_p \in \mathbb{R}^3$ and differential opacity $\sigma_p \in \mathbb{R}$ [S1].

**Numbered Steps:**
1.  **Encoder (Global Code Generation):** Concatenate $N_{views}$ input images (e.g., 3) along the channel axis [S1]. Pass through a 2D convolutional network to predict parameters $\mu, \sigma \in \mathbb{R}^{256}$ of a diagonal Gaussian distribution [S1]. Sample the global animation code $z \in \mathbb{R}^{256}$ using the reparameterization trick: $z = \mu + \epsilon \odot \sigma$, where $\epsilon \sim \mathcal{N}(0, I)$ [S1].
2.  **Decoder (Coarse Grid Generation):** The decoder consists of two 3D convolutional branches conditioned on $z$ [S1]. Branch 1 (View-Independent) predicts $\sigma_{ep}$ and $f_p$, conditioned only on $z$ [S1]. Branch 2 (View-Dependent) predicts $e_{cp}$ and $f_{vp}$, conditioned on $z$ and the viewpoint vector $v \in \mathbb{R}^3$ [S1]. Viewpoint $v$ is computed as the normalized difference between the camera location and the center of the scene [S1]. The output is the coarse voxel grid $G \in \mathbb{R}^{64 \times 64 \times 64 \times 68}$ [S1].
3.  **Coarse Volumetric Rendering:** For a ray $r$ from camera center $o$, sample $N$ points $p_i = o + d_i \cdot r$, where $d_i$ are uniformly sampled between near plane $d_{min}$ and far plane $d_{max}$ [S1]. Retrieve $\sigma_{ep}$ and $e_{cp}$ at $p_i$ via trilinear interpolation from $G$ [S1]. Compute accumulated opacity $A_e$ and color $I_{e0}$: $A_e = \sum_{i=1}^N T_i \alpha_i$, $I_{e0} = \sum_{i=1}^N T_i \alpha_i e_{cp_i}$, where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_{ep_j} \delta_j)$, $\alpha_i = 1 - \exp(-\sigma_{ep_i} \delta_i)$, $\delta_i = |d_{i+1} - d_i|$ [S1]. Compute final coarse rendering $I_e = I_{e0} + (1 - A_e) I_{bg}$, where $I_{bg}$ is the background color [S1].
4.  **Efficient Sampling (Fine Depth Estimation):** Compute coarse depth estimate $d_e = \frac{1}{A_e} \sum_{i=1}^N T_i \alpha_i d_i$ [S1]. Sample fine depths $d$ from a uniform distribution centered at $d_e$ with range $\Delta d$: $d \sim \mathcal{U}[d_e - \Delta d, d_e + \Delta d]$, where $\Delta d = \frac{d_{max} - d_{min}}{k}$ and $k=10$ [S1].
5.  **Fine Volumetric Rendering:** For each fine sample point $p$, retrieve local animation codes $f_p$ and $f_{vp}$ from $G$ via trilinear interpolation [S1]. Apply positional encoding $\phi(\cdot)$ to position $p$ and view vector $v$ [S1]. Evaluate the continuous scene function $f$: $c_p, \sigma_p = f(\phi(p), \phi(v), f_p, f_{vp})$ [S1]. Compute fine accumulated opacity $A_f$ and color $I_f$ using the same compositing equations as the coarse level, substituting $\sigma_p$ for $\sigma_{ep}$ and $c_p$ for $e_{cp}$ [S1].

**Formulas:**
*   Coarse Accumulated Opacity: $A_e = \sum_{i=1}^N T_i \alpha_i$
*   Coarse Transmittance: $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_{ep_j} \delta_j\right)$
*   Coarse Alpha: $\alpha_i = 1 - \exp(-\sigma_{ep_i} \delta_i)$
*   Coarse Accumulated Color: $I_{e0} = \sum_{i=1}^N T_i \alpha_i e_{cp_i}$
*   Coarse Final Rendering: $I_e = I_{e0} + (1 - A_e) I_{bg}$
*   Coarse Depth Estimate: $d_e = \frac{1}{A_e} \sum_{i=1}^N T_i \alpha_i d_i$
*   Fine Sampling Range: $\Delta d = \frac{d_{max} - d_{min}}{k}$, with $k=10$
*   Total Loss: $L = L_r + L_{er} + \lambda_f L_\beta + \lambda_c L_{e\beta} + \lambda_{KL} L_{KL}$
*   Fine Rendering Loss: $L_r = \sum_{r \in R} \|I_r - I_{gt_r}\|_2^2$
*   Opacity Prior Loss: $L_\beta = \sum_{r \in R} (\log A_r + \log(1 - A_r))$ (applied to both fine and coarse)
*   KL Divergence Loss: $L_{KL}$ encourages global latent space smoothness [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def trilinear_interpolate(grid, points):
    """Interpolate values from a 3D grid at given points.
    grid: (B, D, D, D, F), points: (B, N, 3) in [-1, 1]
    Returns: (B, N, F)
    """
    grid_perm = grid.permute(0, 4, 1, 2, 3)
    points_exp = points.unsqueeze(1).unsqueeze(1)
    return F.grid_sample(grid_perm, points_exp, align_corners=False).squeeze(1).squeeze(2)

def positional_encoding(x, num_freqs=10):
    """Apply sinusoidal positional encoding."""
    scales = torch.tensor([2**i for i in range(num_freqs)], dtype=x.dtype, device=x.device)
    shaped = x[..., None, :] * scales[None, None, :]
    return torch.sin(shaped).flatten(-2)

class CoarseFineDynamicRadianceField:
    def __init__(self, D=64, F=68, latent_dim=256, num_views=3, k=10):
        self.D = D
        self.F = F
        self.latent_dim = latent_dim
        self.num_views = num_views
        self.k = k
        # Placeholder for actual network definitions as per [S1]
        self.encoder = None 
        self.decoder_branch1 = None
        self.decoder_branch2 = None
        self.scene_mlp = None

    def encode(self, images):
        # images: (B, num_views, C, H, W)
        x = images.view(images.size(0), -1, images.size(3), images.size(4))
        mu, sigma = self.encoder(x)
        epsilon = torch.randn_like(sigma)
        z = mu + epsilon * sigma
        return z, mu, sigma

    def decode(self, z, viewpoint):
        out1 = self.decoder_branch1(z) # (B, 33, D, D, D)
        out2 = self.decoder_branch2(z, viewpoint) # (B, 35, D, D, D)
        # Layout: [sigma_ep(1), f_p(32), e_cp(3), f_vp(32)] -> F=68
        G = torch.cat([out1[:, :1], out1[:, 1:], out2[:, :3], out2[:, 3:]], dim=1)
        return G.permute(0, 2, 3, 4, 1) # (B, D, D, D, 68)

    def render_coarse(self, G, rays_o, rays_d, d_min, d_max, N_samples):
        t_vals = torch.linspace(d_min, d_max, N_samples)
        z_vals = t_vals.expand_as(rays_d[..., 0])
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)
        # Normalize points to [-1, 1] for grid_sample
        points_norm = (points / self.D) * 2 - 1
        interp_vals = trilinear_interpolate(G, points_norm) # (B, N, 68)
        sigma_ep = interp_vals[..., 0:1]
        e_cp = interp_vals[..., 1:4]
        deltas = z_vals[:, 1:] - z_vals[:, :-1]
        delta_inf = torch.tensor(1e10).expand_as(deltas)
        deltas = torch.cat([deltas, delta_inf], dim=1)
        alpha = 1.0 - torch.exp(-sigma_ep.squeeze(-1) * deltas)
        T = torch.exp(-torch.cumsum(sigma_ep.squeeze(-1) * deltas[:, :-1], dim=1))
        T = torch.cat([torch.ones_like(T[:, :1]), T], dim=1)
        weights = T * alpha
        A_coarse = torch.sum(weights, dim=1)
        I_coarse = torch.sum(weights.unsqueeze(-1) * e_cp, dim=1)
        d_coarse = torch.sum(weights * z_vals, dim=1) / (A_coarse + 1e-10)
        return I_coarse, A_coarse, d_coarse

    def render_fine(self, G, rays_o, rays_d, d_min, d_max, N_coarse, N_fine, d_coarse):
        delta_d = (d_max - d_min) / self.k
        t_vals = torch.linspace(-delta_d, delta_d, N_fine)
        z_vals_fine = d_coarse.unsqueeze(1) + t_vals.expand_as(d_coarse)
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals_fine.unsqueeze(2)
        points_norm = (points / self.D) * 2 - 1
        interp_vals = trilinear_interpolate(G, points_norm)
        f_p = interp_vals[..., 1:33]
        f_vp = interp_vals[..., 36:68]
        pos_enc_p = positional_encoding(points)
        pos_enc_v = positional_encoding(rays_d.unsqueeze(1).expand_as(points))
        input_features = torch.cat([pos_enc_p, pos_enc_v, f_p, f_vp], dim=-1)
        sigma_f, c_f = self.scene_mlp(input_features)
        deltas_fine = z_vals_fine[:, 1:] - z_vals_fine[:, :-1]
        delta_inf = torch.tensor(1e10).expand_as(deltas_fine)
        deltas_fine = torch.cat([deltas_fine, delta_inf], dim=1)
        alpha_f = 1.0 - torch.exp(-sigma_f.squeeze(-1) * deltas_fine)
        T_f = torch.exp(-torch.cumsum(sigma_f.squeeze(-1) * deltas_fine[:, :-1], dim=1))
        T_f = torch.cat([torch.ones_like(T_f[:, :1]), T_f], dim=1)
        weights_f = T_f * alpha_f
        A_fine = torch.sum(weights_f, dim=1)
        I_fine = torch.sum(weights_f.unsqueeze(-1) * c_f, dim=1)
        return I_fine, A_fine

    def forward(self, images, rays_o, rays_d, d_min, d_max, N_coarse, N_fine):
        z, mu, sigma = self.encode(images)
        viewpoint = rays_d
        G = self.decode(z, viewpoint)
        I_coarse, A_coarse, d_coarse = self.render_coarse(G, rays_o, rays_d, d_min, d_max, N_coarse)
        I_fine, A_fine = self.render_fine(G, rays_o, rays_d, d_min, d_max, N_coarse, N_fine, d_coarse)
        return I_fine, A_fine, I_coarse, A_coarse, mu, sigma

    def compute_loss(self, I_fine, A_fine, I_coarse, A_coarse, mu, sigma, I_gt, I_bg):
        L_r = torch.mean((I_fine - I_gt) ** 2)
        I_coarse_final = I_coarse + (1 - A_coarse.unsqueeze(-1)) * I_bg
        L_er = torch.mean((I_coarse_final - I_gt) ** 2)
        L_beta_fine = torch.mean(torch.log(A_fine) + torch.log(1 - A_fine))
        L_beta_coarse = torch.mean(torch.log(A_coarse) + torch.log(1 - A_coarse))
        L_KL = torch.mean(0.5 * torch.sum(torch.exp(sigma) + mu**2 - 1 - sigma, dim=1))
        # Lambda values not given in the sources.
        lambda_f = 1.0
        lambda_c = 1.0
        lambda_KL = 1.0
        L = L_r + L_er + lambda_f * L_beta_fine + lambda_c * L_beta_coarse + lambda_KL * L_KL
        return L
```

**Parameters:**
*   $D=64$: Spatial dimension of the voxel grid [S1].
*   $F=68$: Dimensionality of the field (3 color + 1 opacity + 32 view-indep local code + 32 view-dep local code) [S1].
*   $k=10$: Factor for fine sampling range reduction ($\Delta d = (d_{max}-d_{min})/k$) [S1].
*   Training Data: Multi-camera system with ~100 cameras, 2048x1334 resolution at 30Hz, downsampled to 1024x667 [S1].
*   Dataset Split: Trained on $m=93$ cameras, tested on $q=33$ frames from $p=7$ other cameras [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The reparameterization trick requires stable gradients through the sampling of $z$ [G].
*   **Boundaries:** The efficient sampling range $\Delta d$ must be chosen carefully; if too small, fine details outside the coarse depth estimate are missed. If too large, computational cost increases [G].
*   **Degenerate Input:** The encoder requires a sparse set of views (e.g., 3) [S1]. Performance degradation with fewer views or highly occluded scenes is not given in the sources.

## Operating characteristics
*   **Time Complexity:** Rendering involves two passes: coarse ray-marching on a $64^3$ grid and fine ray-marching on an MLP [S1]. The efficient sampling reduces the number of MLP queries compared to uniform sampling over the entire depth range [S1].
*   **Memory Complexity:** The voxel grid is $64^3 \times 68$ floats, which is significantly smaller than a high-resolution single grid (e.g., $128^3$ or $256^3$) used in methods like Neural Volumes [S1]. The MLP size is fixed and does not scale with voxel resolution, unlike single-grid methods where memory grows cubically with resolution [S1].
*   **Strengths:** Captures fine-level detail better than pure voxel methods (like NV) while avoiding their memory constraints [S1]. Better generalization for dynamic scenes than pure MLP methods (like NeRF) due to the structured prior from the voxel grid [S1].
*   **Limitations:** Requires a multi-camera setup for training [S1]. The coarse grid resolution is fixed ($64^3$), limiting the maximum geometric detail that can be explicitly stored [S1].
*   **When to use:** Dynamic human head capture with multi-camera rigs where high-frequency detail (skin, hair) and animation are required [S1].
*   **When not to use:** Static scenes (NeRF is simpler), scenes with very large scale variations (voxel grid may not cover the volume efficiently), or single-view setups [G].

## Background
The method was introduced in "Learning Compositional Radiance Fields of Dynamic Human Heads" [S1]. It builds upon the concept of compositional representations, combining the strengths of discrete voxel-based methods (like Neural Volumes [S1]) and continuous neural rendering (like NeRF [S1]). The key innovation is the use of a hybrid coarse-fine structure conditioned on a global latent code and spatially-varying local animation codes, enabling efficient and high-quality rendering of dynamic human heads [S1].

## Sources
[S1] Learning Compositional Radiance Fields of Dynamic Human Heads, https://arxiv.org/abs/2012.09955v1, fetched 2026-10-26
