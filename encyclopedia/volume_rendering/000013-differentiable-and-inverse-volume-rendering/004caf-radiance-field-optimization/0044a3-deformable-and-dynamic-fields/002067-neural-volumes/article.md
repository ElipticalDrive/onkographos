# Neural Volumes

Also called: Deformable Volumes, Neural Rendering (specific variant), Neural Volumes: Learning Dynamic Renderable Volumes from Images, Volumetric Reconstruction with Ray Potentials

## Overview
Neural Volumes (NV) is a method for synthesizing novel views of dynamic, semi-transparent objects by learning a 3D volumetric representation from multi-view video [S1, S4]. It solves the problem of reconstructing complex, time-varying geometry (such as hair, smoke, or fuzzy toys) without explicit tracking or mesh construction [S5, unofficial]. What sets it apart from its siblings, such as [EndoNeRF](5540-endonerf.md) and [Fluid Motion Reconstruction Framework](10672-fluid-motion-reconstruction-framework.md), is its use of an explicit, discretized 3D voxel grid for color and opacity, combined with a learned 3D warp field to model non-rigid deformation [S1, S4]. Unlike coordinate-based implicit methods (e.g., [Deformable and Dynamic Fields](11311-deformable-and-dynamic-fields.md) variants like D-NeRF), NV relies on a fixed-function differentiable ray-marching operator over a voxel tensor, providing an interpretable volume that facilitates better viewpoint generalization [S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of synchronized, calibrated multi-view images of a dynamic scene. Typically, a subset of $K=3$ cameras (e.g., frontal, left, right) is used [S4].
*   **Outputs:** A stream of rendered novel-view images and alpha mattes, given camera parameters and a latent code sequence [S4].

**Data Structures:**
1.  **Voxel Grid ($T$):** A 3D tensor of size $D \times D \times D \times 4$. It stores the template (canonical) volume.
    *   Channels: $\mathbf{V}_{\text{rgb}} \in \mathbb{R}^3$ (color) and $\mathbf{V}_{\alpha} \in \mathbb{R}$ (differential opacity, range $[0, \infty]$) [S4].
    *   Voxel grid resolution: $128^3$ samples [S1][S5, unofficial].
2.  **Warp Grid ($W^{-1}$):** A 3D tensor of size $D_w \times D_w \times D_w \times 3$. It stores the inverse warp field, encoding the location within the template grid from which color/opacity should be sampled [S4].
    *   Warp grid resolution: $32^3$ samples [S1].
3.  **Latent Code ($z$):** A vector $z \in \mathbb{R}^{256}$ representing the scene state at a specific time instant [S4].
4.  **Conditioning Variable ($c$):** An optional vector $c \in \mathbb{R}^L$ concatenated with $z$ to allow conditional decoding (e.g., head pose, expression) [S4].

**Algorithm Steps:**

1.  **Encoding:**
    *   Input images from $K$ cameras are passed through dedicated CNN branches [S4].
    *   Outputs are concatenated and encoded into parameters of a diagonal 256-dimensional Gaussian: mean $\mu$ and standard deviation $\sigma$ [S4].
    *   Sample latent code $z$ using the reparameterization trick: $z = \mu + \sigma \odot \epsilon$, where $\epsilon \sim \mathcal{N}(0, I)$ [S4].

2.  **Decoding (Voxel and Warp Generation):**
    *   Concatenate $z$ with conditioning variable $c$ (if applicable) [S4].
    *   Pass through a Volume Decoder Network to produce:
        *   Template Voxel Grid $T \in \mathbb{R}^{D \times D \times D \times 4}$ [S7, unofficial].
        *   Inverse Warp Grid $W^{-1} \in \mathbb{R}^{D_w \times D_w \times D_w \times 3}$ [S7, unofficial].
    *   *Decoder Architectures:*
        *   **Convolutional Decoder:** Uses 3D transposed convolutions to upsample a $1 \times 1 \times 1$ feature cube to full resolution $D^3$ [S7, unofficial].
        *   **Linear Basis Decoder:** Uses fully connected layers to directly generate a flattened vector representing the grid, reshaped to $D^3 \times 4$ [S7, unofficial].
    *   Apply `softplus` activation to ensure non-negative RGB and opacity values [S7, unofficial].

3.  **Warp Field Interpolation (Affine Spatial Mixing):**
    *   To model piecewise deformations and reduce blocky artifacts, the warp field is modeled as a spatially-weighted mixture of $N$ affine transformations [S5, S7, unofficial].
    *   For a query point $x$ in the canonical space, the inverse warp $W^{-1}(x)$ is computed by mixing $N$ affine inverses $A_i^{-1}(x)$:
        $$ W^{-1}(x) = \frac{\sum_{i=1}^{N} w_i(A_i^{-1}(x)) \times A_i^{-1}(x)}{\sum_{i=1}^{N} w_i(A_i^{-1}(x))} $$
    *   Here, $A_i^{-1}(x) = R_i^{-1}(x - t_i)$, where $R_i$ is rotation, $t_i$ is translation [S7, unofficial].
    *   Weights $w_i$ are sampled in "warp space" (the space of the warp grid values), not world space [S7, unofficial].

4.  **Differentiable Ray Marching:**
    *   For each pixel in the target view, cast a ray $\mathbf{r}$.
    *   Sample points $r_j$ along the ray.
    *   **Warping:** For each sample point $r_j$, compute the canonical coordinate $x_j = W^{-1}(r_j)$ using the affine warp spatial mixing [S4][S7, unofficial].
    *   **Sampling:** Sample the template volume $T$ at $x_j$ to obtain $\mathbf{V}_{\text{rgb}}(x_j)$ and $\mathbf{V}_{\alpha}(x_j)$ [S4][S7, unofficial].
    *   **Accumulation:** Compute color $I_{\text{rgb}}$ and alpha $I_{\alpha}$ using front-to-back alpha blending [S7, unofficial]:
        $$ I_{\text{rgb}}(p) = \sum_{j} \mathbf{V}_{\text{rgb}}(r_j) \cdot \mathbf{V}_{\alpha}(r_j) \cdot \prod_{k<j} (1 - \mathbf{V}_{\alpha}(r_k)) $$
        $$ I_{\alpha}(p) = 1 - \prod_{j} (1 - \mathbf{V}_{\alpha}(r_j)) $$
    *   Note: $\mathbf{V}_{\alpha}$ is differential opacity. The term $(1 - \mathbf{V}_{\alpha})$ represents the transmittance decrement [S4][S7, unofficial].

5.  **Training (Optimization):**
    *   Minimize the loss function $\mathcal{L}(\theta)$ end-to-end [S7, unofficial]:
        $$ \mathcal{L}(\theta) = \| I_{\text{rgb}} - I^*_{\text{rgb}} \|_2^2 + \beta \cdot D_{KL}(z \| \mathcal{N}(0,1)) + \lambda_{tv} J_{tv}(\mathbf{V}_{\alpha}) + \lambda_B J_B(I_{\alpha}) $$
    *   **Terms:**
        *   $\| I_{\text{rgb}} - I^*_{\text{rgb}} \|_2^2$: L2 pixel reconstruction error against target images [S7, unofficial].
        *   $D_{KL}(z \| \mathcal{N}(0,1))$: KL-divergence regularization for the latent code [S4].
        *   $J_{tv}(\mathbf{V}_{\alpha})$: Total Variation regularization on log-opacity to encourage sharp boundaries [S7, unofficial].
        *   $J_B(I_{\alpha})$: Beta distribution prior on output alpha to encourage binary occlusion (fully transparent or opaque) [S7, unofficial].
    *   Parameters $\beta, \lambda_{tv}, \lambda_B$ are hyperparameters [S7, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NeuralVolumes:
    def __init__(self, voxel_res=128, warp_res=32, latent_dim=256, num_affines=16, beta=1.0):
        self.voxel_res = voxel_res
        self.warp_res = warp_res
        self.latent_dim = latent_dim
        self.num_affines = num_affines
        self.beta = beta
        # Encoder: CNN branches for K views, concatenated, then bottleneck to Gaussian params [S4]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.bottleneck = nn.Linear(64, latent_dim * 2) # Outputs mu and log_var
        # Decoder: Linear/ConvNet mapping z to T and W_inv grids [S7, unofficial]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, voxel_res**3 * 4),
            nn.Softplus()
        )
        self.warp_decoder = nn.Sequential(
            nn.Linear(latent_dim, warp_res**3 * 3)
        )

    def encode(self, images):
        # images: (K, H, W, 3)
        features = [self.encoder(images[i]) for i in range(images.shape[0])]
        combined = torch.cat(features, dim=1).squeeze(-1).squeeze(-1)
        params = self.bottleneck(combined)
        mu, log_var = torch.chunk(params, 2, dim=-1)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z, mu, log_var

    def decode(self, z, conditioning=None):
        if conditioning is not None:
            z = torch.cat([z, conditioning], dim=-1)
        T_flat = self.decoder(z)
        T = T_flat.view(self.voxel_res, self.voxel_res, self.voxel_res, 4)
        W_inv_flat = self.warp_decoder(z)
        W_inv = W_inv_flat.view(self.warp_res, self.warp_res, self.warp_res, 3)
        return T, W_inv

    def render(self, T, W_inv, rays_o, rays_d, near=0.1, far=1.0, N_samples=128):
        # rays_o, rays_d: (H, W, 3)
        H, W = rays_o.shape[:2]
        t_vals = torch.linspace(near, far, N_samples)
        z_vals = t_vals.expand(H, W, N_samples)
        pts = rays_o.unsqueeze(2) + rays_d.unsqueeze(2) * z_vals
        pts_flat = pts.reshape(-1, 3)
        
        # Warp to canonical space via grid sampling [S4][S7, unofficial]
        pts_canonical = F.grid_sample(
            W_inv.permute(3, 0, 1, 2).unsqueeze(0),
            pts_flat.unsqueeze(0).unsqueeze(0).unsqueeze(0),
            mode='bilinear', padding_mode='border'
        ).squeeze().reshape(H, W, N_samples, 3)
        
        # Sample volume T at canonical points [S4][S7, unofficial]
        pts_norm = 2 * pts_canonical - 1
        T_tensor = T.permute(3, 0, 1, 2).unsqueeze(0)
        samples = F.grid_sample(T_tensor, pts_norm.unsqueeze(0), mode='trilinear', padding_mode='zeros').squeeze()
        rgb_vals = samples[..., :3]
        alpha_vals = samples[..., 3:]
        
        # Front-to-back alpha blending [S7, unofficial]
        transmittance = torch.ones(H, W, 1, device=rgb_vals.device)
        rgb_acc = torch.zeros(H, W, 3, device=rgb_vals.device)
        for i in range(N_samples):
            alpha = alpha_vals[..., i:i+1]
            transmittance = transmittance * (1 - alpha)
            rgb_acc = rgb_acc + rgb_vals[..., i:i+1, :] * alpha * transmittance
        rendered_rgb = rgb_acc
        rendered_alpha = 1 - transmittance
        return rendered_rgb, rendered_alpha

    def compute_loss(self, rendered_rgb, target_rgb, z, mu, log_var):
        recon_loss = torch.mean((rendered_rgb - target_rgb) ** 2)
        kl_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu**2 - torch.exp(log_var), dim=-1))
        # TV regularization on log-opacity and Beta prior on output alpha are applied to T and rendered_alpha respectively [S7, unofficial]
        return recon_loss + self.beta * kl_loss
```

## Subtopics

### [Voxel Grid Decoders](2219-voxel-grid-decoders.md)
Voxel Grid Decoders model the volume function $V(\mathbf{x}; \mathbf{z})$ as a discrete 3D grid of voxels, producing an explicit 3D voxel grid as the output tensor of a neural network. This approach avoids the prohibitive computational and memory requirements of evaluating large Multi-Layer Perceptrons (MLPs) at every step along each ray in the ray-marching process, which is necessary for real-time applications. It serves as the explicit representation component within Neural Volumes, replacing the implicit coordinate-based MLP.

### [RenderNet Architecture](6691-rendernet-architecture.md)
RenderNet is a deep convolutional network designed for the differentiable rendering of voxelized 3D shapes. It solves the problem of synthesizing novel views by mapping a 3D input volume directly to a 2D image. What sets it apart from its siblings, such as [Voxel Grid Decoders](2219-voxel-grid-decoders.md) and [GRU Volume Fusion](7543-gru-volume-fusion.md), is its explicit architectural separation of 3D feature extraction and 2D image decoding, connected by a projection unit that aggregates features along the viewing ray using an MLP. Unlike methods that extract features in object space independent of camera parameters, RenderNet performs view-space resampling at the beginning of the pipeline, making the features inherently dependent on the camera pose.

### [GRU Volume Fusion](7543-gru-volume-fusion.md)
GRU Volume Fusion is a method for incremental 3D reconstruction that fuses sequentially estimated local radiance fields into a single global sparse representation using a Gated Recurrent Unit (GRU). It solves the problem of accumulating errors and outliers in sequential reconstruction by adaptively updating a global volume with new local observations, setting it apart from its sibling [Bi-level Fusion](14766-bi-level-fusion.md) which uses explicit weighted averaging of latent codes followed by an optimization step rather than recurrent neural updates.

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive. It requires at least 12 hours to train per scene [S1]. Inference is real-time capable once the latent codes are generated, as the decoder and ray-marching are feed-forward [S4].
*   **Memory Complexity:** Memory usage is dominated by the voxel grid ($128^3 \times 4$ floats) and the warp grid ($32^3 \times 3$ floats), which is significantly less than storing a full high-resolution 3D texture or MLP weights for every point [S1, S4]. However, the voxel grid resolution limits the detail [S1].
*   **Performance:** Captures reasonably detailed volumetric geometry and appearance [S1]. However, it is limited by the low volume resolution ($128^3$), which can result in blurry results compared to higher-resolution or implicit methods [S6].
*   **Strengths:**
    *   Handles semi-transparent materials (smoke, hair) effectively [S4][S5, unofficial].
    *   No explicit tracking or mesh construction required [S5, unofficial].
    *   Interpretable volume allows for better viewpoint generalization [S4].
    *   Supports real-time inference at test time [S4].
*   **Limitations:**
    *   Cannot scale to represent fine details at high resolutions due to the explicit voxel grid [S1].
    *   Requires a bounded volume with a distinct background (background must be captured separately) [S1].
    *   Training time is long (12+ hours per scene) [S1].
*   **When to use:** Suitable for synthesizing novel views of dynamic, semi-transparent objects within a bounded volume when high-resolution detail is less critical than handling complex topology and transparency [S1][S5, unofficial].
*   **When not to use:** Not suitable for static scenes where higher resolution is needed (use [Deformable and Dynamic Fields](11311-deformable-and-dynamic-fields.md) variants like NeRF) or for scenes with large disparities where the voxel grid cannot capture fine geometry [S1].

## Background
Neural Volumes was introduced by Lombardi et al. in 2019 [S4]. It was one of the first methods to propose using a volumetric representation consisting of opacity and color at each position in 3D space for view synthesis, regressing a 3D volume of density and color using a warped voxel-based representation [S3, unofficial]. The method leverages the fact that a semi-transparent representation disperses gradient information along the ray of integration, effectively widening the basin of convergence during optimization [S3, unofficial]. It builds on earlier work in ray potentials and voxel-based rendering [S4].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S3] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S4] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
[S5] State of the Art on Neural Rendering., https://arxiv.org/abs/2004.03805, fetched 2026-10-27 (unofficial)
[S6] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S7] Neural Volumes: 从图像中学习动态可渲染体, https://www.alphaxiv.org/zh/abs/1906.07751, fetched 2026-10-30 (unofficial)
