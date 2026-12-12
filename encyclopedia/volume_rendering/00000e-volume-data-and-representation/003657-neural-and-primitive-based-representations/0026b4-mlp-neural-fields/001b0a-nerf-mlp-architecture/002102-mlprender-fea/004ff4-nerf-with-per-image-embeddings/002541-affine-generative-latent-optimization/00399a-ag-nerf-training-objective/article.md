# AG-NeRF Training Objective
Also called: AG-NeRF Loss, Attention-Guided NeRF Objective

## Overview
The AG-NeRF training objective defines the loss function and optimization strategy for the Attention-Guided Neural Radiance Fields (AG-NeRF) framework, which synthesizes novel views of large-scale outdoor scenes from multi-altitude imagery [S1]. It differs from standard NeRF objectives by incorporating fused features from selected source images into the MLP input, thereby leveraging scene priors to accelerate convergence and improve geometry reconstruction for varying camera heights [S1]. Unlike multi-stage methods such as BungeeNeRF, this objective enables fully differentiable training without requiring a priori camera height knowledge [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $V$ source images (typically $V=10$) providing feature priors; a target ray $r$ defined by origin and direction; ground truth pixel color $C(r)$; coarse sample points $\{q_k\}_{k=1}^{N_c}$ and fine sample points $\{q_k\}_{k=1}^{N_f}$ along the ray [S1].
*   **Outputs:** Predicted coarse color $\tilde{C}_c(r)$ and fine color $\tilde{C}_f(r)$; scalar loss $L$ [S1].

**Data Structures**
*   **Feature Vector:** The fused feature vector $f_{att}(q_k)$ has dimension $d_f = 35$ [S1].
*   **MLP1 (Density/Feature):** 4 layers, 64 feature dimensions per layer [S1].
*   **MLP2 (Color):** 1 layer, 64 feature dimensions [S1].
*   **Positional Encoding:** $\gamma(\cdot)$ maps coordinates and directions to high-dimensional space using exponential frequencies [S1].

**Numbered Steps**
1.  **Feature Extraction and Fusion:** For each ray, extract features from relevant source images and fuse them into a single feature vector $f_{att}(q_k)$ for each sample point $q_k$ using an attention-based module [S1].
2.  **Positional Encoding:** Compute positional encodings for the 3D point coordinates $q_k = (x, y, z)$ and the viewing direction $d_k = (\theta, \phi)$ [S1].
3.  **Density and Intermediate Feature Prediction:** Concatenate the positional encoding of the point $\gamma(q_k)$, the fused features $f_{att}(q_k)$, and pass them through MLP1 to obtain the volume density $\sigma_k$ and an intermediate feature vector $h_k$ [S1]:
    $$ \sigma_k, h_k = \text{MLP1}(\gamma(q_k), f_{att}(q_k)) $$
4.  **Color Prediction:** Concatenate the positional encoding of the direction $\gamma(d_k)$ and the intermediate feature $h_k$, then pass them through MLP2 to obtain the view-dependent color $c_k$ [S1]:
    $$ c_k = \text{MLP2}(\gamma(d_k), h_k) $$
5.  **Volume Rendering:** Compute the accumulated transmittance $T_k$ and the predicted color $\tilde{C}(r)$ for the ray using the discrete volume rendering integral [S1]:
    $$ T_k = \exp\left(-\sum_{j=1}^{k-1} \sigma_j \delta_j\right) $$
    $$ \tilde{C}(r) = \sum_{k=1}^{N} T_k (1 - \exp(-\sigma_k \delta_k)) c_k $$
    where $\delta_k$ is the distance between adjacent sample points, and $N$ is the number of samples [S1].
6.  **Loss Calculation:** Compute the total squared error between the rendered colors (coarse and fine) and the ground truth colors $C(r)$ for all rays $r$ in the batch $\mathcal{R}$ [S1]:
    $$ L = \sum_{r \in \mathcal{R}} \left( \| C(r) - \tilde{C}_c(r) \|^2 + \| C(r) - \tilde{C}_f(r) \|^2 \right) $$
7.  **Optimization:** Update network parameters using the Adam optimizer [S1].

**Parameters**
*   $N_c = 64$: Number of coarse sample points per ray [S1].
*   $N_f = 64$: Number of fine sample points per ray [S1].
*   $V = 10$: Number of source images used for feature fusion [S1].
*   $d_f = 35$: Dimension of the fused feature vector [S1].
*   Learning Rate (Feature Extraction Network): $10^{-3}$ [S1].
*   Learning Rate (MLP): $5 \times 10^{-4}$ [S1].
*   Total Iterations: 200,000 [S1].
*   Rays per Iteration: 2,048 [S1].

**Pitfalls**
*   **Source Image Dependency:** The attention-based feature extraction and fusion module fails to function if no source images are provided ($V=0$), degrading performance significantly (approx. 11 dB PSNR drop) [S1].
*   **Source Image Count:** Increasing source images beyond 10 yields diminishing returns (tiny margin on 3D reconstruction) while increasing computational cost; 10 is the optimal balance [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class AGNeRFTrainingObjective:
    def __init__(self, n_coarse=64, n_fine=64, feature_dim=35):
        self.n_coarse = n_coarse
        self.n_fine = n_fine
        self.feature_dim = feature_dim
        # MLP1: 4 layers, 64 dims
        self.mlp1 = nn.Sequential(
            nn.Linear(64 + feature_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64)
        )
        # MLP2: 1 layer, 64 dims
        self.mlp2 = nn.Sequential(
            nn.Linear(64 + 64, 3)
        )

    def positional_encoding(self, x, min_deg=0, max_deg=10):
        """Standard NeRF positional encoding with exponential frequencies [G]."""
        scales = torch.tensor([2**i for i in range(min_deg, max_deg + 1)])
        shaped = x.shape[:-1] + (-1, len(scales))
        scale = torch.reshape(scales, [1, 1, len(scales)])
        piece = torch.reshape(x[..., None, :] * scale, shaped)
        return torch.reshape(
            torch.cat([torch.sin(piece), torch.cos(piece)], dim=-1),
            x.shape[:-1] + (-1,)
        )

    def volume_render(self, sigma, color, delta):
        """Compute rendered color from density, color, and interval distances [G]."""
        transmittance = torch.exp(-torch.cumsum(sigma, dim=-1) * delta)
        alpha = 1.0 - torch.exp(-sigma * delta)
        weights = alpha * transmittance
        return torch.sum(weights * color, dim=-2)

    def forward(self, rays, source_features, gt_colors):
        """
        rays: Tensor of shape [B, N_rays, 3] (origin) and [B, N_rays, 3] (direction)
        source_features: Tensor of shape [B, N_rays, N_samples, feature_dim]
        gt_colors: Tensor of shape [B, N_rays, 3]
        """
        # Ray sampling (q_coarse, q_fine, delta) is performed by the parent renderer [G]
        q_coarse = rays.origin.unsqueeze(2) + rays.direction.unsqueeze(2) * torch.linspace(0, 1, self.n_coarse).to(rays.device)
        q_fine = rays.origin.unsqueeze(2) + rays.direction.unsqueeze(2) * torch.linspace(0, 1, self.n_fine).to(rays.device)
        delta_coarse = torch.diff(q_coarse, dim=2, prepend=q_coarse[:, :, :1])
        delta_fine = torch.diff(q_fine, dim=2, prepend=q_fine[:, :, :1])
        
        d = rays.direction.unsqueeze(2).expand(-1, -1, self.n_coarse, -1)
        
        gamma_q_coarse = self.positional_encoding(q_coarse)
        gamma_d = self.positional_encoding(d)
        
        input_coarse = torch.cat([gamma_q_coarse, source_features, gamma_d], dim=-1)
        out_coarse = self.mlp1(input_coarse)
        sigma_coarse = out_coarse[..., :1]
        h_coarse = out_coarse[..., 1:]
        
        input_color_coarse = torch.cat([gamma_d, h_coarse], dim=-1)
        color_coarse = self.mlp2(input_color_coarse)
        pred_color_coarse = self.volume_render(sigma_coarse, color_coarse, delta_coarse)
        
        gamma_q_fine = self.positional_encoding(q_fine)
        input_fine = torch.cat([gamma_q_fine, source_features, gamma_d], dim=-1)
        out_fine = self.mlp1(input_fine)
        sigma_fine = out_fine[..., :1]
        h_fine = out_fine[..., 1:]
        input_color_fine = torch.cat([gamma_d, h_fine], dim=-1)
        color_fine = self.mlp2(input_color_fine)
        pred_color_fine = self.volume_render(sigma_fine, color_fine, delta_fine)
        
        loss = torch.mean((gt_colors - pred_color_coarse)**2) + torch.mean((gt_colors - pred_color_fine)**2)
        return loss, pred_color_coarse, pred_color_fine
```

## Subtopics

### [AG-NeRF](8545-ag-nerf.md)
AG-NeRF is an end-to-end framework for novel view synthesis of large-scale outdoor scenes that handles varying camera altitudes (from drone-level to satellite-level) without requiring a priori camera height or scene scope. It reduces training cost compared to multi-stage methods like BungeeNeRF by using a source image selection method and an attention-based feature fusion approach to extract and fuse the most relevant features of a target view from multi-height images. Unlike BungeeNeRF, which requires manual splitting of training data by camera height and multi-stage training, AG-NeRF is fully differentiable and does not require a priori camera height knowledge.

### [Latent Code Optimization for X-ray to CT Reconstruction](21184-latent-code-optimization-for-x-ray-to-ct-reconstruction.md)
This method reconstructs a 3D Computed Tomography (CT) volume from a single 2D X-ray projection by optimizing the latent code $z$ of a pre-trained conditional Neural Radiance Field (NeRF) generator, rather than optimizing the network weights. It solves the ill-posed inverse problem of single-view tomography by leveraging a learned generative prior to constrain the solution space. Unlike standard NeRF training which optimizes network weights, this approach keeps the generator weights fixed and treats the latent vector as the trainable parameter, enabling reconstruction from a single view without retraining the network.

### [Generator (NeRF Wrapper with Latent Code & Near/Far Adjustment)](21734-generator-nerf-wrapper-with-latent-code-near-far-adjustment.md)
Wraps a NeRF network to render rays conditioned on a latent code $z$, handling camera pose sampling, ray generation, and dynamic near/far plane adjustment for variable radii. It differs from standard NeRF renderers by injecting the latent code into the feature space and dynamically shifting clipping planes based on the camera's distance from the origin.

### [NeRF with Global Animation Code](21806-nerf-with-global-animation-code.md)
This method extends the static NeRF MLP architecture to handle dynamic sequences by conditioning the radiance field on a global animation code. While standard NeRF learns a continuous function of scene radiance (RGB and opacity) conditioned only on 3D coordinates and viewing direction, it is not directly applicable to dynamic scenes. By introducing a global animation code generated from an encoder (such as the one in NV), the model can render novel views of dynamic content by varying this code. It builds on [AG-NeRF Training Objective](8502-ag-nerf-training-objective.md) by providing the specific architectural integration of the animation code into the NeRF MLP.

### Depth Conditioning
Conditioning the NeRF MLP on the difference between sample location and estimated depth to serve as a strong prior for visual opacity [S2]. Use TransMVSNet architecture to estimate depth from sparse observations. Input four images $I(i)$ to predict per-view depth maps $D(i)$ and standard deviations $D_{std}(i)$ [S2]. Input the calculated difference $\Delta z$ to the pixelNeRF MLP $f_1$ as additional conditioning: $V(i) = f_1(x(i), d(i), \omega(i), \gamma(\Delta z))$ [S2].

### Latent NeRF Model
A 3D representation that optimizes a set of latent codes to condition the view-dependent color function of a NeRF, enabling it to render novel views of a relit object under target illumination for any sampled latent code [S3]. Optimize parameters $\theta$ of the latent NeRF model by maximizing the log-likelihood of relit data, approximated via Maximum A Posteriori (MAP) estimation of latent variables $Z$ [S3]. $\theta^\star = \arg \min_\theta \min_Z \sum_{i=1}^N \| D_i^T - \text{latent-NeRF}(\theta, Z_i, \pi_i) \|^2$ [S3]. $Z$ is a latent vector implicitly representing lighting, material, and geometry parameters; in implementation, geometry does not depend on $Z$, so $Z$ represents material properties. For inference, $Z$ is set to 0 for all views [S3]. Integrating over all possible latents $Z$ is intractable, requiring a MAP approximation [S3].

### NeRF in the Wild (NeRF-W)
Adds additional modules to the MLP representation to account for inconsistent lighting and objects across different images, removing transient objects and capturing time-varying appearance [S4, unofficial]. Add additional modules to the MLP representation to account for inconsistent lighting and objects across different images. Remove transient objects such as people and cars. Capture time-varying appearance through use of a latent code embedding associated with each input image [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Significantly faster than multi-stage methods. AG-NeRF converges in 1 day on a single RTX 4090 GPU, compared to 5 days for BungeeNeRF [S1].
*   **Memory Complexity:** Uses shallow MLPs (4 layers for density, 1 for color) with 64 feature dimensions, reducing memory footprint compared to deeper architectures [S1].
*   **Performance:** On the 56 Leonard dataset, AG-NeRF achieves PSNR 30.450, SSIM 0.963, LPIPS 0.065 (same iterations as baselines) [S1]. On Transamerica, PSNR 30.599, SSIM 0.959, LPIPS 0.076 [S1]. This represents an increase of about 6 dB in PSNR compared to BungeeNeRF [S1].
*   **Scaling:** Performance improves with the number of source images up to 10; increasing beyond 10 yields minimal gains (tiny margin on 3D reconstruction) [S1].
*   **Strengths:** Rapid convergence (1 day vs 5 days for BungeeNeRF); sharp geometry reconstruction in close views and complete geometry in remote views [S1].
*   **Limitations:** Requires source images; attention module fails without them; sensitive to the number of source images [S1].

## Background
AG-NeRF was proposed by Guo, Jingfeng, et al. in the paper "AG-NeRF: Attention-Guided Neural Radiance Fields for Multi-height Large-Scale Outdoor Scene Rendering" [S1]. It addresses the limitations of existing methods for large-scale outdoor scenes, particularly the computationally expensive multi-stage training processes required by approaches like BungeeNeRF [S1]. The method builds upon the standard NeRF volume rendering pipeline but integrates attention-guided feature fusion from multiple source images to provide scene priors [S1].

## Sources
[S1] AG-NeRF: Attention-Guided Neural Radiance Fields for Multi-height Large-Scale Outdoor Scene Rendering, https://doi.org/10.1007/978-981-97-8508-7_8, fetched 2026-10-30
[S2] DINER: Depth-aware Image-based NEural Radiance fields, https://doi.org/10.1109/cvpr52729.2023.01198, fetched 2026-10-29
[S3] IllumiNeRF: 3D Relighting without Inverse Rendering, https://doi.org/10.48550/arXiv.2406.06527, fetched 2026-10-29
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
