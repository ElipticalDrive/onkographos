# Depth-Guided NeRF Training via Earth Mover’s Distance

Also called: Depth-guided NeRF via Earth Mover’s Distance, EM D-Guided Sampling, EMD-Guided Depth Supervision for NeRF, EMD-NeRF, EMD-based objective

## Overview
This method improves the geometric accuracy of Neural Radiance Fields (NeRF) trained on sparse views by supervising the distribution of ray termination distances using Earth Mover’s Distance (EMD) against a monocular depth prior, rather than enforcing direct pixel-wise depth matching [S1]. It distinguishes itself from siblings like [DäRF](12331-d-rf.md) and [SCADE](12330-monocular-depth-regularization-on-seen-views.md) by treating the depth prior as a probabilistic guide rather than a hard constraint, utilizing uncertainty maps derived from diffusion models to selectively weight the supervision [S1]. This approach prevents the propagation of prior inaccuracies and avoids the collapse of multimodal ray termination distributions [S1].

## How it works
The method integrates a pre-trained diffusion-based monocular depth estimation (MDE) network with a standard NeRF optimization loop. It replaces naive L2 depth losses with an EMD-based objective on sampled ray termination distances, weighted by pixel-wise uncertainty [S1].

### Inputs and Outputs
*   **Inputs:** A set of $N$ input images $\{I_i\}_{i=1}^N$ with known camera poses $(x_i, y_i, z_i, \theta_i, \phi_i)$ [S1].
*   **Outputs:** A trained NeRF network $F_\Theta$ capable of rendering novel views and depth maps [S1].

### Data Structures
1.  **NeRF Network ($F_\Theta$):** A multilayer perceptron (MLP) [S1].
    *   **Input:** 5D vector $(x, y, z, \theta, \phi)$ representing camera position and viewing direction [S1].
    *   **Output:** Color $c$ and volume density $\sigma$ [S1].
    *   **Regularization:** Dropout layers with probability $p=0.1$ and weight decay $\lambda_{wd} = 10^{-6}$ [S1].
2.  **Depth Prior ($z_0$):** The final depth estimate from the DiffDP network [S1].
3.  **Uncertainty Map ($u$):** A per-pixel map in $[0, 1]$ derived from the diffusion denoising process [S1].
4.  **Ray Samples:**
    *   Coarse network: 64 samples per ray [S1].
    *   Fine network: 128 samples per ray [S1].
    *   EMD Sampling: Additional 128 samples for EMD calculation [S1].

### Algorithm Steps

1.  **Generate Depth Prior and Uncertainty:**
    *   Input image $I$ to the pre-trained DiffDP network [S1].
    *   DiffDP performs denoising $p_\theta(z_{0:T}|I)$ from noise $z_T \sim \mathcal{N}(0, I)$ to final estimate $z_0$ [S1].
    *   Compute temporal uncertainty count $c(z_{0:T})$ by comparing estimates at consecutive steps $t$:
        $$ c(z_{0:T}) = \frac{1}{T} \sum_{t=T,\dots,1} \mathbb{I}(|z_t - z_{t-1}| \ge \tau) $$
        where $\mathbb{I}$ is the indicator function and $\tau$ is a threshold [S1].
    *   Compute spatial consistency uncertainty using the mirrored image $M(I)$:
        $$ U(z_{0:T}|I) = \frac{c(z_{0:T}|I) + M(c(z_{0:T}|M(I)))}{2} $$
    *   Augment with final prediction difference:
        $$ u(z_{0:T}|I) = U(z_{0:T}|I) \cdot \| z_0|I - M(z_0|M(I)) \|_1 $$
    *   Normalize $u$ to $[0, 1]$ [S1].

2.  **NeRF Forward Pass (Coarse/Fine):**
    *   Cast ray $r$ through camera origin and pixel.
    *   Sample $N_s$ termination distances $t_i$ within $[near, far]$ [S1].
    *   Query $F_\Theta$ for density $\sigma_i$ and color $c_i$ at each $t_i$ [S1].
    *   Compute sample weights $w_i$ (probability of ray traversal):
        $$ w_i = T_i (1 - \exp(-\sigma_i \delta_i)) $$
        where $\delta_i$ is the distance between samples $t_i$ and $t_{i-1}$, and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance [S1].

3.  **EMD-Guided Sampling:**
    *   Normalize weights to form a piece-wise constant probability density function (PDF):
        $$ \hat{w}_i = \frac{w_i}{\sum_{j=1}^{N_s} w_j} $$
    *   Construct the Cumulative Distribution Function (CDF) from $\hat{w}_i$ [S1].
    *   Sample $N_{EMD}$ new ray termination distances $y = \{y_1, \dots, y_{N_{EMD}}\}$ using inverse transform sampling from the CDF [S1].

4.  **Loss Calculation:**
    *   **Photometric Loss:**
        $$ L_{photo} = \| \hat{C}(r) - C(r) \|_2^2 $$
        where $\hat{C}(r) = \sum w_i c_i$ and $C(r)$ is the observed color [S1].
    *   **EMD Loss:** Compute the Earth Mover’s Distance between the sampled ray termination distances $y$ and the depth prior $z_0$. Since EMD is non-differentiable, approximate it using Sinkhorn Divergence [S1]:
        $$ L_{EMD} \approx \text{Sinkhorn}(y, z_0) $$
    *   **Total Loss:** Combine losses weighted by uncertainty $u$ and balancing weight $\lambda$:
        $$ L = (1 + u)^\gamma L_{photo} + \lambda (1 - u)^\gamma L_{EMD} $$
        where $\gamma$ controls the impact of uncertainty [S1]. Note: The source uses $\gamma$ in the exponent for uncertainty weighting, distinct from the standard focal loss formulation [S1].

5.  **Optimization:**
    *   Update NeRF parameters $\Theta$ using gradients of $L$ [S1].
    *   Initialize depth prior scale to 1 and learn scale with a small learning rate [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DiffDP:
    """Simplified Diffusion Depth Prior model."""
    def __init__(self, num_steps=10):
        self.num_steps = num_steps
        
    def denoise(self, image):
        """Returns list of depth maps [z_T, ..., z_0] from noise to clean."""
        z_t_list = []
        current_depth = torch.randn_like(image) # z_T
        for _ in range(self.num_steps):
            current_depth = 0.9 * current_depth + 0.1 * image # Simplified denoising step
            z_t_list.append(current_depth)
        z_t_list.reverse() # Now [z_0, ..., z_T]
        return z_t_list

def compute_diffdp_prior_and_uncertainty(image, model):
    """Generates depth prior and uncertainty map using DiffDP."""
    z_t_list = model.denoise(image)
    z0 = z_t_list[0]
    
    # Temporal uncertainty count
    tau = 0.1 # Empirical threshold
    temporal_uncertainty = torch.zeros_like(image)
    for t in range(len(z_t_list) - 1, 0, -1):
        z_t = z_t_list[t]
        z_prev = z_t_list[t-1]
        diff = torch.abs(z_t - z_prev)
        indicator = (diff >= tau).float()
        temporal_uncertainty += indicator
    temporal_uncertainty = temporal_uncertainty / len(z_t_list)
    
    # Spatial consistency using mirrored image
    image_mirrored = torch.flip(image, dims=[2])
    z_t_list_mirrored = model.denoise(image_mirrored)
    z0_mirrored = z_t_list_mirrored[0]
    
    temporal_uncertainty_mirrored = torch.zeros_like(image_mirrored)
    for t in range(len(z_t_list_mirrored) - 1, 0, -1):
        z_t = z_t_list_mirrored[t]
        z_prev = z_t_list_mirrored[t-1]
        diff = torch.abs(z_t - z_prev)
        indicator = (diff >= tau).float()
        temporal_uncertainty_mirrored += indicator
    temporal_uncertainty_mirrored = temporal_uncertainty_mirrored / len(z_t_list_mirrored)
    
    # Mirror back to original orientation
    temporal_uncertainty_mirrored = torch.flip(temporal_uncertainty_mirrored, dims=[2])
    
    U = (temporal_uncertainty + temporal_uncertainty_mirrored) / 2.0
    
    # Augmented uncertainty
    z0_mirrored_back = torch.flip(z0_mirrored, dims=[2])
    l1_diff = torch.abs(z0 - z0_mirrored_back)
    augmented_u = U * l1_diff
    
    # Normalize to [0, 1]
    u = augmented_u / (augmented_u.max() + 1e-8)
    
    return z0, u

def nerf_forward(ray_origins, ray_directions, near, far, nerf_model, num_samples):
    """Standard NeRF forward pass."""
    t_vals = torch.linspace(near, far, num_samples)
    points = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(0).unsqueeze(-1)
    directions = ray_directions.unsqueeze(1).expand_as(points)
    
    points_flat = points.view(-1, 3)
    directions_flat = directions.view(-1, 3)
    
    c_flat, sigma_flat = nerf_model(points_flat, directions_flat)
    c = c_flat.view(ray_origins.shape[0], num_samples, 3)
    sigma = sigma_flat.view(ray_origins.shape[0], num_samples)
    
    deltas = t_vals[1:] - t_vals[:-1]
    sigma_delta = sigma * torch.cat([deltas, torch.zeros(ray_origins.shape[0], 1, device=sigma.device)], dim=1)
    cum_sigma_delta = torch.cumsum(sigma_delta, dim=1)
    
    T = torch.zeros_like(sigma)
    T[:, 0] = 1.0
    if num_samples > 1:
        T[:, 1:] = torch.exp(-cum_sigma_delta[:, :-1])
        
    weights = T * (1 - torch.exp(-sigma_delta))
    
    C_hat = torch.sum(weights.unsqueeze(-1) * c, dim=1)
    d_hat = torch.sum(weights * t_vals, dim=1)
    
    return weights, c, t_vals, C_hat, d_hat

def sinkhorn_divergence(y, z, num_iters=10, epsilon=0.01):
    """Approximates EMD using Sinkhorn iterations for 1D distributions."""
    y = y.unsqueeze(2) # (num_rays, num_samples, 1)
    z = z.unsqueeze(1) # (num_rays, 1, num_samples)
    C = torch.abs(y - z)
    
    a = torch.ones_like(y[:, 0, 0]) / y.shape[1]
    b = torch.ones_like(z[:, 0, 0]) / z.shape[2]
    
    K = torch.exp(-C / epsilon)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    
    for _ in range(num_iters):
        u = a / (K @ v)
        v = b / (K.T @ u)
        
    P = torch.diag(u).unsqueeze(1) @ K @ torch.diag(v).unsqueeze(0)
    loss = torch.sum(P * C, dim=(1, 2))
    return loss

def inverse_transform_sample(cdf, u_rand):
    """Samples from CDF using inverse transform sampling."""
    indices = torch.searchsorted(cdf, u_rand, right=True)
    indices = torch.clamp(indices, 0, cdf.shape[1] - 1)
    return indices

def gather_from_map(map_tensor, ray_pixel_indices):
    """Gathers values from a 2D map given pixel indices."""
    if map_tensor.dim() == 2:
        return map_tensor[ray_pixel_indices]
    else:
        return map_tensor[torch.arange(ray_pixel_indices.shape[0]), ray_pixel_indices]

def train_step(ray_origins, ray_directions, ray_pixel_indices, image, poses, nerf_model, diffdp_model, 
               depth_prior, uncertainty_map, num_coarse, num_fine, num_emd, lambda_bal, gamma, near, far):
    """Single training step."""
    # 1. Get Depth Prior and Uncertainty
    z0, u = compute_diffdp_prior_and_uncertainty(image, diffdp_model)
    
    # 2. Coarse Pass
    weights_c, c_c, t_c, C_hat_c, d_hat_c = nerf_forward(ray_origins, ray_directions, near, far, nerf_model, num_coarse)
    
    # 3. Fine Pass
    weights_f, c_f, t_f, C_hat_f, d_hat_f = nerf_forward(ray_origins, ray_directions, near, far, nerf_model, num_fine)
    
    # 4. EMD Sampling
    weights_norm = weights_f / (weights_f.sum(dim=1, keepdim=True) + 1e-8)
    cdf = torch.cumsum(weights_norm, dim=1)
    u_rand = torch.rand_like(cdf)
    indices = inverse_transform_sample(cdf, u_rand)
    
    # Gather sampled depths
    y = t_f.gather(1, indices)
    
    # 5. Losses
    C_obs = image[:, ray_pixel_indices] # Assuming image is (C, H, W)
    L_photo = torch.norm(C_hat_f - C_obs, p=2)**2
    
    z0_rays = gather_from_map(depth_prior, ray_pixel_indices)
    # Expand z0_rays to match y shape for Sinkhorn
    z0_expanded = z0_rays.unsqueeze(1).expand(-1, num_emd)
    L_emd = sinkhorn_divergence(y, z0_expanded)
    
    u_rays = gather_from_map(uncertainty_map, ray_pixel_indices)
    
    L = ((1 + u_rays)**gamma * L_photo) + (lambda_bal * (1 - u_rays)**gamma * L_emd)
    
    return L
```

### Parameters
*   **N:** Number of input images, typically $N < 20$ [S1].
*   **Rays per batch:** 1024 [S1].
*   **Coarse samples:** 64 [S1].
*   **Fine samples:** 128 [S1].
*   **EMD samples:** 128 additional samples [S1].
*   **Dropout probability:** 0.1 [S1].
*   **Weight decay:** $10^{-6}$ [S1].
*   **$\lambda$:** Balancing weight between photometric and EMD losses [S1].
*   **$\gamma$:** Controls the impact of uncertainty $u$ in the loss weighting [S1].
*   **Depth prior scale initialization:** Initialize depth prior scale to 1, learn scale with a small learning rate [S1].

### Edge Cases and Pitfalls
*   **Photometric-Geometric Mismatch:** High photometric quality (PSNR/SSIM) does not guarantee correct geometry; models may render plausible images while misinterpreting structure (e.g., misinterpreting a cabinet as a carpet pattern) [S1].
*   **Uncertainty Handling:** Unlike Focal Loss which up-weights uncertain examples, this method down-weights uncertain pixels to rely more on photometric loss [S1].
*   **Prior Noise:** Using multiple depth hypotheses (as in SCADE) can introduce harmful noise and training instability dependent on random seeds [S1].
*   **Diffusion Uncertainty:** The uncertainty map is specific to diffusion-based priors (DiffDP) and may not be directly transferable to other MDE networks without adaptation [S1].

## Operating characteristics
*   **Time Complexity:** Training time is increased by the forward pass of the DiffDP network (computed once per image or cached) and the Sinkhorn Divergence calculation for EMD [S1].
*   **Memory Complexity:** Requires storing the NeRF weights, DiffDP weights (if not offloaded), and intermediate ray samples [S1].
*   **Performance:** On ScanNet+, reduces baseline RMSE by at least 56% while maintaining comparable photometric results [S1]. With DiffDP prior, EMD objective reduces initial prior RMSE by 31.4%; with DepthAnything prior, reduces it by 18.8% [S1].
*   **Strengths:** Robust to depth prior inaccuracies; handles multimodal ray termination distributions; selective supervision via uncertainty [S1].
*   **Limitations:** Uncertainty measure is tied to diffusion models; sensitive to hyperparameters in uncertainty construction [S1].
*   **When to use:** Sparse view reconstruction (N < 20) of challenging indoor scenes where geometric accuracy is critical [S1].
*   **When not to use:** Dense view settings where NeRF is well-constrained; scenes where diffusion-based uncertainty is unavailable or unreliable [S1].

## Background
The method was proposed by A. Rau et al. in the paper "Depth-Guided NeRF Training via Earth Mover’s Distance" [S1]. It addresses the limitation of standard NeRFs in sparse view settings, where they often fail to learn accurate geometry despite good photometric reconstruction [S1]. It builds on the use of monocular depth priors [S1] and improves upon methods like DäRF [S1] and SCADE [S1] by using EMD to guide the ray termination distribution rather than enforcing direct depth matching [S1].

## Sources
[S1] Depth-Guided NeRF Training via Earth Mover’s Distance, https://link.springer.com/chapter/10.1007/978-3-031-73039-9_1, fetched 2026-10-27
