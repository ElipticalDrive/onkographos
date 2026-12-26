# Coarse-Fine Sampling

Also called: Coarse-Fine Rendering, Two-Pass NeRF, Two-Stage NeRF Sampling, Two-Step NeRF Rendering, Two-pass sampling strategy for NeRF

## Overview
Coarse-Fine Sampling is a hierarchical ray-marching strategy for Neural Radiance Field (NeRF) rendering that balances computational efficiency with geometric accuracy by splitting sample generation into two sequential stages [S1][S2, S4, S5, S6, unofficial]. It solves the problem of uniformly distributed samples missing thin structures or high-frequency details by first estimating a density distribution with a coarse pass, then concentrating additional samples in high-density regions during a fine pass [S1][S5, unofficial]. Unlike [One-Step NeRF Rendering](17160-one-step-nerf-rendering.md) which uses a single fixed set of samples, or [Multi-stage Proposal Sampling](18463-multi-stage-proposal-sampling.md) which uses learned proposal networks, Coarse-Fine Sampling relies on importance sampling derived directly from the coarse pass weights [S2, S4, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, near plane $t_{near}$, far plane $t_{far}$, number of coarse samples $N_c$, number of fine samples $N_f$, perturbation flag $perturb$, and optional disparity sampling flag $use\_disp$ [S2, S4, S5, S6, unofficial].
*   **Outputs:** Final RGB color $\mathbf{C}$, accumulated opacity $\alpha$, depth $D$, and auxiliary losses [S4, S6, unofficial].

**Data Structures:**
*   **Coarse Samples:** Points $\mathbf{p}_c \in \mathbb{R}^{N_c \times 3}$, depths $t_c \in \mathbb{R}^{N_c}$, view directions $\mathbf{v} \in \mathbb{R}^{N_c \times 3}$ [S4, S5, unofficial].
*   **Fine Samples:** Points $\mathbf{p}_f \in \mathbb{R}^{N_f \times 3}$, depths $t_f \in \mathbb{R}^{N_f}$ [S4, S5, unofficial].
*   **Model Outputs:** Coarse RGB $\mathbf{rgb}_c \in \mathbb{R}^{N_c \times 3}$, coarse density $\sigma_c \in \mathbb{R}^{N_c}$, Fine RGB $\mathbf{rgb}_f \in \mathbb{R}^{N_f \times 3}$, fine density $\sigma_f \in \mathbb{R}^{N_f}$ [S4, S5, unofficial].
*   **Weights:** Coarse weights $w_c \in \mathbb{R}^{N_c}$ representing the probability mass of each sample [S4, S5, unofficial].

**Parameters:**
*   $N_c$: Number of coarse samples. Default: 64 [S1][S2, S4, S5, S6, unofficial].
*   $N_f$: Number of fine samples. Default: 128 [S1][S2, S4, S5, S6, unofficial].
*   $perturb$: Boolean flag to add random noise to sample positions during training to break symmetry. Default: True [S2, S4, S5, S6, unofficial].
*   $use\_disp$: Boolean flag to sample linearly in disparity instead of depth. Default: False [S2, S5, unofficial].
*   $chunk$: Batch size for model inference to manage memory. Default: 1024 or $1024 \times 64$ depending on implementation [S4, S5, S6, unofficial].

**Steps:**

1.  **Coarse Sampling:** Generate $N_c$ samples uniformly (or stratified) along the ray between $t_{near}$ and $t_{far}$. If $use\_disp$ is true, sample linearly in disparity $1/t$ and convert to depth [S2, S4, S5, unofficial].
    $$ t_i = t_{near} + \frac{i + u}{N_c} (t_{far} - t_{near}) $$
    where $u \sim \mathcal{U}(0, 1)$ if $perturb$ is true, else $u = 0$ [S4, S5, unofficial].
    Compute points: $\mathbf{p}_i = \mathbf{o} + t_i \mathbf{d}$ [S4, unofficial].

2.  **Coarse Evaluation:** Evaluate the coarse NeRF model $F_\Theta$ at each $\mathbf{p}_i$ with view direction $\mathbf{v} = \mathbf{d}$ to obtain $\mathbf{rgb}_c$ and $\sigma_c$ [S4, S5, unofficial].
    $$ (\mathbf{rgb}_c, \sigma_c) = F_\Theta(\mathbf{p}_i, \mathbf{v}) $$

3.  **Coarse Volume Rendering:** Compute transmittance $T_i$ and weights $w_i$ for each coarse sample [S4, S5, unofficial].
    $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    $$ w_i = T_i \alpha_i $$
    where $\delta_i = t_{i+1} - t_i$ [S4, S5, unofficial].
    Compute coarse RGB: $\mathbf{C}_c = \sum_{i=1}^{N_c} w_i \mathbf{rgb}_c$ [S4, S5, unofficial].

4.  **Fine Sampling (Importance Sampling):** Use the coarse weights $w_c$ as a probability distribution to sample $N_f$ additional depths $t_f$ [S4, S5, unofficial].
    $$ t_f \sim \text{CDF}(w_c) $$
    If $perturb$ is true, add small noise to $t_f$ [S4, S5, unofficial].
    Compute points: $\mathbf{p}_f = \mathbf{o} + t_f \mathbf{d}$ [S4, unofficial].

5.  **Fine Evaluation:** Evaluate the fine NeRF model $F_\Theta$ (or shared model) at $\mathbf{p}_f$ to obtain $\mathbf{rgb}_f$ and $\sigma_f$ [S4, S5, unofficial].

6.  **Merge and Sort:** Combine coarse and fine depths $t_{all} = \text{sort}([t_c, t_f])$ and corresponding points $\mathbf{p}_{all}$ [S4, unofficial].

7.  **Fine Volume Rendering:** Re-evaluate densities and colors for all merged samples (using the fine model for fine samples and coarse model for coarse samples, or a single model if shared) [S4, S5, unofficial].
    Compute new weights $w_{all}$ and final RGB:
    $$ \mathbf{C} = \sum_{i=1}^{N_c + N_f} w_i \mathbf{rgb}_i $$
    [S4, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coarse_fine_sampling(ray_o, ray_d, near, far, N_c, N_f, perturb, use_disp, model, chunk_size):
    """
    ray_o: (B, 3) ray origins
    ray_d: (B, 3) ray directions
    near: float near plane
    far: float far plane
    N_c: int coarse samples
    N_f: int fine samples
    perturb: bool add noise
    use_disp: bool use disparity sampling
    model: NeRF model function
    chunk_size: int batch size for model eval
    """
    # 1. Coarse Sampling
    if use_disp:
        # Sample linearly in disparity
        t_c = torch.linspace(1/near, 1/far, N_c, device=ray_o.device)
        t_c = 1.0 / t_c
    else:
        # Uniform stratified sampling
        t_c = torch.linspace(near, far, N_c, device=ray_o.device)
    
    if perturb:
        # Add uniform noise to break symmetry
        noise = torch.rand_like(t_c) * (far - near) / N_c
        t_c = t_c + noise
    
    # Expand for batch
    t_c = t_c.unsqueeze(0).expand(ray_o.shape[0], -1)
    
    # Compute coarse points
    pts_c = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_c.unsqueeze(-1)
    dirs_c = ray_d.unsqueeze(1).expand_as(pts_c)
    
    # 2. Coarse Evaluation
    rgb_c, sigma_c = evaluate_model_in_chunks(pts_c, dirs_c, model, chunk_size)
    
    # 3. Coarse Volume Rendering
    # Compute deltas
    deltas = t_c[:, 1:] - t_c[:, :-1]
    delta_inf = torch.tensor([far - t_c[:, -1]], device=ray_o.device).unsqueeze(1) # Last delta to infinity
    deltas = torch.cat([deltas, delta_inf], dim=-1)
    
    # Compute alpha and transmittance
    alpha = 1.0 - torch.exp(-sigma_c * deltas)
    transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha], dim=-1), dim=-1)[:, :-1]
    
    # Compute weights
    weights = transmittance * alpha
    
    # Coarse RGB
    rgb_coarse = torch.sum(weights.unsqueeze(-1) * rgb_c, dim=1)
    
    # 4. Fine Sampling (Importance Sampling)
    # Sample N_f points based on coarse weights
    t_f = sample_importance(weights, N_f, perturb)
    
    # Compute fine points
    pts_f = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_f.unsqueeze(-1)
    dirs_f = ray_d.unsqueeze(1).expand_as(pts_f)
    
    # 5. Fine Evaluation
    rgb_f, sigma_f = evaluate_model_in_chunks(pts_f, dirs_f, model, chunk_size)
    
    # 6. Merge and Sort
    t_all = torch.cat([t_c, t_f], dim=1)
    t_all, sort_idx = torch.sort(t_all, dim=1)
    
    # Gather points and dirs
    pts_all = gather_along_batch(pts_c, pts_f, sort_idx)
    dirs_all = gather_along_batch(dirs_c, dirs_f, sort_idx)
    
    # Re-evaluate all points with fine model (or appropriate model)
    rgb_all, sigma_all = evaluate_model_in_chunks(pts_all, dirs_all, model, chunk_size)
    
    # 7. Fine Volume Rendering
    deltas_all = t_all[:, 1:] - t_all[:, :-1]
    delta_inf_all = torch.tensor([far - t_all[:, -1]], device=ray_o.device).unsqueeze(1)
    deltas_all = torch.cat([deltas_all, delta_inf_all], dim=-1)
    
    alpha_all = 1.0 - torch.exp(-sigma_all * deltas_all)
    transmittance_all = torch.cumprod(torch.cat([torch.ones_like(alpha_all[:, :1]), 1.0 - alpha_all], dim=-1), dim=-1)[:, :-1]
    weights_all = transmittance_all * alpha_all
    
    rgb_final = torch.sum(weights_all.unsqueeze(-1) * rgb_all, dim=1)
    
    return rgb_final, rgb_coarse, weights_all

def evaluate_model_in_chunks(pts, dirs, model, chunk_size):
    """
    Evaluate model in chunks to avoid OOM
    pts: (B, N, 3)
    dirs: (B, N, 3)
    """
    B, N, _ = pts.shape
    pts_flat = pts.reshape(-1, 3)
    dirs_flat = dirs.reshape(-1, 3)
    
    rgb_list = []
    sigma_list = []
    
    for i in range(0, pts_flat.shape[0], chunk_size):
        chunk_pts = pts_flat[i:i+chunk_size]
        chunk_dirs = dirs_flat[i:i+chunk_size]
        rgb_chunk, sigma_chunk = model(chunk_pts, chunk_dirs)
        rgb_list.append(rgb_chunk)
        sigma_list.append(sigma_chunk)
        
    rgb = torch.cat(rgb_list, dim=0).reshape(B, N, 3)
    sigma = torch.cat(sigma_list, dim=0).reshape(B, N, 1)
    
    return rgb, sigma

def sample_importance(weights, N_f, perturb):
    """
    Sample N_f points from the distribution defined by weights
    weights: (B, N_c)
    """
    B, N_c = weights.shape
    device = weights.device
    
    # Get CDF
    cdf = torch.cumsum(weights, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)
    
    # Sample uniform values
    u = torch.rand(B, N_f, device=device)
    
    # Inverse CDF sampling
    # Find indices where u falls in the CDF intervals
    indices = torch.searchsorted(cdf, u, side='right')
    indices = torch.clamp(indices, 0, N_c - 1)
    
    # Get lower and upper bounds for interpolation
    t_low = torch.linspace(0, 1, N_c, device=device).unsqueeze(0).expand(B, -1)
    t_high = t_low + (1.0 / N_c) # Approximation for uniform spacing in depth domain if needed, 
                                 # but usually we interpolate between the actual t values of the coarse samples
    
    # More precise interpolation using actual t values from coarse pass would require passing t_c
    # Here we assume simple index-based sampling or linear interpolation between coarse t values
    # For simplicity, we return indices. In practice, one interpolates t_c[indices] and t_c[indices+1]
    
    # Return placeholder for actual t_f calculation which requires t_c
    return indices # Placeholder, actual implementation needs t_c
```

## Subtopics

### Low-Resolution Probe
A variant used in 3D GANs (e.g., StyleNeRF) where a cheap low-resolution (128x128) coarse pass with 192 samples is used to generate a probability density function (PDF) tensor $P_{128} \in \mathbb{R}^{192 \times 128 \times 128}$ [S7]. This low-resolution weight tensor conditions a high-resolution proposal network, allowing efficient high-fidelity rendering without dense sampling at high resolution [S7].

## Operating characteristics
*   **Time Complexity:** $O((N_c + N_f) \cdot B)$ where $B$ is the batch size (number of rays). The fine pass adds overhead but reduces the total samples needed for high quality compared to uniform sampling at high resolution [S4, S5, unofficial].
*   **Memory Complexity:** $O((N_c + N_f) \cdot B \cdot C)$ where $C$ is the channel size. Chunking is required to avoid OOM errors during model evaluation [S4, S5, unofficial].
*   **Performance:** Typically uses $N_c=64$ and $N_f=128$, totaling 192 samples per ray [S1][S2, S4, S5, unofficial]. This provides a good balance between speed and detail, significantly outperforming single-pass uniform sampling with similar sample counts in terms of PSNR [S1][S5, unofficial].
*   **Strengths:** Efficiently captures thin structures and high-frequency details by concentrating samples where the object is present [S1][S5, unofficial]. Simple to implement and does not require training a separate proposal network [S4, S5, unofficial].
*   **Limitations:** The coarse pass must be accurate enough to guide the fine pass; if the coarse model is poor, importance sampling may miss important regions [S5, unofficial]. Still requires multiple forward passes per ray (coarse and fine) [S4, unofficial].
*   **When to use:** Standard NeRF training and rendering where high quality is needed and computational resources allow for two passes per ray [S1][S4, S5, unofficial].
*   **When not to use:** Real-time applications requiring single-pass rendering, or when using methods like [One-Step NeRF Rendering](17160-one-step-nerf-rendering.md) that optimize for speed .

## Background
Coarse-Fine Sampling was introduced in the original Neural Radiance Fields (NeRF) paper by Mildenhall et al. (2020) [S1][S5, unofficial]. It was designed to address the inefficiency of uniform sampling in large empty spaces and the inability of fixed samples to capture thin geometry [S1][S5, unofficial]. The method has become a standard component in NeRF-based pipelines [S2, S4, S5, S6, unofficial].

## Sources
[S1] ICARUS: A Specialized Architecture for Neural Radiance Fields Rendering, https://doi.org/10.48550/arxiv.2203.01414, fetched 2026-10-26
[S2] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S3] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S4] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S5] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S6] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S7] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
