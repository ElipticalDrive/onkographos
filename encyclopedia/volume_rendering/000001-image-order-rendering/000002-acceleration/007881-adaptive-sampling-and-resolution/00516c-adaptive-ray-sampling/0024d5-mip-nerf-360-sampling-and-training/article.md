# Mip-NeRF 360 Sampling and Training

Also called: Failure Case: Floaters, Floaters

## Overview
Mip-NeRF 360 Sampling and Training defines the ray parameterization, hierarchical sampling strategy, and regularization techniques required to train unbounded Neural Radiance Fields (NeRFs) [S1]. It addresses "floaters" (small disconnected regions of volumetrically dense space that explain a subset of input views but appear as blurry clouds from other angles) and "background collapse" (distant surfaces incorrectly modeled as semi-transparent clouds close to the camera) [S1]. The method sets itself apart from standard NeRF by using a contraction mapping for unbounded scenes and a proposal network trained via online distillation to guide efficient resampling, whereas alternatives like [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) focus on step-size heuristics rather than distributional bounding [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- Set of training rays $\mathcal{R}$, where each ray $\mathbf{r}$ has a near plane $t_n$ and far plane $t_f$ [S1].
- Ground truth image colors $\mathbf{C}^*(\mathbf{r})$ [S1].
- Proposal MLP $\Theta_{prop}$: Predicts volumetric density, converted to proposal weights $\hat{\mathbf{w}}$ [S1].
- NeRF MLP $\Theta_{NeRF}$: Predicts weights $\mathbf{w}$ and color $\mathbf{c}$ [S1].

**Outputs:**
- Rendered image colors $\mathbf{C}(\mathbf{r})$ for all training rays [S1].
- Updated MLP parameters $\Theta_{prop}$ and $\Theta_{NeRF}$ [S1].

### Data Structures
The method operates on histograms of ray distances and weights [S1].
- **Ray Distance Vector ($\mathbf{t}$ or $\mathbf{s}$):** A sorted vector of $K$ scalar values representing sample positions along the ray [S1].
  - In Euclidean space: $\mathbf{t} = [t_1, \dots, t_K]$ [S1].
  - In normalized space: $\mathbf{s} = [s_1, \dots, s_K]$, where $s \in [0, 1]$ [S1].
- **Weight Vector ($\mathbf{w}$ or $\hat{\mathbf{w}}$):** A vector of $K$ scalar values representing the contribution (opacity $\times$ distance interval) of each sample [S1].
  - $\mathbf{w}$: Weights predicted by the NeRF MLP [S1].
  - $\hat{\mathbf{w}}$: Weights predicted by the Proposal MLP [S1].
- **Interval Definition:** Each sample $i$ defines an interval $T_i$ (or $\hat{T}_i$) centered at $t_i$ (or $s_i$) with width determined by the midpoint to adjacent samples [S1].

### Coordinate Transformation and Contraction
To handle unbounded scenes, spatial coordinates $\mathbf{x}$ are mapped to a bounded ball of radius 2 using a contraction function [S1]:

$$
\text{contract}(\mathbf{x}) = 
\begin{cases} 
\mathbf{x} & \text{if } \|\mathbf{x}\| \le 1 \\
\left(2 - \frac{1}{\|\mathbf{x}\|}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|} & \text{if } \|\mathbf{x}\| > 1 
\end{cases}
$$

Ray distances are parameterized using an invertible mapping between Euclidean distance $t$ and normalized distance $s \in [0, 1]$ [S1]:

$$
s \triangleq \frac{g(t) - g(t_n)}{g(t_f) - g(t_n)}, \quad t \triangleq g^{-1}(s \cdot g(t_f) + (1-s) \cdot g(t_n))
$$

The function $g(\cdot)$ determines the sampling distribution [S1]. Setting $g(x) = 1/x$ produces samples distributed linearly in disparity (inverse depth) [S1]. Setting $g(x) = \log(x)$ yields logarithmic spacing [S1]. The method uses disparity-linear spacing ($g(x)=1/x$) to counter-balance the perspective projection's density variation [S1].

### Training Procedure
1. **Initialization:** Initialize $\Theta_{prop}$ and $\Theta_{NeRF}$ randomly [S1].
2. **Coarse Sampling:** For each ray $\mathbf{r}$, sample $K_c$ points $\mathbf{s}^c$ uniformly in normalized disparity space $[0, 1]$ [S1].
3. **Proposal Evaluation:** Transform $\mathbf{s}^c$ to Euclidean space $\mathbf{t}^c$, query $\Theta_{prop}$ for density, and convert to proposal weights $\hat{\mathbf{w}}^c$ [S1].
4. **Fine Resampling:** Resample $K_f$ points $\mathbf{s}^f$ proportional to the proposal weights $\hat{\mathbf{w}}^c$ [S1].
5. **NeRF Evaluation:** Query $\Theta_{NeRF}$ at both coarse samples $\mathbf{t}^c$ and fine samples $\mathbf{t}^f$ to get weights $\mathbf{w}^c, \mathbf{w}^f$ and colors [S1].
6. **Rendering:** Compute rendered color $\mathbf{C}(\mathbf{r})$ using standard volume rendering integration over $\mathbf{w}^c$ and $\mathbf{w}^f$ [S1].
7. **Loss Computation:** Compute reconstruction loss (MSE) and proposal loss $\mathcal{L}_{prop}$ [S1].
8. **Update:** Backpropagate the total loss to update both MLPs, applying a stop-gradient on the NeRF MLP's outputs $\mathbf{t}$ and $\mathbf{w}$ when computing $\mathcal{L}_{prop}$ so that the NeRF MLP leads and the proposal MLP follows [S1].

### Formulas
**Total Loss:**
The training objective is a weighted sum of coarse and fine reconstruction losses [S1]:

$$
\mathcal{L}_{\text{total}} = \sum_{\mathbf{r} \in \mathcal{R}} \left( \frac{1}{10} \mathcal{L}_{\text{recon}}(\mathbf{C}(\mathbf{r}, \mathbf{t}^c), \mathbf{C}^*(\mathbf{r})) + \mathcal{L}_{\text{recon}}(\mathbf{C}(\mathbf{r}, \mathbf{t}^f), \mathbf{C}^*(\mathbf{r})) \right)
$$

Where $\mathcal{L}_{\text{recon}}$ is Mean Squared Error (MSE) [S1]. The coarse loss is down-weighted by $1/10$ [S1].

**Proposal Loss ($\mathcal{L}_{\text{prop}}$):**
This loss ensures the proposal weights $\hat{\mathbf{w}}$ form an upper envelope over the NeRF weights $\mathbf{w}$ [S1]. It is defined as [S1]:

$$
\mathcal{L}_{\text{prop}}(\mathbf{t}, \mathbf{w}, \hat{\mathbf{t}}, \hat{\mathbf{w}}) = \sum_i \frac{1}{w_i} \max(0, w_i - \text{bound}(\hat{\mathbf{t}}, \hat{\mathbf{w}}, T_i))^2
$$

Where $\text{bound}(\hat{\mathbf{t}}, \hat{\mathbf{w}}, T_i)$ computes the sum of all proposal weights $\hat{w}_j$ whose intervals $\hat{T}_j$ overlap with the NeRF interval $T_i$ [S1]:

$$
\text{bound}(\hat{\mathbf{t}}, \hat{\mathbf{w}}, T_i) = \sum_{j: T_i \cap \hat{T}_j \neq \emptyset} \hat{w}_j
$$

The division by $w_i$ ensures well-behaved optimization gradients [S1]. This loss is asymmetric; it only penalizes the proposal for underestimating the NeRF mass, as overestimates are expected and the proposal histogram forms an upper envelope [S1].

**Efficient Computation:**
Because $\mathbf{t}$ and $\hat{\mathbf{t}}$ are sorted, the $\text{bound}$ function can be computed efficiently using summed-area tables [S1].

**Regularization (Floaters):**
To prevent floaters and background collapse, a distance regularization term $\mathcal{L}_{\text{dist}}$ is applied to the step function defined by normalized distances $\mathbf{s}$ and weights $\mathbf{w}$ [S1]:

$$
\mathcal{L}_{\text{dist}}(\mathbf{s}, \mathbf{w}) = \iint_{-\infty}^{\infty} \mathbf{w}_{\mathbf{s}}(u) \mathbf{w}_{\mathbf{s}}(v) |u - v| \, du \, dv
$$

This encourages the mass to be concentrated around the true scene geometry rather than dispersed as disconnected clouds [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def contract(x):
    """Maps 3D coordinates to a ball of radius 2."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    inside = norm <= 1.0
    factor = np.where(inside, 1.0, (2.0 - 1.0 / norm) / norm)
    return x * factor

def disparity_to_t(s, t_near, t_far):
    """Maps normalized disparity s in [0, 1] to Euclidean distance t using g(x)=1/x."""
    inv_t_near = 1.0 / t_near
    inv_t_far = 1.0 / t_far
    inv_t = s * (inv_t_far - inv_t_near) + inv_t_near
    return 1.0 / inv_t

def compute_weights(sigma, t):
    """Computes volume rendering weights from density and sorted distances."""
    dt = np.diff(t, axis=-1, prepend=t[..., :1], append=t[..., -1:])
    dt = (dt[..., :1] + dt[..., 1:]) / 2.0
    alpha = 1.0 - np.exp(-sigma * dt)
    transmittance = np.cumprod(1.0 - alpha, axis=-1)
    transmittance = np.concatenate([np.ones_like(transmittance[..., :1]), transmittance[..., :-1]], axis=-1)
    return alpha * transmittance

def sample_proportional(s, w, num_samples):
    """Samples indices proportional to weights using inverse CDF sampling."""
    cdf = np.cumsum(w, axis=-1)
    cdf = cdf / cdf[..., -1:]
    u = np.random.uniform(0, 1, size=(w.shape[0], num_samples))
    indices = np.searchsorted(cdf, u, side='right')
    indices = np.clip(indices, 0, w.shape[1] - 1)
    return s[np.arange(s.shape[0])[:, None], indices]

def compute_bound(t_hat, w_hat, t):
    """Computes the sum of proposal weights overlapping each NeRF interval."""
    t_left = np.concatenate([t[..., :1], (t[..., :-1] + t[..., 1:]) / 2.0], axis=-1)
    t_right = np.concatenate([(t[..., :-1] + t[..., 1:]) / 2.0, t[..., -1:]], axis=-1)
    t_hat_left = np.concatenate([t_hat[..., :1], (t_hat[..., :-1] + t_hat[..., 1:]) / 2.0], axis=-1)
    t_hat_right = np.concatenate([(t_hat[..., :-1] + t_hat[..., 1:]) / 2.0, t_hat[..., -1:]], axis=-1)
    
    bounds = np.zeros_like(t)
    for i in range(t.shape[1]):
        overlaps = (t_hat_right > t_left[:, i]) & (t_hat_left < t_right[:, i])
        bounds[:, i] = np.sum(w_hat * overlaps, axis=-1)
    return bounds

def train_step(rays, gt_colors, t_near, t_far, proposal_mlp, nerf_mlp, K_c, K_f, lambda_prop, lambda_dist):
    """Single training step for Mip-NeRF 360."""
    # 1. Coarse sampling in normalized disparity space
    s_c = np.random.uniform(0, 1, size=(rays.shape[0], K_c))
    t_c = disparity_to_t(s_c, t_near, t_far)
    
    # 2. Proposal evaluation
    coords_c = contract(rays.origin + rays.direction * t_c[..., None])
    sigma_c = proposal_mlp(coords_c, t_c)
    w_hat_c = compute_weights(sigma_c, t_c)
    
    # 3. Fine resampling
    s_f = sample_proportional(s_c, w_hat_c, K_f)
    t_f = disparity_to_t(s_f, t_near, t_far)
    
    # 4. NeRF evaluation
    coords_c_nerf = contract(rays.origin + rays.direction * t_c[..., None])
    sigma_c_nerf, color_c = nerf_mlp(coords_c_nerf, t_c)
    coords_f_nerf = contract(rays.origin + rays.direction * t_f[..., None])
    sigma_f_nerf, color_f = nerf_mlp(coords_f_nerf, t_f)
    
    w_c = compute_weights(sigma_c_nerf, t_c)
    w_f = compute_weights(sigma_f_nerf, t_f)
    
    # 5. Rendering
    C_coarse = np.sum(w_c * color_c, axis=-1)
    C_fine = np.sum(w_f * color_f, axis=-1)
    
    # 6. Reconstruction loss
    loss_rec = np.mean((C_coarse - gt_colors) ** 2) / 10.0 + np.mean((C_fine - gt_colors) ** 2)
    
    # 7. Proposal loss (stop-gradient on NeRF outputs for this term)
    bounds = compute_bound(t_c, w_hat_c, t_c)
    safe_w = np.maximum(w_c, 1e-8)
    surplus = np.maximum(0, w_c - bounds)
    loss_prop = np.mean(surplus ** 2 / safe_w)
    
    # 8. Regularization loss (floaters)
    loss_dist = np.mean(np.abs(t_f[:, :, None] - t_f[:, None, :]) * w_f[:, :, None] * w_f[:, None, :])
    
    total_loss = loss_rec + lambda_prop * loss_prop + lambda_dist * loss_dist
    
    # 9. Backpropagation
    # Gradients flow to both MLPs, but L_prop uses stop-gradient on NeRF outputs
    return total_loss
```

### Parameters
- **$g(x)$:** Set to $1/x$ for disparity-linear sampling [S1].
- **Loss Weights:** Coarse reconstruction loss is weighted by $1/10$ relative to fine loss [S1].
- **$\lambda_{prop}, \lambda_{dist}$:** Not explicitly given in the primary source text [G: Typical values for $\lambda_{prop}$ are small, e.g., 0.1-1.0, to prevent the proposal from dominating the NeRF's shape learning.]

### Edge Cases and Pitfalls
- **Proposal Loss Asymmetry:** The loss only penalizes underestimation, as overestimation is expected and allowed when the proposal forms an upper envelope [S1].
- **Precision:** Division by $w_i$ in $\mathcal{L}_{prop}$ requires guarding against zero weights to avoid NaN gradients [G].
- **Floaters:** Without regularization, NeRFs produce "floaters" (disconnected dense regions) and "background collapse" (distant surfaces near camera) [S1, S2]. These are mitigated by $\mathcal{L}_{dist}$ and disparity sampling [S1].
- **Unbounded Scenes:** Standard NeRF parameterization fails for unbounded scenes, requiring the contraction function and disparity sampling [S1].

## Operating characteristics
- **Time Complexity:** The proposal loss computation is $O(K^2)$ naively, but can be reduced to $O(K \log K)$ or $O(K)$ with summed-area tables due to sorted intervals [S1]. The dominant cost remains the MLP evaluations for $K_c + K_f$ samples per ray [S1].
- **Memory Complexity:** $O(K)$ per ray for storing weights and distances [S1]. The proposal MLP is smaller than the NeRF MLP, reducing memory footprint compared to training a single large MLP with many samples [S1].
- **Strengths:** Effectively eliminates floaters and background collapse in unbounded scenes [S1]. Efficient sampling via proposal network reduces the number of expensive NeRF queries needed for high-quality rendering [S1].
- **Limitations:** Requires joint training of two MLPs [S1]. The proposal network must be carefully tuned to bound the NeRF without being too coarse or too fine [S1].
- **When to Use:** Unbounded scene reconstruction (e.g., 360-degree indoor/outdoor scans) where geometric artifacts are prevalent [S1].
- **When Not to Use:** Bounded scenes with simple geometry where standard NeRF suffices, or when computational resources are extremely limited (two MLPs vs one) [G].

## Background
Not given in the sources. The method extends the original Mip-NeRF by addressing the limitations of bounded scene representations and the prevalence of floaters in unbounded neural rendering [S1]. The method builds on the concept of continuous volume rendering and anti-aliasing, introducing a novel parameterization for unbounded spaces and a hierarchical sampling strategy guided by a proposal network [S1]. The "floaters" phenomenon was further analyzed in subsequent works like RealFusion [S2], which noted that without image-specific prompts, floaters appear in the majority of reconstructions, and while image-specific prompts greatly alleviate the issue, they do not entirely remove it [S2].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
