# Depth Prior Loss

Also called: Depth Loss ($\mathcal{L}_z$), line-of-sight priors regularizer

## Overview
Depth Prior Loss is a regularization term used in differentiable volume rendering to constrain scene geometry by aligning rendered depth estimates with external depth priors, such as monocular predictions or stereo ground truth [S1, S2]. It differs from its parent [Monocular Depth Consistency Loss](4668-monocular-depth-consistency-loss.md) by directly minimizing the L2 distance between predicted and prior depth values without an intermediate closed-form scale-shift alignment step, and from siblings like [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md) by focusing on direct pixel-wise depth consistency rather than geometric reprojection errors [S1, S2].

## How it works
The method regularizes density values along a ray to concentrate on the actual surface, thereby improving the capture of scene geometry [S1]. It defines three components: a direct depth consistency loss and two line-of-sight priors that shape the rendering weight distribution around the predicted surface [S1].

**Inputs and Outputs:**
*   **Inputs:**
    *   $\mathcal{R}$: A set of sampled rays.
    *   $z(\mathbf{r})$: The target depth value for ray $\mathbf{r}$ (ground truth or prior).
    *   $\hat{z}(\mathbf{r})$: The predicted depth for ray $\mathbf{r}$, computed from the volume rendering weights.
    *   $w(t)$: The rendering weight at sample point $t$ along ray $\mathbf{r}$.
    *   $t_n$: The nearest sampling point along the ray.
    *   $\epsilon$: A width parameter for the Gaussian distribution, defining the surface region [S1].
*   **Outputs:**
    *   $\mathcal{L}_z$: The total depth prior loss value.

**Data Structures:**
*   Ray samples are stored as a list or batch of tuples $(\mathbf{r}, z(\mathbf{r}))$ [G].
*   Rendering weights $w(t)$ are typically stored as a 1D array or tensor corresponding to the discrete samples along each ray [G].

**Parameters:**
*   $\epsilon$: Initial value is 1 cm, exponentially reduced to 1 mm over training time [S1]. It defines the width of the Gaussian distribution for the near-surface constraint [S1].

**Formulas:**
The method defines the following components [S1]:

1.  **Depth Loss ($\mathcal{L}_{\text{depth}}$):**
    Minimizes the L2 error between predicted and target depth:
    $$ \mathcal{L}_{\text{depth}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{z}(\mathbf{r}) - z(\mathbf{r})\|_2^2 \quad (4) $$
    where $\hat{z}(\mathbf{r})$ is the predicted depth and $z(\mathbf{r})$ is the ground-truth or prior depth [S1].

2.  **Near-Surface Regularization ($\mathcal{L}_{\text{near}}$):**
    Ensures that rendering weights $w(t)$ in the region $[z(\mathbf{r})-\epsilon, z(\mathbf{r})+\epsilon]$ follow a Gaussian distribution centered at $z(\mathbf{r})$ [S1]:
    $$ \mathcal{L}_{\text{near}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{z(\mathbf{r})-\epsilon}^{z(\mathbf{r})+\epsilon} (w(t) - \mathcal{K}_\epsilon(t - z(\mathbf{r})))^2 dt \right] \quad (5) $$
    where $\mathcal{K}_\epsilon(x) = \mathcal{N}(0, (\epsilon/3)^2)$ is a Gaussian kernel with standard deviation $\epsilon/3$ [S1].

3.  **Empty Region Penalty ($\mathcal{L}_{\text{empty}}$):**
    Pushes rendering weights to zero in the empty region between the nearest sample $t_n$ and the surface region [S1]:
    $$ \mathcal{L}_{\text{empty}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{t_n}^{z(\mathbf{r})-\epsilon} (w(t))^2 dt \right] $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_depth_prior_loss(rays, targets, weights, t_samples, epsilon):
    """
    Computes the Depth Prior Loss components.
    
    Args:
        rays: List of ray identifiers or indices.
        targets: Array of target depth values z(r) for each ray.
        weights: 2D array of rendering weights w(t) for each ray and sample point.
        t_samples: 2D array of sample positions t along each ray, matching weights shape.
        epsilon: Current width parameter for the Gaussian kernel.
        
    Returns:
        total_loss: Scalar loss value.
    """
    l_depth = 0.0
    l_near = 0.0
    l_empty = 0.0
    sigma = epsilon / 3.0
    n_rays = len(rays)
    
    for i in range(n_rays):
        z_target = targets[i]
        w = weights[i]
        t = t_samples[i]
        t_n = t[0]  # Nearest sampling point
        
        # 1. Depth Loss: L2 between predicted and target depth
        # Predicted depth is the expected value of samples weighted by w(t)
        z_hat = sum(t_k * w_k for t_k, w_k in zip(t, w))
        l_depth += (z_hat - z_target) ** 2
        
        # 2. Near-Surface Regularization
        # Discrete approximation of the integral over [z_target - epsilon, z_target + epsilon]
        near_sum = 0.0
        for t_k, w_k in zip(t, w):
            if z_target - epsilon <= t_k <= z_target + epsilon:
                # Gaussian kernel K_epsilon(t - z_target)
                k_val = (1.0 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((t_k - z_target) / sigma) ** 2)
                near_sum += (w_k - k_val) ** 2
        l_near += near_sum
        
        # 3. Empty Region Penalty
        # Discrete approximation of the integral over [t_n, z_target - epsilon]
        empty_sum = 0.0
        for t_k, w_k in zip(t, w):
            if t_n <= t_k <= z_target - epsilon:
                empty_sum += w_k ** 2
        l_empty += empty_sum
        
    # Average over the batch of rays
    total_loss = (l_depth + l_near + l_empty) / n_rays
    return total_loss
```

**Edge Cases and Pitfalls:**
*   **Scale Mismatches:** Using $L_d$ alone initially offers good performance but later suffers from higher error due to scale mismatches [S2].
*   **Precision:** The exponential reduction of $\epsilon$ from 1 cm to 1 mm requires careful scheduling to avoid instability [S1].

## Subtopics

### [Relative Depth Loss](12871-relative-depth-loss.md)
Uses a relative formulation ($D_{mvs}/D_r$) sensitive to closer depths, rejecting erroneous MVS values via thresholding.

## Operating characteristics
*   **Performance:** Combining $L_{geo}$ and $L_d$ yields better results than using either alone, demonstrating complementarity [S2]. $L_d$ alone initially offers good performance but suffers from higher error later due to scale mismatches [S2].
*   **Strengths:** Improves scene geometry capture by concentrating density on actual surfaces [S1].
*   **Limitations:** Sensitive to scale mismatches between depth priors and voxel resolutions if used in isolation [S2].

## Background
The Depth Prior Loss was introduced in the context of differentiable volume rendering to regularize geometry using external depth cues [S1, S2]. It is often used in conjunction with other geometric losses like $L_{geo}$ to balance initial convergence and final accuracy [S2].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
[S2] FrugalNeRF: Fast Convergence for Extreme Few-shot Novel View Synthesis without Learned Priors, https://doi.org/10.1109/cvpr52734.2025.01049, fetched 2026-10-29
