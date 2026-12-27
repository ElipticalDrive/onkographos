# Geometric Baseline Regularization

Also called: Geometric Baseline, Geometric Loss

## Overview
Geometric Baseline Regularization is a composite loss function designed to prevent degenerate solutions in Neural Radiance Field (NeRF) optimization, particularly in few-view settings where the network might collapse to memorizing training images [S1]. It combines photometric reconstruction with three geometric priors: foreground completeness, frustum consistency, and distribution compactness [S1].

## How it works
**Inputs:** Training images $\mathcal{I}$, camera poses, ray origins $o$ and directions $d$, sample depths $t_i$ along rays, and hyperparameters $\lambda_{\text{fg}}, \lambda_{\text{fr}}, \lambda_{\text{dist}}$ [S1].
**Outputs:** Gradient updates for density $\sigma$ and color $\mathbf{c}$ fields [G].

**Data Structures:**
*   **Ray Samples:** For each ray $\mathbf{r}$, a list of $N$ sample points $t_i$ with associated rendering weights $w_i$ [G].
*   **Rendering Weights:** $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$, where $T_i = \prod_{j=1}^{i-1} (1 - \rho_j)$ is the accumulated transmittance, $\rho_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity, and $\delta_i = t_{i+1} - t_i$ [G].
*   **Frustum Count:** $n_i$ is the number of training view frustums containing the 3D point $\mathbf{r}(t_i)$ [S1].

**Formulas:**
The total loss is:
$$ \mathcal{L}_{\text{geom}} = \mathcal{L}_{\text{photo}} + \lambda_{\text{fg}} \mathcal{L}_{\text{fg}} + \lambda_{\text{fr}} \mathcal{L}_{\text{fr}} + \lambda_{\text{dist}} \mathcal{L}_{\text{dist}} $$ [S1]

1.  **Photometric Loss:**
    $$ \mathcal{L}_{\text{photo}}(\sigma, \mathbf{c}) = \sum_{i=1}^{\mathcal{I}} ||I_i - \mathbf{C}_i||_2 $$ [S1]
    where $I_i$ is the input image and $\mathbf{C}_i$ is the rendered color [S1].

2.  **Foreground Loss ($\mathcal{L}_{\text{fg}}$):** Encourages rays to be fully absorbed by scene geometry (weights sum to 1) [S1].
    $$ \mathcal{L}_{\text{fg}} = \left( 1 - \sum_{i=1}^N w_i \right)^2 $$ [S1]

3.  **Frustum Loss ($\mathcal{L}_{\text{fr}}$):** Penalizes density placed in only one view frustum to prevent image copying [S1].
    $$ \mathcal{L}_{\text{fr}} = \sum_i w_i \mathbf{1}(n_i \le 1) $$ [S1]
    where $\mathbf{1}(\cdot)$ is the indicator function [S1].

4.  **Distribution Loss ($\mathcal{L}_{\text{dist}}$):** Encourages compact weight distribution along the ray [S1].
    $$ \mathcal{L}_{\text{dist}} = \frac{1}{\bar{D}(\mathbf{r})} \left( \sum_{i,j} w_i w_j \left| \frac{t_i + t_{i+1}}{2} - \frac{t_j + t_{j+1}}{2} \right| + \frac{1}{3} \sum_{i=1}^N w_i^2 (t_{i+1} - t_i) \right) $$ [S1]
    where $\bar{D}(\mathbf{r})$ is the expected depth [S1].

**Parameters:**
*   $\lambda_{\text{fg}}, \lambda_{\text{fr}}$: Not explicitly given in sources, assumed to be 1 or tuned [S1].
*   $\lambda_{\text{dist}}$: Scheduled. Value is 0 for the first 2500 steps. Then linearly increases to $1 \times 10^{-4}$ (DTU) or $1.5 \times 10^{-5}$ (LLFF) at 8000 steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometric_baseline_loss(rendered_colors, input_images, weights, depths, frustum_counts, step, dataset):
    # Helper for L2 norm
    def l2_norm(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    # 1. Photometric Loss
    photo_loss = sum(l2_norm(img, pred) for img, pred in zip(input_images, rendered_colors))

    # 2. Foreground Loss: Encourage sum of weights to be 1
    fg_loss = 0.0
    for ray_w in weights:
        fg_loss += (1.0 - sum(ray_w)) ** 2

    # 3. Frustum Loss: Penalize weights in only 1 frustum
    fr_loss = 0.0
    for ray_w, ray_n in zip(weights, frustum_counts):
        for w_i, n_i in zip(ray_w, ray_n):
            if n_i <= 1:
                fr_loss += w_i

    # 4. Distribution Loss
    dist_loss = 0.0
    for ray_w, ray_t in zip(weights, depths):
        N = len(ray_t)
        # Expected depth D(r)
        num = sum(w * t for w, t in zip(ray_w, ray_t))
        den = sum(ray_w)
        if den == 0:
            continue
        expected_depth = num / den

        # Term 1: Pairwise distance between midpoints
        # Midpoints m_i = (t_i + t_{i+1}) / 2 for i in 0..N-2
        midpoints = [(ray_t[i] + ray_t[i+1]) / 2.0 for i in range(N - 1)]
        pairwise_dist = 0.0
        for i in range(len(midpoints)):
            for j in range(len(midpoints)):
                pairwise_dist += ray_w[i] * ray_w[j] * abs(midpoints[i] - midpoints[j])

        # Term 2: Variance-like term
        variance_term = 0.0
        for i in range(N - 1):
            delta = ray_t[i+1] - ray_t[i]
            variance_term += (ray_w[i] ** 2) * delta

        dist_loss += (pairwise_dist + (1.0 / 3.0) * variance_term) / expected_depth

    # Schedule lambda_dist
    if step < 2500:
        lambda_dist = 0.0
    else:
        progress = (step - 2500) / (8000 - 2500)
        max_val = 1e-4 if dataset == "DTU" else 1.5e-5
        lambda_dist = progress * max_val

    total_loss = photo_loss + fg_loss + fr_loss + lambda_dist * dist_loss
    return total_loss
```

## Operating characteristics
*   **Strengths:** Effectively prevents the "image copying" degenerate solution in few-view scenarios [S1]. Provides a strong baseline without requiring external depth data [S1].
*   **Complexity:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Few-view reconstruction where standard NeRFs fail to converge to a 3D structure [S1].

## Background
Geometric Baseline Regularization was introduced in the context of DiffusioNeRF [S1]. It is used as a baseline in comparisons with diffusion-regularized NeRFs [S1].

## Sources
[S1] DiffusioNeRF: Regularizing Neural Radiance Fields with Denoising Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00407, fetched 2026-10-26
