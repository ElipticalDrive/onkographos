# Hierarchical Sampling

Also called: Coarse and Refined Stage Sampling, Importance Sampling for NeRF, Multi-Stage Voxel Sampling, Two-Stage Sampling

## Overview
Hierarchical sampling is a two-stage importance sampling strategy used in neural volume rendering to efficiently determine evaluation points along a ray [S3, unofficial][S8]. It addresses the point-sampling bottleneck by using a coarse network to estimate geometry and density, which then guides the placement of fine samples in regions of high opacity or color change [S5, unofficial][S8]. It sets itself apart from uniform sampling by concentrating computational effort on visually significant areas, and from standard inverse-CDF sampling by explicitly decoupling density estimation (coarse) from high-fidelity prediction (fine) into two jointly trained networks [S2, S8].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray $r$ defined by origin and direction; bounds $[t_n, t_f]$ (near and far clipping planes); number of coarse samples $N_c$; number of fine samples $N_f$; coarse network $f_c$ (predicts density $\sigma$ and color $c$); fine network $f_f$ (predicts density $\sigma$ and color $c$) [G].
*   **Outputs:** Rendered color $C(r)$ and depth/transmittance for the ray [S8].

**Data Structures:**
*   **Sample Depths:** Arrays of floats $t$ of size $N_c$ and $N_f$ [G].
*   **Weights:** Array of floats $w$ of size $N_c$ representing the contribution of each coarse sample [S8].
*   **CDF:** Cumulative distribution function derived from normalized weights [S5, unofficial][S8].

**Parameters:**
*   $N_c$: Number of coarse samples. Typical value: 64 [S2, S7, S8].
*   $N_f$: Number of fine samples. Typical value: 64 [S2, S8] or 128 [S5, unofficial][S7].
*   Additional fine samples: 16 samples drawn from a normal distribution with standard deviation 0.01 around the expected ray termination depth from the coarse model [S1].

**Steps:**
1.  **Coarse Sampling:** Generate $N_c$ sample depths $t_i$ uniformly (or stratified uniformly) along the ray interval $[t_n, t_f]$ [S1, S2, S7, S8].
2.  **Coarse Evaluation:** Evaluate the coarse network $f_c$ at each $t_i$ to obtain density $\sigma_i$ and color $c_i$ [S8].
3.  **Weight Calculation:** Compute the weight $w_i$ for each coarse sample, representing its contribution to the final pixel color. This is based on the transmittance $T_i$ and the density $\sigma_i$ [S5, unofficial][S8]:
    $$ w_i = T_i (1 - \exp(-\sigma_i \delta_i)) $$
    where $\delta_i = t_{i+1} - t_i$ is the interval length, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the accumulated transmittance up to sample $i$ [S7, S8]. Note: $T_1 = 1$.
4.  **Normalization:** Normalize the weights to form a piecewise-constant probability density function (PDF) $\hat{w}_i$:
    $$ \hat{w}_i = \frac{w_i}{\sum_{j=1}^{N_c} w_j} $$
    [S8].
5.  **CDF Construction:** Construct the cumulative distribution function (CDF) from the normalized weights $\hat{w}_i$ [S5, unofficial][S8].
6.  **Fine Sampling (Importance Sampling):** Sample $N_f$ new depths $t_{fine}$ from the CDF using inverse transform sampling [S5, unofficial][S8]. These points are concentrated in regions where the coarse network predicted high density/opacity [S8].
7.  **Additional Surface Sampling:** Generate 16 additional fine samples from a normal distribution $\mathcal{N}(\mu, \sigma^2)$ where $\mu$ is the expected ray termination depth (derived from the coarse model's transmittance) and $\sigma = 0.01$ [S1]. This promotes denser sampling near surfaces [S1].
8.  **Fine Evaluation:** Evaluate the fine network $f_f$ at the combined set of coarse samples $t_i$ and fine samples $t_{fine}$ (and the additional surface samples) to obtain refined densities and colors [S8].
9.  **Rendering:** Compute the final rendered color $C(r)$ using all $N_c + N_f$ (plus additional) samples [S8].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def hierarchical_sample(ray_origin, ray_direction, t_near, t_far, N_c, N_f, coarse_net, fine_net):
    """
    Performs hierarchical sampling for a single ray.
    
    Args:
        ray_origin: (3,) array, ray origin.
        ray_direction: (3,) array, normalized ray direction.
        t_near: float, near clipping plane.
        t_far: float, far clipping plane.
        N_c: int, number of coarse samples.
        N_f: int, number of fine samples.
        coarse_net: function, takes (points, directions) -> (sigma, color).
        fine_net: function, takes (points, directions) -> (sigma, color).
        
    Returns:
        final_color: (3,) array, rendered color.
    """
    
    # Step 1: Coarse Sampling (Stratified Uniform)
    t_coarse = []
    for i in range(N_c):
        u = random.uniform(0, 1)
        t_i = t_near + (t_far - t_near) * (i + u) / N_c
        t_coarse.append(t_i)
    
    # Step 2: Coarse Evaluation
    points_coarse = [ray_origin + t * ray_direction for t in t_coarse]
    sigma_coarse, color_coarse = coarse_net(points_coarse, ray_direction)
    
    # Step 3: Weight Calculation
    weights = []
    transmittance = 1.0
    for i in range(N_c):
        delta = t_coarse[i+1] - t_coarse[i] if i < N_c - 1 else t_far - t_coarse[i]
        if delta <= 0:
            delta = 1e-6
        alpha = 1.0 - math.exp(-sigma_coarse[i] * delta)
        weight = transmittance * alpha
        weights.append(weight)
        transmittance *= (1.0 - alpha)
        
    # Step 4: Normalization
    sum_weights = sum(weights)
    if sum_weights == 0:
        normalized_weights = [1.0 / N_c] * N_c
    else:
        normalized_weights = [w / sum_weights for w in weights]
        
    # Step 5 & 6: Fine Sampling (Inverse CDF)
    cdf = []
    cum = 0.0
    for w in normalized_weights:
        cum += w
        cdf.append(cum)
        
    t_fine = []
    for _ in range(N_f):
        u = random.uniform(0, 1)
        idx = 0
        while idx < len(cdf) - 1 and cdf[idx] < u:
            idx += 1
        t_start = t_coarse[idx]
        t_end = t_coarse[idx+1] if idx < N_c - 1 else t_far
        cdf_start = cdf[idx]
        cdf_end = cdf[idx+1] if idx < len(cdf) - 1 else 1.0
        if cdf_end == cdf_start:
            t_sample = t_start
        else:
            t_sample = t_start + (t_end - t_start) * (u - cdf_start) / (cdf_end - cdf_start)
        t_fine.append(t_sample)
        
    # Step 7: Additional Surface Sampling
    expected_depth = sum(t * w for t, w in zip(t_coarse, weights)) / sum(weights) if sum(weights) > 0 else (t_near + t_far) / 2
    additional_samples = [random.gauss(expected_depth, 0.01) for _ in range(16)]
    
    # Combine all sample depths
    all_t = t_coarse + t_fine + additional_samples
    
    # Step 8: Fine Evaluation
    points_all = [ray_origin + t * ray_direction for t in all_t]
    sigma_all, color_all = fine_net(points_all, ray_direction)
    
    # Step 9: Rendering
    samples = sorted(zip(all_t, sigma_all, color_all))
    final_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    background_color = [1.0, 1.0, 1.0]
    
    for i in range(len(samples)):
        t_i, sigma_i, color_i = samples[i]
        delta = samples[i+1][0] - t_i if i < len(samples) - 1 else t_far - t_i
        if delta <= 0:
            delta = 1e-6
        alpha = 1.0 - math.exp(-sigma_i * delta)
        weight = transmittance * alpha
        final_color = [final_color[j] + weight * color_i[j] for j in range(3)]
        transmittance *= (1.0 - alpha)
        
    final_color = [final_color[j] + transmittance * background_color[j] for j in range(3)]
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Non-differentiable Sampling:** The sampling step is non-differentiable with respect to the coarse model's output if gradients are intended to flow back to update the coarse model's density predictions based on the fine sampling. The implementation must detach the inputs to prevent this [S5, unofficial].
*   **Coarse Network Loss:** The coarse network loss is minimized even though the final rendering comes from the fine network. This ensures the weight distribution of the coarse network is useful for distributing samples in the fine network [S8].
*   **Precision:** Numerical stability in calculating transmittance and alpha is crucial, especially for long rays or high-density regions [G].

## Subtopics

### [Hierarchical Density Adaptation](4868-hierarchical-density-adaptation.md)
Controls rendering density using a hierarchy of sampled data to maintain constant frame rates, trading image smoothness for speed. It generates the coarse density estimate on-the-fly via convolution rather than a separate pre-allocated grid.

### [Hu et al. Density-based Sampling](7323-hu-et-al-density-based-sampling.md)
Uses a hard density threshold to define "pivotal" points for fine sampling, differing from the continuous inverse-CDF distribution used in standard hierarchical sampling.

### [DDNeRF](8860-ddnerf.md)
Improves efficiency by learning a continuous density distribution (mixture of truncated Gaussians) within each ray interval, replacing the discrete piecewise-constant PDF of standard hierarchical sampling.

### [Hierarchical Volume Sampling](16798-hierarchical-volume-sampling.md)
An importance sampling strategy for direct volume ray casting that uses a single network for both coarse and fine stages, or a compact 3D volume representation in the fine stage, differing from the two-network approach of NeRF.

## Operating characteristics
*   **Time Complexity:** $O(N_c + N_f)$ network evaluations per ray. The coarse pass is $O(N_c)$ and the fine pass is $O(N_f)$ [G].
*   **Memory Complexity:** $O(N_c + N_f)$ to store sample depths, densities, and colors [G].
*   **Measured Performance:** In NeRF, using $N_c=64$ and $N_f=64$ (or 128) provides a significant quality improvement over uniform sampling with similar computational cost, or better quality for the same number of samples [S2, S7].
*   **Strengths:** Concentrates samples in visually significant regions (high opacity/color change), reducing noise and improving detail in complex scenes [S5, unofficial][S8].
*   **Limitations:** Requires training two networks (or one network with two heads) jointly. The coarse network must be accurate enough to guide the fine sampling effectively [S8].
*   **When to use:** When rendering neural radiance fields or similar implicit volume representations where density varies significantly along rays [G].
*   **When not to use:** For simple, uniform volumes where density is constant, uniform sampling may be sufficient and simpler to implement [G].

## Background
Hierarchical sampling was introduced in the original NeRF paper to address the bottleneck of point sampling in neural volume rendering [S3, unofficial][S8]. It uses two models (coarse and fine) to efficiently determine points to evaluate [S3, unofficial]. The coarse pass estimates geometry, and the fine pass uses these estimates for better point sampling [S4, unofficial]. It is a foundational technique in neural radiance fields, enabling high-quality novel view synthesis with manageable computational cost [S8].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
[S3] VaxNeRF: Revisiting the Classic for Voxel-Accelerated Neural Radiance Field, https://doi.org/10.48550/arxiv.2111.13112, fetched 2026-10-26 (unofficial)
[S4] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S5] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S6] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S7] 360FusionNeRF: Panoramic Neural Radiance Fields with Joint Guidance, https://doi.org/10.1109/iros55552.2023.10341346, fetched 2026-10-26
[S8] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S9] Neural Radiance Fields - Lei Mao's Log Book, https://leimao.github.io/blog/Neural-Radiance-Fields-NeRF/, fetched 2026-10-27 (unofficial)
[S10] Volume Rendering Integral: Definition & AI/ML Use, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/volume-rendering-integral, fetched 2026-10-28 (unofficial)
