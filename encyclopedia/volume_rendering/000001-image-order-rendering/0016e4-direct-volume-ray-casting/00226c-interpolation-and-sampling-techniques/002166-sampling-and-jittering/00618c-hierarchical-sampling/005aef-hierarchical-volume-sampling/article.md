# Hierarchical Volume Sampling
Also called: Coarse and fine sampling, Two-Stage Sampling

## Overview
Hierarchical volume sampling is an importance sampling strategy for direct volume ray casting that concentrates samples in regions of high density to improve rendering quality per sample [S1, unofficial][S2]. It differs from standard NeRF by using a single network for both coarse and fine stages [S1, unofficial], or by constructing a compact 3D view frustum volume in the fine stage [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera ray parameters (origin, direction), near and far clipping planes, coarse density predictions [S1, unofficial][S2].
*   **Outputs:** Final pixel color (RGB) and alpha [S1, unofficial][S2].

**Data Structures:**
*   **Coarse Samples:** $N$ points uniformly distributed along the ray segment $[t_n, t_f]$ [S1, unofficial][S2].
*   **Fine Samples:** $M$ points distributed according to the probability density function (PDF) derived from coarse predictions [S1, unofficial][S2].
*   **Fine Volume (MuRF specific):** A 3D tensor $z \in \mathbb{R}^{W/8 \times H/8 \times D \times 16}$ constructed at full resolution with a reduced channel dimension [S2].

**Steps:**
1.  **Coarse Sampling:** Uniformly sample $N$ points along the ray between the near and far planes [S1, unofficial][S2].
2.  **Coarse Prediction:** Query the coarse model (or single network) at these $N$ points to obtain density and color [S1, unofficial].
3.  **PDF Construction:** Compute the PDF on each ray by normalizing the color composition weights in the volume rendering equation derived from the coarse density prediction [S2].
4.  **Importance Sampling:** Sample $M$ new points along the ray according to this distribution [S1, unofficial][S2].
5.  **Fine Prediction:** 
    *   *Single Network (StyleNeRF):* Query the same network at the $M$ fine points to get density and color [S1, unofficial].
    *   *Compact Volume (MuRF):* Construct a target view frustum volume at full resolution, reduce the channel dimension from 128 to 16, and use a lightweight 3D U-Net to predict color and density from this compact volume [S2].
6.  **Final Rendering:** Composite the fine samples using the volume rendering equation to produce the final color [S1, unofficial][S2].

**Formulas:**
*   Opacity: $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [G]
*   Transmittance: $T_0 = 1$, $T_i = T_{i-1}(1 - \alpha_{i-1})$ for $i > 0$ [G]
*   Unnormalized weight: $w_i = T_i \alpha_i$ [G]
*   PDF: $p_i = w_i / \sum_{k=0}^{N-1} w_k$ [G]
where $\sigma_i$ is density, $\delta_i$ is the distance between adjacent samples, and the empty product for $i=0$ equals 1 [G].

**Parameters:**
*   $N$ (coarse samples): 64 [S2].
*   $M$ (fine samples): 16 [S2].
*   Coarse channel dimension: 128 [S2].
*   Fine channel dimension: 16 [S2].

**Edge Cases and Pitfalls:**
*   If all coarse densities are zero, the PDF is set to uniform to avoid division by zero [G].
*   Precision issues in $\exp(-\sigma \delta)$ calculation when $\sigma \delta$ is very large or very small [G].
*   Degenerate rays (zero direction components) require careful handling of $\delta_i$ to avoid division by zero or incorrect spacing [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def hierarchical_volume_sampling(ray_origin, ray_direction, near, far, coarse_model, fine_model, N=64, M=16):
    # Step 1: Coarse Uniform Sampling
    t_coarse = [near + i * (far - near) / (N - 1) for i in range(N)]
    points_coarse = [(ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2]) for t in t_coarse]

    # Step 2: Coarse Prediction
    sigma_coarse, c_coarse = coarse_model(points_coarse)

    # Step 3: PDF Construction
    delta = (far - near) / (N - 1)
    alpha = [1.0 - math.exp(-s * delta) for s in sigma_coarse]
    
    T = [1.0]
    for i in range(1, N):
        T.append(T[-1] * (1.0 - alpha[i-1]))
        
    w = [T[i] * alpha[i] for i in range(N)]
    total_w = sum(w)
    
    if total_w == 0:
        pdf = [1.0 / N] * N
    else:
        pdf = [w_i / total_w for w_i in w]

    # Step 4: Importance Sampling (Stratified over CDF)
    cum_pdf = []
    s = 0.0
    for p in pdf:
        s += p
        cum_pdf.append(s)
        
    t_fine = []
    for i in range(M):
        u = (i + random.random()) / M
        idx = 0
        while idx < N - 1 and cum_pdf[idx] < u:
            idx += 1
        if idx == 0:
            t_fine.append(t_coarse[0])
        else:
            frac = (u - cum_pdf[idx-1]) / (cum_pdf[idx] - cum_pdf[idx-1] + 1e-8)
            t_fine.append(t_coarse[idx-1] + frac * (t_coarse[idx] - t_coarse[idx-1]))
            
    points_fine = [(ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2]) for t in t_fine]

    # Step 5: Fine Prediction
    # Note: fine_model may be identical to coarse_model per [S1, unofficial]
    sigma_fine, c_fine = fine_model(points_fine)

    # Step 6: Final Rendering
    alpha_fine = [1.0 - math.exp(-s * delta) for s in sigma_fine]
    T_fine = [1.0]
    for i in range(1, M):
        T_fine.append(T_fine[-1] * (1.0 - alpha_fine[i-1]))
        
    R = sum(T_fine[i] * alpha_fine[i] * c_fine[i][0] for i in range(M))
    G = sum(T_fine[i] * alpha_fine[i] * c_fine[i][1] for i in range(M))
    B = sum(T_fine[i] * alpha_fine[i] * c_fine[i][2] for i in range(M))
    A = 1.0 - T_fine[-1]
    return R, G, B, A
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Reduced in the fine stage if a compact volume is used, lowering the channel dimension from 128 to 16 [S2].
*   **Strengths:** Removes empty space and occluded regions, allowing fewer samples for similar quality [S2].
*   **Limitations:** Requires two passes (coarse then fine) [S1, unofficial][S2].
*   **When to use:** Not given in the sources.
*   **When not to use:** When the coarse prediction is inaccurate, as importance sampling will misallocate fine samples [G].

## Background
The method is adopted from NeRF-style hierarchical sampling [S1, unofficial][S2]. StyleNeRF implements it using a single network for both coarse and fine stages [S1, unofficial]. MuRF implements it using a compact 3D U-Net operating on a reduced-channel view frustum volume [S2].

## Sources
[S1] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S2] MuRF: Multi-Baseline Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.01894, fetched 2026-10-27
