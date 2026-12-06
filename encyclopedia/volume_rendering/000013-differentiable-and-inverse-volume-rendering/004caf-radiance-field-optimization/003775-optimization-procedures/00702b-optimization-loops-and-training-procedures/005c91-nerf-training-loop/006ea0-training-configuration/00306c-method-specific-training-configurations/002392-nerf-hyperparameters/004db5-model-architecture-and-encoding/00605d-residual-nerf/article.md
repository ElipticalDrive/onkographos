# Residual-NeRF

Also called: Residual-NeRF-S (ablation variant)

## Overview
Residual-NeRF is a method for improving depth perception and training speed for transparent objects in mostly static scenes by leveraging a static scene prior [S1]. It solves the problem of inaccurate depth estimation for transparent objects, where standard volume rendering fails due to multiple surfaces radiating light along a ray, leading to holes or hallucinated surfaces in depth maps [S1]. It sets itself apart from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) by explicitly decoupling the scene into a pre-trained background NeRF and a residual NeRF, blended via a learned Mixnet, rather than relying on single-network optimizations or simple additive blending [S1]. Unlike methods requiring pre-defined spatial areas for fusion, the Mixnet learns to blend the two NeRFs at every point in space [S1].

## How it works
Residual-NeRF consists of three neural networks: a Background NeRF ($\Phi_{bg}$), a Residual NeRF ($\Phi_{res}$), and a Mixnet ($\Phi_{mix}$) [S1]. The method operates in two training phases followed by a rendering phase [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Background training images $I_{bg}$ (scene without transparent objects) [S1].
    *   Residual training images $I_{res}$ (scene with transparent objects) [S1].
    *   Ray parameters: origin $o_{world}$, direction $d_{world}$, sampled positions $x_k = o_{world} + \lambda_k d_{world}$, and view directions $d$ [S1].
*   **Outputs:**
    *   Rendered color $\hat{C}(r)$ for a ray $r$ [S1].
    *   Inferred depth $\hat{D}(r)$ using a thresholding strategy [S1].

### Data Structures and Layout
The architecture comprises three Multi-Layer Perceptrons (MLPs) [S1]:

1.  **Background NeRF ($\Phi_{bg}$):**
    *   **Input:** Encoded position $h(x, y, z)$ and view direction $h(\theta, \phi)$ [S1].
    *   **Output:** Pre-activation color $c'_{bg}$ and density $\sigma_{bg}$ [S1].
    *   **Structure:** Standard NeRF MLP layout as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1].
2.  **Residual NeRF ($\Phi_{res}$):**
    *   **Input:** Encoded position $h(x, y, z)$ and view direction $h(\theta, \phi)$ [S1].
    *   **Output:** Pre-activation color $c'_{res}$ and density $\sigma_{res}$ [S1].
    *   **Structure:** Identical to $\Phi_{bg}$ [S1].
3.  **Mixnet ($\Phi_{mix}$):**
    *   **Input:** Encoded position $h(x, y, z)$ using a location-dependent multi-resolution hash encoding [S1].
    *   **Output:** Scalar mixing weight $\beta \in [0, 1]$ [S1].
    *   **Structure:** MLP with a sigmoid activation output [S1].

*Note: The positional encoding $h(\cdot)$ follows the hierarchical definition in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1]. The implementation uses Torch-NGP, which employs multi-resolution hash grids for encoding [S1].*

### Numbered Steps

1.  **Train Background NeRF:** Train $\Phi_{bg}$ on images $I_{bg}$ to learn the static background scene [S1]. The network outputs $\sigma_{bg}$ and $c'_{bg}$ for any query $(x, d)$ [S1].
2.  **Train Residual NeRF and Mixnet:** Train $\Phi_{res}$ and $\Phi_{mix}$ on images $I_{res}$ [S1]. $\Phi_{bg}$ is frozen during this phase [S1].
    *   $\Phi_{res}$ learns the residual density $\sigma_{res}$ and pre-activation color $c'_{res}$ caused by the transparent object [S1].
    *   $\Phi_{mix}$ learns the mixing weight $\beta$ based on spatial location [S1].
3.  **Compute Mixing Weight:** For a sample point $x$ along a ray, compute $\beta$ using the Mixnet:
    $$ \beta = S(\Phi_{mix}(h(x, y, z))) $$
    where $S(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid function [S1].
4.  **Render Color:** Compute the final color $\hat{C}(r)$ by integrating along the ray using the combined density and color:
    $$ \hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-((1 - \beta)\sigma_{bg} + \beta\sigma_{res})_i \delta_i)) (c_{bg} + c_{res})_i $$
    where:
    *   $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the accumulated transmittance [S1].
    *   $\delta_i$ is the segment length between samples [S1].
    *   The combined color $(c_{bg} + c_{res})_i$ is computed as:
        $$ (c_{bg} + c_{res})_i = S((1.0 - \beta_i)c'_{bg,i} + \beta_i c'_{res,i}) $$
        where $c'_{bg}$ and $c'_{res}$ are the pre-activation colors from $\Phi_{bg}$ and $\Phi_{res}$ respectively [S1].
5.  **Compute Depth:** Standard depth estimation is inaccurate for transparent objects due to multiple surfaces radiating light along the ray [S1]. Instead, find the closest point to the camera where the total density $\sigma_i \ge m$:
    $$ \hat{D}(r) = t_n \quad \text{where } n = \min \{ i \mid \sigma_i \ge m \} $$
    Here, $m$ is a tunable parameter for finding the closest point where $\sigma_i \ge m$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def render_ray(t_values, directions, bg_mlp, res_mlp, mix_mlp, m_threshold):
    """
    Renders a single ray using Residual-NeRF.
    
    Args:
        t_values: List of float sample positions along the ray (sorted).
        directions: List of float view directions (normalized).
        bg_mlp: Background NeRF function returning (c_prime_bg, sigma_bg).
        res_mlp: Residual NeRF function returning (c_prime_res, sigma_res).
        mix_mlp: Mixnet function returning raw beta before sigmoid.
        m_threshold: Density threshold for depth estimation.
        
    Returns:
        color: Rendered RGB color.
        depth: Inferred depth.
    """
    N = len(t_values)
    colors = [0.0, 0.0, 0.0]
    depth = t_values[-1]  # Default to far plane
    
    # Compute segment lengths: delta_i = t_{i+1} - t_i
    deltas = [0.0] * N
    for i in range(N - 1):
        deltas[i] = t_values[i+1] - t_values[i]
    deltas[N-1] = t_values[N-1] - t_values[N-2]  # Handle last segment
    
    accumulated_transmittance = 1.0
    
    for i in range(N):
        # 1. Query networks
        c_prime_bg, sigma_bg = bg_mlp(t_values[i], directions[i])
        c_prime_res, sigma_res = res_mlp(t_values[i], directions[i])
        beta_raw = mix_mlp(t_values[i])
        beta = sigmoid(beta_raw)
        
        # 2. Combine density and color
        sigma_combined = (1.0 - beta) * sigma_bg + beta * sigma_res
        
        c_prime_combined = [(1.0 - beta) * c_prime_bg[j] + beta * c_prime_res[j] for j in range(3)]
        color_combined = [sigmoid(c) for c in c_prime_combined]
        
        # 3. Volumetric rendering step
        alpha = 1.0 - math.exp(-sigma_combined * deltas[i])
        weight = accumulated_transmittance * alpha
        colors = [colors[j] + weight * color_combined[j] for j in range(3)]
        accumulated_transmittance *= (1.0 - alpha)
        
        # 4. Depth estimation (first hit above threshold)
        if sigma_combined >= m_threshold:
            depth = t_values[i]
            break
            
    return colors, depth
```

### Parameters
*   **$m$**: Depth estimation threshold. A tunable parameter for finding the closest point where $\sigma_i \ge m$ [S1]. Typical value: 3.0 for Blender synthetic scenes; tuned per real environment [S1].
*   **$\beta$**: Mixing weight, output of Mixnet sigmoid, constrained to $[0, 1]$ [S1].
*   **$N_{samples}$**: Number of samples per ray. Standard configuration uses 128 [S1].
*   **Sampling Range**: Inherited from parent [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1].

### Edge Cases and Pitfalls
*   **Transparent Objects:** Standard depth estimation is inaccurate for transparent objects due to multiple surfaces radiating light along the ray [S1].
*   **Mixnet Necessity:** Without the Mixnet (using simple addition, referred to as Residual-NeRF-S), the residual NeRF must deduce the background NeRF's predictions in previously empty regions, leading to unpredictable behavior, significant noise in view reconstruction, and holes in depth maps [S1].
*   **Depth Map Holes:** Perceived holes in depth maps can lead to robot collisions, while hallucinating non-existent surfaces may lead to no available grasp location [S1].
*   **Threshold Tuning:** The parameter $m$ must be tuned carefully [S1]. Tuning starts from 0.0 and increases until holes disappear; further increases lead to more noise without additional gains [S1].

## Operating characteristics
*   **Time Complexity:** Training involves two phases [S1]. Phase 1 trains $\Phi_{bg}$ on $I_{bg}$ [S1]. Phase 2 trains $\Phi_{res}$ and $\Phi_{mix}$ on $I_{res}$ [S1]. The use of multi-resolution hash grids (via Torch-NGP) accelerates training compared to vanilla NeRF [S1].
*   **Memory Complexity:** Requires storing parameters for three MLPs ($\Phi_{bg}, \Phi_{res}, \Phi_{mix}$) and hash grids [S1].
*   **Performance:** On synthetic data, Residual-NeRF achieves 46.1% lower RMSE and 29.5% lower MAE compared to baselines (NeRF, Dex-NeRF) [S1].
    *   **Bowl Scene RMSE:** NeRF 0.1900, Dex-NeRF 0.1065, Residual-NeRF 0.0699 [S1].
    *   **Bowl Scene MAE:** NeRF 0.1453, Dex-NeRF 0.0195, Residual-NeRF 0.0140 [S1].
*   **Strengths:** Improves depth perception for transparent objects; speeds up training by leveraging a static prior; robust grasp planning [S1].
*   **Limitations:** Requires images of the scene without the transparent object for background training; sensitive to the threshold parameter $m$ [S1].
*   **When to Use:** Depth perception and grasp planning for transparent objects in mostly static scenes (e.g., robotics workspaces) [S1].
*   **When Not to Use:** Dynamic scenes where the background changes; scenes where background images are unavailable [S1].

## Background
Residual-NeRF was proposed to address the challenges of depth perception for transparent objects in robotics, specifically for grasp planning using planners like Dex-Net [S1]. It builds on the observation that robot work areas are often static and opaque, allowing a background NeRF to serve as a strong prior [S1]. The method was implemented using Torch-NGP (PyTorch version of InstantNGP) with multi-resolution hash grids, running on RTX 4090 and AMD Ryzen Threadripper PRO 5965WX [S1]. It was evaluated on synthetic Blender scenes and real-world scenes with transparent objects like coffee containers and wine glasses [S1].

## Sources
[S1] Residual-NeRF: Learning Residual NeRFs for Transparent Object Manipulation, https://doi.org/10.1109/icra57147.2024.10611224, fetched 2026-10-26
