# Residual-NeRF

Also called: Residual-NeRF-S (ablation variant)

## Overview
Residual-NeRF improves depth perception and training speed for transparent objects in mostly static scenes by leveraging a static scene prior [S1]. It solves the problem of inaccurate depth estimation for transparent objects, where standard volume rendering fails due to multiple surfaces radiating light along a ray, leading to perceived holes or hallucinated surfaces that hinder robotic grasp planning [S1]. Unlike methods that require pre-defined areas for scene fusion (e.g., Block-NeRF, NeRFusion), Residual-NeRF uses a learned Mixnet to adaptively blend a pre-trained background NeRF and a residual NeRF at every point in space without spatial partitioning [S1].

## How it works
Residual-NeRF operates in two distinct training phases [S1]. First, a background NeRF is trained on images of the scene without the transparent object [S1]. Second, a residual NeRF and a Mixnet are trained on images of the full scene (with the transparent object), while the background NeRF remains frozen [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Background training images $I_{bg}$ (scene without transparent object) [S1].
    *   Residual training images $I_{res}$ (scene with transparent object) [S1].
    *   Ray parameters: origin $o$, direction $d$, and sample positions $x_i$ along the ray [S1].
    *   Sample distances $t_i$ along rays, used to compute segment lengths $\delta_i$ [S1].
*   **Outputs:**
    *   Rendered color $\hat{C}(r)$ for a ray $r$ [S1].
    *   Depth map $D(r)$ for grasp planning [S1].

### Data Structures and Network Layout
The method utilizes three Multi-Layer Perceptrons (MLPs) [S1]:
1.  **Background NeRF ($\Phi_{bg}$):**
    *   **Input:** Encoded position $h(x, y, z)$ and view direction $h(\theta, \phi)$ [S1].
    *   **Output:** Pre-activation color $c'_{bg}$ and density $\sigma_{bg}$ [S1].
    *   **State:** Frozen after initial training [S1].
2.  **Residual NeRF ($\Phi_{res}$):**
    *   **Input:** Encoded position $h(x, y, z)$ and view direction $h(\theta, \phi)$ [S1].
    *   **Output:** Pre-activation color $c'_{res}$ and density $\sigma_{res}$ [S1].
3.  **Mixnet ($\Phi_{mix}$):**
    *   **Input:** Encoded position $h(x, y, z)$ using a location-dependent multi-resolution hash encoding [S1].
    *   **Output:** Scalar mixing weight $\beta$ [S1].

### Numbered Steps

1.  **Train Background NeRF:**
    Train $\Phi_{bg}$ using images $I_{bg}$ to infer $\sigma_{bg}$ and $c'_{bg}$ for the static background scene [S1]. Freeze $\Phi_{bg}$ weights [S1].

2.  **Train Residual NeRF and Mixnet:**
    Train $\Phi_{res}$ and $\Phi_{mix}$ using images $I_{res}$ [S1]. The objective is to learn the residual changes caused by the transparent object [S1]. $\Phi_{res}$ outputs $\sigma_{res}$ and $c'_{res}$ [S1]. $\Phi_{mix}$ outputs $\beta$ [S1].

3.  **Compute Mixing Weight:**
    For each sample point $x_i$ along a ray, compute the mixing weight $\beta_i$ using the Mixnet [S1].

4.  **Render Color:**
    Compute the final color $\hat{C}(r)$ by integrating along the ray [S1]. The density is a weighted sum of background and residual densities, and the color is a sigmoid-weighted sum of the pre-activation colors [S1].

5.  **Estimate Depth:**
    Standard depth estimation is inaccurate for transparent objects because multiple surfaces radiate light along the ray [S1]. Instead, find the point closest to the camera where the density $\sigma_i \ge m$ [S1].

### Formulas
*   **Mixing Weight:** $\beta_i = S(\Phi_{mix}(h(x_i, y_i, z_i)))$, where $S(x) = \frac{1}{1 + e^{-x}}$ constrains $\beta \in [0, 1]$ [S1].
*   **Rendered Color:** $\hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-((1 - \beta_i)\sigma_{bg,i} + \beta_i\sigma_{res,i}) \delta_i)) S((1 - \beta_i)c'_{bg,i} + \beta_i c'_{res,i})$ [S1].
*   **Transmittance:** $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_{combined,j} \delta_j\right)$, where $\sigma_{combined,j} = (1 - \beta_j)\sigma_{bg,j} + \beta_j\sigma_{res,j}$ [S1].
*   **Depth Estimation:** $\hat{D}(r) = t_n$ such that $\sigma_{combined,n} \ge m$ and $\sigma_{combined,n-1} < m$ [S1].

### Parameters
*   **$m$ (Depth Threshold):** A tunable parameter for depth map hole filling. Typical value: $3.0$ for Blender synthetic scenes; tuned per real environment [S1].
*   **$\beta$ (Mixing Weight):** Inferred by Mixnet, constrained to $[0, 1]$ via sigmoid [S1].
*   **Network Inputs:** Positional encoding $h(\cdot)$ and view direction encoding $h(\cdot)$ [S1]. The source specifies a location-dependent multi-resolution hash encoding for the Mixnet input [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def positional_encoding(x, L):
    """Hierarchical positional encoding from parent article [G]."""
    encoded = []
    for l in range(L):
        freq = 2.0 ** l
        encoded.extend([math.sin(freq * math.pi * x), math.cos(freq * math.pi * x)])
    return encoded

def hash_encoding(x):
    """Multi-resolution hash grid lookup [G]."""
    # Simplified deterministic mapping for standard Python [G]
    return [math.sin(x * 10.0), math.cos(x * 10.0)]

class ResidualNeRF:
    def __init__(self, bg_mlp, res_mlp, mix_mlp):
        self.bg_mlp = bg_mlp
        self.res_mlp = res_mlp
        self.mix_mlp = mix_mlp
        # Freeze background network [S1]
        self.bg_mlp.requires_grad = False

    def forward(self, positions, directions, t_values, m_threshold=3.0):
        """
        Renders a batch of rays.
        Args:
            positions: List of lists of 3D coordinates (..., N, 3) [S1].
            directions: List of lists of 3D coordinates (..., 3) [S1].
            t_values: List of lists of sample distances along rays (..., N) [S1].
            m_threshold: Float, density threshold for depth estimation [S1].
        Returns:
            colors: List of rendered colors [S1].
            depths: List of estimated depths [S1].
        """
        colors = []
        depths = []
        for ray_pos, ray_dir, ray_t in zip(positions, directions, t_values):
            N = len(ray_pos)
            # 1. Encode inputs
            pos_enc = [positional_encoding(p, 10) for p in ray_pos]
            dir_enc = [positional_encoding(d, 4) for d in ray_dir]
            mix_enc = [hash_encoding(p) for p in ray_pos]

            # 2. Query Background NeRF (Frozen)
            bg_out = [self.bg_mlp(p + d) for p, d in zip(pos_enc, dir_enc)]
            c_prime_bg = [o[:3] for o in bg_out]
            sigma_bg = [o[3] for o in bg_out]

            # 3. Query Residual NeRF
            res_out = [self.res_mlp(p + d) for p, d in zip(pos_enc, dir_enc)]
            c_prime_res = [o[:3] for o in res_out]
            sigma_res = [o[3] for o in res_out]

            # 4. Query Mixnet
            beta = [sigmoid(self.mix_mlp(m)) for m in mix_enc]

            # 5. Compute Combined Density and Color
            sigma_combined = [(1 - beta[i]) * sigma_bg[i] + beta[i] * sigma_res[i] for i in range(N)]
            c_prime_combined = [(1 - beta[i]) * c_prime_bg[i] + beta[i] * c_prime_res[i] for i in range(N)]
            c_combined = [sigmoid(c) for c in c_prime_combined]

            # 6. Volumetric Rendering
            deltas = [ray_t[i] - ray_t[i-1] if i > 0 else 0.0 for i in range(N)]
            alpha = [1.0 - math.exp(-sigma_combined[i] * deltas[i]) for i in range(N)]
            # Transmittance T_i = product_{j=0}^{i-1} (1 - alpha_j)
            T = [1.0]
            for i in range(1, N):
                T.append(T[-1] * (1.0 - alpha[i-1]))
            weights = [T[i] * alpha[i] for i in range(N)]
            color = sum(weights[i] * c_combined[i] for i in range(N))
            colors.append(color)

            # 7. Depth Estimation
            depth = float('nan')
            for i in range(N):
                if sigma_combined[i] >= m_threshold:
                    depth = ray_t[i]
                    break
            depths.append(depth)
        return colors, depths
```

### Edge Cases and Pitfalls
*   **Transparent Objects:** Standard depth estimation is inaccurate because multiple surfaces radiate light along the ray [S1]. Using the density threshold $m$ is required [S1].
*   **Mixnet Necessity:** Using simple addition (Residual-NeRF-S) instead of the Mixnet leads to unpredictable behavior and significant noise in view reconstruction and depth maps, as the residual NeRF must deduce the background NeRF's predictions in previously empty regions [S1].
*   **Depth Holes vs. Noise:** Tuning $m$ balances depth map completeness and noise: increasing $m$ from 0.0 eliminates holes until a point where further increases introduce noise without additional gains [S1].
*   **Static Scene Assumption:** The method assumes the background is static and opaque [S1].

## Operating characteristics
*   **Time Complexity:** Training involves two phases [S1]. Phase 1 is standard NeRF training [S1]. Phase 2 trains two additional MLPs [S1]. The source notes that Residual-NeRF speeds up training compared to baselines like Dex-NeRF [S1].
*   **Memory Complexity:** Requires storing weights for three MLPs ($\Phi_{bg}, \Phi_{res}, \Phi_{mix}$) and their associated encodings [S1]. The implementation uses Torch-NGP with multi-resolution hash grids, which are memory-efficient [S1].
*   **Performance:** On synthetic data, Residual-NeRF achieves 46.1% lower RMSE and 29.5% lower MAE compared to baselines (NeRF, Dex-NeRF) [S1].
    *   Example RMSE on 'Bowl' scene: NeRF 0.1900, Dex-NeRF 0.1065, Residual-NeRF 0.0699 [S1].
    *   Example MAE on 'Bowl' scene: NeRF 0.1453, Dex-NeRF 0.0195, Residual-NeRF 0.0140 [S1].
*   **Strengths:** Improves depth perception for transparent objects; reduces holes and noise in depth maps; speeds up training; does not require pre-defined spatial areas for mixing [S1].
*   **Limitations:** Requires images of the background scene without the transparent object; assumes static background; performance depends on tuning $m$ for real-world scenes [S1].
*   **When to use:** Robotic grasp planning for transparent objects in static environments [S1].

## Background
Residual-NeRF was proposed by Ichnowski et al. in 2024 [S1]. It addresses the challenges of dexterous manipulation of transparent objects, where common depth sensors fail [S1]. The method builds on the observation that robot work areas (kitchens, labs) are often static and opaque, allowing a background NeRF to serve as a strong prior [S1]. It is implemented using Torch-NGP (PyTorch version of InstantNGP) and evaluated on synthetic Blender scenes and real-world scenes using a Nikon D3200 DSLR camera [S1].

## Sources
[S1] Residual-NeRF: Learning Residual NeRFs for Transparent Object Manipulation, https://doi.org/10.1109/icra57147.2024.10611224, fetched 2026-10-26
