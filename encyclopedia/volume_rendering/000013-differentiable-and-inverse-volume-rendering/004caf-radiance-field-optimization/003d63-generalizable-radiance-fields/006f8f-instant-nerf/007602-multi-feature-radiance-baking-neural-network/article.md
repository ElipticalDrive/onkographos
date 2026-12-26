# Multi-feature Radiance Baking Neural Network

Also called: MRPNN, Multi-feature Radiance Baking

## Overview
Multi-feature Radiance Baking Neural Network (MRBNN) is a neural volumetric rendering method that achieves real-time performance by leveraging analytic decomposition of scattering with an efficient learned representation [S1]. It reformulates the in-scattering integral in the Volumetric Radiance Transfer Equation (VRTE) into a diagonal scaling operator in the spherical harmonics spectrum, eliminating explicit spherical integration [S1]. Unlike its parent [Instant-NeRF](21892-instant-nerf.md) and sibling MRPNN, MRBNN operates without the low-density volume assumption, supports spatially varying albedo and heterogeneous phase functions, and achieves a 4–5× speedup over state-of-the-art methods while maintaining high visual fidelity [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, viewing direction $\omega$, volume bounding box, scattering coefficients (albedo $\alpha$, phase function parameter $g$), and light direction $\omega_s$ [S1].
*   **Outputs:** Radiance $S(p, \omega)$ at point $p$ [S1].

**Data Structures:**
1.  **Feature Grids:** Multi-resolution voxel grids storing features [S1].
    *   **Base Grid ($\mathcal{B}$):** Stores base features, sampled via towards-light sampling [S1].
    *   **Transmittance Map ($\mathcal{T}$):** Stores optical depth normalized by maximum density, mipmapped [S1].
    *   **Light Grid ($\mathcal{L}$):** Stores spherical harmonic coefficients $\mathcal{L}_{i,l}^m(p)$ [S1].
    *   **View, Geometry, and Albedo Features:** Extracted per level as $\mathcal{V}_i(\omega)$, $\mathcal{G}_i(g(p), \cos \theta)$, and $\mathcal{A}_i(\alpha(p, \omega), \cos \theta)$ [S1]. For production volumes, scattering and extinction coefficients are stored as scalar voxels (direction-independent) [S1].
2.  **Latent Features ($O_i$):** Intermediate representations fused across levels, where $O_0$ is a zero vector [S1].
3.  **MLPs:** Lightweight networks for feature fusion and decoding, each consisting of two 64-neuron fully-connected layers [S1].

**Parameters:**
*   $M_1$: Number of grid levels and total steps towards light to sample $\mathcal{B}$. Typical value: 4 [S1].
*   $M_2$: Number of steps to sample $\mathcal{T}$. Typical value: 4 [S1].
*   $K$: Order of spherical harmonics expansion [S1].
*   Coordinate Mapping: $\cos \theta \in [-1, 1]$ is mapped to $[0, 1]$ by $(x+1)/2$ [S1].
*   Grid Resolution Mapping: Finer grid resolution is allocated for media with higher albedo using the non-linear mapping $(e^x - 1)/(e - 1)$ [S1].
*   Activation: ReLU6 is used as the final layer activation in MLPs for numeric stability [S1].

**Algorithm Steps:**

1.  **Reformulate Scattering:** The in-scattering integral in the VRTE is reformulated as a diagonal scaling operator in the spherical harmonics spectrum, allowing the scattering operator to be approximated by a low-rank, factorized representation in latent space [S1].
2.  **Sample Base and Transmittance Features:** Perform towards-light sampling (cone tracing) to sample the Base feature $\mathcal{B}$ and Transmittance feature $\mathcal{T}$ [S1]. Sample $\mathcal{B}$ at $M_1$ points $p_i$ along the towards-light direction [S1]. Sample $\mathcal{T}$ at $M_2$ points $p_j$ along the towards-light direction, with exponentially increasing step size [S1].
3.  **Extract Multi-Feature Components:** For each level $i \in \{1, \dots, M_1\}$, extract features at the current shading point $p$ and view direction $\omega$: Base feature $\mathcal{B}_i(p_i)$ [S1], Light feature approximated by $\sum_{l=0}^K g(p)^l \sum_{m=-l}^l \mathcal{L}_{i,l}^m(p)Y_l^m(\omega_s)$ [S1], View feature $\mathcal{V}_i(\omega)$ [S1], Geometry feature $\mathcal{G}_i(g(p), \cos \theta)$ [S1], Albedo feature $\mathcal{A}_i(\alpha(p, \omega), \cos \theta)$ [S1], and Transmittance vector $[\mathcal{T}_i(p_j, \omega_s)]_{j=1}^{M_2}$ [S1].
4.  **Construct Feature Vector:** Concatenate the components to form the feature vector $\mathcal{F}_i(p, \omega)$:
    $$ \mathcal{F}_i(p, \omega) = \left( \mathcal{B}_i(p_i), \sum_{l=0}^K g(p)^l \sum_{m=-l}^l \mathcal{L}_{i,l}^m(p)Y_l^m(\omega_s), \mathcal{V}_i(\omega), \mathcal{G}_i(g(p), \cos \theta), \mathcal{A}_i(\alpha(p, \omega), \cos \theta), [\mathcal{T}_i(p_j, \omega_s)]_{j=1}^{M_2} \right) $$
    [S1]
5.  **Fuse Features Hierarchically:** Use hierarchical residual blocks to fuse features across levels [S1]. For level $i$, compute the fused feature $\overline{O_i}$ and update the latent feature $O_i$:
    $$ \overline{O_i}(p, \omega) = O_{i-1}(p, \omega) + \mathcal{F}_i(p, \omega) $$
    $$ O_i(p, \omega) = \mathcal{S}_i(\overline{O_i}(p, \omega)) + \overline{O_i}(p, \omega) $$
    where $\mathcal{S}_i$ is an MLP with input and output dimension $D$ [S1]. $O_0$ is initialized to a zero vector [S1].
6.  **Decode Radiance:** After aggregating all $M_1$ levels, use the final MLP $\mathcal{S}_{M_1+1}$ to decode the final latent representation $O_{M_1}$ into radiance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu6(x):
    """Applies ReLU6 activation for numeric stability [S1]."""
    return min(max(x, 0.0), 6.0)

def dot(a, b):
    """Standard dot product [G]."""
    return sum(x * y for x, y in zip(a, b))

def query_grid(grid, coords, *args):
    """Standard trilinear/grid lookup [G]."""
    # Implementation depends on specific grid library; returns feature vector.
    return grid.sample(coords, *args)

def evaluate_sh_basis(l, m, theta, phi):
    """Standard spherical harmonic basis evaluation [G]."""
    if l == 0 and m == 0:
        return 0.28209479177387814
    if l == 1 and m == 0:
        return 0.4886025119029199 * math.cos(theta)
    if l == 1 and m == 1:
        return 0.4886025119029199 * math.sin(theta) * math.cos(phi)
    if l == 1 and m == -1:
        return 0.4886025119029199 * math.sin(theta) * math.sin(phi)
    # Higher orders follow standard associated Legendre polynomial definitions [G]
    return 0.0

def sh_sum(l_max, g_val, L_coeffs, omega_s_theta, omega_s_phi):
    """Computes sum_{l=0}^K g^l sum_{m=-l}^l L_{l,m} Y_l^m(omega_s) [S1]."""
    total = 0.0
    for l in range(l_max + 1):
        term = g_val ** l
        for m in range(-l, l + 1):
            Y_lm = evaluate_sh_basis(l, m, omega_s_theta, omega_s_phi)
            term += L_coeffs[l][m] * Y_lm
        total += term
    return total

def linear_layer(input_vec, weights, bias):
    """Fully connected layer: output = W * input + b [G]."""
    out_dim = len(bias)
    in_dim = len(input_vec)
    result = [0.0] * out_dim
    for i in range(out_dim):
        s = bias[i]
        w_row = weights[i]
        for j in range(in_dim):
            s += w_row[j] * input_vec[j]
        result[i] = s
    return result

def mrbnn_render(p, omega, volume_params, grid_data):
    M1 = 4
    M2 = 4
    K = 2
    D = 64
    O_prev = [0.0] * D
    
    for i in range(1, M1 + 1):
        # Towards-light sampling with exponentially increasing step size [S1]
        base_dist = 0.1
        step_dist = base_dist * (2.0 ** (i - 1))
        p_i = [p[k] + step_dist * volume_params['light_direction'][k] for k in range(3)]
        B_i = query_grid(grid_data['B'], p_i)
        
        T_samples = []
        for j in range(1, M2 + 1):
            step_dist_j = base_dist * (2.0 ** (j - 1))
            p_j = [p[k] + step_dist_j * volume_params['light_direction'][k] for k in range(3)]
            T_samples.append(query_grid(grid_data['T'], p_j, volume_params['omega_s']))
            
        L_coeffs = query_grid(grid_data['L'], p)
        light_feat = sh_sum(K, volume_params['g'], L_coeffs, volume_params['omega_s_theta'], volume_params['omega_s_phi'])
        
        V_i = query_grid(grid_data['V'], omega)
        cos_theta = dot(omega, volume_params['normal'])
        cos_theta_mapped = (cos_theta + 1.0) / 2.0
        G_i = query_grid(grid_data['G'], [volume_params['g'], cos_theta_mapped])
        
        alpha = volume_params['alpha']
        A_i = query_grid(grid_data['A'], [alpha, cos_theta_mapped])
        
        # Concatenate feature components [S1]
        F_i = B_i + [light_feat] + V_i + G_i + A_i + T_samples
        
        # Hierarchical residual fusion [S1]
        O_prev_plus_F = [x + y for x, y in zip(O_prev, F_i)]
        O_prev = [relu6(x) for x in linear_layer(O_prev_plus_F, grid_data['S_i_weights'], grid_data['S_i_bias'])] + O_prev_plus_F
        
    # Decode radiance [S1]
    radiance = linear_layer(O_prev, grid_data['S_final_weights'], grid_data['S_final_bias'])
    return radiance
```

**Edge Cases and Pitfalls:**
*   **High-frequency Ambient Lighting:** Stochastic light direction drawing causes severe flickering and requires seconds to converge; baking ambient lighting (treating it as self-emission) stabilizes this [S1].
*   **Low-Density Assumption:** MRBNN does not assume low-density volumes, avoiding over-illumination artifacts in fragmented-volume scenarios where MRPNN fails [S1].
*   **Albedo/Phase Variation:** MRBNN supports spatially varying albedo and heterogeneous phase functions, whereas MRPNN requires consistent parameters throughout the scene [S1].

## Operating characteristics
*   **Time Complexity:** The method achieves real-time performance [S1]. MRBNN renders complex multi-scattering effects of dense volumes at 200 FPS for 1024 × 1024 resolution with three-channel albedo [S1].
*   **Memory Complexity:** Uses compact latent-space neural baking with low-rank compression, offering practical space complexity [S1].
*   **Performance:** Achieves a 4–5× speedup over the state-of-the-art (MRPNN) [S1]. Sampling strategy yields ~1.6× speedup; network inference achieves >20× speedup compared to MRPNN [S1]. MRPNN (single) takes 1.09ms delta tracking, 4.12ms sampling, 13.19ms MLP inference, <0.5ms post-process (51.1 FPS) [S1]. MRBNN (single) takes 0.653ms MLP inference [S1]. MRPNN (full) takes 19.0ms MLP inference (40.5 FPS) [S1]. MRBNN (full) takes 0.753ms MLP inference, 203ms post-process (5.01x), resulting in higher FPS [S1].
*   **Strengths:** Real-time rendering, support for spatially varying albedo and heterogeneous phase functions, temporal stability, no low-density assumption [S1].
*   **Limitations:** Requires training (10 epochs per scene, ~4 hours on RTX 4090) [S1]. High-frequency ambient lighting requires baking to avoid flickering [S1].
*   **When to Use:** Real-time volumetric rendering of complex, dense volumes with varying material properties [S1].
*   **When Not to Use:** Not given in the sources.

## Background
MRBNN was introduced by Jiaming Liang, Hongliang Yuan, Meng Gai, Guoping Wang, and Sheng Li in 2026 at SIGGRAPH Conference Papers '26 [S1]. It builds on the limitations of MRPNN, which assumed fragmented volumes to be continuous low-density volumes (causing over-illumination) and required consistent albedo and phase function parameters [S1]. MRBNN addresses these by using analytic decomposition of scattering and a compact factorized representation [S1].

## Sources
[S1] Multi-feature Radiance Baking Neural Networks for Instant Volumetric Rendering, https://doi.org/10.1145/3799902.3811179, fetched 2026-10-31
