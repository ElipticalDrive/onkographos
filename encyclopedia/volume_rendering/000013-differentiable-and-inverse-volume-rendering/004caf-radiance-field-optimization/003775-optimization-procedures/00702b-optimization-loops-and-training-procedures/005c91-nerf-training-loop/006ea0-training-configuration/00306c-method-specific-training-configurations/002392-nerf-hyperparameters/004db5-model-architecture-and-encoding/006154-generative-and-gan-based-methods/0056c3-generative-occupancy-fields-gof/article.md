# Generative Occupancy Fields (GOF)
## Overview
Generative Occupancy Fields (GOF) is a 3D-aware image synthesis method that redefines radiance fields to predict occupancy probability ($\alpha$) directly rather than volume density ($\sigma$), enabling explicit surface location via root-finding [S1, unofficial]. It solves the shape-color ambiguity and gradient sparsity issues inherent in standard generative radiance fields and direct occupancy networks by transitioning from cumulative volumetric rendering to surface-aware rendering [S1, unofficial].
## How it works
**Inputs:**
*   Latent code $z \sim p_z$ [S1, unofficial].
*   Camera pose $\xi \sim p_\xi$ [S1, unofficial].
*   Training images $I \sim p_D$ (unposed) [S1, unofficial].

**Outputs:**
*   Synthesized image $\tilde{C}(r, z)$ for ray $r$ defined by camera pose $\xi$ [S1, unofficial].
*   Implicit surface representation defined by the zero-level set of the occupancy field [S1, unofficial].

**Data Structures:**
*   **Generator $G_\theta$**: A neural network (e.g., FiLMed-SIREN) mapping $(x, z) \to \alpha_\theta(x, z) \in [0, 1]$ and $c_\theta(x, d, z) \in \mathbb{R}^3$ [S1, unofficial].
*   **Discriminator $D_\phi$**: A standard 2D CNN discriminator distinguishing real images from generated ones [S1, unofficial].
*   **Sampling Parameters**:
    *   $N$: Number of points for rendering (default 12) [S1, unofficial].
    *   $M$: Number of bins for root-finding (default 12) [S1, unofficial].
    *   $m_s$: Secant iterations for surface refinement (default 3) [S1, unofficial].
    *   $\tau$: Occupancy threshold for surface crossing (default 0.5) [S1, unofficial].
    *   $\Delta_{init}$: Initial sampling half-width, set to $(t_f - t_n)/2$ [S1, unofficial].
    *   $\Delta_{min}$: Minimal sampling half-width (lower bound for shrinking) [S1, unofficial].
    *   $\gamma$: Decay rate for shrinking region [S1, unofficial].

**Algorithm Steps:**

1.  **Surface Location via Root-Finding**:
    To locate the surface $S$ along a ray $r(t) = o + td$ bounded by $[t_n, t_f]$:
    1.  Sample $M$ evenly-spaced points $x_k = o + t_k d$ for $k=0, \dots, M$, where $t_k = t_n + \frac{k}{M}(t_f - t_n)$ [S1, unofficial].
    2.  Query the generator for occupancy values $\alpha_\theta(x_k, z)$ [S1, unofficial]. Gradients are not computed for these points to save memory/time [S1, unofficial].
    3.  Identify the bin $k_S$ where the occupancy crosses the threshold $\tau$:
        $$ k_S = \arg\min_k (\alpha_\theta(x_k, z) < \tau \le \alpha_\theta(x_{k+1}, z)) $$
    4.  Apply the secant method iteratively $m_s$ times within the interval $[t_{k_S}, t_{k_{S+1}}]$ to find the precise surface parameter $t_s$ [S1, unofficial]. The surface point is $x_s = o + t_s d$.

2.  **Shrinking Sampling Region (Training Only)**:
    To transition from radiance field behavior to occupancy behavior, the sampling region shrinks over training steps $n$:
    1.  Compute the current sampling half-width $\Delta_n$:
        $$ \Delta_n = \max(\Delta_{init} \exp(-\gamma n), \Delta_{min}) $$
    2.  Sample $N$ points uniformly in the interval $[t_s - \Delta_n, t_s + \Delta_n]$ [S1, unofficial]. The $i$-th point $x_i$ is sampled at parameter:
        $$ t_i \sim U\left[t_s - \Delta_n + \frac{2i-2}{N}\Delta_n, \quad t_s - \Delta_n + \frac{2i}{N}\Delta_n\right] $$
        for $i=1, \dots, N$.
    3.  If the interval $[t_s - \Delta_n, t_s + \Delta_n]$ exceeds the global bounds $[t_n, t_f]$, shift it back to fit within $[t_n, t_f]$ [S1, unofficial].

3.  **Rendering**:
    Render the image using alpha composition [S1, unofficial]. Since GOF predicts $\alpha$ directly, the transmittance $T_i$ and color $\tilde{C}(r, z)$ are computed as:
    $$ \tilde{C}(r, z) = \sum_{i=1}^{N} \alpha_\theta(x_i, z) \left( \prod_{j=1}^{i-1} (1 - \alpha_\theta(x_j, z)) \right) c_\theta(x_i, d, z) $$
    where the term $\prod_{j=1}^{i-1} (1 - \alpha_\theta(x_j, z))$ represents the accumulated transmittance $T_i$ [S1, unofficial].

4.  **Inference Optimization**:
    During inference, the region is fixed at the minimal width $\Delta_{min}$ [S1, unofficial]. For speed, rendering can be performed using only the single surface point $x_s$ (i.e., $N=1$), as the surface is sharp and compact [S1, unofficial].

**Loss Functions:**
The total loss is a combination of GAN loss and regularizations:
$$ L(\theta, \phi) = L_{origin}(\theta, \phi) + \lambda_{normal} L_{normal} + \lambda_{opacity} L_{opacity} $$

*   **GAN Loss ($L_{origin}$)**:
    $$ L_{origin}(\theta_D, \theta_G) = \mathbb{E}_{z \sim p_z, \xi \sim p_\xi} f(D_{\theta_D}(G_{\theta_G}(z, \xi))) + \mathbb{E}_{I \sim p_D} f(-D_{\theta_D}(I)) + \lambda ||\nabla_{D_{\theta_D}}(I)||_2^2 $$
    where $f(u) = -\log(1 + \exp(-u))$ [S1, unofficial].

*   **Opacity Regularization ($L_{opacity}$)**:
    Reduces the entropy of alpha values to encourage binary occupancy (0 or 1):
    $$ L_{opacity} = \frac{1}{N} \sum_{i=1}^{N} \left[ \log(\alpha_\theta(x_i, z)) + \log(1 - \alpha_\theta(x_i, z)) \right] $$

*   **Normal Regularization ($L_{normal}$)**:
    Encourages surface smoothness using the surface points $x_s \in S$:
    $$ L_{normal} = \sum_{x_s \in S} ||n_\theta(x_s, z) - n_\theta(x_s + \epsilon, z)||_2^2 $$
    where $n_\theta$ is the surface normal estimated via finite differences or Jacobian of the occupancy field [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_gof(ray_o, ray_d, latent_z, g_occ, g_col, training_step,
               N=12, M=12, ms=3, tau=0.5, t_near=0.0, t_far=1.0,
               delta_init=0.5, gamma=0.01, delta_min=0.01):
    """
    Renders an image for a given ray and latent code using GOF.
    g_occ: function(x, z) -> alpha in [0, 1]
    g_col: function(x, d, z) -> color in R^3
    """
    # 1. Surface Location via Root-Finding
    t_bins = [t_near + k * (t_far - t_near) / M for k in range(M + 1)]
    # Query occupancy without gradients to save memory/time [S1, unofficial]
    alpha_bins = [g_occ(ray_o + t * ray_d, latent_z) for t in t_bins]

    # Find crossing bin k_S where alpha < tau <= alpha_next
    k_S = -1
    for k in range(M):
        if alpha_bins[k] < tau <= alpha_bins[k + 1]:
            k_S = k
            break
    if k_S == -1:
        k_S = M - 1  # Fallback if surface not found in bins

    t_left, t_right = t_bins[k_S], t_bins[k_S + 1]
    alpha_left, alpha_right = alpha_bins[k_S], alpha_bins[k_S + 1]

    # Secant method refinement for ms iterations [S1, unofficial]
    for _ in range(ms):
        denom = alpha_right - alpha_left
        if abs(denom) < 1e-6:
            denom = 1e-6
        t_new = t_right - alpha_right * (t_right - t_left) / denom
        t_new = max(t_left, min(t_right, t_new))  # Clamp to bin
        x_new = ray_o + t_new * ray_d
        alpha_new = g_occ(x_new, latent_z)
        if alpha_new < tau:
            t_left, alpha_left = t_new, alpha_new
        else:
            t_right, alpha_right = t_new, alpha_new

    t_s = (t_left + t_right) / 2.0
    x_s = ray_o + t_s * ray_d

    # 2. Shrinking Sampling Region (Training Only)
    delta_n = max(delta_init * math.exp(-gamma * training_step), delta_min)
    t_start = t_s - delta_n
    t_end = t_s + delta_n

    # If the interval exceeds global bounds, shift it back to fit within [t_near, t_far] [S1, unofficial]
    if t_start < t_near:
        t_start = t_near
        t_end = min(t_far, t_start + 2 * delta_n)
    elif t_end > t_far:
        t_end = t_far
        t_start = max(t_near, t_end - 2 * delta_n)

    # Sample N points uniformly in [t_start, t_end] [S1, unofficial]
    # Using deterministic midpoints for reproducibility, equivalent to uniform sampling
    t_render = [t_start + (2 * i - 1) / N * (t_end - t_start) / 2 for i in range(1, N + 1)]

    # 3. Rendering via alpha composition [S1, unofficial]
    alpha_render = [g_occ(ray_o + t * ray_d, latent_z) for t in t_render]
    color_render = [g_col(ray_o + t * ray_d, ray_d, latent_z) for t in t_render]

    T = 1.0
    rendered_color = [0.0, 0.0, 0.0]
    for i in range(N):
        # T_i = product_{j<i} (1 - alpha_j) [S1, unofficial]
        if i > 0:
            T *= (1.0 - alpha_render[i - 1])
        weight = alpha_render[i] * T
        rendered_color = [rendered_color[j] + weight * color_render[i][j] for j in range(3)]

    return rendered_color, alpha_render, x_s, t_s, delta_n
```

## Operating characteristics
*   **Time Complexity**: GOF requires $M + m_s + N$ queries to the generator for standard rendering, or $M + m_s + 1$ queries if rendering with only the surface point [S1, unofficial].
*   **Memory Complexity**: The root-finding step requires storing $M$ occupancy values, but gradients are not computed for these points, reducing memory overhead compared to full volumetric backpropagation for all samples [S1, unofficial].
*   **Strengths**:
    *   Produces compact and smooth surfaces, outperforming baselines on the Mean Angle Deviation (MAD) metric [S1, unofficial].
    *   Mitigates shape-color ambiguity by reinterpreting alpha values as occupancy and using root-finding to explicitly locate surfaces [S1, unofficial].
    *   Enables efficient inference by allowing single-point surface rendering [S1, unofficial].
*   **Limitations**:
    *   Requires careful tuning of the shrinking schedule ($\gamma, \Delta_{min}$) to ensure convergence [S1, unofficial].
    *   Avoids density thresholding difficulty (values 0-50) by using alpha values in $[0, 1]$ [S1, unofficial].
*   **When to use**: Suitable for 3D-aware synthesis of solid objects with well-defined surfaces (e.g., faces, rigid objects) where surface compactness is critical [S1, unofficial].
*   **When not to use**: Not suitable for scenes with complex internal structures, transparency, or non-solid textures where volume rendering is necessary [S1, unofficial].

## Background
Generative Occupancy Fields (GOF) was proposed by Xudong Xu, Xingang Pan, Dahua Lin, and Bo Dai from CUHK, SenseTime, Max Planck Institute for Informatics, and Nanyang Technological University [S1, unofficial]. It was published on arXiv in November 2021 [S1, unofficial]. The method addresses the limitations of prior generative radiance fields (like pi-GAN) which suffer from diffused surfaces due to the "shape-color ambiguity" of cumulative rendering [S1, unofficial]. It builds on the concept of occupancy networks, which use root-finding for surface extraction, but integrates this into a generative framework with a training-time transition from volumetric to surface rendering [S1, unofficial]. GOF has been evaluated on CelebA, BFM, and Cats datasets [S1, unofficial].

## Sources
[S1] Generative Occupancy Fields for 3D Surface-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2111.00969, fetched 2026-10-29 (unofficial)
