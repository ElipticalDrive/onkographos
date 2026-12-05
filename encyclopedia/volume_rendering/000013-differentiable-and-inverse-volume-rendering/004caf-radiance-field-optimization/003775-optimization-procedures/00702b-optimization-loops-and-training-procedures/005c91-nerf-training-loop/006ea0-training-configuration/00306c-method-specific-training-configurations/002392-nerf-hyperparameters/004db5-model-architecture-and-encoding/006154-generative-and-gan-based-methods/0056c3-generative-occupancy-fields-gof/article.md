# Generative Occupancy Fields (GOF)
## Overview
Generative Occupancy Fields (GOF) is a 3D-aware image synthesis method that learns compact object surfaces by transitioning from cumulative volumetric rendering to surface-point rendering [S1, unofficial]. It solves the shape-color ambiguity and diffused surface artifacts inherent in standard generative radiance fields (like pi-GAN) by reinterpreting alpha values as occupancy probabilities and using root-finding to locate the surface [S1, unofficial]. Unlike siblings that predict volume density, GOF predicts alpha directly, enabling a gradual shrinking of the sampling region during training to enforce surface compactness without the gradient sparsity issues of direct occupancy networks [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Latent code $z \sim p_z$ (typically Gaussian), camera pose parameters $\xi \sim p_\xi$, and optionally a truncated latent code $\hat{z}$ for inference [S1, unofficial].
- **Outputs**: Rendered image $\tilde{C}(r, z)$ for a ray $r$ defined by origin $o$ and direction $d$ [S1, unofficial].

### Data Structures
- **Generator $g_\theta$**: A neural network (FiLMed-SIREN backbone) mapping $(x, d, z)$ to alpha $\alpha_\theta(x, z) \in [0, 1]$ and color $c_\theta(x, d, z) \in \mathbb{R}^3$ [S1, unofficial].
- **Discriminator $D_{\theta_D}$**: A 2D CNN classifying images as real or fake [18126, 15773].
- **Sampling Interval $\Delta$**: A scalar controlling the width of the sampling region around the surface [S1, unofficial].

### Numbered Steps
1. **Surface Location via Root-Finding**:
   1. Sample $M$ evenly-spaced points $x_k$ along the ray segment $[t_n, t_f]$ (near to far bounds) [S1, unofficial].
   2. Query the generator for alpha values $\alpha_\theta(x_k, z)$ for each $x_k$ [S1, unofficial]. [G: These queries do not require gradient computation.]
   3. Identify the bin $k_S$ where the alpha value crosses the threshold $\tau$:
      $$ k_S = \arg\min_k (\alpha_\theta(x_k, z) < \tau \le \alpha_\theta(x_{k+1}, z)) $$
   4. Apply the secant method iteratively $m_s$ times within the bin $[x_{k_S}, x_{k_S+1}]$ to find the precise surface point $x_s = o + t_s d$ [S1, unofficial].

2. **Shrinking Sampling Region**:
   1. Initialize the sampling interval $\Delta_{init} = (t_f - t_n)/2$ [S1, unofficial].
   2. At training step $n$, compute the current interval $\Delta_n$:
      $$ \Delta_n = \max(\Delta_{init} \exp(-\gamma n), \Delta_{min}) $$
      where $\gamma$ is the decay rate and $\Delta_{min}$ is the minimum interval [S1, unofficial].
   3. Sample $N$ points uniformly within $[t_s - \Delta_n, t_s + \Delta_n]$. The $i$-th point $t_i$ is sampled as:
      $$ t_i \sim U\left[t_s - \Delta_n + \frac{2i-2}{N}\Delta_n, t_s - \Delta_n + \frac{2i}{N}\Delta_n\right] $$
   4. If the sampling region exceeds the global bounds $[t_n, t_f]$, shift it back to fit within $[t_n, t_f]$ [S1, unofficial].

3. **Rendering**:
   1. Compute the integrated color $\tilde{C}(r, z)$ using alpha composition over the $N$ sampled points:
      $$ \tilde{C}(r, z) = \sum_{i=1}^{N} \alpha_\theta(x_i, z) \left( \prod_{j<i} (1 - \alpha_\theta(x_j, z)) \right) c_\theta(x_i, d, z) $$
   2. During inference, the region is fixed at $\Delta_{min}$ [S1, unofficial]. Rendering can use $N$ points or just $N=1$ (the surface point $x_s$) for speed [S1, unofficial].

### Formulas
- **Alpha Definition**: The generator predicts $\alpha_\theta(x, z)$ directly. It is related to density $\sigma_\theta$ by $\alpha_\theta = 1 - \exp(-\sigma_\theta \delta_i)$, but GOF treats $\alpha_\theta$ as the primary output representing occupancy [S1, unofficial].
- **Opacity Regularization Loss**:
  $$ L_{opacity} = \frac{1}{N} \sum_{i=1}^{N} \left( \log(\alpha_\theta(x_i, z)) + \log(1 - \alpha_\theta(x_i, z)) \right) $$
  This reduces the entropy of alpha values, pushing them towards 0 or 1 [S1, unofficial].
- **Normal Regularization Loss**:
  $$ L_{normal} = \sum_{x_s \in S} ||n_\theta(x_s, z) - n_\theta(x_s + \epsilon, z)||_2^2 $$
  Encourages smooth surface normals at the located surface points $S$ [S1, unofficial].
- **GAN Loss**:
  $$ L_{origin}(\theta_D, \theta_G) = \mathbb{E}_{z \sim p_z, \xi \sim p_\xi} f(D_{\theta_D}(G_{\theta_G}(z, \xi))) + \mathbb{E}_{I \sim p_D} f(-D_{\theta_D}(I)) + \lambda ||\nabla_{D_{\theta_D}}(I)||_2^2 $$
  where $f(u) = -\log(1 + \exp(-u))$ is the softplus function [S1, unofficial].
- **Total Loss**:
  $$ L(\theta, \phi) = L_{origin}(\theta, \phi) + \lambda_{normal} L_{normal} + \lambda_{opacity} L_{opacity} $$

### Parameters
- **Threshold $\tau$**: Pre-defined threshold for root-finding. Typical value: 0.5 [S1, unofficial].
- **Rendering Samples $N$**: Points sampled for rendering. Typical value: 12 [S1, unofficial].
- **Root-Finding Bins $M$**: Points used for surface location. Typical value: 12 [S1, unofficial].
- **Secant Iterations $m_s$**: Number of iterative refinements. Typical value: 3 [S1, unofficial].
- **$\Delta_{min}$**: Minimum sampling interval. Not given in the sources.
- **$\gamma$**: Decay rate for shrinking. Not given in the sources.

### Edge Cases and Pitfalls
- **Shape-Color Ambiguity**: Small perturbations on surfaces can still produce realistic RGB images, fooling the discriminator. GOF mitigates this by concentrating weights near the surface via shrinking [S1, unofficial].
- **Gradient Sparsity**: Direct occupancy networks suffer from sparse gradients on surfaces. GOF avoids this by starting with cumulative rendering (dense gradients) and transitioning to surface rendering [S1, unofficial].
- **Density Thresholding**: Predicted densities in generative radiance fields can range from 0 to 50, making thresholding difficult. GOF uses alpha values (bounded [0,1]) instead [S1, unofficial].
- **Over-smoothing**: Surface rendering mode ($N=1$) may make textured objects (e.g., furry cats) over-smooth and less realistic. GOF is more suitable for solid objects with only one surface [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_gof(ray_origin, ray_direction, generator, latent_code,
               t_near, t_far, N=12, M=12, ms=3, tau=0.5,
               delta_init=None, delta_min=0.01, gamma=0.001, training_step=0):
    # 1. Surface Location via Root-Finding
    # Sample M evenly-spaced points x_k along [t_near, t_far]
    t_bins = [t_near + i * (t_far - t_near) / M for i in range(M + 1)]
    x_bins = [ray_origin + t * ray_direction for t in t_bins]

    # Query alpha values (no gradients needed for root-finding)
    alphas = [generator(x, ray_direction, latent_code)[0] for x in x_bins]

    # Find bin k_S where alpha crosses tau
    crossings = [(alphas[k] < tau) and (alphas[k+1] >= tau) for k in range(M)]
    if not any(crossings):
        # Fallback: use point with alpha closest to tau
        closest_idx = min(range(M + 1), key=lambda k: abs(alphas[k] - tau))
        t_s = t_bins[closest_idx]
    else:
        k_S = next(k for k, c in enumerate(crossings) if c)
        t_k, t_k1 = t_bins[k_S], t_bins[k_S+1]
        alpha_k, alpha_k1 = alphas[k_S], alphas[k_S+1]

        # Secant method refinement
        t_curr, t_prev = t_k, t_k1
        for _ in range(ms):
            denom = alpha_k1 - alpha_k
            if abs(denom) < 1e-8:
                break
            t_new = t_k + (tau - alpha_k) * (t_k1 - t_k) / denom
            t_prev = t_curr
            t_curr = t_new
        t_s = t_curr

    # 2. Shrinking Sampling Region
    if delta_init is None:
        delta_init = (t_far - t_near) / 2.0
    delta = max(delta_init * math.exp(-gamma * training_step), delta_min)

    # Sample N points uniformly in [t_s - delta, t_s + delta]
    t_start = max(t_near, t_s - delta)
    t_end = min(t_far, t_s + delta)
    if t_end <= t_start:
        t_start = max(t_near, t_s - delta_min)
        t_end = min(t_far, t_s + delta_min)

    t_render = [t_start + i * (t_end - t_start) / (N - 1) for i in range(N)]
    x_render = [ray_origin + t * ray_direction for t in t_render]

    # 3. Rendering
    alphas_r, colors_r = zip(*[generator(x, ray_direction, latent_code) for x in x_render])

    # Alpha composition: C = sum_{i=1}^N alpha_i * (prod_{j<i} (1-alpha_j)) * c_i
    transmittance = 1.0
    color = [0.0, 0.0, 0.0]
    for i in range(N):
        color = [color[j] + transmittance * alphas_r[i] * colors_r[i][j] for j in range(3)]
        transmittance *= (1.0 - alphas_r[i])

    return color
```

## Subtopics

### [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md)
Predicts diffused surfaces using volume densities. Choose when compactness is less critical than ease of training.

### [Generative and GAN-Based Methods](18360-generative-and-gan-based-methods.md)
The parent family. GOF is a specific instance within this family.

## Operating characteristics
- **Time Complexity**: GOF requires $M + m_s + N$ queries for standard rendering, or $M + m_s + 1$ for single-point surface rendering. Baselines (like pi-GAN) typically require $2N$ queries due to hierarchical sampling [S1, unofficial].
- **Memory Complexity**: Not given in the sources.
- **Performance**: GOF outperforms baselines on MAD (Mean Angle Deviation, measuring compactness) and is comparable on SIDE (Scale-Invariant Depth Error, measuring depth accuracy) on CelebA, BFM, and Cats datasets [S1, unofficial].
- **Strengths**: Compact and smooth surfaces; efficient rendering with single-point surface queries; stable training via gradual transition from radiance fields to occupancy representations [S1, unofficial].
- **Limitations**: Surface rendering mode ($N=1$) may make textured objects (e.g., furry cats) over-smooth and less realistic; more suitable for solid objects with only one surface [S1, unofficial].
- **When to use**: When 3D-aware synthesis requires compact, well-defined surfaces and efficient rendering [S1, unofficial].
- **When not to use**: For objects with complex internal structures or highly textured surfaces where single-point rendering fails [S1, unofficial].

## Background
- **Origin**: Proposed by Xudong Xu, Xingang Pan, Dahua Lin, and Bo Dai from CUHK-SenseTime Joint Lab, MPI for Informatics, and Nanyang Technological University [S1, unofficial].
- **Paper**: "Generative Occupancy Fields for 3D Surface-Aware Image Synthesis," arXiv:2111.00969, November 1, 2021 [S1, unofficial].
- **History**: GOF addresses the limitations of generative radiance fields (like pi-GAN) which produce diffused surfaces, and occupancy networks which suffer from gradient sparsity. It bridges the gap by transitioning from cumulative rendering to surface rendering [S1, unofficial].
- **Usage**: Evaluated on CelebA, BFM, and Cats datasets for 3D-aware image synthesis [S1, unofficial].

## Sources
[S1] Generative Occupancy Fields for 3D Surface-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2111.00969, fetched 2026-10-29 (unofficial)
