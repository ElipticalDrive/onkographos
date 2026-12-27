# Multi-View Regulated Gaussian Splatting

Also called: Multi-View Regulated Training, Multi-view Regulated Learning, Multi-view gradient aggregation

## Overview
Multi-View Regulated Gaussian Splatting (MVGS) is a training strategy for 3D Gaussian Splatting that aggregates gradients from multiple views in each optimization step to enforce multi-view coherence and stabilize gradient descent [S1]. Unlike standard 3DGS which updates Gaussians based on single-view supervision per iteration, MVGS jointly optimizes parameters using a summed gradient from $M$ views, reducing gradient variance and improving consistency across viewpoints [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A set of $N$ 3D Gaussians $\mathcal{G} = \{\theta_i\}_{i=1}^N$ initialized from Structure-from-Motion (SfM) point clouds, and a batch of $M$ training views (images and camera poses) for the current iteration [S1].
- **Output:** Updated Gaussian parameters $\theta_i$ for position $\mu_i$, covariance $\Sigma_i$, opacity $o_i$, and view-dependent color $c_i$ [S1].

**Data Structures:**
Each Gaussian $\theta_i$ is defined by:
- Position: $\mu_i \in \mathbb{R}^3$
- Covariance: $\Sigma_i \in \mathbb{S}^{3++}$ (symmetric positive definite matrix)
- Color: $c_i \in \mathbb{R}^3$ (parameterized via spherical harmonics basis $\psi(\omega)$ where $\omega$ is the view direction) [S1]
- Opacity: $o_i \in [0, 1]$ [S1]

**Rendering Equation:**
The color $C$ of a pixel is computed via alpha blending [S1]:
$$
C = \sum_{i=1}^N c_i \alpha_i \prod_{j=1}^{i-1}(1-\alpha_j)
$$
where the opacity $\alpha_i$ of the $i$-th Gaussian at a sample point $x_i$ is:
$$
\alpha_i = o_i \exp \left (-\frac {1}{2}\Delta x_i^T\Sigma _i^{-1}\Delta x_i\right )
$$
and $\Delta x_i = x_i - \mu_i$ [S1].

**Algorithm Steps:**
The method consists of three core components: Multi-View Regulated Learning (MVRL), Cross-Intrinsic Guidance (CIG), and Multi-View Cross-Ray Densification [S1].

1. **Initialization:** Initialize 3D Gaussians from SfM point clouds [S1].
2. **Multi-View Regulated Learning (MVRL):**
   - Select $M$ training views for the current iteration [S1].
   - For each view $m \in \{1, \dots, M\}$, render the image and compute the loss $\mathcal{L}_m$ (typically a combination of $\mathcal{L}_1$ and $\mathcal{L}_{\text{D-SSIM}}$) [S1].
   - Compute the gradient for each view with respect to the Gaussian parameters $\theta$ [S1].
   - Aggregate the gradients by summing them across all $M$ views. Do not average the gradient [S1]:
     $$
     \frac {\partial \mathcal {L}_{\text {MV}}}{\partial \boldsymbol {\theta }} = \sum _{m=1}^M\frac {\partial \mathcal {L}_m}{\partial \boldsymbol {\theta }}
     $$
   - Update the Gaussian parameters using the summed gradient [S1]. Summing increases the gradient magnitude for jointly observed Gaussians, effectively acting as an adaptive learning rate increase for these primitives [S1].
3. **Cross-Intrinsic Guidance (CIG):**
   - Train in a coarse-to-fine manner [S1].
   - **Low-Resolution Phase:** Use a larger number of multi-view images to capture global and coarse appearances rapidly [S1].
   - **High-Resolution Phase:** Initialize finer-scale Gaussians from the coarsely estimated ones from the previous phase, rather than optimizing from scratch [S1].
4. **Multi-View Cross-Ray Densification:**
   - When input views exhibit minimal overlap, apply multi-view augmented densification [S1].
   - In overlapped 3D space where rays from multiple views intersect, apply cross-ray densification to split Gaussians dynamically, accommodating drastic viewpoint variations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mvgs_training_loop(gaussians, training_views, num_iterations, M):
    # gaussians: List of dicts with keys 'mu', 'Sigma', 'c', 'o'
    # training_views: List of (image_array, camera_matrix) tuples
    # M: Number of views to aggregate per step
    for iteration in range(num_iterations):
        # 1. Select M views for this iteration
        selected_views = training_views[:M]  # [G] Standard view sampling strategy

        # 2. Initialize summed gradient accumulator
        summed_grads = {key: [zeros_like(g[key]) for g in gaussians] for key in ['mu', 'Sigma', 'c', 'o']}

        # 3. Compute gradients for each selected view
        for view in selected_views:
            image, pose = view

            # Render image from current Gaussians and pose
            rendered_image = render_tile_based(gaussians, pose)  # [G] Standard tile-based alpha blending rasterization

            # Compute loss for this view (L1 + D-SSIM)
            loss = compute_l1_dssim(rendered_image, image)  # [G] Standard L1 + D-SSIM combination

            # Compute gradients for this view
            grads = compute_autograd(loss, gaussians)  # [G] Standard automatic differentiation

            # Accumulate gradients (Sum, not Average)
            for g_idx, g in enumerate(gaussians):
                for key in ['mu', 'Sigma', 'c', 'o']:
                    summed_grads[g_idx][key] = summed_grads[g_idx][key] + grads[g_idx][key]

        # 4. Update Gaussians using summed gradients
        for g_idx, g in enumerate(gaussians):
            for key in ['mu', 'Sigma', 'c', 'o']:
                # Apply optimizer step (e.g., Adam) with summed_grads[g_idx][key]
                apply_optimizer_step(g, key, summed_grads[g_idx][key])  # [G] Standard optimizer update

        # 5. Apply Cross-Intrinsic Guidance (CIG) if resolution changes
        if is_low_resolution_phase(iteration):
            # Use more views (M is larger) handled by sampling logic above
            pass
        else:
            # Initialize finer Gaussians from coarse ones if starting high-res phase
            if is_start_high_res_phase(iteration):
                gaussians = inherit_finer_gaussians(gaussians)  # [G] Standard Gaussian splitting/inheritance

        # 6. Apply Multi-View Cross-Ray Densification
        gaussians = multi_view_cross_ray_densify(gaussians, selected_views)  # [G] Standard densification with multi-view ray intersection checks
```

**Parameters:**
- $M$: The number of training views used for gradient aggregation. The paper does not fix a single typical value but discusses increasing $M$ for variance reduction [S1].

**Edge Cases and Pitfalls:**
- **Minimal Overlap:** Standard densification may fail when views have minimal overlap. The method explicitly addresses this with multi-view cross-ray densification [S1].
- **Gradient Conflict:** Single-view optimization can lead to Gaussians satisfying one view's supervision while conflicting with physical restrictions. Summing gradients mitigates this by enforcing consistency [S1].

## Operating characteristics
- **Complexity:** The explicit representation allows for real-time rendering via tile-based rasterization with $O(N)$ complexity, where $N$ is the number of Gaussians [S1].
- **Variance Reduction:** The variance of the multi-view gradient is bounded by:
  $$
  \mathrm {Var}\left [\frac {\partial \mathcal {L}_{\text {MV}}}{\partial \boldsymbol {\theta }}\right ] \leq M\sigma ^2\left (1 + (M-1)\rho \right )
  $$
  where $\sigma^2$ is the single-view gradient variance, $M$ is the number of views, and $\rho$ is the average correlation coefficient defined as $\rho = \frac{1}{\sigma^2}\mathbb{E}[\mathrm{Tr} \mathrm{Cov}[\frac{\partial \mathcal{L}_i}{\partial \boldsymbol{\theta}}, \frac{\partial \mathcal{L}_j}{\partial \boldsymbol{\theta}}]]$ [S1].
- **Strengths:** Improves multi-view consistency, stabilizes gradient updates, and achieves state-of-the-art performance in novel view synthesis [S1]. It is a plug-and-play optimizer compatible with many 3DGS variants [S1].
- **Limitations:** Requires computing and storing gradients for $M$ views per iteration, increasing memory and compute cost per step compared to single-view training [S1].

## Background
- **Origin:** MVGS was introduced in the paper "MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis" [S1].
- **Problem Addressed:** Prior Gaussian-based methods typically followed a single-view optimization paradigm, which suffers from unstable gradients and suboptimal rendering quality [S1].
- **Development:** The method enhances 3D Gaussian multi-view consistency by imposing multi-view coherent (MVC) constraints throughout the optimization process [S1]. It also introduces cross-intrinsic guidance and multi-view cross-ray densification to handle multi-scale features and minimal overlap issues [S1].

## Sources
[S1] MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis, https://doi.org/10.48550/arXiv.2410.02103, fetched 2026-11-03
