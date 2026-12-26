# Activation-Informed Coarse-to-Fine Rendering

Also called: Activation-based early exit, Masked fine pass

## Overview
This method accelerates neural volume rendering by skipping the expensive fine-pass evaluation of the NeRF MLP for rays where the scalar activation $v_\ell < \tau$, based on intermediate activation values from the coarse pass [S1]. It differs from standard coarse-to-fine rendering [Continuous Coarse-To-Fine Optimization](13025-continuous-coarse-to-fine-optimization.md) by introducing a conditional mask derived from activation statistics rather than uniformly refining all rays [S1]. It is distinct from density approximation methods [S1] by using a global threshold on scalarized activations rather than a learned mapping from activation features to density estimates [S1].

## How it works
**Inputs:**
- Ray $r$ for each pixel $(x, y)$ [S1].
- Coarse MLP $\Theta_{\text{coarse}}$ and Fine MLP $\Theta_{\text{fine}}$ [S1].
- Layer index $\ell$ for activation analysis [S1].

**Outputs:**
- Final radiance $\hat{C}$ for each pixel [S1].

**Data Structures:**
- Activation tensor $A^{(\ell)} \in \mathbb{R}^{N_s \times N_h}$, where $N_s$ is the number of samples along the ray and $N_h$ is the number of hidden units in layer $\ell$ [S1].
- Activation image $V_\ell$, containing the scalar activation $v_\ell$ for each pixel/ray [S1].

**Steps:**

1.  **Coarse Pass:** For each pixel $(x, y)$, generate ray $r$ and apply positional encoding $\gamma(\cdot)$ [S1]. Pass $N_c$ samples along $r$ through $\Theta_{\text{coarse}}$ to obtain predicted densities $\sigma$ and intermediate activations $A^{(\ell)}$ at layer $\ell$ [S1].

2.  **Scalar Activation Calculation:** For each ray $r$, compute the scalar activation $v_\ell$ by summing all elements of the activation tensor $A^{(\ell)}$ and dividing by the total number of elements ($N_s \times N_h$) [S1]:
    $$
    v_\ell = \frac{1}{N_s} \sum_{i=1}^{N_s} \sum_{j=1}^{N_h} A^{(\ell)}_{i,j}
    $$
    Note: $A^{(\ell)}$ is recorded after the ReLU activation function has been applied [S1].

3.  **Threshold Calculation:** Calculate the threshold $\tau$ as the mean activation $\mu(V_\ell)$ of the activation image $V_\ell$ across all rays/pixels [S1]:
    $$
    \tau = \mu(V_\ell) = \frac{1}{N_{\text{pixels}}} \sum_{\text{pixels}} v_\ell
    $$

4.  **Mask Generation:** Identify the set of rays $P$ where $v_\ell < \tau$. These rays are treated as having no significant scene content (e.g., transparent background) [S1]:
    $$
    P = \{ r : v_\ell < \tau \}
    $$

5.  **Conditional Fine Pass:** For each ray $r$:
    - If $r \in P$, evaluate $\Theta_{\text{fine}}$ to compute the final radiance [S1].
    - If $r \notin P$, use the coarse radiance $\hat{C}_c$ as the final output $\hat{C}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sample_ray(origin, direction, N, near, far):
    """Generate N uniform sample positions along a ray between near and far planes."""
    t = np.linspace(near, far, N)
    return origin + t[:, np.newaxis] * direction

def volume_render(t, sigma, color_fn):
    """Compute radiance using standard volume rendering integration [G]."""
    deltas = np.diff(t)
    alpha = 1.0 - np.exp(-sigma * deltas)
    T = np.exp(-np.cumsum(sigma * deltas))
    weights = T * alpha
    colors = color_fn(t)
    return np.sum(weights[:, np.newaxis] * colors, axis=0)

def mlp_forward(params, samples, layer):
    """Forward pass through the trained MLP returning density and layer activations [G]."""
    # In practice, this executes the network weights and returns sigma and A^(layer)
    return params.sigma_fn(samples), params.activations[layer]

def activation_informed_rendering(rays, theta_coarse, theta_fine, N_c, N_f, layer_index, near, far):
    """
    Renders a batch of rays using activation-informed coarse-to-fine strategy.
    """
    N_rays = len(rays)
    coarse_radiance = np.zeros(N_rays)
    scalar_activations = np.zeros(N_rays)

    # Step 1 & 2: Coarse pass and scalar activation calculation
    for i, ray in enumerate(rays):
        t_c = sample_ray(ray.origin, ray.direction, N_c, near, far)
        sigma_c, activations = mlp_forward(theta_coarse, t_c, layer_index)
        coarse_radiance[i] = volume_render(t_c, sigma_c, theta_coarse.color_fn)

        N_h = activations.shape[1]
        v_l = np.sum(activations) / (N_c * N_h)
        scalar_activations[i] = v_l

    # Step 3: Threshold calculation
    tau = np.mean(scalar_activations)

    # Step 4 & 5: Mask generation and conditional fine pass
    final_radiance = np.zeros(N_rays)
    for i, ray in enumerate(rays):
        if scalar_activations[i] < tau:
            t_f = sample_ray(ray.origin, ray.direction, N_f, near, far)
            sigma_f, _ = mlp_forward(theta_fine, t_f, layer_index)
            final_radiance[i] = volume_render(t_f, sigma_f, theta_fine.color_fn)
        else:
            final_radiance[i] = coarse_radiance[i]

    return final_radiance
```

**Parameters:**
- $\tau$: Threshold for skipping fine pass. Value: $\mu(V_\ell)$, the mean of the activation image $V_\ell$ [S1].
- $\ell$: Layer index for activation analysis. Typical value: 1, 2, or 3. Applying to earlier layers accelerates inference more substantially [S1].
- Sample budget: The fine pass uses a combined sample budget of $N_c + N_f = 192$ samples [S1].

**Edge Cases and Pitfalls:**
- The method relies on transparent backgrounds found in synthetic scenes (e.g., Blender dataset) [S1]. It fails on real-world scenes with detailed backgrounds, necessitating the density approximation method described in Section 4.3 of the source [S1].
- Using ReLU activations is recommended over pre-activation values for more consistent histograms, despite information loss [S1].

## Operating characteristics
- **Time Complexity:** Reduces inference time by evaluating the fine pass only for rays where $v_\ell < \tau$ [S1].
- **Measured Performance:** On the Blender 'lego' scene (800x800):
    - Layer 1: 34.69% speedup, 40% of rays processed by fine pass, PSNR 29.66, SSIM 0.93, LPIPS 0.04 [S1].
    - Layer 3: 55% speedup, 47% of rays processed by fine pass, PSNR 31.21, SSIM 0.95, LPIPS 0.02 [S1].
- **Strengths:** Significant performance improvement with negligible image quality loss for synthetic scenes with transparent backgrounds [S1].
- **Limitations:** Not applicable to real-world scenes with complex backgrounds without modification (e.g., density approximation) [S1].

## Background
This method was introduced in "Analyzing the Internals of Neural Radiance Fields" [S1]. It leverages the observation that intermediate activations in NeRF MLPs contain structural information about scene density, allowing for efficient culling of background rays [S1].

## Sources
[S1] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
