# Activation-Informed Coarse-to-Fine Rendering

Also called: Activation-based early exit, Masked fine pass

## Overview
This method accelerates neural volume rendering by skipping the expensive fine-pass evaluation of the NeRF MLP for rays determined to be empty or background, based on intermediate activation values from the coarse pass [S1]. It distinguishes itself from standard coarse-to-fine rendering by using a data-driven mask derived from hidden layer statistics rather than a fixed geometric threshold or density approximation, specifically targeting synthetic scenes with transparent backgrounds [S1].

## How it works
**Inputs:**
- Ray $r$ for each pixel $(x, y)$ [S1].
- Coarse MLP $\Theta_{\text{coarse}}$ and Fine MLP $\Theta_{\text{fine}}$ [S1].
- Positional encoding function $\gamma(\cdot)$ [S1].
- Number of coarse samples $N_c$ and fine samples $N_f$ [S1].
- Layer index $\ell$ for activation analysis [S1].

**Outputs:**
- Final radiance image $\hat{C}$ [S1].

**Data Structures:**
- Activation tensor $A^{(\ell)} \in \mathbb{R}^{N_s \times N_h}$, where $N_s$ is the number of samples along the ray and $N_h$ is the number of hidden units in layer $\ell$ [S1].
- Activation image $V_\ell$, a 2D map where each element corresponds to a pixel's scalar activation $v_\ell$ [S1].

**Steps:**

1.  **Coarse Pass and Activation Extraction:**
    For each pixel $(x, y)$, generate ray $r$ and apply positional encoding $\gamma(\cdot)$ [S1]. Pass the $N_c$ samples along $r$ through $\Theta_{\text{coarse}}$ to obtain predicted densities $\sigma$ and intermediate activations $A^{(\ell)}$ at layer $\ell$ [S1].

2.  **Scalar Activation Computation:**
    Compute the scalar activation $v_\ell$ for the ray by summing all elements of the activation tensor $A^{(\ell)}$ and dividing by the total number of elements ($N_s \times N_h$) [S1]:
    $$
    v_\ell = \frac{1}{N_s} \sum_{i=1}^{N_s} \sum_{j=1}^{N_h} A^{(\ell)}_{i,j}
    $$
    Note: $A^{(\ell)}$ is recorded after the ReLU activation function has been applied [S1].

3.  **Threshold Calculation:**
    Calculate the threshold $\tau$ as the mean activation $\mu(V_\ell)$ of the activation image $V_\ell$ across all rays/pixels in the current frame or batch [S1]:
    $$
    \tau = \mu(V_\ell)
    $$

4.  **Mask Generation:**
    Identify the set of rays $P$ where $v_\ell < \tau$ [S1]. These rays are treated as having no significant scene content (background) [S1]:
    $$
    P = \{ r : v_\ell < \tau \}
    $$

5.  **Conditional Fine Pass:**
    For each ray $r$:
    - If $r \in P$, evaluate $\Theta_{\text{fine}}$ using $N_f$ samples to compute the final radiance contribution [S1].
    - If $r \notin P$, use the coarse radiance $\hat{C}_c$ (computed from $\Theta_{\text{coarse}}$) as the final output [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_frequencies=6):
    """Standard NeRF positional encoding [G]."""
    scales = [2 ** i for i in range(num_frequencies)]
    vec = []
    for freq in scales:
        vec.append(math.sin(x * freq))
        vec.append(math.cos(x * freq))
    return vec

def sample_ray_uniform(ray_origin, ray_direction, t_near, t_far, num_samples):
    """Generate uniform samples along a ray segment [G]."""
    t_vals = [t_near + i * (t_far - t_near) / num_samples for i in range(num_samples)]
    points = [ray_origin + ray_direction * t for t in t_vals]
    deltas = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)] + [t_vals[-1] - t_vals[-2]]
    return points, deltas

def volume_render(densities, colors, deltas):
    """Compute radiance from densities, colors, and sample spacings [G]."""
    transmittance = 1.0
    radiance = [0.0, 0.0, 0.0]
    for sigma, c, delta in zip(densities, colors, deltas):
        weight = transmittance * (1.0 - math.exp(-sigma * delta))
        radiance = [radiance[k] + weight * c[k] for k in range(3)]
        transmittance *= math.exp(-sigma * delta)
    return radiance

def activation_informed_rendering(ray_origin, ray_direction, t_near, t_far, theta_coarse, theta_fine, layer_index, N_coarse, N_fine, tau):
    """
    Renders a single ray using activation-informed coarse-to-fine strategy.
    theta_coarse/fine: callable returning (densities, colors, activations)
    """
    # 1. Coarse Pass
    coarse_samples, coarse_deltas = sample_ray_uniform(ray_origin, ray_direction, t_near, t_far, N_coarse)
    encoded_coarse = [positional_encoding(p) for p in coarse_samples]
    coarse_densities, coarse_colors, coarse_activations = theta_coarse(encoded_coarse)
    coarse_radiance = volume_render(coarse_densities, coarse_colors, coarse_deltas)

    # 2. Scalar Activation v_l
    A = coarse_activations[layer_index]
    N_s = N_coarse
    N_h = len(A[0])
    v_l = sum(A[i][j] for i in range(N_s) for j in range(N_h)) / (N_s * N_h)

    # 3. Conditional Fine Pass
    if v_l < tau:
        # Ray is in set P (background/empty) -> evaluate fine MLP
        fine_samples, fine_deltas = sample_ray_uniform(ray_origin, ray_direction, t_near, t_far, N_fine)
        encoded_fine = [positional_encoding(p) for p in fine_samples]
        fine_densities, fine_colors, _ = theta_fine(encoded_fine)
        final_radiance = volume_render(fine_densities, fine_colors, fine_deltas)
    else:
        # Ray is not in set P (foreground/content) -> use coarse radiance
        final_radiance = coarse_radiance

    return final_radiance
```

**Parameters:**
- $\ell$: Layer index for activation analysis. Typical values are 1, 2, or 3. Applying the method to earlier layers accelerates inference more substantially [S1].
- $\tau$: Threshold for skipping the fine pass. Value: $\mu(V_\ell)$, the mean of the activation image $V_\ell$ [S1].

**Edge Cases and Pitfalls:**
- **Real-world Scenes:** The method relies on transparent backgrounds found in synthetic scenes (e.g., Blender dataset) [S1]. It fails on real-world scenes with detailed backgrounds, necessitating alternative density approximation methods [S1].
- **ReLU Information Loss:** Although applying the activation function (ReLU) causes information loss, early experiments showed it resulted in more consistent histograms for feature representations $f_\ell$ compared to pre-activation values [S1].

## Operating characteristics
- **Performance:** On the Blender 'lego' scene (800x800), using layer 1 and threshold $\tau$ achieved a 34.69% speedup with 40% of rays processed by the fine pass, resulting in PSNR 29.66, SSIM 0.93, and LPIPS 0.04 [S1]. Using layer 3 achieved a 55% speedup with 47% of rays processed by the fine pass, resulting in PSNR 31.21, SSIM 0.95, and LPIPS 0.02 [S1].
- **Strengths:** Significant performance improvement with negligible image quality loss in synthetic scenes with transparent backgrounds [S1].
- **Limitations:** Not applicable to real-world captures with complex, non-transparent backgrounds without modification [S1].

## Background
This method was introduced in the analysis of neural radiance field internals, highlighting the relationship between intermediate MLP activations and volumetric density [S1]. It leverages the observation that early MLP layers store structural information, allowing for efficient inference acceleration in specific rendering contexts [S1].

## Sources
[S1] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
