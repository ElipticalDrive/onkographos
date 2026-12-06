# NeRF with Per-Frame Latent Codes

Also called: NeRFace, NeRF with Facial Expression Coefficients

## Overview
NeRF with Per-Frame Latent Codes (NeRFace) is a dynamic human face modeling method that uses a morphable model to implicitly control a neural radiance field, enabling novel view synthesis and expression editing from monocular video [S2, unofficial]. It distinguishes itself from siblings like [Neural Body](12176-neural-body.md) and [NeuMan](12480-neuman.md) by employing a 76-dimensional blendshape coefficient vector derived from the Face2Face tracker as the primary deformation signal, rather than skeletal graphs or local convolutional codes [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Monocular video of a human face [S2, unofficial].
*   **Output:** A trained neural radiance field (MLP) parameterized by position, viewing direction, blendshape coefficients, and a latent code, capable of rendering novel views and edited expressions [S2, unofficial].

**Data Structures:**
1.  **Blendshape Coefficients ($\mathbf{b}$):** A 76-dimensional vector representing facial expression parameters, reconstructed from the Face2Face tracker [S1][S2, unofficial].
2.  **Per-Frame Latent Code ($\mathbf{z}$):** A learnable vector stored per training frame; its dimension is not given in the sources [S2, unofficial].
3.  **Camera Pose ($\mathbf{c}$):** Extrinsic parameters for each training view, reconstructed by the tracker [S2, unofficial].
4.  **Neural Radiance Field (MLP):** A multi-layer perceptron that maps 3D coordinates and conditioning vectors to density ($\sigma$) and color ($\mathbf{c}$) [S2, unofficial].

**Steps:**
1.  **Tracking:** Use the Face2Face tracker to reconstruct face blendshape parameters ($\mathbf{b}$) and camera poses ($\mathbf{c}$) for all training views [S2, unofficial].
2.  **Assumption:** Assume a known static background; the radiance field stores information only about the face [S2, unofficial].
3.  **Conditioning:** Condition the MLP on the 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, the blendshape vector $\mathbf{b}$, and the per-frame latent code $\mathbf{z}$ [S2, unofficial].
4.  **Training:** Optimize the MLP weights and the set of per-frame latent codes $\{\mathbf{z}_i\}$ to minimize the difference between rendered and ground-truth pixel colors [S2, unofficial].
5.  **Latent Code Purpose:** The latent codes $\mathbf{z}$ compensate for missing tracking information (e.g., shoulders) and tracking errors [S2, unofficial].
6.  **Inference/Editing:** To render a novel view or expression, provide the desired blendshape coefficients $\mathbf{b}'$ and camera pose $\mathbf{c}'$ [S2, unofficial].

**Formulas:**
Volume rendering composites sampled colors along rays using transmittance and opacity:
$$C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right), \quad \alpha_i = 1 - \exp(-\sigma_i \delta_i)$$
where $\mathbf{r}$ is the ray, $N$ is the number of samples, $\sigma_i$ is density, $\mathbf{c}_i$ is color, $\delta_i$ is the segment length between samples, and $T_i$ is the accumulated transmittance [G].

**Parameters:**
*   **Blendshape Dimension:** 76 [S1].
*   **Latent Code Dimension:** Not given in the sources [S2, unofficial].
*   **Background:** Static and known; excluded from the radiance field [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Tracking Errors:** The method relies on the accuracy of the Face2Face tracker; errors are partially mitigated by the latent code [S2, unofficial].
*   **Missing Geometry:** The latent code compensates for parts not tracked by Face2Face, such as the shoulders [S2, unofficial].
*   **Background:** The method assumes a static background; dynamic backgrounds are not handled [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
# b: 76-dim blendshape coefficients from Face2Face tracker
# c: Camera pose from Face2Face tracker
# z: Learnable latent code, initialized randomly [G]
# MLP: Neural Radiance Field taking (x, d, b, z) -> (sigma, color)

# Training Loop
for i in range(num_frames):
    b_i = get_blendshape_coefficients(i)  # 76-dim vector
    c_i = get_camera_pose(i)
    z_i = latent_codes[i]

    rays = generate_rays(image_i, c_i)  # Standard ray generation [G]
    pixel_colors = []

    for ray in rays:
        t_vals = linspace(near, far, num_samples)
        points = ray.origin + ray.direction * t_vals[:, None]
        sigma, color = MLP(points, ray.direction, b_i, z_i)

        # Volume rendering [G]
        deltas = t_vals[1:] - t_vals[:-1]
        delta_inf = full_like(deltas, fill_value=inf)
        deltas = concatenate([deltas, delta_inf], axis=-1)
        alpha = 1.0 - exp(-sigma * deltas)
        transmittance = exp(-cumsum(sigma * deltas, axis=-1))
        transmittance = concatenate([ones_like(alpha[..., :1]), transmittance[..., :-1]], axis=-1)
        weights = alpha * transmittance
        rendered_color = sum(weights * color, axis=-1)
        pixel_colors.append(rendered_color)

    loss = mean((stack(pixel_colors) - ground_truth_image) ** 2)
    optimizer.step(loss)
```

## Subtopics

### Neural Body
Uses skeletal deformation graphs for full-body avatars [G]. Choose when modeling full-body motion rather than just facial expressions [12176-neural-body.md].

### NeuMan
Uses a differentiable body model for human avatars [G]. Choose when full-body reconstruction is required [12480-neuman.md].

## Operating characteristics
*   **Time Complexity:** Training time depends on the MLP size and the number of training frames [S2, unofficial].
*   **Memory Complexity:** Requires storing one latent code per training frame [S2, unofficial].
*   **Strengths:** Enables direct control over facial expressions via blendshape coefficients; allows reenactment and expression editing [S2, unofficial].
*   **Limitations:** Limited to face modeling; assumes static background; relies on external tracker (Face2Face) [S2, unofficial].
*   **When to use:** When high-fidelity facial reenactment and expression editing from monocular video are required [S2, unofficial].
*   **When not to use:** For full-body avatars, dynamic backgrounds, or scenes without a reliable face tracker [S2, unofficial].

## Background
NeRFace was introduced in December 2020 as one of the first approaches to use a morphable model to implicitly control a neural radiance field for face reenactment [S1][S2, unofficial]. It builds on the baseline NeRF architecture [11368-scene-representation-and-architecture.md] and uses the Face2Face tracker for pose and expression estimation [S2, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
