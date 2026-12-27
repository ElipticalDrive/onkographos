# NeRF Rendering Formula

Also called: Discrete Volumetric Rendering Equation, NeRF-style Volume Rendering, Radiance Field Rendering Formula, Standard Volumetric Rendering, Volume Rendering (NeRF-style), Volumetric RGB Rendering

## Overview
The NeRF Rendering Formula computes the final pixel color by accumulating weighted contributions of samples along a ray, where the weight of each sample is determined by its opacity and the cumulative transmittance of all preceding samples [S1, S7, unofficial]. It solves the problem of synthesizing novel views from a set of input images by treating the scene as a continuous volumetric radiance field, approximating the single-path light transport assumption [S4]. Unlike [Standard volume rendering equation](1165-standard-volume-rendering-equation.md), which is a general physical model, this formula is specifically parameterized for neural radiance fields where density and color are learned by neural networks, and it explicitly supports background color blending and packed ray indices for efficient GPU implementation [S1, unofficial].

## How it works
**Inputs:**
*   `rgb`: Tensor of shape `(*bs, num_samples, 3)` containing the RGB color predicted for each sample point [S1, unofficial].
*   `density` (or `raw`): Tensor containing the volume density $\sigma$ or raw network output from which density is derived [S2][S5, unofficial].
*   `dists`: Tensor of shape `(*bs, num_samples)` representing the distance between adjacent sample points along the ray [S5, unofficial].
*   `background_color`: Color to blend behind the volume. Can be a tensor of shape `(3)` or `(*bs, 3)`, or a string keyword ('random', 'black', 'white', 'last_sample') [S1, unofficial].
*   `ray_indices` (optional): Indices mapping packed samples to rays. If provided, the method uses packed accumulation logic [S1, unofficial].

**Outputs:**
*   `comp_rgb`: Tensor of shape `(*bs, 3)` containing the final composited RGB color per ray [S1, unofficial].
*   `accumulated_weight`: Tensor of shape `(*bs, 1)` containing the sum of weights (opacity) per ray [S1, unofficial].

**Data Structures and Layout:**
The method operates on tensors where the last dimension corresponds to samples along the ray [S1, unofficial]. For packed samples, `ray_indices` maps the flattened sample dimension to specific rays [S1, unofficial].

**Parameters:**
*   `raw_noise_std`: Standard deviation for noise added to density during training. Default 0 [S5, unofficial].
*   `white_bkgd`: Boolean flag. If True, blends the result onto a white background instead of using the `background_color` parameter [S5, unofficial].

**Step-by-Step Method:**

1.  **Compute Segment Distances:**
    Calculate the distance between consecutive samples [S5, unofficial]. If `z_vals` (sample positions) are available, compute `dists = z_vals[..., 1:] - z_vals[..., :-1]` [S5, unofficial]. Append a large value (e.g., $10^{10}$) to the end to represent the infinite distance to the far plane for the last segment [S5, unofficial]. If real-world distances are required, multiply by the ray direction norm: `dists = dists * norm(rays_d)` [S5, unofficial].

2.  **Compute Opacity ($\alpha$):**
    Convert raw density predictions to opacity [S5, unofficial]. If `raw_noise_std > 0`, add Gaussian noise to the raw density: `noise = randn_like(raw[..., 3]) * raw_noise_std` [S5, unofficial].
    Compute opacity using the exponential attenuation model:
    $$ \alpha = 1 - \exp(-\text{relu}(\text{raw}[..., 3] + \text{noise}) \cdot \text{dists}) $$
    [S5, unofficial]. Here, $\text{raw}[..., 3]$ represents the density $\sigma$ [S5, unofficial].

3.  **Compute Transmittance ($T$):**
    Calculate the cumulative transmittance, which is the probability that light travels from the camera to the current sample without being absorbed [S7, unofficial]. This is an exclusive cumulative product:
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    Implementation detail: Concatenate a tensor of ones with shape `(*bs, 1)` to the beginning of $(1-\alpha)$, compute the cumulative product along the sample axis, and slice off the last element to exclude the current sample's contribution [S5, unofficial]. A small epsilon ($10^{-10}$) is added to $(1-\alpha)$ to prevent numerical instability in the log/exp operations [S5, unofficial].

4.  **Compute Weights ($w$):**
    The weight for each sample is the product of the transmittance up to that point and the opacity of the sample itself:
    $$ w_i = T_i \cdot \alpha_i $$
    [S2][S5, unofficial].

5.  **Accumulate Color:**
    Compute the final RGB color by summing the weighted colors:
    $$ C = \sum_{i=1}^{N} w_i c_i $$
    [S1, S5, unofficial]. If `ray_indices` is provided (packed samples), use a specialized accumulation function (e.g., `nerfacc.accumulate_along_rays`) to handle non-contiguous rays [S1, unofficial]. Otherwise, sum over the sample dimension [S1, unofficial].

6.  **Background Blending:**
    Retrieve the background color tensor. If `background_color` is a string, convert it to a tensor (e.g., 'white' $\rightarrow$ $(1,1,1)$) [S1, unofficial]. Check for a global override `BACKGROUND_COLOR_OVERRIDE` [S1, unofficial].
    Compute the accumulated weight (total opacity):
    $$ W = \sum_{i=1}^{N} w_i $$
    [S1, unofficial].
    The final color is:
    $$ C_{final} = C + C_b \cdot (1 - W) $$
    [S1, unofficial]. If `white_bkgd` is True, use $C_b = (1,1,1)$ instead of the specified `background_color` [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Packed Samples:** The 'last_sample' background color mode is not implemented for packed samples (when `ray_indices` is not None) and will raise a `NotImplementedError` [S1, unofficial].
*   **Opaque Surfaces:** Once the ray reaches an opaque surface ($\alpha_i \approx 1$), the transmittance $T_i$ for subsequent samples becomes zero, effectively switching off their contribution [S7, unofficial].
*   **Numerical Stability:** Adding epsilon to $(1-\alpha)$ in the transmittance calculation prevents division by zero or log(0) errors during gradient computation [S5, unofficial].

**Pseudocode:**

```python
import math

def nerf_rendering_formula(rgb, raw_density, dists, background_color='random', 
                           raw_noise_std=0.0, white_bkgd=False, ray_indices=None):
    """
    Renders RGB color from raw NeRF predictions using volume rendering.
    
    Args:
        rgb: List of (r, g, b) tuples or list of lists of shape (num_samples, 3).
        raw_density: List of floats of shape (num_samples). Contains raw density output from MLP.
        dists: List of floats of shape (num_samples). Distance between samples.
        background_color: String or list of 3 floats.
        raw_noise_std: Float. Noise std dev for density.
        white_bkgd: Bool. If True, use white background.
        ray_indices: List or None. Indices for packed samples.
        
    Returns:
        comp_rgb: List of 3 floats.
        accumulated_weight: Float.
    """
    N = len(dists)
    if N == 0:
        return [0.0, 0.0, 0.0], 0.0

    # 1. Compute Opacity
    sigma = [max(0.0, d) for d in raw_density]
    # Noise is typically added during training; skipped here for deterministic inference
    alpha = [1.0 - math.exp(-sigma[i] * dists[i]) for i in range(N)]

    # 2. Compute Transmittance (Exclusive Cumulative Product)
    # T_i = product_{j < i} (1 - alpha_j)
    # T_0 = 1.0
    transmittance = [1.0] * N
    prod = 1.0
    for i in range(1, N):
        prod *= (1.0 - alpha[i-1] + 1e-10)
        transmittance[i] = prod

    # 3. Compute Weights
    weights = [alpha[i] * transmittance[i] for i in range(N)]

    # 4. Accumulate Color
    comp_rgb = [0.0, 0.0, 0.0]
    for i in range(N):
        comp_rgb[0] += weights[i] * rgb[i][0]
        comp_rgb[1] += weights[i] * rgb[i][1]
        comp_rgb[2] += weights[i] * rgb[i][2]

    # 5. Accumulate Weight (Total Opacity)
    accumulated_weight = sum(weights)

    # 6. Background Blending
    if isinstance(background_color, str):
        if background_color == 'white':
            bg = [1.0, 1.0, 1.0]
        elif background_color == 'black':
            bg = [0.0, 0.0, 0.0]
        elif background_color == 'random':
            import random
            bg = [random.random(), random.random(), random.random()]
        elif background_color == 'last_sample':
            if ray_indices is not None:
                raise NotImplementedError("last_sample background color not supported for packed samples")
            bg = rgb[-1]
        else:
            bg = [0.0, 0.0, 0.0]
    else:
        bg = list(background_color)

    if white_bkgd:
        bg = [1.0, 1.0, 1.0]

    final_rgb = [
        comp_rgb[0] + bg[0] * (1.0 - accumulated_weight),
        comp_rgb[1] + bg[1] * (1.0 - accumulated_weight),
        comp_rgb[2] + bg[2] * (1.0 - accumulated_weight)
    ]

    return final_rgb, accumulated_weight
```

## Subtopics

### [Radiance Mapping](20852-radiance-mapping.md)
A lightweight rendering method for point clouds that simplifies the NeRF volume rendering formulation by replacing volumetric density prediction with a direct latent feature output. It models the view-dependent color of the first-time intersection between an estimated surface and a camera ray, augmenting each 3D point with a learnable feature indicating first-hit color, thereby avoiding redundant computation on internal ray samples. Unlike NeRF, which requires dense spatial sampling and density estimation, Radiance Mapping assumes only the first intersected surface matters, discarding translucent back-surface evaluation and reducing the MLP size significantly.

### [GIRAFFE Volume Rendering](20868-giraffe-volume-rendering.md)
GIRAFFE Volume Rendering is a multi-object volume rendering method that renders multiple object bounding boxes and a background plane simultaneously. It solves the problem of compositional scene representation by using a composite function that handles multiple sigma (density) fields before standard alpha compositing. It sets itself apart from standard NeRF rendering by explicitly managing discrete object instances via bounding boxes and supporting both max and weighted composition strategies for merging object features.

### [Piecewise Linear Volume Rendering (PL-NeRF)](23184-piecewise-linear-volume-rendering-pl-nerf.md)
Piecewise Linear Volume Rendering (PL-NeRF) is a volume rendering method that reformulates the sample-based rendering equation to correspond to the exact integral under the assumption of piecewise linear volume density (opacity) and piecewise constant color. It serves as a drop-in replacement for the classical rendering equation used in NeRFs, resolving quadrature instability, ray conflicts, and non-differentiability of quantiles associated with piecewise constant opacity assumptions. Unlike [Radiance Mapping](20852-radiance-mapping.md) which alters the sampling distribution via neural networks or occupancy caching, PL-NeRF derives an invertible Cumulative Distribution Function (CDF) directly from the opacity model, enabling precise importance sampling without surrogate functions. Compared to [GIRAFFE Volume Rendering](20868-giraffe-volume-rendering.md), PL-NeRF focuses on the mathematical stability of the integration step itself rather than hierarchical feature aggregation.

### Concentrate-and-Scatter Method
A post-processing rendering technique that applies depth-of-field blur to a neural radiance field by scattering radiance from in-focus pixels to out-of-focus neighbors based on a computed defocus map [S8]. It implements radiance scattering via a pixel-wise algorithm that traverses neighboring pixels and calculates weights based on the defocus radius [S8].

### Transparency-aware depth estimation
A method to compute depth maps from NeRF for transparent objects by finding the first sample along a ray where the density exceeds a fixed threshold, avoiding the noisy depth maps produced by standard weighted sum depth estimation [S9, unofficial]. For each pixel, it iterates through samples and sets the depth to the distance of the first sample where $\sigma_i > m$ (typical $m=15$) [S9, unofficial]. Low values cause noise; high values create holes [S9, unofficial].

### ScatterNeRF
Integrates the Koschmieder scattering model into the process of volume rendering to handle foggy environments [S10]. It acquires a distinct understanding of the scattering volume and scene objects using physical heuristic losses [S10]. It may encounter difficulties in managing severe foggy environments with high fog inconsistency [S10].

### NeRD
Assumes full light source visibility, ignoring self-occlusions, and assumes all light sources in the upper hemisphere above any surface are fully visible [S11, unofficial]. It accelerates rendering by representing environment lighting and scene BRDFs as mixtures of spherical Gaussians, enabling the hemispherical integral of incoming light multiplied by the BRDF to be computed in closed form [S11, unofficial].

### Refractive Volume Rendering with Boundary
A volume rendering equation that integrates density and radiance along the curved Eikonal path and adds a boundary term for the background seen through the refractive object [S12]. The formula is $\hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i + T_{N+1} C'(d_N)$, where $C'$ is a skybox represented as a small MLP [S12].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples. The accumulation is a linear pass over the samples [S7, unofficial].
*   **Memory Complexity:** $O(N)$ per ray to store intermediate transmittance and weights tensors [S5, unofficial].
*   **Performance:** The method is differentiable and suitable for gradient-based optimization via backpropagation [S7, unofficial]. It is computationally efficient compared to full path tracing because it assumes single-path light transport [S4].
*   **Strengths:** Continuous and differentiable; handles transparency and opacity naturally; supports background blending; efficient GPU implementation via tensor operations [S7, unofficial].
*   **Limitations:** Assumes single-path light transport, ignoring complex effects like caustics or multiple bounces [S4]. Performance depends heavily on the number of samples $N$ and the sampling strategy [S6].
*   **When to use:** When rendering neural radiance fields (NeRFs) or 3D Gaussian Splats where the scene is represented as a continuous field of density and color [S4][S7, unofficial].
*   **When not to use:** When physically accurate multi-bounce lighting is required, or when the scene contains complex participating media with significant scattering (though variants like ScatterNeRF exist) [S4, S10].

## Background
The NeRF Rendering Formula is based on the discrete form of the Volumetric Rendering Equation (VRE) [S4]. It was introduced in the seminal paper "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" by Mildenhall et al. (2020) [S6]. The method approximates the continuous integral of the radiative transfer equation by sampling discrete points along rays and summing their contributions weighted by opacity and transmittance [S4]. It has become the standard rendering function for neural radiance fields and 3D Gaussian Splatting [S4][S7, unofficial].

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S2] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S3] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S4] 14 Rendering Volume and Subsurface Scattering - Foundations of Visual ..., https://learnvisualcomputing.github.io/rendering-rte.html, fetched 2026-10-27
[S5] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S6] GeoAug: Data Augmentation for Few-Shot NeRF with Geometry Constraints, https://doi.org/10.1007/978-3-031-19790-1_20, fetched 2026-10-29
[S7] Volume Rendering, https://www.thomasantony.com/notes/202510052138-volume-rendering/, fetched 2026-10-30 (unofficial)
[S8] DoF-NeRF: Depth-of-Field Meets Neural Radiance Fields, https://doi.org/10.1145/3503161.3548088, fetched 2026-10-29
[S9] Dex-NeRF: Using a Neural Radiance Field to Grasp Transparent Objects, https://doi.org/10.48550/arxiv.2110.14217, fetched 2026-10-26 (unofficial)
[S10] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S11] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S12] Sampling Neural Radiance Fields for Refractive Objects, https://doi.org/10.1145/3550340.3564234, fetched 2026-10-26
