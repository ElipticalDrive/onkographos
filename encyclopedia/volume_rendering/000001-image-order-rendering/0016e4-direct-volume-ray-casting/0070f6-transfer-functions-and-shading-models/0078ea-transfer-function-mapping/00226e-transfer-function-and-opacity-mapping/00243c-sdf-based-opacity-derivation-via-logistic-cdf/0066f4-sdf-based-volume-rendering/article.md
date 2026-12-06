# SDF-based Volume Rendering

Also called: NeuS Opacity Derivation, NeuS Opacity Formula, SDF-to-Opacity via Sigmoid, SVO Opacity Prediction, VolSDF-style Rendering, Volume Rendering with SDF

## Overview
SDF-based volume rendering is a technique that converts a Signed Distance Field (SDF) into volumetric opacity or density to enable differentiable volume rendering of surfaces [S2][S5, unofficial][S6]. It solves the problem of modeling surface opacity by ensuring the weight function peaks at the surface intersection (zero level set), avoiding the bias of naive SDF-to-density mappings that do not account for the geometric significance of the zero-crossing [S3, S6]. It sets itself apart from occupancy-based methods by leveraging the continuous gradient information of the SDF to define surface thickness and opacity falloff, and from coverage-based methods by deriving opacity directly from the signed distance values rather than geometric coverage estimates [S3][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A neural implicit function $f_\theta(\mathbf{x})$ predicting the signed distance $d$ at 3D points $\mathbf{x}$; camera parameters (origin $\mathbf{o}$, direction $\mathbf{v}$); sampling strategy parameters.
*   **Output:** Rendered color $C_r$, depth, and normal maps for each pixel.

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{v}$.
*   **Samples:** A set of points $\mathbf{q}_i = \mathbf{o} + t_i \mathbf{v}$ along the ray.
*   **SDF Field:** Parameterized by an MLP or grid encoding, outputting scalar distance values.

**Numbered Steps:**

1.  **Ray Emission and Sampling:**
    Emit a ray $\mathbf{r}$ from camera center $\mathbf{o}$ through a pixel in viewing direction $\mathbf{v}$ [S2][S5, unofficial]. Sample points $\mathbf{q}_i$ along the ray.
    *   *Strategy A (Surface-intersecting rays):* Sample points near the surface and between the near bound and the surface. A common configuration is 16 points near the surface and 16 points between the near bound and the surface [S1].
    *   *Strategy B (Non-intersecting rays):* Uniformly sample points across the entire ray segment (e.g., 64 points) [S1].
    *   *Strategy C (General):* Sample $I$ points uniformly or adaptively along the ray [S2][S5, unofficial].

2.  **Implicit Function Evaluation:**
    For each sample point $\mathbf{q}_i$, predict the signed distance $d_i = f_\theta(\mathbf{q}_i)$ and the color/radiance $c_i$ using a color network [S2]. The color network may also take normal $\mathbf{n}$, viewing direction $\mathbf{v}$, and positional encodings as input [S1, S2].

3.  **SDF to Density/Opacity Conversion:**
    Convert the signed distance $d_i$ (or $g_i$) into volume density $\sigma_i$ or opacity $\alpha_i$. Several formulations exist:

    *   **VolSDF-style (CDF-based Density):**
        Compute density $\sigma$ using the CDF of the Laplace distribution with negated SDF values [S1]:
        $$ \sigma(\hat{\mathbf{x}}) = \frac{1}{b} \left( \frac{1}{2} + \frac{1}{2} \text{sign}(-f_{\sigma_f}(\hat{\mathbf{x}})) \left(1 - \exp\left(-\frac{|-f_{\sigma_f}(\hat{\mathbf{x}})|}{b}\right)\right) \right) $$
        where $b$ is a learnable parameter [S1].

    *   **NeuS-style (Sigmoid Opacity):**
        Compute opacity $\alpha_i$ directly using the logistic CDF $\Phi_s$ (sigmoid) [S5, unofficial][S6]:
        $$ \alpha_i = \max \left( \frac{\Phi_s(f(\mathbf{x}_i)) - \Phi_s(f(\mathbf{x}_{i+1}))}{\Phi_s(f(\mathbf{x}_i))}, 0 \right) $$
        where $\Phi_s(x) = (1 + e^{-sx})^{-1}$ and $s$ is a learnable or manually updated slope parameter [S5, unofficial][S6].

    *   **SDF (Density) Geometric Function:**
        Compute density $\sigma_i$ using a sigmoid scaled by a learnable parameter $\beta$ [S3]:
        $$ \sigma_i = \beta \cdot \text{sig}(-\beta \cdot g_i) $$
        where $g_i$ is the SDF value and $\text{sig}$ is the sigmoid function [S3].

    *   **SDF (Surface) Geometric Function:**
        Compute weight $w_i$ (equivalent to opacity contribution in some formulations) as [S3]:
        $$ w_i = \text{sig}(g_{i-1}) \cdot \text{sig}(-g_i) $$
        where $g_i$ is the SDF value at sample $i$ [S3].

    *   **SDF (Direct) Geometric Function:**
        Compute opacity $\alpha_i$ using truncated sigmoid [S3]:
        $$ \alpha_i = \max(\text{sig}(g_i), 0) $$
        where truncation is applied to the SDF [S3].

    *   **TSDF-to-Opacity Mapping (Octree/Voxel):**
        For voxel-based representations, truncate the TSDF value $F$ to $[-1, 1]$ [S4, unofficial]. Map $F$ to opacity $\alpha$ using a sigmoid:
        $$ \phi(F) = \frac{1}{1 + \exp(-\varepsilon F)} $$
        The slope $\varepsilon$ is chosen such that a voxel at $F = -a$ (where $a$ is a small offset, typically $0.1$) attains a target opacity $p$ (typically $0.9$) [S4, unofficial].
        $$ \varepsilon = -\frac{1}{a} \ln \left( \frac{1}{p} - 1 \right) $$
        Rescale mapped opacity to $[\alpha_{\min}, \alpha_{\max}]$ and prune voxels where the maximum corner opacity is below a threshold $\tau_{\text{prune}}$ [S4, unofficial].

4.  **Volume Rendering Integration:**
    Integrate color along the ray using standard volume rendering equations [S2][S5, unofficial]:
    $$ C_r = \sum_{i=1}^{I} T_i \alpha_i c_i $$
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $\alpha_i$ is the opacity (or $1 - \exp(-\delta_i \sigma_i)$ if using density $\sigma$), $c_i$ is the color, and $T_i$ is the accumulated transmittance [S2][S5, unofficial]. If using density $\sigma_i$ and interval $\delta_i$:
    $$ \alpha_i = 1 - \exp(-\delta_i \sigma_i) $$
    $$ T_i = \exp\left(-\sum_{j<i} \sigma_j \delta_j\right) $$
    [S1, S2].

**Parameters:**
*   $b$: Learnable parameter for Laplace CDF scaling [S1].
*   $s$ or $\varepsilon$: Sigmoid slope/steepness parameter [S5, unofficial][S6][S4, unofficial].
*   $\beta$: Learnable parameter for SDF (density) formulation [S3].
*   $a$: Small offset in TSDF units (e.g., $0.1$) [S4, unofficial].
*   $p$: Target opacity at $F=-a$ (e.g., $0.9$) [S4, unofficial].
*   $\tau_{\text{prune}}$: Threshold for voxel pruning [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** In the NeuS opacity formula, if $\Phi_s(f(\mathbf{x}_i)) = 0$, division by zero occurs. The $\max(..., 0)$ guard handles negative numerators, but the denominator must be strictly positive. Since $\Phi_s$ is a sigmoid, it approaches 0 asymptotically but never reaches it for finite inputs, though numerical underflow can cause issues [S6].
*   **Slope Parameter $p=1$:** In TSDF mapping, if $p=1$, the log term in the slope calculation becomes undefined ($\ln(0)$). The method assumes $p < 1$ [S4, unofficial].
*   **Precision:** SDF values can be large; sigmoid saturation can lead to vanishing gradients if the slope is not tuned correctly [S3][S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def sigmoid(x, s=1.0):
    """Sigmoid function with slope s."""
    return 1.0 / (1.0 + np.exp(-s * x))

def sdf_to_density_laplace(sdf_val, b):
    """
    VolSDF-style density conversion using Laplace CDF.
    Args:
        sdf_val: Signed distance value.
        b: Learnable scale parameter.
    Returns:
        Volume density sigma.
    """
    neg_sdf = -sdf_val
    sign_term = np.sign(neg_sdf)
    exp_term = np.exp(-np.abs(neg_sdf) / b)
    sigma = (1.0 / b) * (0.5 + 0.5 * sign_term * (1.0 - exp_term))
    return sigma

def sdf_to_opacity_neus(sdf_curr, sdf_next, s=1.0):
    """
    NeuS-style opacity derivation.
    Args:
        sdf_curr: SDF value at current sample point.
        sdf_next: SDF value at next sample point.
        s: Sigmoid slope parameter.
    Returns:
        Opacity alpha.
    """
    phi_curr = sigmoid(sdf_curr, s)
    phi_next = sigmoid(sdf_next, s)
    # Avoid division by zero
    if phi_curr < 1e-8:
        return 0.0
    alpha = (phi_curr - phi_next) / phi_curr
    return max(alpha, 0.0)

def sdf_to_opacity_sigmoid_tsdf(tsdf_val, a=0.1, p=0.9):
    """
    TSDF-to-opacity mapping with calibrated slope.
    Args:
        tsdf_val: Truncated SDF value.
        a: Offset distance (e.g., 0.1).
        p: Target opacity at -a (e.g., 0.9).
    Returns:
        Opacity alpha.
    """
    # Calculate slope epsilon such that phi(-a) = p
    # p = 1 / (1 + exp(-eps * -a)) => 1/p = 1 + exp(eps*a) => exp(eps*a) = 1/p - 1
    # eps = ln(1/p - 1) / a
    if p >= 1.0:
        raise ValueError("p must be less than 1.0")
    eps = math.log(1.0 / p - 1.0) / a
    alpha = sigmoid(tsdf_val, eps)
    return alpha

def volume_render(rays, sdf_network, color_network, s=1.0, b=None, use_neus=True):
    """
    Main volume rendering loop.
    Args:
        rays: Array of shape (N, 2) with origins and directions.
        sdf_network: Function f_theta(x) returning SDF.
        color_network: Function l_phi(x, ...) returning color.
        s: Sigmoid slope for NeuS.
        b: Laplace scale for VolSDF.
        use_neus: If True, use NeuS opacity; else use VolSDF density.
    Returns:
        Rendered colors.
    """
    # 1. Sample points along rays
    # For simplicity, assume uniform sampling of I points per ray
    I = 64
    t_vals = np.linspace(0.0, 1.0, I) # Placeholder for actual near/far bounds
    points = rays[:, :3, np.newaxis] + rays[:, 3:, np.newaxis] * t_vals[np.newaxis, np.newaxis, :]
    
    # 2. Evaluate SDF and Color
    # points shape: (N, 3, I)
    # Reshape for network input
    N, _, I = points.shape
    points_flat = points.reshape(-1, 3)
    
    sdf_vals_flat = sdf_network(points_flat) # Shape (N*I,)
    sdf_vals = sdf_vals_flat.reshape(N, I)
    
    # Color prediction (simplified, ignoring normals/view dir for brevity)
    colors_flat = color_network(points_flat) # Shape (N*I, 3)
    colors = colors_flat.reshape(N, I, 3)
    
    # 3. Compute Opacity/Density
    alphas = np.zeros_like(sdf_vals)
    
    if use_neus:
        # NeuS: alpha_i depends on phi(s_i) - phi(s_{i+1})
        # Handle last point: assume alpha_I = 0 or use s_{I+1} = s_I
        phi_vals = sigmoid(sdf_vals, s)
        # Shift for next point
        phi_next = np.roll(phi_vals, -1, axis=1)
        phi_next[:, -1] = phi_vals[:, -1] # Last point has no next, assume same or 0 opacity contribution
        
        numer = phi_vals - phi_next
        denom = phi_vals
        # Guard against zero denominator
        denom = np.maximum(denom, 1e-8)
        alphas = numer / denom
        alphas = np.maximum(alphas, 0.0)
        
    else:
        # VolSDF: Convert to density, then alpha
        if b is None:
            b = 0.1 # Default or learnable
        densities = sdf_to_density_laplace(sdf_vals, b)
        # Delta t is constant in this uniform sample example
        dt = t_vals[1] - t_vals[0]
        alphas = 1.0 - np.exp(-densities * dt)
        
    # 4. Volume Rendering
    # Transmittance T_i = product(1 - alpha_j) for j < i
    # T_1 = 1
    # T_i = T_{i-1} * (1 - alpha_{i-1})
    
    # Compute transmittance
    one_minus_alpha = 1.0 - alphas
    # Cumulative product
    cum_prod = np.ones((N, I + 1))
    cum_prod[:, 1:] = np.cumprod(one_minus_alpha, axis=1)
    T = cum_prod[:, :-1] # Shape (N, I)
    
    # Color integration
    # C_r = sum(T_i * alpha_i * c_i)
    weights = T * alphas
    rendered_colors = np.sum(weights[:, :, np.newaxis] * colors, axis=1)
    
    return rendered_colors
```

## Subtopics

### [MPF Volume Rendering](10260-mpf-volume-rendering.md)
MPF Volume Rendering replaces the SDF backbone with Metric-Phase Fields (MPFs) to handle sign-ambiguous geometry and thin structures. It derives opacity from a signed composite field $\phi$ using a NeuS-style occupancy mapping, while color is predicted by a separate radiance network, isolating the geometry representation change from the rendering pipeline.

### Sigmoidal OTF
A transfer function that maps normalized feature detector values to opacity using a threshold $T$ and steepness parameter $\gamma$, designed to produce smoothly highlighted edges in volume renderings [S7]. It differs from threshold-based OTF by replacing hard cutoffs with smooth transitions, making it more effective for highlighting edges without abrupt opacity jumps [S7]. Typical value for $\gamma$ is 50; larger $\gamma$ yields sharp delineation, smaller $\gamma$ yields gradual transition [S7]. Applied to color and gradient feature detectors for cryo-imaging volume rendering [S7].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray $I$ and the number of rays (pixels) $N$. $O(N \cdot I)$.
*   **Memory Complexity:** Depends on the implicit representation. MLP-based SDFs require storing MLP weights. Grid-based SDFs (e.g., hash encoding) require storing feature grids.
*   **Measured Performance:** Methods like NeuS and VolSDF enable high-fidelity surface reconstruction and novel view synthesis. NeuS converges faster than occupancy-based methods due to per-point losses [S3].
*   **Strengths:** Differentiable surface representation; smooth gradients; ability to reconstruct fine details; consistent surface thickness control via parameters like $b$ or $\varepsilon$ [S1][S4, unofficial].
*   **Limitations:** Requires careful tuning of sigmoid slope/steepness parameters; prone to artifacts if sampling is insufficient near the surface; computational cost of evaluating MLPs for every sample [S1, S2].
*   **When to use:** When high-quality surface reconstruction and novel view synthesis are required, and the scene can be represented as a continuous implicit field [S2][S5, unofficial].
*   **When not to use:** For scenes with large empty spaces where sparse voxel representations are more efficient, or when real-time performance is critical and MLP evaluation is too slow [S3].

## Background
SDF-based volume rendering originated from the need to integrate surface reconstruction with neural rendering. VolSDF (Yariv et al., 2021) proposed converting SDF predictions to density using a logistic function [S2, S6]. NeuS (Wang et al., 2021) introduced a specific opacity formulation based on the logistic CDF to ensure the weight function peaks at the surface, enabling joint optimization of geometry and appearance [S5, unofficial][S6]. This approach has been widely adopted in subsequent works like Neuralangelo and various SLAM systems [S3, S6].

## Sources
[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S2] Sensing Surface Patches in Volume Rendering for Inferring Signed Distance Functions, https://doi.org/10.1609/aaai.v39i4.32426, fetched 2026-10-26
[S3] Benchmarking Implicit Neural Representation and Geometric Rendering in Real-Time RGB-D SLAM, https://doi.org/10.1109/cvpr52733.2024.02017, fetched 2026-10-26
[S4] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
[S5] Voxurf: Voxel-based Efficient and Accurate Neural Surface Reconstruction, https://doi.org/10.48550/arxiv.2208.12697, fetched 2026-10-26 (unofficial)
[S6] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S7] Enhanced volume rendering techniques for high-resolution color cryo-imaging data, https://doi.org/10.1117/12.813756, fetched 2026-11-08
