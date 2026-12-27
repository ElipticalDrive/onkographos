# Inverse Mean Residual Color (IMRC) Metric

Also called: IMRC (Inverse Mean Residual Color)

## Overview
The Inverse Mean Residual Color (IMRC) metric evaluates the geometric quality of a radiance field by measuring the transmittance-density-weighted residual color in decibels, serving as a ground-truth-free alternative to Chamfer Distance [S2]. Unlike PSNR, which assesses the radiance field as a whole, IMRC specifically targets geometry consistency by verifying how well the reconstructed density field recovers the low-frequency color prior of the scene [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A trained radiance field representation (density field $\sigma$ and color field), a set of validation rays $V$, and configuration parameters for the color estimation (SH degree, volume resolution) [S1, S2].
*   **Outputs:** A scalar IMRC score in dB. Higher values indicate better geometry quality [S1, S2].

**Data Structures:**
The method operates on a voxel grid representing the density field [S2].
*   **Voxel Grid:** A 3D grid of resolution $R^3$ (e.g., $512^3$) [S2]. Each voxel $v$ stores density $\sigma_v$ and color features [S1].
*   **Ray Samples:** For each ray $r \in V$, a set of sample points $k$ is defined along the ray [G]. Each sample has a transmittance $T_{v,k}$ and a position within a voxel $v$ [G].

**Formulas:**
The IMRC is defined as the negative logarithm of the weighted mean squared error of the residual color [S1]:

$$
IMRC = -10 \log_{10} \frac{\sum_{v \in V} \sum_k T_{v,k} (1 - \exp(-F_v \cdot \delta_v)) L^2_{\tilde{c}_{v,k}}}{\sum_{v \in V} \sum_k T_{v,k} (1 - \exp(-F_v \cdot \delta_v))}
$$

Where:
*   $V$ is the set of all voxels or sample points [S1].
*   $k$ indexes the samples along the rays [S1].
*   $T_{v,k}$ is the transmittance at sample $k$ in voxel $v$, defined in the volume rendering transmittance pipeline [S1].
*   $F_v$ is the integrated density along the ray segment corresponding to voxel $v$ [S1].
*   $\delta_v$ is the half-width of the voxel, used as the step size in density integration [S1].
*   $L_{\tilde{c}_{v,k}}$ is the residual color at sample $k$ in voxel $v$ [S1].

**Residual Color Calculation:**
The residual color $L_{\tilde{c}_{v,k}}$ is the difference between the ground truth observation color and the recovered radiance based on the estimated geometry and color field [S1]. Specifically, it is computed using a closed-form color estimation [S1]. Let $\mathbf{c}_{gt}$ be the ground truth color of the pixel [S1]. The estimated color $\hat{\mathbf{c}}$ is derived from spherical harmonics (SH) coefficients [S1]. The residual is:

$$
L_{\tilde{c}_{v,k}} = \mathbf{c}_{gt} - \hat{\mathbf{c}}(d_k)
$$

Where $\hat{\mathbf{c}}(d_k)$ is the color estimated at direction $d_k$ using the SH basis functions [S1]. The specific implementation uses a bias-reduced scheme where the SH coefficients are estimated to minimize the difference between the rendered color and the observed color [S1].

**Parameters:**
*   **SH Degree:** The degree of spherical harmonics used to compute the residual color. Typical value is 2 [S2]. It should be smaller than the number of observations for sparse-view reconstruction to avoid overfitting [S2].
*   **Volume Resolution:** The resolution of the density volume grid. Typical value is $512^3$ [S2]. Higher resolution slightly improves IMRC but relative method ranks remain stable [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_imrc(rays, density_field, color_field, sh_degree=2, volume_resolution=512):
    """
    Computes the Inverse Mean Residual Color (IMRC) metric.
    
    Args:
        rays: List of ray objects with .origin, .direction, and .gt_color.
        density_field: Object with .query(pos) returning density sigma.
        color_field: Object with .get_coeff(l, m) returning SH coefficients.
        sh_degree: Degree of spherical harmonics for color estimation.
        volume_resolution: Resolution of the voxel grid.
        
    Returns:
        imrc_score: Float, the IMRC score in dB.
    """
    numerator = 0.0
    denominator = 0.0
    voxel_size = 1.0 / volume_resolution
    delta_v = voxel_size / 2.0  # Half-width of a voxel [S1]

    for ray in rays:
        num_samples = 128
        ray_length = 2.0  # Assuming unit cube [-1, 1]^3
        step = ray_length / num_samples
        current_T = 1.0

        for k in range(num_samples):
            t = (k + 0.5) * step
            pos = ray.origin + t * ray.direction
            sigma = density_field.query(pos)
            F_v = sigma * step  # Integrated density for the voxel segment [S1]

            # Weight: T_{v,k} * (1 - exp(-F_v * delta_v))
            weight = current_T * (1.0 - math.exp(-F_v * delta_v))

            if weight > 1e-9:
                # Estimate color using SH basis functions [S1]
                estimated_color = sh_evaluate(ray.direction, sh_degree, color_field)
                residual = [ray.gt_color[i] - estimated_color[i] for i in range(3)]
                L_c_sq = sum(c**2 for c in residual)  # L2 norm squared

                numerator += weight * L_c_sq
                denominator += weight

            # Update transmittance for next sample
            current_T *= math.exp(-sigma * step)

    if denominator == 0:
        return float('inf')

    mse = numerator / denominator
    return -10 * math.log10(mse)

def sh_evaluate(direction, degree, color_field):
    # Standard spherical harmonics basis evaluation [G]
    x, y, z = direction
    r = math.sqrt(x*x + y*y + z*z)
    if r < 1e-8: return [0.0, 0.0, 0.0]
    x, y, z = x/r, y/r, z/r
    color = [0.0, 0.0, 0.0]
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            coeff = color_field.get_coeff(l, m)
            if l == 0:
                ylm = 0.28209479177387814
            elif l == 1:
                if m == -1: ylm = 0.4886025119029199 * y
                elif m == 0: ylm = 0.4886025119029199 * z
                else: ylm = 0.4886025119029199 * x
            elif l == 2:
                if m == -2: ylm = 1.0925484305920792 * x * y
                elif m == -1: ylm = 1.0925484305920792 * y * z
                elif m == 0: ylm = 0.9461746957575600 * (3*z*z - 1)
                elif m == 1: ylm = 1.0925484305920792 * x * z
                else: ylm = 0.5462742152960396 * (x*x - y*y)
            elif l == 3:
                if m == -3: ylm = 0.5900435899266435 * y * (3*x*x - y*y)
                elif m == -2: ylm = 2.890611442640554 * x * y * z
                elif m == -1: ylm = 0.4570457994644658 * y * (5*z*z - 1)
                elif m == 0: ylm = 0.3731763325901154 * z * (5*z*z - 3)
                elif m == 1: ylm = 0.4570457994644658 * x * (5*z*z - 1)
                elif m == 2: ylm = 1.445305721320277 * z * (x*x - y*y)
                else: ylm = 0.5900435899266435 * x * (x*x - 3*y*y)
            color = [c + coeff[i] * ylm for i, c in enumerate(color)]
    return color
```

**Edge Cases and Pitfalls:**
*   **Specular Surfaces:** The metric relies on a low-frequency color prior. It fails on purely specular surfaces or surfaces with high specular reflection (e.g., mirrors) because this prior no longer holds [S2].
*   **Empty Density Fields:** The metric produces high scores for empty density fields containing only a few points observed by a small number of cameras, incorrectly indicating good geometry [S2].
*   **Sparse Views:** If the number of observations is small, the SH degree must be decreased. The SH degree should be smaller than the number of observations [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources. Standard ray marching implementations scale linearly with the number of validation rays and samples per ray [G]. The memory complexity depends on the storage of the radiance field and the validation rays [G].

**Measured Performance:**
*   **SH Degree Sweep (DTU Dataset):** Degree 0 yields 13.60, degree 1 yields 14.54, degree 2 yields 15.64, degree 3 yields 16.28. Ranks remain stable across degrees [S2].
*   **Resolution Sweep (DTU Dataset):** $64^3$ yields 15.09, $128^3$ yields 15.45, $256^3$ yields 15.64, $512^3$ yields 15.64, $768^3$ yields 15.67. Ranks remain stable [S2].
*   **Impact of Distortion Loss:** DVGO with distortion loss improves IMRC on DTU (18.19 to 18.47), NeRF Synthetic (17.25 to 17.94), and LLFF (18.87 to 20.76) [S2].

**Strengths and Limitations:**
*   **Strengths:** Evaluates the entire density field rather than a single iso-surface, avoiding information loss from marching cubes and eliminating the need for point-cloud ground-truth [S2]. More consistent with human UserRank for geometry evaluation than PSNR [S2].
*   **Limitations:** Fails on specular surfaces [S2]. Can be misleading for sparse or empty fields [S2]. Should be combined with PSNR and SSIM to reduce evaluation bias [S2].

**When to Use:**
Use IMRC when evaluating the geometry of a radiance field in the absence of ground-truth depth or point clouds, particularly for scenes with diffuse surfaces [S2]. It is suitable for comparing methods that optimize density fields, such as those using distortion loss [S2].

**When Not to Use:**
Do not use IMRC as the sole metric. It should be combined with PSNR and SSIM [S2]. Avoid using it for scenes with significant specular reflections or mirrors [S2].

## Background
The IMRC metric was introduced to address the lack of proper quantitative metrics for evaluating the geometry of radiance fields without ground-truth [S2]. It is based on the insight that a good geometry should better recover the low-frequency color prior of the scene [S1, S2]. The metric was benchmarked on datasets such as DTU, NeRF Synthetic, and LLFF [S2]. It is often used in conjunction with other regularization techniques, such as distortion loss, to improve geometry quality [S2].

## Sources
[S1] Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method, https://doi.org/10.52202/075280-2570, fetched 2026-10-26
[S2] Evaluate Geometry of Radiance Fields with Low-Frequency Color Prior, https://doi.org/10.1609/aaai.v38i2.27938, fetched 2026-10-26
