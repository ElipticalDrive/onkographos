# SGGX-based Precomputed Convolution

Also called: SGGX-GGX convolution fit, SGGX-SG convolution fit, SGGX Convolution with SG/GGX Kernel

## Overview
This method approximates the convolution of an SGGX microflake distribution with an isotropic spherical distribution (such as a GGX microfacet distribution or a Spherical Gaussian) as another SGGX distribution sharing the same eigenvectors [S1, unofficial]. It solves the problem of efficiently computing the roughening effect of convolution in participating media by mapping the original roughness parameters to new parameters via a precomputed lookup table, avoiding expensive Monte Carlo integration at runtime [S1, unofficial]. It builds on [Convolution of Aggregated Microfacet and Surface NDF](10871-convolution-of-aggregated-microfacet-and-surface-ndf.md) [S1, unofficial].

## How it works
**Inputs:**
1. An SGGX distribution defined by eigenbasis $R = (\omega_1, \omega_2, \omega_3)$ and projected areas $\sigma(\omega_1) \le \sigma(\omega_2) \le \sigma(\omega_3)$ [S1, unofficial].
2. A target isotropic distribution $g$ (either GGX with roughness $\alpha_{ggx}$ or Spherical Gaussian with sharpness $\kappa$) [S1, unofficial].

**Outputs:**
A new SGGX distribution with the same eigenbasis $R$ but updated roughness parameters $\alpha^+ = (\alpha_x^+, \alpha_y^+)$ [S1, unofficial].

**Data Structures:**
Two precomputed 3D lookup tables (LUTs) storing the additional roughness $\alpha^+$:
1. **SGGX-GGX Mapping ($M_2$):** Resolution $50 \times 50 \times 50 \times 2$ [S1, unofficial]. Stores the additional roughness $\alpha^+$ computed from $(\alpha_x, \alpha_y, \alpha_{ggx})$ [S1, unofficial].
2. **SGGX-SG Mapping ($M_1$):** Resolution $20 \times 20 \times 20 \times 2$ [S1, unofficial]. Stores the additional roughness $\alpha^+$ computed from $(\alpha_x, \alpha_y, \kappa)$ [S1, unofficial].

**Steps:**

1. **Normalize the SGGX Matrix:** Scale the SGGX matrix $S$ by $1/\sigma^2(\omega_3)$ to obtain $S'$ [S1, unofficial]. This normalization ensures the third eigenvalue corresponds to a unit projected area, allowing the roughness parameters to be derived directly from the first two eigenvalues relative to the third [S1, unofficial].
   $$ S' = \frac{1}{\sigma^2(\omega_3)} S = (\omega_1, \omega_2, \omega_3) \begin{bmatrix} \frac{\sigma^2(\omega_1)}{\sigma^2(\omega_3)} & 0 & 0 \\ 0 & \frac{\sigma^2(\omega_2)}{\sigma^2(\omega_3)} & 0 \\ 0 & 0 & 1 \end{bmatrix} (\omega_1, \omega_2, \omega_3)^T $$
   [S1, unofficial]

2. **Extract Original Roughness Parameters:** Compute the initial roughness parameters $\alpha = (\alpha_x, \alpha_y)$ for the SGGX distribution [S1, unofficial]. These are derived from the normalized eigenvalues:
   $$ \alpha_x = \frac{\sigma(\omega_1)}{\sigma(\omega_3)} $$
   $$ \alpha_y = \frac{\sigma(\omega_2)}{\sigma(\omega_3)} $$
   [G] *(Note: The source text contains a typographical error stating $\alpha_y = \sigma(\omega_1)/\sigma(\omega_3)$; standard SGGX parameterization and the context of distinct eigenvalues require $\sigma(\omega_2)$ for $\alpha_y$ [G].)*

3. **Lookup Additional Roughness:** Depending on the target distribution $g$:
   - **For GGX:** Query the $M_2$ LUT with inputs $(\alpha_x, \alpha_y, \alpha_{ggx})$ to retrieve $\alpha^+ = M_2(\alpha, \alpha_{ggx})$ [S1, unofficial].
   - **For Spherical Gaussian:** Query the $M_1$ LUT with inputs $(\alpha_x, \alpha_y, \kappa)$ to retrieve $\alpha^+ = M_1(\alpha, \kappa)$ [S1, unofficial].
   The ground-truth convolution for fitting these mappings is computed by Monte Carlo integration with a large number of samples, and the mappings are found via nonlinear least-square fit [S1, unofficial].

4. **Construct Resulting SGGX:** The resulting distribution is $D_{sggx}(n; R, \alpha^+)$ [S1, unofficial]. The eigenbasis $R$ remains unchanged. The new projected areas are reconstructed from $\alpha^+$ and the original $\sigma(\omega_3)$ as $\sigma_1^+ = \alpha_x^+ \sigma(\omega_3)$ and $\sigma_2^+ = \alpha_y^+ \sigma(\omega_3)$, while $\sigma_3$ remains unchanged [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Precomputed lookup tables from the source's nonlinear least-square fits [S1, unofficial]
LUT_M2 = np.zeros((50, 50, 50, 2))  # SGGX-GGX mapping: resolution 50x50x50x2
LUT_M1 = np.zeros((20, 20, 20, 2))  # SGGX-SG mapping: resolution 20x20x20x2

def sggx_precomputed_convolution(S, target_type, target_param):
    """
    Approximates the convolution of an SGGX distribution with a target isotropic distribution.
    Args:
        S: 3x3 SGGX matrix.
        target_type: 'GGX' or 'SG'.
        target_param: roughness alpha_ggx for GGX, or sharpness kappa for SG.
    Returns:
        new_S: Resulting SGGX matrix.
    """
    # Step 1: Eigen decomposition and sorting
    # S = R * diag(sigma1^2, sigma2^2, sigma3^2) * R^T
    # np.linalg.eigh returns eigenvalues in ascending order, matching sigma1 <= sigma2 <= sigma3 [S1, unofficial]
    eigenvalues, R = np.linalg.eigh(S)
    sigma = np.sqrt(np.maximum(eigenvalues, 0.0))
    sigma1, sigma2, sigma3 = sigma[0], sigma[1], sigma[2]

    # Guard against degenerate zero projected area [G]
    if sigma3 == 0.0:
        raise ValueError("sigma3 must be positive for normalization.")

    # Step 2: Normalize and extract roughness parameters
    alpha_x = sigma1 / sigma3
    alpha_y = sigma2 / sigma3

    # Step 3: Lookup additional roughness alpha_plus
    if target_type == 'GGX':
        alpha_plus = trilinear_interpolate(LUT_M2, alpha_x, alpha_y, target_param)
    elif target_type == 'SG':
        alpha_plus = trilinear_interpolate(LUT_M1, alpha_x, alpha_y, target_param)
    else:
        raise ValueError("Unsupported target distribution type")

    alpha_x_plus, alpha_y_plus = alpha_plus

    # Step 4: Reconstruct the new SGGX matrix
    sigma1_new = alpha_x_plus * sigma3
    sigma2_new = alpha_y_plus * sigma3
    sigma3_new = sigma3

    diag_new = np.diag([sigma1_new**2, sigma2_new**2, sigma3_new**2])
    new_S = R @ diag_new @ R.T

    return new_S

def trilinear_interpolate(LUT, x, y, z):
    """Standard trilinear interpolation for a 3D LUT [G]."""
    x = np.clip(x, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    z = np.clip(z, 0.0, 1.0)

    Dx, Dy, Dz, _ = LUT.shape
    ix = np.floor(x * (Dx - 1)).astype(int)
    iy = np.floor(y * (Dy - 1)).astype(int)
    iz = np.floor(z * (Dz - 1)).astype(int)

    fx = x * (Dx - 1) - ix
    fy = y * (Dy - 1) - iy
    fz = z * (Dz - 1) - iz

    ix1 = np.minimum(ix + 1, Dx - 1)
    iy1 = np.minimum(iy + 1, Dy - 1)
    iz1 = np.minimum(iz + 1, Dz - 1)

    v000 = LUT[ix, iy, iz]
    v100 = LUT[ix1, iy, iz]
    v010 = LUT[ix, iy1, iz]
    v110 = LUT[ix1, iy1, iz]
    v001 = LUT[ix, iy, iz1]
    v101 = LUT[ix1, iy, iz1]
    v011 = LUT[ix, iy1, iz1]
    v111 = LUT[ix1, iy1, iz1]

    v00 = v000 * (1 - fx) + v100 * fx
    v01 = v001 * (1 - fx) + v101 * fx
    v10 = v010 * (1 - fx) + v110 * fx
    v11 = v011 * (1 - fx) + v111 * fx

    v0 = v00 * (1 - fy) + v10 * fy
    v1 = v01 * (1 - fy) + v11 * fy

    result = v0 * (1 - fz) + v1 * fz
    return result
```

**Edge Cases and Pitfalls:**
- **Precision:** The LUTs are precomputed using nonlinear least-square fits against Monte Carlo ground truth. Accuracy depends on the resolution of the LUTs [S1, unofficial]. The source provides RMSE plots to validate accuracy but does not specify a maximum error threshold [S1, unofficial].
- **Boundaries:** The method assumes the SGGX matrix is valid and the eigenvalues are sorted correctly. The normalization by $\sigma^2(\omega_3)$ requires $\sigma(\omega_3) > 0$ [G].
- **Degenerate Input:** If $\sigma(\omega_1) = \sigma(\omega_2) = \sigma(\omega_3)$, the distribution is isotropic, and the roughness parameters evaluate to $\alpha_x = \alpha_y = 1$ [G].
- **Restricted Domain:** When convolving over a restricted domain $X$, the contribution of the original distribution is clamped to black by $X$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G] Runtime is dominated by a single trilinear LUT lookup and matrix reconstruction.
- **Memory Complexity:** Requires storing two LUTs: $50^3 \times 2$ floats for SGGX-GGX and $20^3 \times 2$ floats for SGGX-SG [S1, unofficial].
- **Accuracy:** Validated against Monte Carlo ground truth. The source provides RMSE error plots for varying $\kappa$ (SGGX-SG) and $\alpha$ (SGGX-GGX) but does not give a single numerical error value [S1, unofficial].
- **Strengths:** Efficient approximation of convolution for microflake models; allows for precomputed roughening in real-time or LOD rendering [S1, unofficial].
- **Limitations:** Approximation error exists; limited to isotropic target distributions (GGX, SG); requires precomputation [S1, unofficial].

## Background
This technique is part of the ABSDF (Aggregated Bidirectional Scattering Distribution Function) framework for efficient scene appearance aggregation [S1, unofficial]. It was introduced by Yang Zhou, Tao Huang, Ravi Ramamoorthi, Pradeep Sen, and Ling-Qi Yan in their 2010 paper "Efficient Scene Appearance Aggregation for Level-of-Detail Rendering" presented at the Symposium on Interactive 3D Graphics (SI3D) [S1, unofficial]. The method leverages the properties of SGGX distributions and precomputed fits to accelerate the convolution of microflake distributions with other microfacet or spherical distributions [S1, unofficial].

## Sources
[S1] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
