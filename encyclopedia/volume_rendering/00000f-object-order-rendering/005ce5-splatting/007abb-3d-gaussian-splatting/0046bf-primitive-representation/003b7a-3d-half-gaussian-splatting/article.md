# 3D Half-Gaussian Splatting

Also called: 3D-HGS

## Overview
3D Half-Gaussian Splatting (3D-HGS) replaces the standard 3D Gaussian kernel with a 3D Half-Gaussian kernel to resolve shape and color discontinuities at object boundaries and texture-rich areas [S1]. It achieves state-of-the-art rendering quality without compromising speed by allowing each half of the split Gaussian to carry independent opacity values while sharing geometric parameters [S1]. Unlike 2D-GS, which switches to surface rendering, 3D-HGS retains volumetric rendering to preserve performance while accurately modeling discontinuous functions [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- Initial set of 3D Gaussians positioned at sparse points obtained via Structure-from-Motion (SfM) [S1].
- Camera parameters including the view matrix $W$ and the Jacobian of the affine approximation of the projective transformation $J$ [S1].
- Ground-truth images for loss computation [S1].

**Outputs:**
- Rendered 2D images [S1].
- Optimized primitive parameters [S1].

### Data Structures
Each 3D Half-Gaussian primitive extends the standard 3D-GS primitive layout [S1]:
- **Mean ($\boldsymbol{\mu}$):** 3D position vector $[\mu_x, \mu_y, \mu_z]^T$ [S1].
- **Covariance ($\Sigma$):** Parameterized by scaling matrix $S$ and rotation matrix $R$ in world space: $\Sigma^w = R S S^T R^T$ [S1].
- **Splitting Plane Normal ($\mathbf{n}$):** 3D vector defining the plane that bisects the Gaussian through its center [S1].
- **Opacities ($\alpha_1, \alpha_2$):** Two scalar opacity values, one assigned to each half-space defined by $\mathbf{n}$ [S1].

### Numbered Steps

1.  **Initialization:** Initialize 3D Half-Gaussians at sparse SfM points [S1]. Set initial opacity to 0.02 for each half [S1].
2.  **Parameterization:** Define $\boldsymbol{\mu}$, $S$, $R$, $\mathbf{n}$, and $\alpha_1, \alpha_2$ for each kernel [S1].
3.  **Covariance Transformation (Pre-computation):** Approximate the splitting plane by computing a transformed covariance matrix $\sigma$ for a smaller circumscribing ellipsoid with a shortened third axis aligned with $\mathbf{n}$ [S1]. Execute this every 5000 iterations [S1]:
    - Normalize $\mathbf{n} \leftarrow \mathbf{n}/\|\mathbf{n}\|$ [S1].
    - Compute basis vectors $v_1, v_2$:
        - If $n_x = 0$ and $n_y = 0$, set $v_1 = (1, 0, 0)$ and $v_2 = (0, 1, 0)$ [S1].
        - Else, $v_1 \leftarrow (n_y, -n_x, 0)/\|(n_y, -n_x, 0)\|$ and $v_2 \leftarrow \mathbf{n} \times v_1/\|\mathbf{n} \times v_1\|$ [S1].
    - Construct basis matrix $basis \leftarrow [v_1, v_2, \mathbf{n}]$ (column concatenation) [S1].
    - Transform covariance: $cov \leftarrow basis^T \cdot \Sigma \cdot basis$ [S1].
    - Compute transformed components:
        - $a' \leftarrow cov[0, 0] - \frac{cov[0,2]^2}{cov[2,2]}$ [S1].
        - $b' \leftarrow cov[0, 1] - \frac{cov[0, 2] cov[1, 2]}{cov[2, 2]}$ [S1].
        - $c' \leftarrow cov[1, 1] - \frac{cov[1, 2] cov[1, 2]}{cov[2, 2]}$ [S1].
    - Construct new covariance $\sigma$ in basis frame:
        $$ \sigma = \begin{bmatrix} a' & b' & 0 \\ b' & c' & 0 \\ 0 & 0 & \min(a', c')/100 \end{bmatrix} $$ [S1].
    - Transform back: $\sigma \leftarrow basis \cdot \sigma \cdot basis^T$ [S1].
4.  **Rasterization:** Map 3D Half-Gaussians to 2D images via GPU tile-based rasterization [S1].
    - Project covariance to camera space: $\Sigma = J W \Sigma^w W^T J^T$ [S1].
    - Partition $\Sigma$ as:
        $$ \Sigma = \begin{bmatrix} \Sigma_{xx} & \Sigma_{xz} \\ \Sigma_{zx} & \sigma_{zz} \end{bmatrix} $$
        where $\Sigma_{xx}$ is $2 \times 2$, $\Sigma_{xz}$ is $2 \times 1$, $\Sigma_{zx}$ is $1 \times 2$, and $\sigma_{zz}$ is scalar [S1].
    - Compute conditional mean and variance:
        - $\mu_{z|xy} = \Sigma_{zx} \Sigma_{xx}^{-1} \begin{bmatrix} x \\ y \end{bmatrix}$ [S1].
        - $\sigma_{zz|xy} = \sigma_{zz} - \Sigma_{zx} \Sigma_{xx}^{-1} \Sigma_{xz}$ [S1].
    - Compute the 2D projected density using the complementary error function ($\operatorname{erfc}$):
        $$ \int_{\mathbf{n}^T \mathbf{x} \geq 0} HG_{\Sigma}(\mathbf{x}) dz = \hat{G}_{\Sigma}(\hat{\mathbf{x}} - \hat{\mu}) \frac{1}{2} \operatorname{erfc} \left( - \frac{([n_1 \ n_2] / n_3 + \Sigma_{zx} \Sigma_{xx}^{-1}) \begin{bmatrix} x \\ y \end{bmatrix}}{\sqrt{2 (\sigma_{zz} - \Sigma_{zx} \Sigma_{xx}^{-1} \Sigma_{xz})}} \right) $$ [S1].
        where $\hat{G}_{\Sigma}$ is the 2D Gaussian component [S1].
    - Use the precomputed $\sigma$ to determine the inner boundary for splitting, combined with the outer boundary from the original Gaussian, to partition into two halves [S1].
5.  **Optimization:** Optimize parameters ($\boldsymbol{\mu}, S, R, \mathbf{n}, \alpha_1, \alpha_2$) against a loss function on rendered vs. ground-truth images [S1].
    - Learning rate for $\mathbf{n}$ is 0.003 [S1].
    - Learning rates for opacity and $\mathbf{n}$ are reduced by a factor of 1.4 progressively [S1].
    - Perform adaptive kernel density adjustment (pruning and adding) using an opacity threshold of 0.01 [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def normalize(v):
    return v / np.linalg.norm(v)

def compute_covariance_transformation(Sigma, n):
    """
    Computes the transformed covariance matrix sigma for the circumscribing ellipsoid.
    Sigma: 3x3 covariance matrix of the original Gaussian.
    n: 3D normal vector of the splitting plane.
    Returns: 3x3 transformed covariance matrix sigma.
    """
    # Normalize normal vector
    n = normalize(n)
    
    # Compute basis vectors v1, v2
    if n[0] == 0 and n[1] == 0:
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
    else:
        v1 = normalize(np.array([n[1], -n[0], 0.0]))
        v2 = normalize(np.cross(n, v1))
    
    # Construct basis matrix (columns are v1, v2, n)
    basis = np.column_stack((v1, v2, n))
    
    # Transform covariance to basis frame
    cov = basis.T @ Sigma @ basis
    
    # Guard against division by zero if extent along normal is zero [G]
    cov_22 = max(cov[2, 2], 1e-6)
    
    # Compute transformed components
    a_prime = cov[0, 0] - (cov[0, 2]**2) / cov_22
    b_prime = cov[0, 1] - (cov[0, 2] * cov[1, 2]) / cov_22
    c_prime = cov[1, 1] - (cov[1, 2]**2) / cov_22
    
    # Construct new covariance in basis frame
    sigma_basis = np.array([
        [a_prime, b_prime, 0.0],
        [b_prime, c_prime, 0.0],
        [0.0, 0.0, min(a_prime, c_prime) / 100.0]
    ])
    
    # Transform back to world/camera frame
    sigma = basis @ sigma_basis @ basis.T
    
    return sigma

def project_half_gaussian(Sigma, n, x, y):
    """
    Computes the 2D projected density of a 3D Half-Gaussian at screen coordinates (x, y).
    Sigma: 3x3 covariance matrix in camera space.
    n: 3D normal vector of the splitting plane in camera space.
    x, y: Screen coordinates.
    Returns: Projected density value.
    """
    # Partition Sigma
    Sigma_xx = Sigma[:2, :2]
    Sigma_xz = Sigma[:2, 2]
    Sigma_zx = Sigma[2, :2]
    sigma_zz = Sigma[2, 2]
    
    # Compute conditional mean and variance
    Sigma_xx_inv = np.linalg.inv(Sigma_xx)
    mu_z_xy = Sigma_zx @ Sigma_xx_inv @ np.array([x, y])
    sigma_zz_xy = sigma_zz - Sigma_zx @ Sigma_xx_inv @ Sigma_xz
    
    # Compute 2D Gaussian component G_hat
    xy_vec = np.array([x, y])
    exponent_2d = -0.5 * xy_vec @ Sigma_xx_inv @ xy_vec
    G_hat = np.exp(exponent_2d)
    
    # Compute erfc argument
    if n[2] == 0:
        raise ValueError("n3 should not be zero for standard projection")
        
    term1 = np.array([n[0], n[1]]) / n[2]
    term2 = Sigma_zx @ Sigma_xx_inv
    arg_numerator = (term1 + term2) @ xy_vec
    
    arg_denominator = np.sqrt(2 * sigma_zz_xy)
    erfc_arg = -arg_numerator / arg_denominator
    
    # Compute erfc using standard library [G]
    erfc_val = 0.5 * math.erfc(erfc_arg)
    
    # Final density
    density = G_hat * erfc_val
    
    return density
```

### Parameters
- **Normal vector learning rate:** 0.003 [S1].
- **Opacity threshold for densification/pruning:** 0.01 [S1].
- **Initial opacity value for half-Gaussians:** 0.02 [S1].
- **Learning rate reduction factor for opacity and normal vector:** 1.4 [S1].
- **Covariance transformation frequency:** Every 5000 iterations [S1].

### Edge Cases and Pitfalls
- **Normal Vector Orientation:** The splitting plane normal $\mathbf{n}$ defines the active half-space [S1].
- **Numerical Stability:** The covariance transformation divides by $cov[2,2]$; a small epsilon guard is required to prevent division by zero when the Gaussian has negligible extent along the normal [G].

## Operating characteristics
- **Time Complexity:** Comparable to standard 3D-GS due to efficient tile-based rasterization and precomputed splitting plane approximation [S1].
- **Memory Complexity:** Slightly higher than 3D-GS due to the additional $\mathbf{n}, \alpha_1, \alpha_2$ parameters per primitive [S1].
- **Measured Performance:** Achieves state-of-the-art PSNR on MipNeRF-360, Tanks&Temples, and Deep Blending datasets with similar or better rendering speed than 3D-GS [S1].
- **Strengths:** Mitigates Gibbs oscillatory effect, better fits vertical discontinuities, and captures higher-frequency components [S1].
- **Limitations:** Requires optimization of additional parameters, increasing training complexity [S1].

## Background
3D Half-Gaussian Splatting was introduced in CVPR 2025 by Haolin Li et al. [S1]. It addresses the limitations of 3D Gaussian Splatting in modeling discontinuous functions, which are common in 3D scenes at edges, corners, and texture-rich areas [S1]. The method builds on the principles of 3D-GS but replaces the reconstruction kernel with a 3D Half-Gaussian [S1].

## Sources
[S1] 3D-HGS: 3D Half-Gaussian Splatting*, https://doi.org/10.1109/cvpr52734.2025.01027, fetched 2026-10-30
