# 3D Half-Gaussian Splatting Covariance Transformation and Regularization

Also called: 3D-HGS

## Overview
This method regularizes 3D Gaussian covariance matrices to enforce a half-ellipsoid geometry aligned with surface normals, modeling sharp transitions between object surfaces and empty space [S1]. It differs from standard 3D Gaussian Splatting [3D Gaussian Splatting](3D-Gaussian-Splatting.md) by modifying the covariance tensor to penalize volume extending behind the surface, thereby reducing noise and dust artifacts [S1]. Unlike spectral or depth-based regularizers, it enforces geometric priors directly through algebraic covariance transformation [S1].

## How it works
The method transforms the standard 3D Gaussian covariance matrix $\Sigma$ into a local basis defined by the surface normal, modifies the diagonal and off-diagonal elements to enforce a half-ellipsoid shape, and transforms it back to world space [S1]. This transformation is applied periodically during training [S1].

**Inputs:**
- $\Sigma$: The $3 \times 3$ symmetric positive-definite covariance matrix of a 3D Gaussian kernel.
- $n$: The surface normal vector at the Gaussian's center, assumed to be normalized ($\|n\|=1$).

**Outputs:**
- $\sigma$: The regularized $3 \times 3$ covariance matrix representing a half-Gaussian.

**Data Structures:**
- `basis`: A $3 \times 3$ matrix where columns are the orthonormal vectors $v_1, v_2, n$.
- `cov`: A $3 \times 3$ matrix representing $\Sigma$ in the local basis.
- `sigma`: A $3 \times 3$ matrix representing the regularized covariance in the local basis.

**Parameters:**
- `iteration_step`: The regularization is applied every 5000 iterations [S1].
- `opacity_threshold_densify_prune`: Increased to 0.01 to eliminate noise [S1].
- `opacity_reset_half_gaussian`: Set to 0.02 for half-Gaussians [S1].

**Algorithm:**

1.  **Construct Local Basis:**
    Normalize $n$: $n \leftarrow n/\|n\|$ [S1].
    If $n_x = 0$ and $n_y = 0$ (i.e., $n$ is parallel to the z-axis):
    $$v_1 \leftarrow (1, 0, 0), \quad v_2 \leftarrow (0, 1, 0)$$
    Else:
    $$v_1 \leftarrow \frac{(n_y, -n_x, 0)}{\|(n_y, -n_x, 0)\|}, \quad v_2 \leftarrow \frac{n \times v_1}{\|n \times v_1\|}$$
    Construct the basis matrix `basis` by concatenating these vectors as columns: `basis` $= [v_1, v_2, n]$ [S1].

2.  **Transform to Local Basis:**
    Project the world-space covariance $\Sigma$ into the local basis: `cov` $= \text{basis}^T \cdot \Sigma \cdot \text{basis}$ [S1].

3.  **Compute Modified Diagonal/Off-Diagonal Terms:**
    Calculate the Schur-complement-like modifications for the top-left $2 \times 2$ block, accounting for the coupling with the normal direction ($z$-axis in local space):
    $$a' \leftarrow \text{cov}[0,0] - \frac{\text{cov}[0,2]^2}{\text{cov}[2,2]}$$
    $$b' \leftarrow \text{cov}[0,1] - \frac{\text{cov}[0,2] \cdot \text{cov}[1,2]}{\text{cov}[2,2]}$$
    $$c' \leftarrow \text{cov}[1,1] - \frac{\text{cov}[1,2]^2}{\text{cov}[2,2]}$$ [S1].

4.  **Construct Regularized Local Covariance:**
    Create the new local covariance matrix $\sigma$ with the following structure:
    $$\sigma \leftarrow \begin{bmatrix} a' & b' & 0 \\ b' & c' & 0 \\ 0 & 0 & \frac{\min(a', c')}{100} \end{bmatrix}$$ [S1].
    The off-diagonal terms connecting the tangent plane ($x,y$) to the normal ($z$) are set to 0 [S1]. The normal component's variance is heavily penalized (divided by 100) to flatten the ellipsoid along the surface normal, enforcing the "half" geometry [S1].

5.  **Transform Back to World Space:**
    $$\sigma \leftarrow \text{basis} \cdot \sigma \cdot \text{basis}^T$$ [S1].

6.  **Application Schedule:**
    This transformation is performed every 5000 training iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def regularize_covariance(cov_world: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """
    Transforms a 3D Gaussian covariance matrix into a half-Gaussian 
    aligned with the surface normal.
    
    Args:
        cov_world: 3x3 symmetric covariance matrix in world space.
        normal: 3D normal vector (assumed normalized).
        
    Returns:
        sigma: 3x3 regularized covariance matrix in world space.
    """
    # 1. Normalize normal
    n = normal / np.linalg.norm(normal)
    
    # 2. Construct basis vectors v1, v2
    if n[0] == 0 and n[1] == 0:
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
    else:
        v1_raw = np.array([n[1], -n[0], 0.0])
        v1 = v1_raw / np.linalg.norm(v1_raw)
        v2_raw = np.cross(n, v1)
        v2 = v2_raw / np.linalg.norm(v2_raw)
        
    # 3. Construct basis matrix B (columns are v1, v2, n)
    B = np.column_stack((v1, v2, n))
    
    # 4. Transform covariance to local basis
    cov_local = B.T @ cov_world @ B
    
    # 5. Compute modified terms
    cov_zz = cov_local[2, 2]
    if cov_zz == 0:
        cov_zz = 1e-8  # [G] Guard against degenerate case
        
    a_prime = cov_local[0, 0] - (cov_local[0, 2]**2) / cov_zz
    b_prime = cov_local[0, 1] - (cov_local[0, 2] * cov_local[1, 2]) / cov_zz
    c_prime = cov_local[1, 1] - (cov_local[1, 2]**2) / cov_zz
    
    # 6. Construct regularized local covariance
    sigma_zz = min(a_prime, c_prime) / 100.0
    
    sigma_local = np.array([
        [a_prime, b_prime, 0.0],
        [b_prime, c_prime, 0.0],
        [0.0, 0.0, sigma_zz]
    ])
    
    # 7. Transform back to world space
    sigma = B @ sigma_local @ B.T
    
    return sigma
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $\text{cov}_{2,2}$ (the variance along the normal in local space) is zero or near-zero, the division in step 3 will fail. A small epsilon should be added [G].
- **Degenerate Normals:** If the normal vector is zero, normalization fails. This implies the Gaussian has no associated surface geometry, which should be handled by skipping regularization or using a default orientation [G].
- **Precision:** The subtraction in $a', b', c'$ can lead to loss of precision if $\text{cov}_{0,2}$ is large relative to $\text{cov}_{2,2}$. Ensure floating-point stability [G].

## Operating characteristics
- **Time Complexity:** The transformation involves fixed-size matrix multiplications ($3 \times 3$) and vector operations, which is $O(1)$ per Gaussian [G]. It is applied only every 5000 iterations, making the per-frame overhead negligible during rendering [S1].
- **Memory Complexity:** Not given in the sources [G].
- **Performance:** On the Mip-NeRF 360 dataset, 3D-HGS with an Efficient Rasterizer achieves 125 FPS and 29.66 PSNR using 3.8M kernels [S1]. On Tank & Dengin, it achieves 160 FPS and 24.45 PSNR using 1.8M kernels [S1]. On Tank & Blending, it achieves 126 FPS and 29.76 PSNR using 2.6M kernels [S1].
- **Strengths:** Consistently outperforms original 3D Gaussian Splatting across all metrics on evaluated datasets [S1]. The adjusted opacity thresholds (0.01 for densification/pruning, 0.02 for half-Gaussians) help eliminate dust and noise, leading to cleaner representations [S1].
- **Limitations:** Requires surface normals, which may not be available for all scenes without additional estimation steps [G]. The method is evaluated against Scaffold, mip-splatting, and MCMC architectures, showing superiority over these as well [S1].

## Background
The method originates from the paper "3D-HGS: 3D Half-Gaussian Splatting" [S1]. It was developed to address the issue of "floating" geometry and noise in 3D Gaussian Splatting by enforcing a half-ellipsoid shape aligned with surface normals [S1]. The splitting planes used in this method generally align well with scene surface normals, effectively modeling sharp transitions between object surfaces and empty space [S1].

## Sources
[S1] 3D-HGS: 3D Half-Gaussian Splatting*, https://doi.org/10.1109/cvpr52734.2025.01027, fetched 2026-10-30
