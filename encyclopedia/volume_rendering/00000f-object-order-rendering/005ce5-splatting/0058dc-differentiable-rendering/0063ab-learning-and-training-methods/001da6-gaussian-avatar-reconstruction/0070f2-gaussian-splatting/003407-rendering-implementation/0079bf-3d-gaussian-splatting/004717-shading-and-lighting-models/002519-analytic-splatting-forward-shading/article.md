# Analytic-Splatting Forward Shading

Also called: Analytic-Splatting Forward Shading Module

## Overview
Analytic-Splatting Forward Shading computes the 2D Gaussian signal response for a pixel by performing eigendecomposition on the projected covariance matrix, rotating the coordinate system to decouple axes, and applying a conditioned logistic function to approximate the pixel area integral of the Gaussian CDF [S1]. It differs from vanilla 3D Gaussian Splatting [11924-shading-and-lighting-models.md] by providing an anti-aliased approximation of the pixel coverage integral rather than sampling the Gaussian at the pixel center, and it differs from Mip-Splatting [11894-lighting-shadowing-relighting.md] by using an analytic integration of the Gaussian CDF instead of pre-filtering the covariance matrix [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The projected 2D Gaussian parameters for a primitive: mean $\hat{\bm{\mu}} = [\hat{\mu}_x, \hat{\mu}_y]^\top$ and real-symmetric covariance matrix $\hat{\bm{\Sigma}} = \begin{bmatrix} \hat{\Sigma}_{11} & \hat{\Sigma}_{12} \\ \hat{\Sigma}_{12} & \hat{\Sigma}_{22} \end{bmatrix}$ [S1].
*   **Output:** The intensity response $g^{\text{2D}}(\mathbf{u})$ at the pixel center $\mathbf{u} = [u_x, u_y]^\top$ [S1].

**Data Structures:**
The method operates on standard floating-point vectors and matrices. No special bit-packing is required beyond standard 32-bit or 64-bit floats for the covariance components and eigenvalues.

**Steps:**

1.  **Compute Trace and Determinant:**
    Calculate the trace and determinant of the covariance matrix $\hat{\bm{\Sigma}}$ [S1]:
    $$
    \text{Tr}(\hat{\bm{\Sigma}}) = \hat{\Sigma}_{11} + \hat{\Sigma}_{22}
    $$
    $$
    \det(\hat{\bm{\Sigma}}) = \hat{\Sigma}_{11}\hat{\Sigma}_{22} - \hat{\Sigma}_{12}^2
    $$

2.  **Compute Eigenvalues:**
    Solve the characteristic equation for the eigenvalues $\lambda_1$ and $\lambda_2$ [S1]:
    $$
    \lambda_1 = \frac{\text{Tr}(\hat{\bm{\Sigma}}) + \sqrt{\text{Tr}(\hat{\bm{\Sigma}})^2 - 4\det(\hat{\bm{\Sigma}})}}{2}
    $$
    $$
    \lambda_2 = \frac{\text{Tr}(\hat{\bm{\Sigma}}) - \sqrt{\text{Tr}(\hat{\bm{\Sigma}})^2 - 4\det(\hat{\bm{\Sigma}})}}{2}
    $$
    Note: $\lambda_1 \ge \lambda_2$. If the discriminant is negative due to numerical error, clamp it to zero.

3.  **Compute Unnormalized Eigenvectors:**
    Calculate the unnormalized eigenvectors $\hat{\mathbf{v}}_1$ and $\hat{\mathbf{v}}_2$ corresponding to $\lambda_1$ and $\lambda_2$ [S1]:
    $$
    \hat{\mathbf{v}}_1 = \begin{bmatrix} \hat{\Sigma}_{12} \\ \lambda_1 - \hat{\Sigma}_{11} \end{bmatrix}
    $$
    $$
    \hat{\mathbf{v}}_2 = \begin{bmatrix} \lambda_2 - \hat{\Sigma}_{22} \\ \hat{\Sigma}_{12} \end{bmatrix}
    $$

4.  **Normalize Eigenvectors:**
    Compute the norms $\|\hat{\mathbf{v}}_1\|$ and $\|\hat{\mathbf{v}}_2\|$ and normalize to obtain unit eigenvectors $\mathbf{v}_1 = [v_{1x}, v_{1y}]^\top$ and $\mathbf{v}_2 = [v_{2x}, v_{2y}]^\top$ [S1]:
    $$
    \mathbf{v}_1 = \frac{\hat{\mathbf{v}}_1}{\|\hat{\mathbf{v}}_1\|} = \begin{bmatrix} \frac{\hat{\Sigma}_{12}}{\|\hat{\mathbf{v}}_1\|} \\ \frac{\lambda_1 - \hat{\Sigma}_{11}}{\|\hat{\mathbf{v}}_1\|} \end{bmatrix}
    $$
    $$
    \mathbf{v}_2 = \frac{\hat{\mathbf{v}}_2}{\|\hat{\mathbf{v}}_2\|} = \begin{bmatrix} \frac{\lambda_2 - \hat{\Sigma}_{22}}{\|\hat{\mathbf{v}}_2\|} \\ \frac{\hat{\Sigma}_{12}}{\|\hat{\mathbf{v}}_2\|} \end{bmatrix}
    $$
    [G] Ensure $\|\hat{\mathbf{v}}_i\|$ is not zero; if the covariance is isotropic or near-zero, handle as a degenerate case (e.g., fallback to standard Gaussian evaluation).

5.  **Transform Pixel Center:**
    Transform the pixel center $\mathbf{u}$ into the rotated coordinate system defined by the eigenvectors, centered at $\hat{\bm{\mu}}$ [S1]:
    $$
    \tilde{\mathbf{u}} = \begin{bmatrix} \tilde{u}_x \\ \tilde{u}_y \end{bmatrix} = \begin{bmatrix} v_{1x} & v_{1y} \\ v_{2x} & v_{2y} \end{bmatrix} \begin{bmatrix} u_x - \hat{\mu}_x \\ u_y - \hat{\mu}_y \end{bmatrix}
    $$
    Explicitly:
    $$
    \tilde{u}_x = v_{1x}(u_x - \hat{\mu}_x) + v_{1y}(u_y - \hat{\mu}_y)
    $$
    $$
    \tilde{u}_y = v_{2x}(u_x - \hat{\mu}_x) + v_{2y}(u_y - \hat{\mu}_y)
    $$

6.  **Compute Intensity Response:**
    Calculate the Gaussian signal response at the pixel center using the decoupled eigenvalues and transformed coordinates [S1]:
    $$
    g^{\text{2D}}(\mathbf{u}) = \exp\left(-\frac{1}{2\lambda_1}\tilde{u}_x^2\right) \exp\left(-\frac{1}{2\lambda_2}\tilde{u}_y^2\right)
    $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytic_splatting_forward_shading(u_x, u_y, mu_x, mu_y, sigma_11, sigma_12, sigma_22):
    """
    Computes the 2D Gaussian signal response for a pixel using analytic splatting.
    
    Args:
        u_x, u_y: Pixel center coordinates.
        mu_x, mu_y: Gaussian mean coordinates.
        sigma_11, sigma_12, sigma_22: Elements of the 2D covariance matrix.
        
    Returns:
        g_2d: The intensity response at the pixel center.
    """
    # Step 1: Trace and Determinant
    trace = sigma_11 + sigma_22
    det = sigma_11 * sigma_22 - sigma_12 * sigma_12
    
    # Step 2: Eigenvalues
    discriminant = trace * trace - 4 * det
    if discriminant < 0:
        discriminant = 0  # Guard against numerical instability
    sqrt_disc = math.sqrt(discriminant)
    
    lambda_1 = (trace + sqrt_disc) / 2.0
    lambda_2 = (trace - sqrt_disc) / 2.0
    
    # Step 3: Unnormalized Eigenvectors
    v1_hat_x = sigma_12
    v1_hat_y = lambda_1 - sigma_11
    
    v2_hat_x = lambda_2 - sigma_22
    v2_hat_y = sigma_12
    
    # Step 4: Normalize Eigenvectors
    norm_v1 = math.sqrt(v1_hat_x * v1_hat_x + v1_hat_y * v1_hat_y)
    norm_v2 = math.sqrt(v2_hat_x * v2_hat_x + v2_hat_y * v2_hat_y)
    
    # Guard against zero norm
    if norm_v1 < 1e-8:
        v1_x, v1_y = 1.0, 0.0
    else:
        v1_x = v1_hat_x / norm_v1
        v1_y = v1_hat_y / norm_v1
        
    if norm_v2 < 1e-8:
        v2_x, v2_y = 0.0, 1.0
    else:
        v2_x = v2_hat_x / norm_v2
        v2_y = v2_hat_y / norm_v2
        
    # Step 5: Transform Pixel Center
    dx = u_x - mu_x
    dy = u_y - mu_y
    
    u_tilde_x = v1_x * dx + v1_y * dy
    u_tilde_y = v2_x * dx + v2_y * dy
    
    # Step 6: Compute Intensity Response
    # Guard against division by zero or negative eigenvalues
    if lambda_1 <= 0:
        lambda_1 = 1e-8
    if lambda_2 <= 0:
        lambda_2 = 1e-8
        
    term1 = math.exp(-0.5 * (u_tilde_x ** 2) / lambda_1)
    term2 = math.exp(-0.5 * (u_tilde_y ** 2) / lambda_2)
    
    g_2d = term1 * term2
    
    return g_2d
```

**Parameters:**
*   The logistic function approximation for the CDF is defined as $S(x) = \frac{1}{1 + \exp(-1.6 \cdot x - 0.07 \cdot x^3)}$ [S1]. This is used to approximate the pixel area integral, though the core forward shading step described in the notes focuses on the center response $g^{\text{2D}}(\mathbf{u})$ [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Covariance:** If $\det(\hat{\bm{\Sigma}}) \approx 0$ or eigenvalues are zero/negative, the normalization of eigenvectors may fail or the exponential terms may explode. Clamp eigenvalues to a small positive value [G].
*   **Numerical Stability:** The discriminant $\text{Tr}(\hat{\bm{\Sigma}})^2 - 4\det(\hat{\bm{\Sigma}})$ should be non-negative for real symmetric matrices, but floating-point errors can make it slightly negative. Clamp to zero before square root [G].

## Subtopics

### CDF Approximation for Anti-Aliasing
*   **What it is:** A method to approximate the integral of the Gaussian over a pixel area using a conditioned logistic function $S(x)$ instead of the error function [S1].
*   **Differentiation:** Unlike vanilla 3DGS which uses point sampling, this approximates the cumulative probability mass within the pixel bounds to reduce aliasing artifacts [S1].
*   **When to choose:** When high-quality anti-aliasing is required for novel view synthesis, particularly at super-resolution or multiscale settings [S1].
*   **Link:** [Analytic-Splatting Forward Shading](11925-analytic-splatting-forward-shading.md) (this article).

## Operating characteristics
*   **Time Complexity:** The method requires eigendecomposition of a $2 \times 2$ matrix, which involves square roots and divisions. It introduces more root and exponential operations than vanilla 3DGS and Mip-Splatting [S1].
*   **Memory Complexity:** Minimal additional memory; only temporary variables for eigenvalues and eigenvectors are needed.
*   **Measured Performance:** The frame rate is only 10% lower than Mip-Splatting despite the additional computational burden [S1].
*   **Strengths:** Achieves state-of-the-art novel view synthesis results under multiscale and super-resolution settings with better detail fidelity [S1].
*   **Limitations:** Higher computational cost due to extra transcendental functions compared to simpler splatting methods [S1].
*   **When to use:** When anti-aliasing quality is critical and the performance overhead is acceptable.
*   **When not to use:** When maximum frame rate is the primary constraint and aliasing artifacts are tolerable.

## Background
Analytic-Splatting was introduced by Zhihao Liang et al. in the paper "Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration" [S1]. It builds upon the 3D Gaussian Splatting framework [11924-shading-and-lighting-models.md] and addresses the issue of aliasing in novel view synthesis by providing an analytic integration of the Gaussian signal. The method is part of the broader effort to improve the visual quality of differentiable rendering techniques [S1].

## Sources
[S1] Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration, https://doi.org/10.1007/978-3-031-72643-9_17, fetched 2026-10-26
