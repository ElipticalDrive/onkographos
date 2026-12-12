# Analytic-Splatting

Also called: Analytic Integration for 3D Gaussian Splatting

## Overview
Analytic-Splatting is a rendering method that replaces the point-sampling of 2D Gaussians in 3D Gaussian Splatting with an analytical approximation of the integral of the Gaussian signal over the pixel window area to reduce aliasing artifacts during zooming or resolution changes [S2]. It sets itself apart from standard 3D Gaussian Splatting by integrating over the pixel domain rather than sampling at the center, and from Mip-Splatting by using a conditioned logistic approximation of the CDF instead of a Gaussian low-pass filter, thereby preserving high-frequency details that Mip-Splatting may suppress [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** For each pixel $\mathbf{u} = [u_x, u_y]^\top$, the projected 2D mean $\hat{\bm{\mu}} \in \mathbb{R}^2$, the projected 2D covariance matrix $\hat{\bm{\Sigma}} \in \mathbb{R}^{2\times2}$, the opacity $\alpha$, and the color $\mathbf{c}$ [S2].
*   **Output:** The integrated intensity $\mathcal{I}_g^{2D}(\mathbf{u})$ used in volume rendering [S2].

**Data Structures:**
The method operates on the projected 2D Gaussian parameters [S2]. The covariance matrix $\hat{\bm{\Sigma}}$ is decomposed into eigenvalues $\{\lambda_1, \lambda_2\}$ and eigenvectors $\{\mathbf{v}_1, \mathbf{v}_2\}$ [S2]. The inverse covariance is represented by coefficients $a, b, c$ where $\hat{\bm{\Sigma}}^{-1} = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$ [S2].

**Parameters:**
*   Logistic approximation coefficients: $k_1 = 1.6$ (linear term), $k_2 = 0.07$ (cubic term) [S2].

**Steps:**

1.  **Compute Inverse Covariance Coefficients:**
    Calculate the determinant $|\hat{\bm{\Sigma}}| = \hat{\Sigma}_{11}\hat{\Sigma}_{22} - \hat{\Sigma}_{12}^2$ [S2].
    $$ a = \frac{\hat{\Sigma}_{22}}{|\hat{\bm{\Sigma}}|}, \quad b = -\frac{\hat{\Sigma}_{12}}{|\hat{\bm{\Sigma}}|}, \quad c = \frac{\hat{\Sigma}_{11}}{|\hat{\bm{\Sigma}}|} $$
    [S2]

2.  **Eigenvalue Decomposition:**
    Perform eigenvalue decomposition on $\hat{\bm{\Sigma}}$ to obtain eigenvalues $\lambda_1, \lambda_2$ and corresponding unit eigenvectors $\mathbf{v}_1 = [v_{1x}, v_{1y}]^\top$, $\mathbf{v}_2 = [v_{2x}, v_{2y}]^\top$ [S2].

3.  **Transform Pixel Center to Diagonalized Coordinates:**
    Transform the pixel center $\mathbf{u}$ into the coordinate system defined by the eigenvectors, with $\hat{\bm{\mu}}$ as the origin:
    $$ \tilde{u}_x = v_{1x}(u_x - \hat{\mu}_x) + v_{1y}(u_y - \hat{\mu}_y) $$
    $$ \tilde{u}_y = v_{2x}(u_x - \hat{\mu}_x) + v_{2y}(u_y - \hat{\mu}_y) $$
    [S2]

4.  **Compute Standard Deviations:**
    $$ \sigma_1 = \sqrt{\lambda_1}, \quad \sigma_2 = \sqrt{\lambda_2} $$
    [S2]

5.  **Compute 1D Logistic CDF Approximations:**
    Define the scaled logistic function $S_\sigma(x)$ which approximates the Gaussian CDF with standard deviation $\sigma$:
    $$ S_\sigma(x) = \frac{1}{1 + \exp\left( -1.6 \cdot \frac{x}{\sigma} - 0.07 \cdot \left(\frac{x}{\sigma}\right)^3 \right)} $$
    [S2]

6.  **Compute 1D Integral Approximations:**
    Approximate the integral of the Gaussian signal over a 1-width window centered at $\tilde{u}_x$ and $\tilde{u}_y$:
    $$ \mathcal{I}_{\sigma_1} = S_{\sigma_1}\left(\tilde{u}_x + \frac{1}{2}\right) - S_{\sigma_1}\left(\tilde{u}_x - \frac{1}{2}\right) $$
    $$ \mathcal{I}_{\sigma_2} = S_{\sigma_2}\left(\tilde{u}_y + \frac{1}{2}\right) - S_{\sigma_2}\left(\tilde{u}_y - \frac{1}{2}\right) $$
    [S2]

7.  **Compute 2D Intensity Integral:**
    Combine the 1D integrals to approximate the 2D Gaussian integral over the pixel window:
    $$ \mathcal{I}_g^{2D}(\mathbf{u}) = 2\pi \sigma_1 \sigma_2 \mathcal{I}_{\sigma_1} \mathcal{I}_{\sigma_2} $$
    [S2]

8.  **Volume Rendering:**
    Use $\mathcal{I}_g^{2D}$ instead of the point-sampled Gaussian $g^{2D}$ in the alpha blending equation:
    $$ \mathbf{C}(\mathbf{u}) = \sum_{i \in N} T_i \mathcal{I}_{g-i}^{2D}(\mathbf{u}) \alpha_i \mathbf{c}_i $$
    $$ T_i = \prod_{j=1}^{i-1} \left( 1 - \mathcal{I}_{g-j}^{2D}(\mathbf{u}) \alpha_j \right) $$
    where $N$ is the set of splats sorted by depth [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytic_splatting(pixel_u, mu_hat, Sigma_hat, alpha, color):
    """
    Computes the analytic splat intensity for a single Gaussian.
    
    Args:
        pixel_u: tuple (ux, uy) - Pixel center coordinates.
        mu_hat: tuple (mu_x, mu_y) - Projected 2D mean.
        Sigma_hat: tuple (s11, s12, s22) - Projected 2D covariance matrix elements.
                   Sigma = [[s11, s12], [s12, s22]]
        alpha: float - Opacity.
        color: tuple (cr, cg, cb) - Color.
        
    Returns:
        intensity: float - The integrated intensity I_g^2D.
        color_contrib: tuple (cr, cg, cb) - Color contribution (intensity * alpha * color).
    """
    ux, uy = pixel_u
    mu_x, mu_y = mu_hat
    s11, s12, s22 = Sigma_hat
    
    # Step 1: Determinant and Inverse Coefficients
    det = s11 * s22 - s12 * s12
    if det == 0:
        return 0.0, (0.0, 0.0, 0.0) # Handle degenerate covariance
        
    # Note: Coefficients a, b, c are not explicitly needed for the eigen-decomposition path
    # used in the source, but are part of the standard 3DGS inverse representation.
    
    # Step 2: Eigenvalue Decomposition of 2x2 symmetric matrix
    # Eigenvalues of [[s11, s12], [s12, s22]]
    trace = s11 + s22
    discriminant = math.sqrt((s11 - s22)**2 + 4 * s12**2)
    lambda1 = (trace + discriminant) / 2.0
    lambda2 = (trace - discriminant) / 2.0
    
    # Ensure non-negative eigenvalues for stability
    lambda1 = max(lambda1, 1e-6)
    lambda2 = max(lambda2, 1e-6)
    
    # Eigenvectors
    # For lambda1
    if abs(s12) < 1e-8:
        if s11 >= s22:
            v1x, v1y = 1.0, 0.0
        else:
            v1x, v1y = 0.0, 1.0
    else:
        v1x = s12
        v1y = lambda1 - s11
        norm = math.sqrt(v1x**2 + v1y**2)
        v1x /= norm
        v1y /= norm
        
    # For lambda2 (orthogonal to v1)
    v2x = -v1y
    v2y = v1x
    
    # Step 3: Transform Pixel Center
    dx = ux - mu_x
    dy = uy - mu_y
    tilde_ux = v1x * dx + v1y * dy
    tilde_uy = v2x * dx + v2y * dy
    
    # Step 4: Standard Deviations
    sigma1 = math.sqrt(lambda1)
    sigma2 = math.sqrt(lambda2)
    
    # Step 5 & 6: Logistic CDF and 1D Integrals
    def logistic_cdf_approx(x, sigma):
        # S_sigma(x) = 1 / (1 + exp(-1.6 * (x/sigma) - 0.07 * (x/sigma)^3))
        scaled_x = x / sigma
        exponent = -1.6 * scaled_x - 0.07 * (scaled_x ** 3)
        return 1.0 / (1.0 + math.exp(exponent))
    
    # 1D Integrals
    # I_sigma = S_sigma(u + 0.5) - S_sigma(u - 0.5)
    i_sigma1 = logistic_cdf_approx(tilde_ux + 0.5, sigma1) - logistic_cdf_approx(tilde_ux - 0.5, sigma1)
    i_sigma2 = logistic_cdf_approx(tilde_uy + 0.5, sigma2) - logistic_cdf_approx(tilde_uy - 0.5, sigma2)
    
    # Step 7: 2D Intensity Integral
    intensity = 2.0 * math.pi * sigma1 * sigma2 * i_sigma1 * i_sigma2
    
    # Step 8: Color Contribution
    color_contrib = (intensity * alpha * color[0], 
                     intensity * alpha * color[1], 
                     intensity * alpha * color[2])
                     
    return intensity, color_contrib
```

**Gradient Computation:**
The method supports differentiable training [S1]. The gradient of the conditioned logistic function $S(x)$ with respect to $x$ is:
$$ \frac{\partial S(x)}{\partial x} = (1.6 + 0.21 \cdot x^2) S(x) [1 - S(x)] $$
[S2]
The gradient of the scaled logistic function $S_\sigma(x)$ with respect to $x$ and $\sigma$ are:
$$ \frac{\partial S_\sigma(x)}{\partial x} = \left( 1.6 + 0.21 \cdot \left(\frac{x}{\sigma}\right)^2 \right) S_\sigma\left(\frac{x}{\sigma}\right) \left[ 1 - S_\sigma\left(\frac{x}{\sigma}\right) \right] \cdot \frac{1}{\sigma} $$
$$ \frac{\partial S_\sigma(x)}{\partial \sigma} = \left( 1.6 + 0.21 \cdot \left(\frac{x}{\sigma}\right)^2 \right) S_\sigma\left(\frac{x}{\sigma}\right) \left[ 1 - S_\sigma\left(\frac{x}{\sigma}\right) \right] \cdot -\frac{x}{\sigma^2} $$
[S2]
The gradient of the 2D intensity $\mathcal{I}_g^{2D}$ with respect to the mean $\hat{\bm{\mu}}$ is:
$$ \frac{\partial \mathcal{I}_g^{2D}}{\partial \hat{\bm{\mu}}} = 2\pi \mathcal{I}_{\sigma_2} \left[ \frac{\partial S_{\sigma_1}(\tilde{u}_x + 0.5)}{\partial \tilde{u}_x} \frac{\partial \tilde{u}_x}{\partial \hat{\bm{\mu}}} - \frac{\partial S_{\sigma_1}(\tilde{u}_x - 0.5)}{\partial \tilde{u}_x} \frac{\partial \tilde{u}_x}{\partial \hat{\bm{\mu}}} \right] + 2\pi \mathcal{I}_{\sigma_1} \left[ \frac{\partial S_{\sigma_2}(\tilde{u}_y + 0.5)}{\partial \tilde{u}_y} \frac{\partial \tilde{u}_y}{\partial \hat{\bm{\mu}}} - \frac{\partial S_{\sigma_2}(\tilde{u}_y - 0.5)}{\partial \tilde{u}_y} \frac{\partial \tilde{u}_y}{\partial \hat{\bm{\mu}}} \right] $$
where $\frac{\partial \tilde{u}_x}{\partial \hat{\bm{\mu}}} = [-v_{1x}, -v_{1y}]^\top$ and $\frac{\partial \tilde{u}_y}{\partial \hat{\bm{\mu}}} = [-v_{2x}, -v_{2y}]^\top$ [S2].
The gradient with respect to eigenvalues $\lambda_1$ is:
$$ \frac{\partial \mathcal{I}_g^{2D}}{\partial \lambda_1} = \frac{\pi \mathcal{I}_{\sigma_2}}{\sqrt{\lambda_1}} \left( \left[ S_{\sigma_1}(\tilde{u}_x + 0.5) - S_{\sigma_1}(\tilde{u}_x - 0.5) \right] + \sigma_1 \left[ \frac{\partial S_{\sigma_1}(\tilde{u}_x + 0.5)}{\partial \sigma_1} - \frac{\partial S_{\sigma_1}(\tilde{u}_x - 0.5)}{\partial \sigma_1} \right] \right) $$
[S2]
The gradient with respect to eigenvector $\mathbf{v}_1$ is:
$$ \frac{\partial \mathcal{I}_g^{2D}}{\partial \mathbf{v}_1} = 2\pi \mathcal{I}_{\sigma_2} \left( \frac{\partial S_{\sigma_1}(\tilde{u}_x + 0.5)}{\partial \tilde{u}_x} - \frac{\partial S_{\sigma_1}(\tilde{u}_x - 0.5)}{\partial \tilde{u}_x} \right) \begin{bmatrix} u_x - \hat{\mu}_x \\ u_y - \hat{\mu}_y \end{bmatrix} $$
[S2]
See [Analytic-Splatting Gradient Computation](5597-analytic-splatting-gradient-computation.md) for full details [S1].

## Subtopics

### [Analytic-Splatting Gradient Computation](5597-analytic-splatting-gradient-computation.md)
Computes the exact gradient of the analytically integrated 2D Gaussian splat intensity with respect to the elements of the 2D covariance matrix. It sets itself apart by providing precise backpropagation signals for the covariance, critical for optimizing shape and orientation, using the analytic integral approximation rather than point-sampling.

## Operating characteristics
*   **Time Complexity:** The method replaces the exponential calculation of the 2D Gaussian point sample with eigenvalue decomposition, matrix-vector multiplication, and logistic function evaluations [S2]. Eigenvalue decomposition of a 2x2 matrix is constant time $O(1)$ [G]. The logistic function involves exponentials and polynomials [G]. It is more computationally expensive than standard 3DGS point sampling but cheaper than super-sampling [S2].
*   **Memory Complexity:** No additional memory structures are required beyond the standard 3DGS parameters [G].
*   **Performance:** Analytic-Splatting removes aliasing artifacts present in standard 3DGS and Mip-Splatting while preserving high-frequency details that Mip-Splatting may suppress due to its low-pass filtering nature [S2]. It is sensitive to changes in pixel footprint at different resolutions [S2].
*   **Strengths:** Anti-aliasing capability; preserves high-quality details; closed-form solution avoids Monte Carlo noise; differentiable [S2].
*   **Limitations:** Still relies on conventional density control based on spectral radius and loss gradients without shape-awareness, which can lead to loss of high-frequency details and needle-like artifacts in some scenarios [S4]. The eigenvalue decomposition adds computational overhead compared to simple point sampling [S2].

## Background
Analytic-Splatting was introduced by Zhihao Liang et al. in the paper "Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration" (arXiv:2403.11056, April 2024) [S2]. It addresses the aliasing problem in 3D Gaussian Splatting, which arises because 3DGS treats pixels as isolated points, leading to artifacts like thin Gaussians during zooming or resolution changes [S2]. The method was developed to provide a more accurate intensity response by analytically integrating the Gaussian signal over the pixel window area, using a conditioned logistic function to approximate the Gaussian CDF [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration, https://doi.org/10.1007/978-3-031-72643-9_17, fetched 2026-10-26
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S4] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
