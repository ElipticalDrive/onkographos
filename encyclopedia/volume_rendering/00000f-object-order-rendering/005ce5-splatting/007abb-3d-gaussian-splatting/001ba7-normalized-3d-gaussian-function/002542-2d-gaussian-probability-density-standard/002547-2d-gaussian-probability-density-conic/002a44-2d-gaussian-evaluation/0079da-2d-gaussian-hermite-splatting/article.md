# 2D Gaussian-Hermite Splatting

Also called: 2DGH, Gaussian-Hermite Splatting

## Overview
2D Gaussian-Hermite Splatting (2DGH) enhances 2D Gaussian Splatting (2DGS) by representing primitives with a Gaussian-Hermite expansion to capture high-frequency variations and sharp geometric boundaries [S1]. It solves the problem that conventional Gaussian-shaped elliptical kernels are ill-suited for modeling high-frequency variations at geometric boundaries [S1]. Unlike [2D Gaussian Evaluation (Conic)](4729-2d-gaussian-evaluation-conic.md) which approximates the integral, or [Generalized Gaussian Particles](9164-generalized-gaussian-particles.md) which may lack specific boundary resolution, 2DGH achieves enhanced anisotropic deformation capability via high-order Hermite basis functions to capture fine details and sharp discontinuous edges [S1].

## How it works
2DGH extends the 2DGS pipeline by modeling the 2D density of each primitive as a product of 1D Hermite basis functions along the principal axes of the projected covariance [S1]. This allows the primitive to represent non-Gaussian shapes with high-frequency oscillations or sharp edges by optimizing Hermite coefficients [S1].

### Inputs and Outputs
*   **Inputs:** 3D Gaussian primitives (position $\mathbf{t}$, covariance $\mathbf{\Sigma}$, opacity $\alpha$, spherical harmonics for color $\mathbf{c}$), camera parameters, and training images with ground truth RGB, depth, and normals [G].
*   **Outputs:** Rendered RGB image, depth map, and surface normals [G].

### Data Structures
The primitive stores optimizable Gaussian-Hermite coefficients $c_{mn}$ [S1] alongside standard splatting parameters [G]:
1.  **Position:** $\mathbf{t} \in \mathbb{R}^3$ [G].
2.  **Covariance:** $\mathbf{\Sigma} \in \mathbb{R}^{3 \times 3}$ (or its Cholesky factor $\mathbf{L}$) [G].
3.  **Opacity:** $\alpha \in [0, 1]$ [G].
4.  **Color:** Spherical Harmonics coefficients $\mathbf{c}$ [G].
5.  **Gaussian-Hermite Coefficients:** A set of optimizable parameters $c_{mn}$ representing the weight of the Hermite basis functions in the orthogonal directions [S1]. The maximum rank numbers in orthogonal directions are denoted as $N$ and $M$ [S1].

### Method Steps

1.  **3D to 2D Projection:**
    For each 3D Gaussian, compute the 2D covariance matrix $\mathbf{\Sigma}_{2D}$ in the camera coordinate system [G].
    $$ \mathbf{\Sigma}_{2D} = \mathbf{W}_{2 \times 3} \mathbf{\Sigma} \mathbf{W}_{2 \times 3}^T $$
    where $\mathbf{W}_{2 \times 3}$ contains the first two rows of the view matrix [G].

2.  **Gaussian-Hermite Basis Construction:**
    Instead of evaluating the standard Gaussian PDF, construct the 2D Gaussian-Hermite kernel [G]. The density is modeled as a product of 1D Hermite functions along the principal axes of the projected covariance [S1]. Let $\mathbf{u}, \mathbf{v}$ be the orthogonal directions defined by the eigenvectors of $\mathbf{\Sigma}_{2D}$ [G]. The 2D density $\rho(x, y)$ at a pixel location is approximated by:
    $$ \rho(x, y) \approx \sum_{n=0}^{N} \sum_{m=0}^{M} c_{nm} \psi_n(x') \psi_m(y') $$
    where $\psi_n$ and $\psi_m$ are Hermite basis functions along the principal axes [S1], and the Gaussian envelope normalization is applied as standard [G].

3.  **Rasterization:**
    For each pixel covered by the 2D bounding box of the Gaussian:
    a. Compute the local coordinates $(x', y')$ relative to the Gaussian center in the principal axis frame [G].
    b. Evaluate the Hermite expansion using the current coefficients $c_{nm}$ [S1].
    c. Compute the alpha value $\alpha_{pixel}$ using the opacity $\alpha$ and the evaluated density [G].

4.  **Blending:**
    Composite the colors and depths using alpha blending in front-to-back order, similar to standard volume rendering [G].

5.  **Loss Function and Optimization:**
    The total loss $\mathcal{L}$ combines RGB reconstruction, depth, and normal regularization [S1]:
    $$ \mathcal{L} = \mathcal{L}_c + \lambda_{depth} \mathcal{L}_d + \lambda_{normal} \mathcal{L}_n $$
    where:
    *   $\mathcal{L}_c$ is the RGB reconstruction loss [G].
    *   $\mathcal{L}_d$ is the depth distortion loss [S1].
    *   $\mathcal{L}_n$ is the normal consistency loss [S1].
    *   $\lambda_{normal} = 0.05$ for all datasets [S1].
    *   $\lambda_{depth} = 1000$ for the DTU dataset and $100$ for other datasets (Synthetic NeRF, Detail, Mip-NeRF 360) [S1].

    The coefficients $c_{mn}$ are optimizable parameters [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hermite_polynomial(n, x):
    """Computes the nth probabilist's Hermite polynomial H_n(x)."""
    if n == 0: return 1.0
    if n == 1: return x
    h_prev2, h_prev1 = 1.0, x
    for i in range(2, n + 1):
        h_curr = x * h_prev1 - (i - 1) * h_prev2
        h_prev2, h_prev1 = h_prev1, h_curr
    return h_prev1

def hermite_gaussian_basis(n, x):
    """Computes the normalized Hermite-Gaussian function value."""
    h_n = hermite_polynomial(n, x)
    norm_factor = 1.0 / math.sqrt((2**n) * math.factorial(n) * math.sqrt(math.pi))
    gaussian_env = math.exp(-0.5 * x**2)
    return norm_factor * h_n * gaussian_env

def evaluate_2dgh_kernel(x_prime, y_prime, coeffs_c_nm, max_rank_n, max_rank_m):
    """Evaluates the 2D Gaussian-Hermite density at local coordinates."""
    density = 0.0
    for n in range(max_rank_n + 1):
        for m in range(max_rank_m + 1):
            density += coeffs_c_nm[n][m] * hermite_gaussian_basis(n, x_prime) * hermite_gaussian_basis(m, y_prime)
    return density

def compute_eig_2x2(M):
    """Explicit eigenvalue decomposition for a 2x2 symmetric matrix."""
    a, b, c = M[0][0], M[0][1], M[1][1]
    trace = a + c
    det = a * c - b * b
    disc = trace * trace - 4 * det
    if disc < 0: disc = 0
    sqrt_disc = math.sqrt(disc)
    lam1 = (trace + sqrt_disc) / 2
    lam2 = (trace - sqrt_disc) / 2
    if abs(b) > 1e-8:
        v1 = [b, lam1 - a]
        v2 = [b, lam2 - a]
    else:
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
    def norm(v):
        l = math.sqrt(v[0]**2 + v[1]**2)
        return [v[0]/l, v[1]/l] if l > 1e-8 else [1.0, 0.0]
    return [lam1, lam2], [norm(v1), norm(v2)]

def render_2dgh(primitives, camera, image_width, image_height):
    """Renders the scene using 2DGH splatting."""
    projected_gaussians = []
    for prim in primitives:
        W = camera.view_matrix[:2, :]
        sigma_2d = [[W[0][0]*prim.sigma[0][0] + W[0][1]*prim.sigma[1][0] + W[0][2]*prim.sigma[2][0],
                     W[0][0]*prim.sigma[0][1] + W[0][1]*prim.sigma[1][1] + W[0][2]*prim.sigma[2][1]],
                    [W[1][0]*prim.sigma[0][0] + W[1][1]*prim.sigma[1][0] + W[1][2]*prim.sigma[2][0],
                     W[1][0]*prim.sigma[0][1] + W[1][1]*prim.sigma[1][1] + W[1][2]*prim.sigma[2][1]]]
        eigenvalues, eigenvectors = compute_eig_2x2(sigma_2d)
        sigma_x = math.sqrt(max(eigenvalues[0], 1e-6))
        sigma_y = math.sqrt(max(eigenvalues[1], 1e-6))
        u = eigenvectors[0]
        v = eigenvectors[1]
        center_2d = [W[0][0]*prim.position[0] + W[0][1]*prim.position[1] + W[0][2]*prim.position[2],
                     W[1][0]*prim.position[0] + W[1][1]*prim.position[1] + W[1][2]*prim.position[2]]
        depth = prim.position[2]
        bbox_h, bbox_w = 3 * sigma_y, 3 * sigma_x
        projected_gaussians.append({
            'prim': prim, 'sigma_x': sigma_x, 'sigma_y': sigma_y,
            'u': u, 'v': v, 'center_2d': center_2d, 'depth': depth,
            'bbox_h': bbox_h, 'bbox_w': bbox_w
        })

    projected_gaussians.sort(key=lambda g: g['depth'])

    out_color = [[0.0, 0.0, 0.0] for _ in range(image_height * image_width)]
    out_alpha = [0.0] * (image_height * image_width)
    out_depth = [0.0] * (image_height * image_width)

    for g in projected_gaussians:
        prim = g['prim']
        cx, cy = g['center_2d'][0], g['center_2d'][1]
        y_min, y_max = max(0, int(cy - g['bbox_h']/2)), min(image_height, int(cy + g['bbox_h']/2))
        x_min, x_max = max(0, int(cx - g['bbox_w']/2)), min(image_width, int(cx + g['bbox_w']/2))

        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                pixel_vec = [x - cx, y - cy]
                x_prime = (pixel_vec[0] * g['u'][0] + pixel_vec[1] * g['u'][1]) / g['sigma_x']
                y_prime = (pixel_vec[0] * g['v'][0] + pixel_vec[1] * g['v'][1]) / g['sigma_y']

                density = evaluate_2dgh_kernel(x_prime, y_prime, prim.coeffs_c_nm, prim.max_rank_n, prim.max_rank_m)
                alpha = prim.opacity * density

                if alpha > 0:
                    color = prim.color
                    idx = y * image_width + x
                    prev_a = out_alpha[idx]
                    blend = alpha * (1.0 - prev_a)
                    out_color[idx][0] += color[0] * blend
                    out_color[idx][1] += color[1] * blend
                    out_color[idx][2] += color[2] * blend
                    out_alpha[idx] += blend
                    out_depth[idx] = (out_depth[idx] * prev_a + g['depth'] * blend) / (prev_a + blend)

    return out_color, out_depth
```

### Parameters and Edge Cases
*   **Ranks $N, M$:** The maximum rank numbers in orthogonal directions [S1]. Higher ranks allow modeling more complex shapes but increase memory and computation [S1].
*   **Loss Weights:** $\lambda_{normal} = 0.05$; $\lambda_{depth} = 1000$ (DTU) or $100$ (others) [S1].
*   **Precision:** The use of high-order Hermite polynomials can lead to numerical instability if ranks are too high without proper normalization [G]. Implementers should ensure Hermite polynomials are computed using stable recurrence relations and normalized correctly to avoid overflow/underflow [G].
*   **Degenerate Input:** If the 2D covariance is singular (e.g., Gaussian viewed edge-on), the eigenvalues may be near zero [G]. Standard 2DGS handles this via a lower bound on the determinant or eigenvalues [G]. 2DGH inherits this requirement [G].

## Operating characteristics
*   **Time and Memory Complexity:** Memory overhead increases by approximately 10% compared to 2DGS due to the additional Hermite coefficients [S1]. Training time increases by 10-20% [S1].
*   **Measured Performance:**
    *   **Synthetic NeRF:** 2DGH achieves SSIM 0.9682, PSNR 32.9281 dB, LPIPS 0.0330, outperforming 2DGS (SSIM 0.9673, PSNR 32.7050 dB, LPIPS 0.0354) [S1]. With equal primitives, 2DGH uses 61,654 primitives and 18.525 MB memory, achieving SSIM 0.9677 and PSNR 32.851 dB, compared to 2DGS using 73,118 primitives and 18.585 MB memory [S1].
    *   **Detail Dataset:** 2DGH achieves SSIM 0.9652, PSNR 36.6202 dB, LPIPS 0.0605, outperforming 2DGS (SSIM 0.9598, PSNR 35.6287 dB, LPIPS 0.0710) [S1].
    *   **Mip-NeRF 360 (Indoor):** 2DGH achieves SSIM 0.9134, PSNR 30.127 dB, LPIPS 0.206, outperforming 2DGS (SSIM 0.9102, PSNR 30.017 dB, LPIPS 0.214) [S1].
    *   **DTU:** 2DGH achieves mean Chamfer Distance (CD) of 0.7962, outperforming 2DGS (0.8230), 2DGES (0.8192), and GOF (0.8037) [S1].
    *   **Synthetic NeRF (Geometry):** Mean CD of $2.864 \times 10^{-3}$, outperforming 2DGS ($2.955 \times 10^{-3}$) and 2DGES ($2.895 \times 10^{-3}$) [S1].
*   **Scaling:** 2DGH can reduce the number of primitives by over 15% compared to 2DGS while maintaining superior performance [S1].
*   **Strengths:** Produces sharper edges, captures high-frequency information, and provides superior geometric reconstruction, particularly in regions with rapid geometric variations and intricate surface details [S1].
*   **Limitations:** Slightly higher memory and training time [S1]. In outdoor scenes of Mip-NeRF 360, PSNR may appear lower than SSIM and LPIPS due to camera pose misalignment and local optima discrepancies [S1].

## Background
2DGH was introduced in the paper "2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features" [S1]. It builds on [2D Gaussian Evaluation](4728-2d-gaussian-evaluation.md) and [2D Gaussian Probability Density (Conic)](4729-2d-gaussian-evaluation-conic.md) by addressing their limitations in modeling high-frequency variations at geometric boundaries [S1]. Conventional Gaussian-shaped elliptical kernels are ill-suited for this, and even the GES variant fails to fully resolve boundary irregularities [S1]. 2DGH addresses this through enhanced anisotropic deformation capability achieved via high-order Hermite basis functions [S1].

## Sources
[S1] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
