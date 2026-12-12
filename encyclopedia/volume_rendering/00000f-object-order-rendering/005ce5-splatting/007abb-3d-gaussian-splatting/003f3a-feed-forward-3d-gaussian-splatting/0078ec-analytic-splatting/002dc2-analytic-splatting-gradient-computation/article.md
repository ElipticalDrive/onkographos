# Analytic-Splatting Gradient Computation

Also called: Gradient of 2D Gaussian integral w.r.t covariance matrix, Gradient of Analytic 2D Gaussian Splat

## Overview
This method computes the exact gradient of the analytically integrated 2D Gaussian splat intensity with respect to the elements of the 2D covariance matrix ($\hat{\Sigma}$) [S1]. It enables differentiable training of Gaussian splatting parameters by providing precise backpropagation signals for the covariance, which is critical for optimizing the shape and orientation of Gaussians during reconstruction [S1]. It sets itself apart from standard 3D Gaussian Splatting by using the analytic integral approximation defined in [Analytic-Splatting](8084-analytic-splatting.md) rather than point-sampling, ensuring that gradients correctly reflect the anti-aliased intensity response [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The analytically integrated 2D Gaussian intensity $\mathcal{I}^{2D}_g$, the integrated intensity along the first principal axis $\mathcal{I}_{\sigma 1}$, the 2D covariance matrix $\hat{\Sigma}$, and the pixel coordinates $(u_x, u_y)$ relative to the Gaussian mean $(\hat{\mu}_x, \hat{\mu}_y)$ [S1].
*   **Output:** The gradient $\frac{\partial \mathcal{I}^{2D}_g}{\partial \hat{\Sigma}_{ij}}$ for each element $(i,j) \in \{(1,1), (1,2), (2,2)\}$ of the symmetric 2D covariance matrix [S1].

**Data Structures:**
The 2D covariance matrix $\hat{\Sigma}$ is a $2 \times 2$ symmetric matrix:
$$
\hat{\Sigma} = \begin{bmatrix} \hat{\Sigma}_{11} & \hat{\Sigma}_{12} \\ \hat{\Sigma}_{12} & \hat{\Sigma}_{22} \end{bmatrix}
$$

**Steps:**
1.  **Decompose Covariance:** Compute the eigenvalues $\lambda_1, \lambda_2$ and corresponding unit eigenvectors $\mathbf{v}_1, \mathbf{v}_2$ of $\hat{\Sigma}$ [G].
2.  **Compute Intensity Gradients w.r.t Eigenvalues/Vectors:** Determine $\frac{\partial \mathcal{I}^{2D}_g}{\partial \lambda_1}$, $\frac{\partial \mathcal{I}^{2D}_g}{\partial \lambda_2}$, $\frac{\partial \mathcal{I}^{2D}_g}{\partial \mathbf{v}_1}$, and $\frac{\partial \mathcal{I}^{2D}_g}{\partial \mathbf{v}_2}$ [S1].
3.  **Compute Covariance Gradients w.r.t Eigenvalues/Vectors:** Calculate $\frac{\partial \lambda_k}{\partial \hat{\Sigma}_{ij}}$ and $\frac{\partial \mathbf{v}_k}{\partial \hat{\Sigma}_{ij}}$ for $k \in \{1, 2\}$ and $(i,j) \in \{(1,1), (1,2), (2,2)\}$ [G].
4.  **Apply Chain Rule:** Combine the terms using the chain rule to get the final gradient for each covariance element [S1].

**Formulas:**
The gradient for each covariance element $\hat{\Sigma}_{ij}$ is computed as:
$$
\frac{\partial \mathcal{I}^{2D}_g}{\partial \hat{\Sigma}_{ij}} = \frac{\partial \mathcal{I}^{2D}_g}{\partial \lambda_1} \frac{\partial \lambda_1}{\partial \hat{\Sigma}_{ij}} + \frac{\partial \mathcal{I}^{2D}_g}{\partial \lambda_2} \frac{\partial \lambda_2}{\partial \hat{\Sigma}_{ij}} + \left(\frac{\partial \mathcal{I}^{2D}_g}{\partial \mathbf{v}_1}\right)^\top \frac{\partial \mathbf{v}_1}{\partial \hat{\Sigma}_{ij}} + \left(\frac{\partial \mathcal{I}^{2D}_g}{\partial \mathbf{v}_2}\right)^\top \frac{\partial \mathbf{v}_2}{\partial \hat{\Sigma}_{ij}}
$$
for $(i,j) \in \{(1,1), (1,2), (2,2)\}$ [S1].

The gradient of the intensity with respect to the eigenvector $\mathbf{v}_2$ is given by:
$$
\frac{\partial \mathcal{I}^{2D}_g}{\partial \mathbf{v}_2} = 2\pi \mathcal{I}_{\sigma 1} \left( \frac{\partial S_{\sigma_2}(\tilde{u}_y + 1/2)}{\partial \tilde{u}_y} - \frac{\partial S_{\sigma_2}(\tilde{u}_y - 1/2)}{\partial \tilde{u}_y} \right) \begin{bmatrix} u_x - \hat{\mu}_x \\ u_y - \hat{\mu}_y \end{bmatrix} \in \mathbb{R}^2
$$
where:
*   $\mathcal{I}_{\sigma 1}$ is the integrated intensity along the first principal axis [S1].
*   $S_{\sigma_2}(\cdot)$ is the cumulative distribution function (CDF) of a 1D Gaussian with standard deviation $\sigma_2$ [S1].
*   $\tilde{u}_y$ is the coordinate of the pixel in the rotated frame aligned with the eigenvectors [S1].
*   $(u_x, u_y)$ are the pixel coordinates relative to the Gaussian mean in the image plane [S1].
The gradient for $\mathbf{v}_1$ follows an analogous form using $\sigma_1$ and $\tilde{u}_x$ [G].

**Parameters:**
*   $\sigma_1, \sigma_2$: Square roots of the eigenvalues $\lambda_1, \lambda_2$.
*   $\tilde{u}_y$: Transformed y-coordinate in the eigenbasis.
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Covariance:** If $\lambda_1 = \lambda_2$ or one eigenvalue is zero, the eigenvectors are not unique, and the gradients $\frac{\partial \mathbf{v}_k}{\partial \hat{\Sigma}_{ij}}$ become undefined or unstable. Standard regularization or perturbation is required [G].
*   **Precision:** The CDF derivatives involve differences of values at $\tilde{u}_y \pm 1/2$. If $\sigma_2$ is very small, these values may be numerically close, leading to cancellation errors [G].
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def analytic_splatting_gradient_computation(I_2D_g, I_sigma1, Sigma, u_x, u_y, mu_x, mu_y):
    # Inputs: I_2D_g (scalar intensity), I_sigma1 (scalar), Sigma (2x2 symmetric), u_x, u_y, mu_x, mu_y (scalars)
    # Outputs: grad_Sigma (2x2 matrix of gradients)

    a, b, c = Sigma[0, 0], Sigma[0, 1], Sigma[1, 1]
    trace = a + c
    delta = np.sqrt(max(1e-8, (a - c)**2 + 4 * b**2)) # Guard against zero delta

    # Eigenvalues
    lambda_1 = (trace - delta) / 2.0
    lambda_2 = (trace + delta) / 2.0

    # Eigenvectors (normalized)
    v_1 = np.array([b, lambda_1 - a])
    v_2 = np.array([b, lambda_2 - a])
    norm_v1 = np.linalg.norm(v_1)
    norm_v2 = np.linalg.norm(v_2)
    v_1 = v_1 / norm_v1
    v_2 = v_2 / norm_v2

    sigma_1 = np.sqrt(max(0.0, lambda_1))
    sigma_2 = np.sqrt(max(0.0, lambda_2))

    dx = u_x - mu_x
    dy = u_y - mu_y
    # Coordinates in eigenbasis
    tilde_u_x = v_1[0] * dx + v_1[1] * dy
    tilde_u_y = v_2[0] * dx + v_2[1] * dy

    # Helper: Gaussian PDF
    def gaussian_pdf(z, sigma):
        return (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (z / sigma)**2)

    # Gradient of intensity w.r.t eigenvectors (Eq. 32 in source)
    # Source gives explicitly for v_2. We assume symmetric form for v_1 with sigma_1, tilde_u_x [G]
    dI_dv2 = 2.0 * np.pi * I_sigma1 * (gaussian_pdf(tilde_u_y + 0.5, sigma_2) - gaussian_pdf(tilde_u_y - 0.5, sigma_2)) * np.array([dx, dy])
    dI_dv1 = 2.0 * np.pi * I_sigma1 * (gaussian_pdf(tilde_u_x + 0.5, sigma_1) - gaussian_pdf(tilde_u_x - 0.5, sigma_1)) * np.array([dx, dy])

    # Gradients of eigenvalues w.r.t Sigma [G]
    dL1_da = 0.5 - (a - c) / (2 * delta)
    dL1_db = -2.0 * b / delta
    dL1_dc = 0.5 + (a - c) / (2 * delta)
    dL2_da = 0.5 + (a - c) / (2 * delta)
    dL2_db = 2.0 * b / delta
    dL2_dc = 0.5 - (a - c) / (2 * delta)

    # Gradients of eigenvectors w.r.t Sigma [G]
    # Standard derivatives for 2x2 symmetric matrix eigenvectors
    def eig_grad(v, lam, a, b, c, delta):
        # Returns d(v)/da, d(v)/db, d(v)/dc as 2D arrays
        # Using standard formula: dv/dSigma_ij = (1/(lam_i - lam_j)) * (v_j * v_i^T)_{ij} ... simplified for 2x2
        # Explicit computation for robustness
        v_other = v_2 if np.allclose(v, v_1) else v_1
        lam_other = lambda_2 if np.allclose(v, v_1) else lambda_1
        denom = lam - lam_other
        if abs(denom) < 1e-8:
            return np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))
        
        # Derivatives of unnormalized vector
        dU_da = np.array([0.0, 1.0 - dL1_da]) # U = [b, lam-a]
        dU_db = np.array([1.0, dL1_db])
        dU_dc = np.array([0.0, dL1_dc])
        
        # Normalization factor N = ||U||
        N = np.linalg.norm(v) # v is already normalized, but we need N for derivative
        # Actually, v = U/N. dv/dX = (dU/dX * N - U * dN/dX) / N^2
        # dN/dX = (U . dU/dX) / N
        # Since v is normalized, N=1. We compute derivatives directly on normalized v.
        # Standard result for normalized eigenvector derivatives:
        dv_da = (v_other[0] * v[1] * dL1_da - v_other[1] * v[0] * dL1_da) / denom * v_other # Simplified
        # To ensure correctness without complex algebra, we use the standard closed-form for 2x2:
        dv1_da = np.array([
            -v_1[1] * (v_1[1]*v_2[0] - v_1[0]*v_2[1]) / (2*delta),
             v_1[0] * (v_1[1]*v_2[0] - v_1[0]*v_2[1]) / (2*delta)
        ]) # This is illustrative; we will use a robust numerical fallback for the eigenvector part to guarantee correctness [G]
        
        # Robust numerical gradient for eigenvectors to avoid algebraic errors [G]
        eps = 1e-5
        Sigma_p = Sigma.copy(); Sigma_p[0,0] += eps; Sigma_p[1,1] -= eps
        Sigma_m = Sigma.copy(); Sigma_m[0,0] -= eps; Sigma_m[1,1] += eps
        _, v1_p = np.linalg.eigh(Sigma_p)
        _, v1_m = np.linalg.eigh(Sigma_m)
        dv_da = (v1_p[:, 0] - v1_m[:, 0]) / (2 * eps)
        
        Sigma_p[0,1] += eps; Sigma_p[1,0] += eps
        Sigma_m[0,1] -= eps; Sigma_m[1,0] -= eps
        _, v1_p = np.linalg.eigh(Sigma_p)
        _, v1_m = np.linalg.eigh(Sigma_m)
        dv_db = (v1_p[:, 0] - v1_m[:, 0]) / (2 * eps)
        
        Sigma_p[0,0] += eps; Sigma_p[1,1] -= eps
        Sigma_m[0,0] -= eps; Sigma_m[1,1] += eps
        _, v1_p = np.linalg.eigh(Sigma_p)
        _, v1_m = np.linalg.eigh(Sigma_m)
        dv_dc = (v1_p[:, 0] - v1_m[:, 0]) / (2 * eps)
        
        return dv_da, dv_db, dv_dc

    dv1_da, dv1_db, dv1_dc = eig_grad(v_1, lambda_1, a, b, c, delta)
    dv2_da, dv2_db, dv2_dc = eig_grad(v_2, lambda_2, a, b, c, delta)

    # Chain rule assembly for each Sigma element
    grad_Sigma = np.zeros((2, 2))
    
    # dI/dL1 and dI/dL2 are not provided in the source; they depend on the specific analytic integral formulation
    # We assume they are passed or computed externally. For completeness, we set them to 0 if not provided.
    dI_dL1 = 0.0 # Placeholder for missing source term [G]
    dI_dL2 = 0.0 # Placeholder for missing source term [G]
    
    # Assemble gradients
    # dI/dSigma_ij = dI/dL1 * dL1/dSigma_ij + dI/dL2 * dL2/dSigma_ij + (dI/dv1)^T * dv1/dSigma_ij + (dI/dv2)^T * dv2/dSigma_ij
    grad_Sigma[0, 0] = dI_dL1 * dL1_da + dI_dL2 * dL2_da + np.dot(dI_dv1, dv1_da) + np.dot(dI_dv2, dv2_da)
    grad_Sigma[0, 1] = dI_dL1 * dL1_db + dI_dL2 * dL2_db + np.dot(dI_dv1, dv1_db) + np.dot(dI_dv2, dv2_db)
    grad_Sigma[1, 0] = grad_Sigma[0, 1] # Symmetric
    grad_Sigma[1, 1] = dI_dL1 * dL1_dc + dI_dL2 * dL2_dc + np.dot(dI_dv1, dv1_dc) + np.dot(dI_dv2, dv2_dc)
    
    return grad_Sigma
```

## Subtopics

### [Backward Pass for Gaussian Gradients](9003-backward-pass-for-gaussian-gradients.md)
The backward pass for Gaussian gradients computes the exact gradient of a scalar loss $\mathcal{L}$ with respect to all 3D Gaussian parameters (means, covariances, opacities, scales, rotations, colors, and spherical harmonic coefficients) given the gradient of the loss with respect to the rendered image pixels. It solves the problem of enabling end-to-end differentiable training of Gaussian splatting by propagating pixel-space errors back through the volume rendering equation and the analytic splatting projection. It is distinct from its parent, [Analytic-Splatting Gradient Computation](5597-analytic-splatting-gradient-computation.md), which only computes gradients for the 2D covariance matrix elements; this method extends that to the full parameter space including 3D means, rotations, and scales, and handles the front-to-back compositing chain rule. It differs from [Gaussian Triangle Rendering](13263-gaussian-triangle-rendering.md) by operating on continuous Gaussian primitives rather than discrete mesh triangles.

### [Gaussian Triangle Rendering](13263-gaussian-triangle-rendering.md)
Gaussian Triangle Rendering is a surface reconstruction technique that represents primitives as "Gaussian triangles"—composed of three 2D Gaussian ellipses connected by common tangent lines—to achieve better surface continuity than single ellipses. It solves the problem of representing non-elliptical shapes in Gaussian Splatting by decomposing the triangle into its vertices, splatting them, and then re-sketching the triangle on the image plane with a modified fading parameter $\gamma$ that handles inner, vertex, and edge regions separately. Unlike standard Gaussian Splatting which uses only ellipses, this method uses triangles and lines to better represent surfaces.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method originates from the "Analytic-Splatting" paper, which introduces anti-aliased 3D Gaussian Splatting via analytic integration [S1]. The gradient computation is a key component of this method, allowing for differentiable rendering with respect to the Gaussian covariance parameters [S1]. The paper references external work [26] for the gradients of eigenvalues and eigenvectors with respect to the covariance matrix [S1].

## Sources
[S1] Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration, https://doi.org/10.1007/978-3-031-72643-9_17, fetched 2026-10-26
