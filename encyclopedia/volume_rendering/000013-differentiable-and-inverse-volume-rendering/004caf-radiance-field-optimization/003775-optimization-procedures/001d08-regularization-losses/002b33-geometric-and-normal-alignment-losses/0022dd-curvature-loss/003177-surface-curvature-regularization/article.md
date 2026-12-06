# Surface Curvature Regularization

Also called: Curvature Regularization, Curvature Regularization using Curvatures, Gaussian and Mean Curvature Loss, Mean Curvature Regularization, Surface Regularization using Curvatures

## Overview
Surface Curvature Regularization is a technique for regularizing neural implicit surfaces (specifically Signed Distance Functions, SDFs) by computing and penalizing Gaussian and Mean curvatures directly during training, rather than regularizing projections or depth maps [S3, unofficial]. It sets itself apart from sibling methods by operating on the final implicit function's differential geometry within the loss function, enabling direct surface regularization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of surface points $S$ (typically tetrahedral vertices or samples near the zero-level set), the SDF field $f(\mathbf{x})$, and its first and second derivatives.
*   **Output:** A scalar loss value $\mathcal{L}_{\text{curv}}$ added to the total training loss.

**Data Structures:**
*   **Samples:** A list of 3D coordinates $\mathbf{x}_i \in \mathbb{R}^3$.
*   **Gradients:** The gradient vector $\nabla f(\mathbf{x}_i)$ and the Hessian matrix $\nabla^2 f(\mathbf{x}_i)$ (or its adjoint) computed at each sample point.

**Method Steps:**
1.  **Sample Selection:** Collect $N$ points $\{\mathbf{x}_i\}_{i=1}^N$ located on or near the implicit surface. In implementations using hash encodings (e.g., Neuralangelo), these are often the same points used for normal computation [S2].
2.  **Derivative Computation:** Compute the gradient $\nabla f$ and the Hessian $\nabla^2 f$ (or the discrete Laplacian approximation) at each $\mathbf{x}_i$.
    *   *Note:* If using hash encodings with trilinear interpolation, second-order analytical gradients are zero everywhere. Therefore, a discrete Laplacian approach similar to numerical gradient computation must be used [S2].
3.  **Curvature Calculation:** Compute the curvature metric $\gamma(\mathbf{x}_i)$ based on the chosen variant (Mean or Gaussian).
    *   **Mean Curvature Variant:** Compute the magnitude of the discrete Laplacian of the SDF. The mean curvature is approximated by $|\nabla^2 f(\mathbf{x}_i)|$ [S1, S2].
    *   **Gaussian Curvature Variant:** Compute using the formula:
        $$ \gamma_{\text{gauss}} = \frac{\nabla F \times H^*(F) \times \nabla F^t}{\|\nabla F\|^4} $$
        where $H^*$ is the adjoint of the Hessian of $F$ [S3, unofficial].
4.  **Clipping (Optional):** If using the Gaussian/Mean variant with clipping, apply a threshold $\kappa_{\text{curv}}$:
    $$ \text{clipped}(\gamma) = \min(|\gamma|, \kappa_{\text{curv}}) $$
    [S3, unofficial].
5.  **Loss Aggregation:** Average the curvature values (or clipped values) over all $N$ points.

**Formulas:**
*   **Mean Curvature Loss (Laplacian-based):**
    $$ \mathcal{L}_{\text{curv}} = \frac{1}{N} \sum_{i=1}^N |\nabla^2 f(\mathbf{x}_i)| $$
    where $\nabla^2 f(\mathbf{x}_i)$ is the mean curvature computed from the discrete Laplacian [S2].
*   **Gaussian/Mean Curvature Loss (Clipped):**
    $$ \mathcal{L}_{\text{curv}}(\kappa_{\text{curv}}) = \mathbb{E}_{\mathbf{x} \in S}[\min(|\gamma(\mathbf{x})|, \kappa_{\text{curv}})] $$
    where $\gamma$ is either $\gamma_{\text{mean}}$ or $\gamma_{\text{gauss}}$ [S3, unofficial].

**Parameters:**
*   **$\lambda_{\text{curv}}$ / $w_{\text{curv}}$:** Weight for the curvature loss.
    *   Typical value: $5 \times 10^{-6}$ [S1].
    *   Neuralangelo specific: Linearly warms up to $5 \times 10^{-4}$ following the learning rate schedule and decays by the same spacing factor between hash resolutions every time $\epsilon$ decreases [S2].
*   **$\kappa_{\text{curv}}$:** Clipping value for the curvature regularization loss [S3, unofficial].
*   **$\epsilon$:** Cell size of the finest currently active hash-grid resolution, used for discrete gradient approximations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_curvature_loss(sdf, points, use_clipping=False, kappa_curv=0.0, use_discrete_laplacian=True):
    """
    Computes the surface curvature regularization loss.
    
    Args:
        sdf: Implicit surface function (supports gradient and hessian/laplacian).
        points: Tensor of shape (N, 3) containing surface sample coordinates.
        use_clipping: Whether to clip curvature values.
        kappa_curv: Clipping threshold.
        use_discrete_laplacian: If True, uses discrete Laplacian for hash encodings.
        
    Returns:
        Scalar loss value.
    """
    N = points.shape[0]
    total_loss = 0.0
    
    for i in range(N):
        x = points[i]
        
        # Compute first derivative (gradient)
        grad_f = compute_gradient(sdf, x)
        
        if use_discrete_laplacian:
            # For hash encodings with trilinear interpolation, analytical 2nd derivatives are 0.
            # Use discrete Laplacian similar to numerical gradient approach [S2].
            # This typically involves sampling neighbors at distance epsilon [S1].
            laplacian_f = compute_discrete_laplacian(sdf, x, epsilon=epsilon)
            curvature_val = abs(laplacian_f)
        else:
            # Standard analytical Hessian approach (e.g., for VolSDF without hash)
            hessian_f = compute_hessian(sdf, x)
            
            # Check if Gaussian or Mean curvature is desired
            # For Mean Curvature via Hessian trace (simplified):
            # curvature_val = abs(trace(hessian_f)) 
            # However, sources define L_curv as |Hessian| or |Laplacian| [S1, S2]
            # For Gaussian Curvature [S3, unofficial]:
            # grad_f is vector, hessian_f is matrix.
            # gamma_gauss = (grad_f x H* x grad_f^T) / ||grad_f||^4
            # Note: Implementation of H* (adjoint of Hessian) is complex; 
            # often simplified or approximated in practice. 
            # If Gaussian is not explicitly requested, default to Laplacian magnitude [S1, S2].
            curvature_val = abs(trace(hessian_f)) # Approximation of mean curvature
            
        # Apply clipping if specified [S3, unofficial]
        if use_clipping:
            curvature_val = min(curvature_val, kappa_curv)
            
        total_loss += curvature_val
        
    return total_loss / N
```

## Subtopics

### [DiffNeRF Curvature Regularization](6516-diffnerf-curvature-regularization.md)
DiffNeRF Curvature Regularization is a technique for regularizing neural implicit surfaces (specifically VolSDF) by computing and penalizing Gaussian and Mean curvatures directly during training, rather than regularizing projections or depth maps. It sets itself apart from sibling methods by operating on the final implicit function's differential geometry within the loss function, enabling direct surface regularization.

### Geometry Processing via Field Derivatives
A method for geometry processing tasks (smoothing, sharpening, rigid deformations like twists and bends) that approximates a local surface of a level set by utilizing the derivatives of the underlying field [S4]. It relies solely on field derivatives to use intrinsic geometric properties like curvatures, enabling loss functions that capture surface priors like elasticity or rigidity. It exploits the inherent infinite differentiability of specific neural fields to facilitate optimization of loss functions involving higher-order derivatives through gradient descent [S4].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The cost is proportional to the number of surface samples $N$. Computing the Hessian or discrete Laplacian adds overhead to the gradient computation. Using the discrete Laplacian avoids extra forward passes by reusing samples from normal computation [S2].
*   **Memory:** Minimal additional memory, as it reuses existing gradient/Hessian buffers or computes them on the fly.

**Measured Performance:**
*   In [S2], curvature regularization removes surface noise and prevents undesirable sharp transitions, improving surface smoothness.
*   In [S1], the method is part of a pipeline achieving competitive PSNR/SSIM on DTU datasets, with a typical weight $\lambda_{\text{curv}}$ of $5 \times 10^{-6}$.

**Strengths and Limitations:**
*   **Strengths:** Directly regularizes the geometry, leading to smoother surfaces and better handling of concave shapes [S2]. It avoids the artifacts associated with regularizing projections [S3, unofficial].
*   **Limitations:** Requires stable computation of second-order derivatives. For hash-based encodings, analytical Hessian is zero, necessitating discrete approximations [S2].

**When to Use:**
*   Use when surface smoothness is critical and noise/sharp transitions are observed in the reconstructed mesh [S2].
*   Use when direct geometric regularization is preferred over image-space or depth-space regularization [S3, unofficial].

**When Not to Use:**
*   Avoid if the underlying field does not support stable second-order derivative computation (e.g., without discrete Laplacian fallback for hash grids) [S2].

## Background
Surface Curvature Regularization originated in the context of regularizing neural implicit representations. It was notably applied in VolSDF to regularize the SDF using Gaussian and Mean curvatures [S3, unofficial]. It was further popularized in Neuralangelo for high-fidelity neural surface reconstruction, where it was used to encourage smoothness by regularizing the mean curvature computed via discrete Laplacian [S2]. It is also used in recent end-to-end mesh reconstruction pipelines like Radiance Meshes [S1].

## Sources
[S1] Distance Field Rasterization for End-to-End Mesh Reconstruction, https://doi.org/10.1145/3799902.3811155, fetched 2026-10-26
[S2] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S3] Regularization of NeRFs using differential geometry, https://doi.org/10.48550/arxiv.2206.14938, fetched 2026-10-29 (unofficial)
[S4] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
