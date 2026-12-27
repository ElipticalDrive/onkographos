# Gradient of 2D Gaussian PDF (Conic)

Also called: Gradient of 2D Gaussian Probability Density (Normalized/Unnormalized Factor Only), Gradient of 2D Gaussian Probability Density from Conic and Rescale

## Overview
Computes the probability density function (PDF) value of a 2D Gaussian at a 2D point and its gradients with respect to the Gaussian's mean and covariance parameters [S1, unofficial]. It solves the problem of backpropagating rendering losses through the Gaussian splatting primitive during differentiable training [S1, unofficial]. This method differs from its parent [2D Gaussian Probability Density (Standard)](3466-2d-gaussian-probability-density-standard.md) by explicitly providing the analytical derivatives required for optimization, and from its sibling [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md) by including the gradient computations rather than just the scalar field value [S1, unofficial].

## How it works
The method computes the PDF $p$ and its gradients $\frac{dp}{d\_mean}$ and $\frac{dp}{d\_cov}$ for a 2D Gaussian [S1, unofficial]. Three variants are defined based on the input representation and normalization [S1, unofficial]:

1.  **Normalized (Standard Covariance):** Uses the full covariance matrix $\Sigma$ and includes the normalization factor $\frac{1}{2\pi\sqrt{\det(\Sigma)}}$ [S1, unofficial].
2.  **Unnormalized (Standard Covariance):** Uses the full covariance matrix $\Sigma$ but omits the normalization factor [S1, unofficial].
3.  **Conic and Rescale:** Uses the conic matrix $C$ (inverse covariance) and a rescale factor $R$ (containing the normalization and determinant terms) [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $xy$: The 2D point coordinate at which to evaluate the PDF ($\mathbb{R}^2$) [S1, unofficial].
    *   $gaussian\_mean$: The mean of the 2D Gaussian ($\mathbb{R}^2$) [S1, unofficial].
    *   $gaussian\_covariance$: The $2 \times 2$ covariance matrix $\Sigma$ ($\mathbb{R}^{2 \times 2}$) [S1, unofficial].
    *   $conic\_and\_rescale$: A packed structure containing the conic matrix $C = \Sigma^{-1}$ and rescale factor $R$. Typically stored as a 4D vector or struct where $C = \begin{bmatrix} C_{00} & C_{01} \\ C_{01} & C_{11} \end{bmatrix}$ and $R$ is a scalar [S1, unofficial].
*   **Outputs:**
    *   $p$: The PDF value (scalar) [S1, unofficial].
    *   $d\_p\_d\_mean$: Gradient of $p$ with respect to $gaussian\_mean$ ($\mathbb{R}^2$) [S1, unofficial].
    *   $d\_p\_d\_cov$: Gradient of $p$ with respect to $gaussian\_covariance$ ($\mathbb{R}^{2 \times 2}$) [S1, unofficial]. Note: In Variant 3, this gradient is not computed [S1, unofficial].

### Data Structures
*   **Vector2:** A 2D vector with components $x, y$ [S1, unofficial].
*   **Matrix2:** A $2 \times 2$ matrix with components $[0,0], [0,1], [1,0], [1,1]$ [S1, unofficial].
*   **ConicAndRescale:** A structure containing:
    *   $x, y, z$: Elements of the symmetric conic matrix $C = \begin{bmatrix} x & y \\ y & z \end{bmatrix}$ [S1, unofficial].
    *   $w$: The rescale factor $R$ [S1, unofficial].

### Formulas
Let $\Delta = xy - gaussian\_mean$ [S1, unofficial].

**Variant 1: Normalized (Standard Covariance)**
$$ p = \frac{\exp(-0.5 \Delta^T \Sigma^{-1} \Delta)}{2\pi\sqrt{\det(\Sigma)}} $$
$$ \frac{dp}{d\_mean} = p \cdot \Sigma^{-1} \Delta $$
$$ \frac{dp}{d\_cov} = -0.5 p (\Sigma^{-1} - \Sigma^{-1} \Delta \Delta^T \Sigma^{-1}) $$
[S1, unofficial]

**Variant 2: Unnormalized (Standard Covariance)**
$$ p = \exp(-0.5 \Delta^T \Sigma^{-1} \Delta) $$
$$ \frac{dp}{d\_mean} = p \cdot \Sigma^{-1} \Delta $$
$$ \frac{dp}{d\_cov} = 0.5 p (\Sigma^{-1} \Delta \Delta^T \Sigma^{-1}) $$
[S1, unofficial]

**Variant 3: Conic and Rescale**
$$ p = \exp(-0.5 \Delta^T C \Delta) \cdot R $$
$$ \frac{dp}{d\_mean} = p \cdot C \Delta $$
$$ \frac{dp}{d\_cov} \text{ is not computed.} $$
[S1, unofficial]

### Parameters
*   **Normalization Factor:** $2\pi\sqrt{\det(\Sigma)}$ [S1, unofficial]. Included in Variant 1, omitted in Variant 2 and 3 (where $R$ handles it) [S1, unofficial].
*   **Rescale Factor ($R$):** In Variant 3, $R$ typically encapsulates $\frac{1}{2\pi\sqrt{\det(\Sigma)}}$ or similar scaling constants depending on the specific implementation context [S1, unofficial].

### Edge Cases and Pitfalls
*   **Singular Covariance:** If $\det(\Sigma) = 0$, the inverse $\Sigma^{-1}$ is undefined. The code computes the inverse using the adjugate formula divided by the determinant, which will result in infinity or NaN if the determinant is zero [S1, unofficial].
*   **Rescale Gradient:** The gradient with respect to the rescale factor ($conic\_and\_rescale.w$) is explicitly not computed. The source notes this as a "known caveat" because differentiation with respect to the rescale factor is not intended in the current training pipeline [S1, unofficial].

### Pseudocode
The following pseudocode implements all three variants [S1, unofficial]. It uses standard linear algebra operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gradient_2d_gaussian_pdf_variant1(xy, gaussian_mean, gaussian_covariance):
    """
    Variant 1: Normalized PDF with Standard Covariance.
    Computes p, dp/d_mean, dp/d_cov.
    """
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    
    det_cov = gaussian_covariance[0][0] * gaussian_covariance[1][1] - gaussian_covariance[0][1] * gaussian_covariance[1][0]
    
    inv_cov = [
        [gaussian_covariance[1][1] / det_cov, -gaussian_covariance[0][1] / det_cov],
        [-gaussian_covariance[1][0] / det_cov, gaussian_covariance[0][0] / det_cov]
    ]
    
    inv_cov_delta = [
        inv_cov[0][0] * delta[0] + inv_cov[0][1] * delta[1],
        inv_cov[1][0] * delta[0] + inv_cov[1][1] * delta[1]
    ]
    
    quad_form = delta[0] * inv_cov_delta[0] + delta[1] * inv_cov_delta[1]
    
    exponent = -0.5 * quad_form
    p = math.exp(exponent) / (2.0 * math.pi * math.sqrt(det_cov))
    
    dp_d_mean = [p * inv_cov_delta[0], p * inv_cov_delta[1]]
    
    delta_outer_delta = [
        [delta[0]*delta[0], delta[0]*delta[1]],
        [delta[1]*delta[0], delta[1]*delta[1]]
    ]
    
    temp1 = [
        [inv_cov[0][0]*delta_outer_delta[0][0] + inv_cov[0][1]*delta_outer_delta[1][0], 
         inv_cov[0][0]*delta_outer_delta[0][1] + inv_cov[0][1]*delta_outer_delta[1][1]],
        [inv_cov[1][0]*delta_outer_delta[0][0] + inv_cov[1][1]*delta_outer_delta[1][0], 
         inv_cov[1][0]*delta_outer_delta[0][1] + inv_cov[1][1]*delta_outer_delta[1][1]]
    ]
    temp2 = [
        [temp1[0][0]*inv_cov[0][0] + temp1[0][1]*inv_cov[1][0], 
         temp1[0][0]*inv_cov[0][1] + temp1[0][1]*inv_cov[1][1]],
        [temp1[1][0]*inv_cov[0][0] + temp1[1][1]*inv_cov[1][0], 
         temp1[1][0]*inv_cov[0][1] + temp1[1][1]*inv_cov[1][1]]
    ]
    
    diff = [
        [inv_cov[0][0] - temp2[0][0], inv_cov[0][1] - temp2[0][1]],
        [inv_cov[1][0] - temp2[1][0], inv_cov[1][1] - temp2[1][1]]
    ]
    
    dp_d_cov = [
        [-0.5 * p * diff[0][0], -0.5 * p * diff[0][1]],
        [-0.5 * p * diff[1][0], -0.5 * p * diff[1][1]]
    ]
    
    return p, dp_d_mean, dp_d_cov

def gradient_2d_gaussian_pdf_variant2(xy, gaussian_mean, gaussian_covariance):
    """
    Variant 2: Unnormalized PDF with Standard Covariance.
    Computes p, dp/d_mean, dp/d_cov.
    """
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    
    det_cov = gaussian_covariance[0][0] * gaussian_covariance[1][1] - gaussian_covariance[0][1] * gaussian_covariance[1][0]
    
    inv_cov = [
        [gaussian_covariance[1][1] / det_cov, -gaussian_covariance[0][1] / det_cov],
        [-gaussian_covariance[1][0] / det_cov, gaussian_covariance[0][0] / det_cov]
    ]
    
    inv_cov_delta = [
        inv_cov[0][0] * delta[0] + inv_cov[0][1] * delta[1],
        inv_cov[1][0] * delta[0] + inv_cov[1][1] * delta[1]
    ]
    
    quad_form = delta[0] * inv_cov_delta[0] + delta[1] * inv_cov_delta[1]
    
    exponent = -0.5 * quad_form
    p = math.exp(exponent)
    
    dp_d_mean = [p * inv_cov_delta[0], p * inv_cov_delta[1]]
    
    delta_outer_delta = [
        [delta[0]*delta[0], delta[0]*delta[1]],
        [delta[1]*delta[0], delta[1]*delta[1]]
    ]
    
    temp1 = [
        [inv_cov[0][0]*delta_outer_delta[0][0] + inv_cov[0][1]*delta_outer_delta[1][0], 
         inv_cov[0][0]*delta_outer_delta[0][1] + inv_cov[0][1]*delta_outer_delta[1][1]],
        [inv_cov[1][0]*delta_outer_delta[0][0] + inv_cov[1][1]*delta_outer_delta[1][0], 
         inv_cov[1][0]*delta_outer_delta[0][1] + inv_cov[1][1]*delta_outer_delta[1][1]]
    ]
    temp2 = [
        [temp1[0][0]*inv_cov[0][0] + temp1[0][1]*inv_cov[1][0], 
         temp1[0][0]*inv_cov[0][1] + temp1[0][1]*inv_cov[1][1]],
        [temp1[1][0]*inv_cov[0][0] + temp1[1][1]*inv_cov[1][0], 
         temp1[1][0]*inv_cov[0][1] + temp1[1][1]*inv_cov[1][1]]
    ]
    
    dp_d_cov = [
        [0.5 * p * temp2[0][0], 0.5 * p * temp2[0][1]],
        [0.5 * p * temp2[1][0], 0.5 * p * temp2[1][1]]
    ]
    
    return p, dp_d_mean, dp_d_cov

def gradient_2d_gaussian_pdf_variant3(xy, gaussian_mean, conic_and_rescale):
    """
    Variant 3: Conic and Rescale.
    Computes p, dp/d_mean. dp/d_cov is NOT computed.
    """
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    
    C = [
        [conic_and_rescale.x, conic_and_rescale.y],
        [conic_and_rescale.y, conic_and_rescale.z]
    ]
    R = conic_and_rescale.w
    
    C_delta = [
        C[0][0] * delta[0] + C[0][1] * delta[1],
        C[1][0] * delta[0] + C[1][1] * delta[1]
    ]
    quad_form = delta[0] * C_delta[0] + delta[1] * C_delta[1]
    
    exponent = -0.5 * quad_form
    p = math.exp(exponent) * R
    
    dp_d_mean = [p * C_delta[0], p * C_delta[1]]
    
    # dp/d_cov is not computed for this variant [S1, unofficial]
    dp_d_cov = None
    
    return p, dp_d_mean, dp_d_cov
```

## Subtopics

### Hessian of Projected Gaussian
Computes the Hessian matrix of a projected 2D Gaussian density function with respect to its 3D position parameter [S2]. It is used in SteepGS for steepest descent density control [S2]. It differs from the parent method by operating on 3D position parameters and computing second-order derivatives, whereas the parent computes first-order gradients with respect to 2D mean and covariance [S2]. It is chosen when density control via steepest descent is required [S2]. Formula: $\nabla_p^2 \sigma_\Pi(x; \theta) = \sigma_\Pi(x; \theta) \left( P^\top (P\Sigma P^\top)^{-1} (x - Pp - b) (x - Pp - b)^\top (P\Sigma P^\top)^{-1} P - P^\top (P\Sigma P^\top)^{-1} P \right)$ [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per Gaussian per pixel, dominated by matrix-vector multiplications and exponentiation [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory [S1, unofficial].
*   **Strengths:** Provides exact analytical gradients, enabling efficient backpropagation in differentiable rendering pipelines [S1, unofficial]. The conic variant avoids explicit matrix inversion during the forward pass if the conic is precomputed, though the gradient code still requires the inverse for the standard variants [S1, unofficial].
*   **Limitations:** The conic variant does not provide gradients with respect to the rescale factor, which may limit its use in some optimization scenarios [S1, unofficial]. Numerical stability depends on the conditioning of the covariance matrix [G].
*   **When to use:** When training 3D Gaussian Splatting models and gradients with respect to Gaussian parameters are needed [S1, unofficial]. Use Variant 3 if the conic representation is already available and rescale gradients are not needed [S1, unofficial]. Use Variant 1 or 2 if working directly with covariance matrices [S1, unofficial].

## Background
The method originates from the implementation of 3D Gaussian Splatting in the Taichi language [S1, unofficial]. It is used in differentiable rendering pipelines for Gaussian Avatar Reconstruction and Gaussian Splatting training [S1, unofficial]. The conic representation variant is specifically noted in the context of the `taichi_3d_gaussian_splatting` repository [S1, unofficial]. The Hessian variant is introduced in SteepGS for compact 3D Gaussian Splatting [S2].

## Sources
[S1] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S2] Steepest Descent Density Control for Compact 3D Gaussian Splatting, https://arxiv.org/abs/2505.05587, fetched 2026-10-26
