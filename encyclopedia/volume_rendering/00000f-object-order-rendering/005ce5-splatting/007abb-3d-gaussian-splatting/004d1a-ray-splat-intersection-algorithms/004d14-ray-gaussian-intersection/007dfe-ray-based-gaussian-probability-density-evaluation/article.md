# Ray-based Gaussian Probability Density Evaluation

Also called: MP Gaussian evaluation, Projected Gaussian density on ray

## Overview
This method computes the unnormalized probability density of a 3D Gaussian primitive projected onto a specific viewing ray $\mathbf{x}$, accounting for the transmittance $\tau(\mathbf{x})$ along that ray [S1]. It solves the problem of evaluating the Gaussian contribution in a ray-based rendering pipeline without explicitly constructing the 2D projection matrix $F_x$, thereby avoiding numerical instability and reducing computational cost [S1]. It differs from standard 2D Gaussian splatting by operating directly on the ray vector and incorporating the accumulated transmittance into the covariance structure [S1].

## How it works
**Inputs:**
- $\boldsymbol{\mu} \in \mathbb{R}^3$: The 3D mean (center) of the Gaussian [S1].
- $\Sigma \in \mathbb{R}^{3 \times 3}$: The 3D covariance matrix of the Gaussian [S1].
- $\mathbf{x} \in \mathbb{R}^3$: The unit vector representing the viewing ray direction [S1].
- $\tau(\mathbf{x}) \in [0, 1]$: The accumulated transmittance along the ray up to the current depth [S1].
- $\sigma_x \in \mathbb{R}$: A scaling factor [S1].

**Outputs:**
- $P_{\text{MP}}(\mathbf{x})$: The unnormalized projected Gaussian density value [S1].

**Data Structures:**
- Standard 3D vectors and $3 \times 3$ matrices [G]. No special bit-packing is required for the core evaluation, though $\Sigma$ is typically stored as a symmetric matrix (6 values) or decomposed (rotation quaternion + scale vector) in the primitive storage [G]. The evaluation step operates on the full $3 \times 3$ covariance [S1].

**Steps:**

1.  **Construct the Intermediate Covariance $\hat{\Sigma}_x$**:
    Compute the modified covariance matrix that accounts for the ray-based projection and transmittance [S1]:
    $$ \hat{\Sigma}_x = \Sigma + (\tau(\mathbf{x}) \sigma_x)^2 I $$
    where $I$ is the $3 \times 3$ identity matrix [S1].

2.  **Compute the Inverse $\hat{\Sigma}_x^{-1}$**:
    Calculate the inverse of the $3 \times 3$ matrix $\hat{\Sigma}_x$ [S1]. This is required for both the Mahalanobis distance and the determinant term [S1].

3.  **Compute the Scalar Projection $\hat{\tau}(\mathbf{x})$**:
    Calculate the scalar coefficient representing the projection of the mean onto the ray direction, weighted by the inverse covariance [S1]:
    $$ \hat{\tau}(\mathbf{x}) = \frac{\boldsymbol{\mu}^\top \hat{\Sigma}_x^{-1} \mathbf{x}}{\mathbf{x}^\top \hat{\Sigma}_x^{-1} \mathbf{x}} $$

4.  **Compute the Ray Mahalanobis Distance $\mathcal{D}_{\text{ray}}$**:
    Calculate the exponent term of the Gaussian distribution [S1]. This represents the squared distance of the mean from the ray, normalized by the projected covariance [S1]:
    $$ \mathcal{D}_{\text{ray}}(\mathbf{x}; \boldsymbol{\mu}, \hat{\Sigma}_x) = (\boldsymbol{\mu} - \hat{\tau}(\mathbf{x}) \mathbf{x})^\top \hat{\Sigma}_x^{-1} (\boldsymbol{\mu} - \hat{\tau}(\mathbf{x}) \mathbf{x}) $$

5.  **Compute the Determinant Term**:
    Calculate the normalization factor for the projected density [S1]. Instead of computing the determinant of the projected $2 \times 2$ matrix directly, use the identity derived from block matrix properties [S1]:
    $$ \det(F_x^\top \hat{\Sigma}_x F_x) = \det(\hat{\Sigma}_x) (\mathbf{x}^\top \hat{\Sigma}_x^{-1} \mathbf{x}) $$
    Note: $\det(\hat{\Sigma}_x)$ is the determinant of the $3 \times 3$ intermediate covariance [S1].

6.  **Evaluate the Density**:
    Combine the terms to compute the final unnormalized density [S1]:
    $$ P_{\text{MP}}(\mathbf{x}) \propto \frac{\tau(\mathbf{x})^2}{\sqrt{\det(\hat{\Sigma}_x) (\mathbf{x}^\top \hat{\Sigma}_x^{-1} \mathbf{x})}} \exp \left( -\frac{1}{2} \mathcal{D}_{\text{ray}}(\mathbf{x}; \boldsymbol{\mu}, \hat{\Sigma}_x) \right) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_ray_gaussian_density(mu, Sigma, x, tau, sigma_x):
    """
    Evaluates the ray-based Gaussian probability density [S1].
    
    Args:
        mu: numpy array, shape (3,), 3D mean of the Gaussian [S1].
        Sigma: numpy array, shape (3, 3), 3D covariance matrix [S1].
        x: numpy array, shape (3,), unit ray direction vector [S1].
        tau: float, accumulated transmittance along the ray [S1].
        sigma_x: float, scaling factor [S1].
        
    Returns:
        float: Unnormalized projected Gaussian density P_MP(x) [S1].
    """
    # Step 1: Construct intermediate covariance Sigma_hat_x [S1]
    # Sigma_hat_x = Sigma + (tau * sigma_x)^2 * I
    scale_term = (tau * sigma_x) ** 2
    Sigma_hat = Sigma + scale_term * np.eye(3)
    
    # Step 2: Compute inverse of Sigma_hat_x [S1]
    # Inverse of a 3x3 matrix
    Sigma_hat_inv = np.linalg.inv(Sigma_hat)
    
    # Step 3: Compute scalar projection tau_hat(x) [S1]
    # tau_hat = (mu^T * Sigma_hat_inv * x) / (x^T * Sigma_hat_inv * x)
    numerator = np.dot(mu, np.dot(Sigma_hat_inv, x))
    denominator = np.dot(x, np.dot(Sigma_hat_inv, x))
    
    # Guard against division by zero if denominator is near zero [G]
    if denominator < 1e-12:
        return 0.0
        
    tau_hat = numerator / denominator
    
    # Step 4: Compute Ray Mahalanobis Distance D_ray [S1]
    # D_ray = (mu - tau_hat * x)^T * Sigma_hat_inv * (mu - tau_hat * x)
    diff = mu - tau_hat * x
    D_ray = np.dot(diff, np.dot(Sigma_hat_inv, diff))
    
    # Step 5: Compute Determinant Term [S1]
    # det_term = det(Sigma_hat) * (x^T * Sigma_hat_inv * x)
    det_Sigma_hat = np.linalg.det(Sigma_hat)
    x_inv_x = np.dot(x, np.dot(Sigma_hat_inv, x))
    det_term = det_Sigma_hat * x_inv_x
    
    # Guard against non-positive determinant [G]
    if det_term <= 0:
        return 0.0
        
    # Step 6: Evaluate Density [S1]
    # P_MP(x) proportional to tau^2 / sqrt(det_term) * exp(-0.5 * D_ray)
    # Note: The proportionality constant depends on the specific rendering equation
    # implementation (e.g., inclusion of 1/(2*pi) or other factors) [G].
    # This returns the core evaluated term [S1].
    
    exponent = -0.5 * D_ray
    pre_factor = (tau ** 2) / np.sqrt(det_term)
    
    return pre_factor * np.exp(exponent)
```

**Parameters:**
- $\sigma_x$: Not given in the sources as a fixed value. It is a scaling factor dependent on the rendering context (e.g., pixel footprint) [G].

**Edge Cases and Pitfalls:**
- **Singular Covariance**: If $\hat{\Sigma}_x$ is singular or near-singular, the inverse and determinant calculations will fail or produce NaNs [G]. The term $(\tau \sigma_x)^2 I$ helps regularize $\Sigma$, but if $\Sigma$ is extremely ill-conditioned, numerical instability may occur [G].
- **Zero Denominator**: If $\mathbf{x}^\top \hat{\Sigma}_x^{-1} \mathbf{x}$ is zero (unlikely for positive definite $\hat{\Sigma}_x$ but possible due to precision errors), $\hat{\tau}(\mathbf{x})$ is undefined [G].
- **Transmittance**: If $\tau(\mathbf{x}) = 0$, the density is zero [S1]. The formula handles this via the $\tau^2$ term, but the intermediate covariance $\hat{\Sigma}_x$ still depends on $\tau$ [S1].

## Operating characteristics
- **Time Complexity**: Dominated by the inversion of a $3 \times 3$ matrix and determinant calculation, which is $O(1)$ (constant time relative to scene size, but dependent on dimensionality) [G]. Specifically, matrix inversion is roughly 20-30 floating-point operations. Not given in the sources.
- **Memory Complexity**: $O(1)$ auxiliary memory for the evaluation step [G].
- **Strengths**: Avoids the explicit construction of the $2 \times 2$ projection matrix $F_x$ and its associated basis vectors, which can be numerically unstable or expensive to compute [S1]. It directly uses the 3D covariance and ray direction [S1].
- **Limitations**: Requires the computation of the full $3 \times 3$ inverse and determinant, which is slightly more expensive than a pure 2D projection if the 2D basis is already available [G]. It is specific to ray-based evaluation and not directly applicable to rasterization without adaptation [G].

## Background
This method is derived from the mathematical analysis of projecting 3D Gaussians onto rays, specifically detailed in the paper "Hardware-Rasterized Ray-Based Gaussian Splatting" [S1]. It utilizes Proposition A.6 from that work, which provides identities for block matrices to simplify the determinant and inverse of the projected covariance [S1]. The approach is part of the broader effort to optimize 3D Gaussian Splatting for ray-based rendering pipelines, aiming to reduce the computational overhead of per-pixel Gaussian evaluation [S1].

## Sources
[S1] Hardware-Rasterized Ray-Based Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.00054, fetched 2026-11-04
