# TruncGradGS

Also called: Piecewise truncated gradient, Truncated Gradient Updates

## Overview
TruncGradGS is a modification to the 3D Gaussian Splatting (3DGS) rasterization gradient computation that replaces near-zero Gaussian derivative tails with a linear surrogate to solve the vanishing gradient problem in dynamic scenes with large inter-frame displacements [S1]. It sets itself apart from standard 3DGS by ensuring that Gaussians discarded by the alpha-blending threshold still receive gradient updates, thereby maintaining gradient flow for primitives that are distant or rapidly moving [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D Gaussian parameters (mean $\mu$, covariance $\Sigma$, opacity $\sigma$), 2D pixel coordinates $p$, the alpha-blending discard threshold $\tau$, and the linear slope parameter $m$ [S1].
*   **Outputs:** Modified gradient $\nabla G$ with respect to the Gaussian parameters (specifically the mean $\Delta x$) [S1].

**Data Structures:**
The method operates on the standard 3DGS primitive representation [S1]:
*   Mean $\mu \in \mathbb{R}^3$ [S1].
*   Covariance $\Sigma \in \mathbb{R}^{3 \times 3}$ (positive definite) [S1].
*   Opacity $\sigma \in \mathbb{R}$ [S1].
*   Color $c \in \mathbb{R}^3$ (view-dependent) [S1].

**Numbered Steps:**

1.  **Compute Squared Mahalanobis Distance:**
    For a query pixel $p$ and a Gaussian with mean $\mu$, calculate the squared Mahalanobis distance $d(p)^2$ using the inverse covariance matrix $\Sigma^{-1}$ [S1]:
    $$ d(p)^2 = (\mu - p)^T \Sigma^{-1} (\mu - p) $$
    In the context of the 2D projection used for rasterization, $\Sigma$ refers to the projected 2D covariance, and $p, \mu$ are 2D coordinates [S1].

2.  **Determine Boundary Point ($x_b$):**
    The truncation boundary is defined by the Gaussian isocontour where the density equals the threshold $\tau$: $G_{2D}(x_b) = \tau$ [S1].
    This corresponds to a squared Mahalanobis distance of $-2 \log \tau$ [S1].
    To find the scalar distance $s$ from the pixel $p$ to the boundary point $x_b$ along the ray direction, parametrize the ray as:
    $$ x_b = p + s \frac{\mu - p}{\|\mu - p\|} $$
    Substitute this into the distance equation $(\mu - x_b)^T \Sigma^{-1} (\mu - x_b) = -2 \log \tau$ to form a quadratic equation in $s$ [S1].
    The solution for $s$ is [S1]:
    $$ s = \|\mu - p\| \sqrt{1 \pm \frac{-2 \log \tau}{K}} $$
    where $K$ is defined as [S1]:
    $$ K = a(\mu_x - p_x)^2 + 2b(\mu_x - p_x)(\mu_y - p_y) + c(\mu_y - p_y)^2 $$
    The coefficients $a, b, c$ come from the un-normalized general Gaussian 2D function (conic form) [S1]:
    $$ f(x, y) = \exp\left(-\frac{1}{2} [a(\mu_x - x)^2 + c(\mu_y - y)^2] - b(\mu_x - x)(\mu_y - y)\right) $$
    Select the appropriate root for $s$ that places $x_b$ on the Gaussian splat [S1].

3.  **Calculate True Gradient:**
    Compute the true partial derivative of the 2D Gaussian function $G_{2D}$ with respect to the mean parameter $\Delta x$ (representing the mean offset) [S1].
    The derivative contains interaction terms with the Gaussian function [S1]:
    $$ \frac{\partial G}{\partial \Delta x} $$
    (Specific analytical forms depend on the exact parameterization of $\Delta x$, but it is the standard backpropagated gradient from the rasterizer) [S1].

4.  **Apply Piecewise Truncated Gradient:**
    Determine the gradient update $g$ based on the squared Mahalanobis distance $d(p)^2$ relative to the threshold $-2 \log \tau$ and the sign of the gradient [S1]:

    *   **Case 1 (Inside Threshold):** If $-2 \log G < -2 \log \tau$ (i.e., the pixel is within the effective support), use the true partial derivative:
        $$ g = \frac{\partial G}{\partial \Delta x} $$

    *   **Case 2 (Outside Threshold):** If the Gaussian is outside the threshold, apply a linear surrogate [S1]. First, calculate the bias $b$ to ensure continuity at the boundary $x_b$:
        $$ b = \frac{\partial G}{\partial \Delta x}(x_b) - m x_b $$
        Then, apply the piecewise rule based on the sign of the gradient at the boundary $\frac{\partial G}{\partial \Delta x}(x_b)$ [S1]:
        *   If $\frac{\partial G}{\partial \Delta x}(x_b) < 0$:
            $$ g = \min(m \cdot x + b, \frac{\partial G}{\partial \Delta x}) $$
        *   If $\frac{\partial G}{\partial \Delta x}(x_b) > 0$:
            $$ g = \max(-m \cdot x + b, \frac{\partial G}{\partial \Delta x}) $$
        
        The variable $x$ in the linear terms $mx+b$ represents the distance coordinate along the ray from the pixel to the boundary, effectively scaling the linear surrogate [S1].

5.  **Loss Sign Guard:**
    Only apply the truncated gradient if the Gaussian is decreasing the loss via alpha-blending, i.e., $\frac{\partial L}{\partial \alpha_i} < 0$ [S1]. If $\frac{\partial L}{\partial \alpha_i} \ge 0$, do not apply the truncated gradient [S1]. Applying it when the loss is increasing causes long-range push forces that make Gaussians repel each other [S1].

**Parameters:**
*   $\tau$: The density threshold determining the boundary point. Set to the alpha-blending discard threshold of the rasterizer (typically $1/255$) [S1].
*   $m$: The slope of the linear surrogate gradient. A model parameter controlling the linear scaling of the gradient magnitude [S1].

**Edge Cases and Pitfalls:**
*   **Repulsion:** Applying the truncated gradient when $\frac{\partial L}{\partial \alpha_i} \ge 0$ causes Gaussians to repel each other due to long-range push forces [S1].
*   **Discontinuity:** The method ensures gradient continuity at the boundary $x_b$ by matching the linear surrogate to the true gradient value at that point [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_gaussian_and_grad(mean_2d, cov_inv_2d, point_2d):
    """Computes G and dG/dDelta_x at a given point using the conic form."""
    dx = mean_2d[0] - point_2d[0]
    dy = mean_2d[1] - point_2d[1]
    a, b = cov_inv_2d[0, 0], cov_inv_2d[0, 1]
    c = cov_inv_2d[1, 1]
    exponent = -0.5 * (a * dx**2 + c * dy**2) - b * dx * dy
    G = math.exp(exponent)
    dG_dx = G * (a * dx + b * dy)
    dG_dDelta_x = -dG_dx
    return G, dG_dDelta_x

def truncgradgs_gradient_update(mean_2d, cov_inv_2d, pixel_2d, 
                                current_true_gradient, alpha, sigma, 
                                tau, m, loss_grad_alpha):
    """
    Computes the truncated gradient for a 3D Gaussian splat at a specific pixel.
    
    Args:
        mean_2d: np.array, 2D mean of the Gaussian [mu_x, mu_y]
        cov_inv_2d: np.array, 2x2 inverse covariance matrix of the projected Gaussian
        pixel_2d: np.array, 2D pixel coordinate [p_x, p_y]
        current_true_gradient: float, the standard backpropagated gradient dG/dDelta_x at pixel
        alpha: float, the projected density of the Gaussian at the pixel
        sigma: float, the opacity of the Gaussian
        tau: float, the alpha-blending discard threshold (e.g., 1/255)
        m: float, the slope parameter for the linear surrogate
        loss_grad_alpha: float, the gradient of the loss with respect to alpha (sigma * alpha)
        
    Returns:
        float: The modified gradient to be used for optimization
    """
    # Step 1: Compute Squared Mahalanobis Distance (K)
    diff = mean_2d - pixel_2d
    K = float(diff @ cov_inv_2d @ diff)
    
    # Step 2: Determine if we are inside or outside the threshold
    threshold_val = -2.0 * math.log(tau)
    
    if K < threshold_val:
        # Case 1: Inside threshold, use true gradient
        return current_true_gradient
    
    # Step 3: Loss Sign Guard
    if loss_grad_alpha >= 0:
        # Do not apply truncated gradient if it increases the loss
        return 0.0
    
    # Step 4: Determine Boundary Point distance s
    dist_mu_p = np.linalg.norm(diff)
    if dist_mu_p < 1e-8:
        return current_true_gradient
        
    # s = ||mu - p|| * sqrt(1 + (-2 log tau) / K)
    s = dist_mu_p * math.sqrt(1.0 + threshold_val / K)
    
    # Step 5: Calculate bias b for continuity at boundary
    # Boundary point coordinate along ray
    point_b = pixel_2d + (s / dist_mu_p) * diff
    grad_at_boundary, _ = compute_gaussian_and_grad(mean_2d, cov_inv_2d, point_b)
    
    b = grad_at_boundary - m * s
    
    # Step 6: Apply piecewise rule
    if grad_at_boundary < 0:
        linear_val = m * s + b
        return min(linear_val, current_true_gradient)
    else:
        linear_val = -m * s + b
        return max(linear_val, current_true_gradient)
```

## Subtopics

### Dynamic 3DGS Integration
TruncGradGS is designed to be compatible with dynamic frameworks like 4DGS, addressing the specific challenge of large temporal divergence where primitives move significantly between frames [S1].

### Comparison with Standard 3DGS
Standard 3DGS discards Gaussians with contribution scalar $\sigma_i \alpha_i$ below a threshold, resulting in zero gradients [S1]. TruncGradGS applies the linear surrogate to these discarded Gaussians to maintain gradient flow [S1].

## Operating characteristics
*   **Time Complexity:** The method adds a constant-time overhead per Gaussian-pixel interaction to compute the Mahalanobis distance, solve for the boundary, and apply the piecewise logic [G]. It does not change the asymptotic complexity of the rasterization pass [G].
*   **Memory Complexity:** No additional memory structures are required beyond the standard Gaussian parameters and the scalar parameters $\tau$ and $m$ [S1].
*   **Strengths:** It solves the vanishing gradient problem in dynamic scenes, allowing Gaussians to receive updates even when they are distant or rapidly moving, which improves optimization stability and final reconstruction quality for dynamic content [S1].
*   **Limitations:** Incorrect application (ignoring the loss sign guard) can cause Gaussians to repel each other, leading to instability [S1]. It is specifically beneficial for dynamic scenes; for static scenes with small displacements, the benefit may be marginal compared to the added computational overhead [S1].

## Background
TruncGradGS was introduced in the paper "TruncGradGS: Improved 3D Gaussian Splatting via Truncated Gradient Updates" by T. Morales, N.-Q. Le-Pham, R. Atkins & B.-S. Hua, published in the Proceedings of Eurographics (2026) [S1]. It addresses limitations identified in standard 3DGS rasterization where the exponential falloff of the Gaussian distribution causes gradients to vanish for pixels outside the immediate support, a problem exacerbated in dynamic methods like 4DGS [S1].

## Sources
[S1] TruncGradGS: Improved 3D Gaussian Splatting via Truncated Gradient Updates, https://arxiv.org/abs/2609.03534v1, fetched 2026-10-26
