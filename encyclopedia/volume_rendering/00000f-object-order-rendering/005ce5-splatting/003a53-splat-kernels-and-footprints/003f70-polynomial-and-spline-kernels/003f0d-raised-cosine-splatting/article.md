# Raised Cosine Splatting

Also called: 3DRCS, Modified Raised Cosine

## Overview
Raised Cosine Splatting is a volume rendering technique that replaces the standard Gaussian radial basis function with a compactly supported raised cosine kernel to improve the reconstruction of fine geometric details [S1]. It provides modestly improved visual quality compared to Gaussians, particularly for high-frequency details like buttons, marks, strings, and pot edges [S1].

## How it works
**Inputs:**
*   3D covariance matrix $\Sigma$ (or its inverse, the conic matrix $C$) representing the splat's shape and orientation [S1].
*   Weight $w$ (opacity contribution) [S1].
*   Pixel coordinates $(x, y)$ relative to the splat center [S1].

**Outputs:**
*   Alpha value $\alpha$ for the pixel [S1].

**Data Structures:**
The method operates on the 2D projected covariance matrix (or conic matrix) [S1]. The implementation uses a conic matrix representation where the inverse covariance is stored as coefficients $(a, b, c)$ corresponding to the quadratic form $a d_x^2 + 2b d_x d_y + c d_y^2$ [S1].

**Parameters:**
*   `correctionFactor`: A scalar multiplier applied to the covariance matrix. Value: $0.655$ [S1].
*   `ellipseThreshold`: The maximum squared distance for the kernel support. Value: $6.25$ [S1].
*   `alphaClip`: Maximum alpha value to prevent over-saturation. Value: $0.99$ [S1].

**Steps:**

1.  **Covariance Correction:** Multiply the 3D covariance matrix by the `correctionFactor` ($0.655$) [S1].
2.  **Compute Squared Ellipse Distance ($d_M^2$):** Calculate the squared Mahalanobis distance from the pixel to the splat center using the conic coefficients and pixel offsets $d_x, d_y$:
    $$ ellipse = a \cdot d_x^2 + 2 \cdot b \cdot d_x \cdot d_y + c \cdot d_y^2 $$
    [S1]
3.  **Boundary Check:** If $ellipse < 0$ or $ellipse > 6.25$, the pixel is outside the support. Skip the splat for this pixel [S1].
4.  **Compute Kernel Weight:**
    a. Calculate the square root of the ellipse distance: $d_M = \sqrt{ellipse}$ [S1].
    b. Calculate the scaling factor. The source defines `ellipseFactor` as $\frac{\pi \cdot d_M}{2.5}$, which corresponds to $\xi = \frac{5}{2\pi}$ in the general form $\frac{1}{\xi}d_M$ [S1].
    $$ \text{arg} = \frac{\pi \cdot d_M}{2.5} $$
    c. Compute the cosine weight:
    $$ \text{Cosine} = 0.5 + 0.5 \cdot \cos(\text{arg}) $$
    [S1]
5.  **Compute Alpha:**
    $$ \alpha = \min(0.99, w \cdot \text{Cosine}) $$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def raised_cosine_splatting(d_x, d_y, conic_a, conic_b, conic_c, weight):
    """
    Computes the alpha value for a pixel using Raised Cosine Splatting.
    
    Args:
        d_x: x-offset from splat center.
        d_y: y-offset from splat center.
        conic_a: Coefficient 'a' of the conic matrix (inverse covariance).
        conic_b: Coefficient 'b' of the conic matrix (off-diagonal).
        conic_c: Coefficient 'c' of the conic matrix.
        weight: Base weight/opacity of the splat.
        
    Returns:
        alpha: The computed alpha value.
    """
    # Step 2: Compute squared ellipse distance (dM^2)
    ellipse = conic_a * (d_x ** 2) + 2.0 * conic_b * d_x * d_y + conic_c * (d_y ** 2)
    
    # Step 3: Boundary check
    if ellipse < 0.0 or ellipse > 6.25:
        return 0.0
    
    # Step 4: Compute kernel weight
    d_M = math.sqrt(ellipse)
    arg = math.pi * d_M / 2.5
    cosine_weight = 0.5 + 0.5 * math.cos(arg)
    
    # Step 5: Compute alpha with clipping
    alpha = min(0.99, weight * cosine_weight)
    
    return alpha
```

**Backward Propagation (Gradients):**
The source provides gradients for the loss $L$ with respect to the conic matrix entries ($a, b, c$) [S1]. The correction factor $0.655$ is applied to the gradients of the conic matrix entries [S1].
Let $denom = a \cdot c - b^2$.
Let $denom2inv = 1 / denom$.
The gradients are computed as:
$$ \frac{\partial L}{\partial a} = 0.655 \cdot denom2inv \cdot \left(-c^2 \frac{\partial L}{\partial C_{aa}} + 2bc \frac{\partial L}{\partial C_{ab}} + (denom - ac) \frac{\partial L}{\partial C_{bb}}\right) $$
$$ \frac{\partial L}{\partial c} = 0.655 \cdot denom2inv \cdot \left(-a^2 \frac{\partial L}{\partial C_{bb}} + 2ab \frac{\partial L}{\partial C_{ab}} + (denom - ac) \frac{\partial L}{\partial C_{aa}}\right) $$
$$ \frac{\partial L}{\partial b} = 0.655 \cdot denom2inv \cdot 2 \left(bc \frac{\partial L}{\partial C_{aa}} - (a^2+c^2) \frac{\partial L}{\partial C_{ab}} + ab \frac{\partial L}{\partial C_{bb}}\right) $$
*Note: The source snippet truncates the full expression for $\frac{\partial L}{\partial b}$, but the pattern follows the chain rule through the conic matrix inversion [S1].*

## Subtopics

### [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md)
This family provides separable and spherically symmetric reconstruction filters for splatting, primarily used in volume rendering. It is distinguished from its parent [Raised Cosine Splatting](9916-raised-cosine-splatting.md) by offering specific functional forms (Gaussian and Cosine Bell) that allow for efficient 1D separable implementation or exact spherical symmetry, rather than relying on a single radial basis function with a covariance correction [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel per splat, as it involves basic arithmetic operations and a cosine evaluation [G].
*   **Memory Complexity:** $O(1)$ additional memory per splat [G].
*   **Performance:** In 1D simulation reconstruction error (MSE) tests, Modified Raised Cosine achieved $0.00004$ with $N=10$ components, outperforming Gaussian ($0.0001$) [S1]. With $N=8$ components, it achieved better reconstruction than Gaussians with $N=10$ [S1].
*   **Visual Quality:** Provides modestly improved visual quality compared to Gaussians, particularly for fine details like buttons, marks, strings, and pot edges on datasets such as Mip-NeRF 360, Tanks&Temples, and Deep Blending [S1].
*   **Limitations:** The compact support requires careful handling of the boundary check to avoid artifacts at the edge of the footprint [G].

## Background
Raised Cosine Splatting was introduced in the paper "DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions" [S1]. It was developed to address the limitations of Gaussian kernels in reconstructing fine details and sharp edges, as demonstrated on Mip-NeRF 360, Tanks&Temples, and Deep Blending datasets [S1]. It builds on the principles of [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md) by using a compactly supported analytic function [G].

## Sources
[S1] DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions, https://doi.org/10.1109/WACV61042.2026.00438, fetched 2026-10-30
