# Raised Cosine Splatting

Also called: 3DRCS, Modified Raised Cosine

## Overview
Raised Cosine Splatting is a volume rendering technique that uses a raised cosine function as the radial basis function for splatting 3D Gaussians, requiring a specific correction factor to scale the 3D covariance matrix [S1]. It is distinguished from its parent [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md) by its specific trigonometric functional form and from [Quadratic Spline Splatting](8112-quadratic-spline-splatting.md) by its smooth, single-pulse decay rather than piecewise polynomial segments [S1]. It offers modestly improved visual quality for fine details compared to standard Gaussian splatting [S1].

## How it works
**Inputs:**
- 3D Gaussian parameters: mean $\mu'$, covariance matrix $\Sigma'$, and weight $w$ [S1].
- Projection matrix to transform 3D to 2D screen space [G].
**Outputs:**
- 2D conic matrix $\mathbf{C}$ (inverse covariance) for rasterization [G].
- Alpha value $\alpha$ for blending [S1].
**Data Structures:**
- The 3D covariance $\Sigma'$ is transformed into a 2D conic matrix $\mathbf{C}$ [G]. In the implementation, $\mathbf{C}$ is stored as three scalars corresponding to the symmetric 2×2 matrix entries $a = \mathbf{C}_{00}$, $b = \mathbf{C}_{01}$, $c = \mathbf{C}_{11}$ [G].
- The squared Mahalanobis distance is computed as $ellipse = a \cdot d_x^2 + c \cdot d_y^2 + 2 \cdot b \cdot d_x \cdot d_y$ [S1].
**Steps:**
1. **Covariance Correction:** Multiply the 3D covariance matrix $\Sigma'$ by a correction factor $k_{corr} = 0.655$ [S1].
   $$ \Sigma'_{corrected} = \Sigma' \times 0.655 $$
2. **Projection:** Transform the corrected 3D covariance into a 2D conic matrix $\mathbf{C}$ (inverse covariance) using standard view-space projection and Jacobian transformation [G].
3. **Distance Calculation:** For a pixel at screen coordinates $(x, y)$ and splat center $(\mu'_x, \mu'_y)$, compute the displacement vector $\mathbf{d} = (x - \mu'_x, y - \mu'_y)$ [S1]. Compute the squared Mahalanobis distance (ellipse value):
   $$ ellipse = a \cdot d_x^2 + c \cdot d_y^2 + 2 \cdot b \cdot d_x \cdot d_y $$
4. **Boundary Check:** If $ellipse < 0$ or $ellipse > 6.25$, skip the splat (continue) [S1]. This limits the 2D ellipse to restrict the kernel to one pulse [S1].
5. **Kernel Evaluation:**
   - Compute the square root of the ellipse value: $d_M = \sqrt{ellipse}$ [S1].
   - Compute the scaling factor $\xi = \frac{5}{2\pi}$, so the argument to the cosine is $\frac{\pi \cdot d_M}{2.5}$ [S1].
   - Compute the base weight:
     $$ Cosine = 0.5 + 0.5 \cdot \cos\left(\frac{\pi \cdot d_M}{2.5}\right) $$
   - Compute the final alpha:
     $$ \alpha = \min(0.99, w \cdot Cosine) $$
   [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def raised_cosine_splat_forward(conic_a, conic_b, conic_c, w, mu_2d, pixel_pos):
    """
    Forward pass for a single splat at a single pixel.
    conic_a, conic_b, conic_c: Entries of the 2D conic matrix (inverse covariance)
    w: scalar weight
    mu_2d: 2D mean (x, y)
    pixel_pos: 2D pixel position (x, y)
    Returns: alpha value
    """
    dx = pixel_pos[0] - mu_2d[0]
    dy = pixel_pos[1] - mu_2d[1]
    ellipse = conic_a * dx * dx + conic_c * dy * dy + 2.0 * conic_b * dx * dy

    if ellipse < 0 or ellipse > 6.25:
        return 0.0

    ellipse_root = math.sqrt(ellipse)
    ellipse_factor = math.pi * ellipse_root / 2.5
    cosine_val = 0.5 + 0.5 * math.cos(ellipse_factor)
    alpha = min(0.99, w * cosine_val)

    return alpha

def raised_cosine_splat_backward(dL_dalpha, conic_a, conic_b, conic_c, dL_dconic):
    """
    Backward pass for gradients w.r.t. 2D covariance matrix entries.
    dL_dconic: Gradients of loss w.r.t. conic matrix entries [a, b, c]
    Returns: dL_da, dL_db, dL_dc
    """
    correction_factor = 0.655
    denom = conic_a * conic_c - conic_b * conic_b
    denom2inv = 1.0 / denom

    dL_dconic_a = dL_dconic[0]
    dL_dconic_b = dL_dconic[1]
    dL_dconic_c = dL_dconic[2]

    dL_da = correction_factor * denom2inv * (
        -conic_c * conic_c * dL_dconic_a +
        2.0 * conic_b * conic_c * dL_dconic_b +
        (denom - conic_a * conic_c) * dL_dconic_c
    )

    dL_dc = correction_factor * denom2inv * (
        -conic_a * conic_a * dL_dconic_c +
        2.0 * conic_a * conic_b * dL_dconic_b +
        (denom - conic_a * conic_c) * dL_dconic_a
    )

    # Source snippet for dL_db is truncated; standard chain rule applies [G]
    dL_db = correction_factor * denom2inv * 2.0 * (
        conic_b * conic_c * dL_dconic_a +
        (denom - 2.0 * conic_a * conic_c) * dL_dconic_b +
        conic_a * conic_b * dL_dconic_c
    )

    # Gradients w.r.t. 3D covariance require the projection Jacobian, which is not provided in the sources [G]
    return dL_da, dL_db, dL_dc
```

**Parameters:**
- `correctionFactor`: 0.655 [S1].
- `alpha` clamp: 0.99 [S1].
- `ellipse` max: 6.25 [S1].

**Edge Cases:**
- If $ellipse < 0$, the splat is skipped [S1].
- If $ellipse > 6.25$, the splat is skipped [S1].
- Precision issues near the boundary 6.25 should be handled by the skip condition [S1].

## Subtopics

### [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md)
This family provides separable and spherically symmetric reconstruction filters for splatting, primarily used in volume rendering. It is distinguished from its parent [Raised Cosine Splatting](9916-raised-cosine-splatting.md) by offering specific functional forms (Gaussian and Cosine Bell) that allow for efficient 1D separable implementation or exact spherical symmetry, rather than relying on a single radial basis function with a covariance correction [G].

## Operating characteristics
- **Performance:** In 1D simulation reconstruction error (MSE) with N=10 components, Modified Raised Cosine achieved 0.00004, outperforming Gaussian (0.0001) [S1]. With N=8 components, it achieved better reconstruction than Gaussians with N=10 [S1].
- **Visual Quality:** Provides modestly improved visual quality compared to Gaussians, particularly for fine details like buttons, marks, strings, and pot edges [S1].
- **Limitations:** The kernel is limited to one pulse due to the boundary check on the ellipse value [S1].

## Background
Raised Cosine Splatting was introduced in the DARB-Splatting paper [S1]. It is part of the broader effort to generalize splatting with decaying anisotropic radial basis functions [S1].

## Sources
[S1] DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions, https://doi.org/10.1109/WACV61042.2026.00438, fetched 2026-10-30
