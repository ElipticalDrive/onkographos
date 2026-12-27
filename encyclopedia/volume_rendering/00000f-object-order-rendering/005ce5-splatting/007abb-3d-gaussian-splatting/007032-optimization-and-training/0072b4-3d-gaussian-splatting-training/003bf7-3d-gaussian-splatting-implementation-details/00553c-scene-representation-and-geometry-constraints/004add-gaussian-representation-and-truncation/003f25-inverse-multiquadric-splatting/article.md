# Inverse Multiquadric Splatting

Also called: 3DIQS, Inverse Multiquadric

## Overview
Inverse Multiquadric (IMQ) Splatting replaces the standard Gaussian density function with an inverse multiquadric radial basis function to define the splat's alpha contribution [S1]. It modifies the forward and backward propagation of the CUDA rasterizer to support this alternative kernel [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{G_i\}$, each defined by mean $\boldsymbol{\mu}_i$, 3D covariance $\boldsymbol{\Sigma}_i$, opacity $\alpha_i$, and view-dependent color $\mathbf{c}_i(\omega)$ [G]. The rasterizer receives the projected 2D conic matrix $\mathbf{C}'$ (inverse of the 2D covariance $\boldsymbol{\Sigma}'_{2 \times 2}$) and the 2D mean $\boldsymbol{\mu}'$ [S1].
*   **Output:** The alpha value $\alpha$ for each pixel covered by the splat, and gradients $\frac{\partial L}{\partial \boldsymbol{\mu}'}$ and $\frac{\partial L}{\partial \mathbf{C}'}$ for backpropagation [S1].

**Data Structures:**
The implementation modifies the CUDA rasterizer kernel [S1]. Key variables include:
*   `con_o`: A struct or vector containing the conic matrix elements and opacity. `con_o.x`, `con_o.y`, `con_o.z` correspond to the upper-triangular elements of the 2D conic matrix $\mathbf{C}' = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$. `con_o.w` is the base opacity [S1].
*   `d`: A 2D vector $(d.x, d.y)$ representing the offset from the splat center to the pixel center, i.e., $\mathbf{z} = \mathbf{x} - \boldsymbol{\mu}'$ [S1].
*   `correctionFactor`: A scalar multiplier applied to the covariance matrices. Value: $1.38$ [S1].

**Formulas:**
The 3D inverse multiquadric function is defined as [S1]:
$$ f(d_M) = \frac{1}{\frac{1}{\xi} (d_M)^2 + 1}, \quad d_M \geq 0 $$
where $\xi$ is a parameter. In the 2D rasterization context, the splat weight $w$ is computed using the projected 2D conic matrix $\mathbf{C}' = (\boldsymbol{\Sigma}'_{2 \times 2})^{-1}$ [S1]:
$$ w = \frac{1}{\left[ \frac{1}{\xi} \mathbf{z}^T \mathbf{C}' \mathbf{z} + 1 \right]} $$
The term $\mathbf{z}^T \mathbf{C}' \mathbf{z}$ is computed as the `ellipse` variable in the source code [S1]:
$$ \text{ellipse} = a \cdot d.x^2 + c \cdot d.y^2 + 2b \cdot d.x \cdot d.y $$
where $a = \text{con\_o}.x$, $b = \text{con\_o}.y$, $c = \text{con\_o}.z$ [S1].

The final alpha is calculated as [S1]:
$$ \alpha = \min(0.99, \text{con\_o}.w \cdot G) $$
where $G = \frac{1}{\text{ellipse} + 1}$ is the IMQ weight [S1].

**Parameters:**
*   `correctionFactor`: $1.38$ [S1]. This factor is applied to the 3D covariance $\boldsymbol{\Sigma}$ and the 2D covariance $\boldsymbol{\Sigma}'_{2 \times 2}$ to adjust the spread of the splat [S1].

**Steps:**
1.  **Covariance Correction:** Multiply the 3D covariance matrix $\boldsymbol{\Sigma}$ by `correctionFactor` ($1.38$) before projection [S1].
2.  **Projection:** Project the corrected 3D Gaussian to 2D to obtain the 2D conic matrix $\mathbf{C}'$ and mean $\boldsymbol{\mu}'$ [G].
3.  **2D Covariance Correction:** Multiply the 2D covariance matrix $\boldsymbol{\Sigma}'_{2 \times 2}$ by `correctionFactor` ($1.38$) [S1].
4.  **Ellipse Calculation:** For each pixel $(x, y)$ within the bounding box of the splat, compute the offset $\mathbf{z} = (d.x, d.y) = (x - \mu'_x, y - \mu'_y)$. Calculate:
    $$ \text{ellipse} = \text{con\_o}.x \cdot d.x^2 + \text{con\_o}.z \cdot d.y^2 + 2 \cdot \text{con\_o}.y \cdot d.x \cdot d.y $$
5.  **Boundary Checks:**
    *   If $\text{ellipse} \leq 0$, skip the pixel (continue) [S1].
    *   If $\text{ellipse} \geq 9$, skip the pixel (continue) [S1]. This limits the effective support of the splat [S1].
6.  **Weight Calculation:** Compute the IMQ weight:
    $$ G = \frac{1}{\text{ellipse} + 1} $$
    *(Note: The source code uses `1.f / (ellipse + 1.f)`, implying $\xi=1$ in the 2D formula context or absorbed into the conic matrix scaling)* [S1].
7.  **Alpha Computation:**
    $$ \alpha = \min(0.99, \text{con\_o}.w \cdot G) $$
8.  **Blending:** Composite $\alpha$ and color into the framebuffer [G].

**Backward Pass (Gradients):**
Given the loss gradient w.r.t. alpha, $dL/d\alpha$:

1.  Compute gradient w.r.t. $G$:
    $$ \frac{dL}{dG} = \text{con\_o}.w \cdot \frac{dL}{d\alpha} $$
2.  Compute gradient w.r.t. `ellipse`:
    $$ \frac{dL}{d(\text{ellipse})} = \frac{dL}{dG} \cdot \frac{-1}{(\text{ellipse} + 1)^2} $$
3.  Compute gradients w.r.t. mean components ($d.x, d.y$):
    $$ \frac{dL}{d(d.x)} = \frac{dL}{dG} \cdot \frac{-2}{(\text{ellipse} + 1)^2} (d.x \cdot \text{con\_o}.x + d.y \cdot \text{con\_o}.y) $$
    $$ \frac{dL}{d(d.y)} = \frac{dL}{dG} \cdot \frac{-2}{(\text{ellipse} + 1)^2} (d.x \cdot \text{con\_o}.y + d.y \cdot \text{con\_o}.z) $$
4.  Compute gradients w.r.t. conic matrix elements ($a, b, c$):
    $$ \frac{dL}{da} = \frac{dL}{dG} \cdot \frac{-1}{(\text{ellipse} + 1)^2} d.x^2 $$
    $$ \frac{dL}{db} = \frac{dL}{dG} \cdot \frac{-2}{(\text{ellipse} + 1)^2} d.x \cdot d.y $$
    $$ \frac{dL}{dc} = \frac{dL}{dG} \cdot \frac{-1}{(\text{ellipse} + 1)^2} d.y^2 $$
5.  Apply `correctionFactor` to the gradients of the covariance/conic matrices as per the chain rule, since the covariance was scaled in the forward pass [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_splat(con_o, d, correction_factor=1.38):
    """
    con_o: dict or struct with keys x, y, z (conic matrix a,b,c) and w (opacity)
    d: tuple (dx, dy) offset from mean
    """
    a, b, c = con_o['x'], con_o['y'], con_o['z']
    dx, dy = d[0], d[1]
    
    # 1. Calculate ellipse term (z^T C' z)
    ellipse = a * dx * dx + c * dy * dy + 2.0 * b * dx * dy
    
    # 2. Boundary checks
    if ellipse <= 0.0 or ellipse >= 9.0:
        return None, None
        
    # 3. Compute IMQ weight G
    G = 1.0 / (ellipse + 1.0)
    
    # 4. Compute alpha
    alpha = min(0.99, con_o['w'] * G)
    
    return alpha, G

def backward_splat(con_o, d, dL_dalpha, correction_factor=1.38):
    """
    Returns gradients w.r.t. conic matrix elements (a,b,c) and mean offset (dx, dy).
    """
    a, b, c = con_o['x'], con_o['y'], con_o['z']
    dx, dy = d[0], d[1]
    
    ellipse = a * dx * dx + c * dy * dy + 2.0 * b * dx * dy
    
    # Gradient w.r.t. G
    dL_dG = con_o['w'] * dL_dalpha
    
    # Gradient w.r.t. ellipse: dG/dE = -1/(E+1)^2
    denom_sq = (ellipse + 1.0) ** 2
    dL_d_ellipse = dL_dG * (-1.0 / denom_sq)
    
    # Gradients w.r.t. conic matrix elements (a, b, c)
    dL_da = dL_d_ellipse * (dx * dx)
    dL_db = dL_d_ellipse * (2.0 * dx * dy)
    dL_dc = dL_d_ellipse * (dy * dy)
    
    # Gradients w.r.t. mean offset (via dx, dy)
    # d(ellipse)/dx = 2*a*dx + 2*b*dy
    # d(ellipse)/dy = 2*c*dy + 2*b*dx
    dL_d_dx = dL_d_ellipse * (2.0 * a * dx + 2.0 * b * dy)
    dL_d_dy = dL_d_ellipse * (2.0 * c * dy + 2.0 * b * dx)
    
    # Apply correction factor to covariance/conic gradients
    # The forward pass scaled the covariance, so gradients w.r.t covariance are scaled
    dL_da *= correction_factor
    dL_db *= correction_factor
    dL_dc *= correction_factor
    
    return {
        'dL_da': dL_da,
        'dL_db': dL_db,
        'dL_dc': dL_dc,
        'dL_d_dx': dL_d_dx,
        'dL_d_dy': dL_d_dy
    }
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The formula $1/(\text{ellipse}+1)$ is safe as long as $\text{ellipse} \geq 0$. The check `ellipse <= 0` handles the degenerate case where the pixel is exactly at the center or the conic is singular in a way that produces negative values due to precision errors [S1].
*   **Truncation:** The hard cutoff at `ellipse >= 9` limits the splat's influence. Pixels beyond this threshold receive no gradient, which may affect training stability for large splats if not handled carefully [S1].
*   **Correction Factor:** The value $1.38$ is specific to this implementation [S1]. Using a different value requires re-evaluation of the splat spread.

## Operating characteristics
*   **Time Complexity:** Same as standard Gaussian splatting, $O(N \cdot K)$ where $N$ is the number of Gaussians and $K$ is the number of pixels per splat [G]. The IMQ evaluation involves a division and lacks exponential optimization, but the boundary check `ellipse >= 9` may reduce the average number of pixels processed per splat [S1].
*   **Memory Complexity:** No additional memory overhead compared to standard 3DGS, as it uses the same data structures [G].
*   **Strengths:** Provides a different decay profile that may better fit certain scene geometries or textures compared to the Gaussian kernel [S1].
*   **Limitations:** The hard truncation at `ellipse = 9` may introduce artifacts if the splat is large. The correction factor $1.38$ is a hyperparameter that may need tuning for different scenes [S1].
*   **When to use:** When the Gaussian kernel's decay is too slow or too fast for the specific visual characteristics of the scene, or when experimenting with alternative radial basis functions for differentiable rendering [S1].

## Background
Inverse Multiquadric Splatting was introduced in the context of generalizing splatting with decaying anisotropic radial basis functions [S1]. It is presented in the paper "DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions" [S1]. The method modifies the forward and backward propagation of the CUDA rasterizer to support the IMQ function as an alternative to the Gaussian kernel [S1].

## Sources
[S1] DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions, https://doi.org/10.1109/WACV61042.2026.00438, fetched 2026-10-30
