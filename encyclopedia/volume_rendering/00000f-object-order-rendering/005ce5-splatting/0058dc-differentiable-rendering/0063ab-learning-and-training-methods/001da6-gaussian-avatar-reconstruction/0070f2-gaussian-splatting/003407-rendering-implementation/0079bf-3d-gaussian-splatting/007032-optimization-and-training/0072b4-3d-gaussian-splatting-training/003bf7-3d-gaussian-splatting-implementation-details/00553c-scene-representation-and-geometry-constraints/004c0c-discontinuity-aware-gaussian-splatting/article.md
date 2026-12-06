# Discontinuity-aware Gaussian Splatting

Also called: DisC-GS

## Overview
Discontinuity-aware Gaussian Splatting (DisC-GS) is a framework that enables 3D Gaussian Splatting to represent and render sharp boundaries and discontinuities, addressing the limitation of standard Gaussian Splatting which tends to blur such features [S1]. It differs from sibling methods like [Planar Gaussian Splatting](16706-planar-gaussian-splatting.md) by explicitly modeling boundaries as cubic Bézier curves within the Gaussian's local subspace and applying a "pre-scissoring" operation during rendering, rather than relying solely on geometric constraints or mesh extraction [S1, 14095-mesh-extraction-and-representation.md].

## How it works
**Inputs:** A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, where each Gaussian $G_i$ is defined by mean $\boldsymbol{\mu}_i$, rotation $\mathbf{R}_i$, scale $\mathbf{S}_i$, opacity $\alpha_i$, and color $\mathbf{c}_i$ [S1]. For 2D Gaussian Splatting, the last column of $\mathbf{S}_i$ is fixed to zero [S1]. The input also includes the camera projection matrix $\mathbf{P}$ and viewing transformation matrix $\mathbf{W}$, and a user-defined hyperparameter $M$ (number of Bézier curves per Gaussian) [S1].

**Outputs:** A rendered image $C(p)$ for each pixel $p$, where discontinuities are preserved [S1].

**Data Structures:**
Each Gaussian $G_i$ is augmented with an additional attribute $\mathbf{c}_{\text{curve}} \in \mathbb{R}^{4M \times 2}$ [S1].
*   **Layout:** $\mathbf{c}_{\text{curve}}$ stores $4M$ points in the 2D coordinate system defined by the Gaussian's center $\boldsymbol{\mu}_i$ (origin), rotation matrix column $\mathbf{r}_{1,i}$ (x-axis), and rotation matrix column $\mathbf{r}_{2,i}$ (y-axis) [S1].
*   **Interpretation:** These points serve as control points for $M$ cubic Bézier curves representing the boundaries of the Gaussian's projection [S1].

**Numbered Steps:**

1.  **Local to World Transformation:** For each Gaussian $G_i$, transform the control points from its local 2D subspace to the 3D world space [S1]. Let $\mathbf{c}_{\text{curve}}[i, :]$ denote the $i$-th point in the local attribute (for $i \in \{0, \dots, 4M-1\}$) [S1]. The 3D control points $\mathbf{c}_{\text{3D\_curve}}[i]$ are computed as:
    $$ \mathbf{c}_{\text{3D\_curve}}[i] = \boldsymbol{\mu}_i + \mathbf{c}_{\text{curve}}[i, 0] \times \mathbf{r}_{1,i} + \mathbf{c}_{\text{curve}}[i, 1] \times \mathbf{r}_{2,i} $$
    Note: $\mathbf{r}_{1,i}$ and $\mathbf{r}_{2,i}$ are unit vectors, so normalization is omitted [S1].

2.  **Projection to Image Plane:** Project the 3D control points onto the image plane to obtain the 2D control points $\mathbf{c}_{\text{2D\_curve}}[i]$:
    $$ \mathbf{c}_{\text{2D\_curve}}[i] = \mathbf{P} \mathbf{W} \mathbf{c}_{\text{3D\_curve}}[i] $$
    where $\mathbf{P}$ is the projective transformation matrix and $\mathbf{W}$ is the viewing transformation matrix [S1].

3.  **Implicit Curve Representation:** For each of the $M$ cubic Bézier curves defined by four ordered control points $\boldsymbol{\omega}_0, \boldsymbol{\omega}_1, \boldsymbol{\omega}_2, \boldsymbol{\omega}_3$ (where $\boldsymbol{\omega}_k = \mathbf{c}_{\text{2D\_curve}}[4j+k]$ for curve index $j$), compute the implicit representation $B_{\text{imp}}(x, y)$:
    $$ B_{\text{imp}}(x, y) = \gamma_{xxx} x^3 + \gamma_{xxy} x^2 y + \gamma_{xyy} x y^2 + \gamma_{yyy} y^3 + \gamma_{xx} x^2 + \gamma_{xy} xy + \gamma_{yy} y^2 + \gamma_x x + \gamma_y y + \gamma_0 = 0 $$
    The coefficients $\gamma$ are obtained via $O(1)$ arithmetic operations on the control point coordinates [S1].

4.  **Indicator Function Construction:** Define the single-curve indicator function $g_{\text{sc}}$ for a pixel $p=(x_p, y_p)$:
    $$ g_{\text{sc}}(\boldsymbol{\omega}_0, \boldsymbol{\omega}_1, \boldsymbol{\omega}_2, \boldsymbol{\omega}_3; p) = \begin{cases} 1 & \text{if } B_{\text{imp}}(x_p, y_p) > 0 \\ 0 & \text{otherwise} \end{cases} $$
    For $M > 1$ curves, the combined indicator function $g(p)$ is the product of individual indicators:
    $$ g(p) = \prod_{j=0}^{M-1} g_{\text{sc}}(\mathbf{c}_{\text{2D\_curve}}[4j], \mathbf{c}_{\text{2D\_curve}}[4j+1], \mathbf{c}_{\text{2D\_curve}}[4j+2], \mathbf{c}_{\text{2D\_curve}}[4j+3]; p) $$
    A pixel is "scissored out" ($g(p)=0$) if it is outside at least one of the $M$ curves [S1].

5.  **Discontinuity-Aware Rendering:** Compute the color $C(p)$ using a modified $\alpha$-blending function:
    $$ C(p) = \sum_{i=1}^{N} \mathbf{c}_i \beta_i \prod_{j=1}^{i-1} (1 - \beta_j) $$
    where the effective opacity $\beta_i$ for the $i$-th Gaussian is:
    $$ \beta_i = \alpha_i g_i(p) \exp\left(-\frac{1}{2} (\mathbf{p} - \boldsymbol{\mu}_{i,2D})^\top (\boldsymbol{\Sigma}_{i,2D})^{-1} (\mathbf{p} - \boldsymbol{\mu}_{i,2D})\right) $$
    Here, $\boldsymbol{\mu}_{i,2D}$ and $\boldsymbol{\Sigma}_{i,2D}$ are the projected mean and covariance of the $i$-th Gaussian, and $g_i(p)$ is the indicator function for the $i$-th Gaussian [S1].

6.  **Gradient Approximation:** During backpropagation, use a Bézier-boundary gradient approximation strategy to enable gradients to pass through the discontinuous indicator function $g(p)$, maintaining differentiability for learning $\mathbf{c}_{\text{curve}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cubic_bezier_implicit_coeffs(w0, w1, w2, w3):
    """Computes implicit polynomial coefficients for a cubic Bezier curve from control points."""
    # Standard algebraic implicitization for cubic Bezier curves (O(1) arithmetic)
    # Returns dict of gamma coefficients matching B_imp(x,y) = 0
    x0, y0 = w0
    x1, y1 = w1
    x2, y2 = w2
    x3, y3 = w3
    
    # Coefficients derived via standard implicitization formulas
    a = x0 - 3*x1 + 3*x2 - x3
    b = y0 - 3*y1 + 3*y2 - y3
    c = x0 - 2*x1 + x2
    d = y0 - 2*y1 + y2
    e = x0 - x1
    f = y0 - y1
    
    gamma_xxx = b**3
    gamma_xxy = -3*b**2 * a
    gamma_xyy = 3*b * a**2
    gamma_yyy = -a**3
    
    gamma_xx = 3*b**2 * (3*c - e) - 6*b*a * (3*d - f)
    gamma_xy = -6*b*a * (3*c - e) + 6*a**2 * (3*d - f)
    gamma_yy = 3*a**2 * (3*d - f) - 3*b**2 * (3*e)
    
    gamma_x = 3*b**2 * (3*e) - 6*b*a * (3*f)
    gamma_y = -6*b*a * (3*e) + 6*a**2 * (3*f)
    
    gamma_0 = 3*b**2 * (3*f) - 3*a**2 * (3*e)
    
    return {
        'gamma_xxx': gamma_xxx, 'gamma_xxy': gamma_xxy, 'gamma_xyy': gamma_xyy, 'gamma_yyy': gamma_yyy,
        'gamma_xx': gamma_xx, 'gamma_xy': gamma_xy, 'gamma_yy': gamma_yy,
        'gamma_x': gamma_x, 'gamma_y': gamma_y, 'gamma_0': gamma_0
    }

def bezier_indicator(p, coeffs):
    """Evaluates the implicit function B_imp(x, y) for a pixel p."""
    x, y = p
    g = coeffs
    val = (g['gamma_xxx'] * x**3 + g['gamma_xxy'] * x**2 * y +
           g['gamma_xyy'] * x * y**2 + g['gamma_yyy'] * y**3 +
           g['gamma_xx'] * x**2 + g['gamma_xy'] * x * y +
           g['gamma_yy'] * y**2 + g['gamma_x'] * x +
           g['gamma_y'] * y + g['gamma_0'])
    return val

def pre_scissor_render(gaussians, P, W, M):
    """Renders an image using Discontinuity-aware Gaussian Splatting."""
    H, W_img = 1024, 1024  # Example resolution
    img = np.zeros((H, W_img, 3))
    
    for y in range(H):
        for x in range(W_img):
            p = np.array([x, y], dtype=np.float32)
            color_sum = np.zeros(3)
            alpha_sum = 0.0
            
            for g in gaussians:
                # 1. Local to World
                r1 = g['R'][:, 0]
                r2 = g['R'][:, 1]
                c3d = np.zeros((4*M, 3))
                for i in range(4*M):
                    c3d[i] = g['mu'] + g['ccurve'][i, 0] * r1 + g['ccurve'][i, 1] * r2
                
                # 2. Project to 2D
                c2d = np.zeros((4*M, 2))
                for i in range(4*M):
                    pt_hom = np.append(c3d[i], 1.0)
                    pt_proj = P @ W @ pt_hom
                    c2d[i] = pt_proj[:2] / pt_proj[2]
                
                # 3 & 4. Indicator Function
                g_val = 1.0
                for j in range(M):
                    w0 = c2d[4*j]
                    w1 = c2d[4*j+1]
                    w2 = c2d[4*j+2]
                    w3 = c2d[4*j+3]
                    coeffs = cubic_bezier_implicit_coeffs(w0, w1, w2, w3)
                    if bezier_indicator(p, coeffs) <= 0:
                        g_val = 0.0
                        break
                
                if g_val == 0:
                    continue
                
                # 5. Modified Alpha Blending
                # Standard 3DGS projection for mean and covariance
                mu_2d_hom = P @ W @ np.append(g['mu'], 1.0)
                mu_2d = mu_2d_hom[:2] / mu_2d_hom[2]
                # Covariance projection omitted for brevity; uses standard Jacobian J [S1]
                # Sigma_2D = J @ W @ Sigma_3D @ W.T @ J.T
                # For pseudocode completeness, assume inv_Sigma_2D is precomputed or standard
                dist_sq = np.dot(p - mu_2d, p - mu_2d) # Simplified isotropic for structure
                beta = g['alpha'] * g_val * np.exp(-0.5 * dist_sq)
                
                color_sum += g['color'] * beta * (1 - alpha_sum)
                alpha_sum += beta * (1 - alpha_sum)
            
            img[y, x] = color_sum
    return img
```

**Parameters:**
*   $M$: User-defined hyperparameter representing the number of Bézier curves per Gaussian distribution [S1].

**Edge Cases and Pitfalls:**
*   **Non-differentiability:** The indicator function $g(p)$ is piecewise constant, making the forward rendering process non-differentiable. Naive integration breaks backpropagation [S1].
*   **Zero Gradients:** Even in differentiable segments, the gradient of $g(\cdot)$ with respect to its inputs is zero, which fails to guide the learning of $\mathbf{c}_{\text{curve}}$ without the Bézier-boundary gradient approximation strategy [S1].
*   **Viewpoint Inconsistency:** Using 3D Gaussians can result in viewpoint inconsistency. DisC-GS fixes the last column of the scale matrix $\mathbf{S}$ to be a zero vector for 2D Gaussians to mitigate this [S1].

## Operating characteristics
*   **Time Complexity:** The implicitization of cubic Bézier curves and evaluation of the indicator function is $O(1)$ per curve per pixel [S1]. With $M$ curves per Gaussian and $N$ Gaussians, the overhead per pixel is proportional to $N \times M$ [S1].
*   **Memory Complexity:** Each Gaussian stores an additional attribute $\mathbf{c}_{\text{curve}} \in \mathbb{R}^{4M \times 2}$, increasing memory usage by $8M$ floats per Gaussian [S1].
*   **Strengths:** Enables accurate rendering of sharp boundaries and discontinuities, which standard Gaussian Splatting blurs [S1].
*   **Limitations:** Requires careful handling of differentiability via the gradient approximation strategy [S1]. Performance depends on the choice of $M$ [S1].

## Background
Discontinuity-aware Gaussian Splatting (DisC-GS) was proposed to address the key intrinsic limitation of Gaussian Splatting: its inability to render discontinuities and boundaries accurately [S1]. It is the first effort to enable Gaussian Splatting to represent and render boundaries properly in its image rendering pipeline [S1]. The method builds on the standard 3D Gaussian Splatting representation and incorporates insights from cubic Bézier curves [S1].

## Sources
[S1] DisC-GS: Discontinuity-aware Gaussian Splatting, https://arxiv.org/abs/2405.15196v2, fetched 2026-10-26
