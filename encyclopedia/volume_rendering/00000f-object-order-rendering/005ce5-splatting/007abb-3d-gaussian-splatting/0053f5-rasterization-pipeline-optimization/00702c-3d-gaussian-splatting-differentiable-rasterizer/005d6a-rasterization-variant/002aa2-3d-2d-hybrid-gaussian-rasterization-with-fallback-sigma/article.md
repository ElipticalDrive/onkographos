# 3D/2D Hybrid Gaussian Rasterization with Fallback Sigma


## Overview
This method renders 3D Gaussians by combining a 3D geometric sigma calculation with a 2D screen-space fallback sigma to determine the effective spread of each splat [S1, unofficial]. It addresses inaccurate alpha culling and rendering artifacts when Gaussians are far from the camera or when the 3D covariance projection is numerically unstable [S1, unofficial]. It differs from standard rasterization by using a hybrid sigma bound for tighter alpha thresholds, and from [Masked-Rasterization](4366-masked-rasterization.md) by employing a continuous sigma value instead of a binary mask [S1, unofficial].

## How it works
**Inputs:**
*   `tmp`: Clip-space coordinates for each Gaussian per camera, shape $[C, N, 3]$ [S1, unofficial].
*   `opacities`: Per-Gaussian opacity per camera, shape $[C, N]$ [S1, unofficial].
*   `colors`: Per-Gaussian color per camera, shape $[C, N, 3]$ [S1, unofficial].
*   `normals`: Per-Gaussian normal per camera, shape $[C, N, 3]$ [S1, unofficial].
*   `means2d`: Pre-computed 2D screen-space means per camera, shape $[C, N, 2]$ [S1, unofficial].
*   `background`: Optional background color per camera, shape $[C, 3]$ [S1, unofficial].
*   `H`, `W`: Output image height and width [S1, unofficial].

**Outputs:**
*   `render_colors`: Accumulated RGB images, shape $[C, H, W, 3]$ [S1, unofficial].
*   `render_normals`: Accumulated normal images, shape $[C, H, W, 3]$ [S1, unofficial].
*   `render_alphas`: Accumulated alpha images, shape $[C, H, W, 1]$ [S1, unofficial].

**Parameters:**
*   `MAX_ALPHA`: Maximum alpha value per splat (default $1.0$) [S1, unofficial].
*   `ALPHA_THRESHOLD`: Minimum alpha to process (default $0.01$) [S1, unofficial].
*   `TRANSMITTANCE_THRESHOLD`: Minimum transmittance to continue loop (default $0.0001$) [S1, unofficial].
*   `EPSILON`: Small constant for depth check (default $10^{-10}$) [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize `render_colors`, `render_normals`, and `render_alphas` to $0$ [S1, unofficial].
2.  **Pixel Loop:** Iterate over each camera $c$, pixel row $p_{yf}$, and pixel column $p_{xf}$ [S1, unofficial].
3.  **Transmittance Init:** Set current transmittance $T = 1.0$ for the current pixel [S1, unofficial].
4.  **Gaussian Loop:** Iterate through all Gaussians $gid$ from $0$ to $N-1$ [S1, unofficial].
    a.  **Projection Check:** Extract `tmp[c, gid]` as $(t_0, t_1, t_2)$ [S1, unofficial]. If $|t_2| < \text{EPSILON}$, skip this Gaussian [S1, unofficial].
    b.  **Screen Coordinates:** Calculate $u_s = t_0 / t_2$ and $v_s = t_1 / t_2$ [S1, unofficial].
    c.  **3D Sigma Calculation:** Calculate $\sigma_{3d} = u_s^2 + v_s^2$ [S1, unofficial].
    d.  **2D Fallback Sigma Calculation:** Retrieve $\boldsymbol{\mu}_{2d} = \text{means2d}[c, gid]$ [S1, unofficial]. Calculate $dx = p_{xf} - \mu_{2d}[0]$ and $dy = p_{yf} - \mu_{2d}[1]$ [S1, unofficial]. Then $\sigma_{2d} = 2.0 \times (dx^2 + dy^2)$ [S1, unofficial].
    e.  **Hybrid Sigma:** Calculate $\sigma = 0.5 \times \min(\sigma_{3d}, \sigma_{2d})$ [S1, unofficial].
    f.  **Negative Sigma Guard:** If $\sigma < 0.0$, skip this Gaussian [S1, unofficial].
    g.  **Alpha Calculation:** Calculate $\alpha = \min(\text{opacities}[c, gid] \times \exp(-\sigma), \text{MAX\_ALPHA})$ [S1, unofficial].
    h.  **Alpha Culling:** If $\alpha < \text{ALPHA\_THRESHOLD}$, skip this Gaussian [S1, unofficial].
    i.  **Transmittance Culling:** If $T < \text{TRANSMITTANCE\_THRESHOLD}$, break the Gaussian loop for this pixel [S1, unofficial].
    j.  **Compositing:** Calculate weight $w = T \times \alpha$ [S1, unofficial]. Add $w \times \text{colors}[c, gid]$ to `render_colors[c, py, px]` [S1, unofficial]. Add $w \times \text{normals}[c, gid]$ to `render_normals[c, py, px]` [S1, unofficial]. Update $T \leftarrow T \times (1.0 - \alpha)$ [S1, unofficial].
5.  **Alpha Finalization:** After the Gaussian loop, set `render_alphas[c, py, px, 0] = 1.0 - T` [S1, unofficial].
6.  **Background Addition:** If `background` is provided, for each camera $c$, add $(1.0 - \text{render\_alphas}[c]) \times \text{background}[c]$ to `render_colors[c]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hybrid_rasterization_with_fallback_sigma(
    tmp: list,          # [C, N, 3] clip-space coordinates
    opacities: list,    # [C, N]
    colors: list,       # [C, N, 3]
    normals: list,      # [C, N, 3]
    means2d: list,      # [C, N, 2]
    background: list,   # [C, 3] or None
    H: int, W: int,
    max_alpha: float = 1.0,
    alpha_threshold: float = 0.01,
    transmittance_threshold: float = 0.0001,
    epsilon: float = 1e-10
) -> tuple:
    """
    Renders 3D Gaussians using hybrid 3D/2D sigma fallback.
    Uses standard Python list indexing for clarity.
    """
    C = len(tmp)
    N = len(tmp[0])
    
    # Initialize output buffers to 0
    render_colors = [[[[0.0] * 3 for _ in range(W)] for _ in range(H)] for _ in range(C)]
    render_normals = [[[[0.0] * 3 for _ in range(W)] for _ in range(H)] for _ in range(C)]
    render_alphas = [[[[0.0] for _ in range(W)] for _ in range(H)] for _ in range(C)]
    
    for c in range(C):
        for pyf in range(H):
            for pxf in range(W):
                T = 1.0
                for gid in range(N):
                    t0, t1, t2 = tmp[c][gid]
                    
                    # Projection Check
                    if abs(t2) < epsilon:
                        continue
                    
                    # Screen Coordinates
                    us = t0 / t2
                    vs = t1 / t2
                    
                    # 3D Sigma Calculation
                    sigma_3d = us * us + vs * vs
                    
                    # 2D Fallback Sigma Calculation
                    mu = means2d[c][gid]
                    dx = pxf - mu[0]
                    dy = pyf - mu[1]
                    sigma_2d = 2.0 * (dx * dx + dy * dy)
                    
                    # Hybrid Sigma
                    sigma = 0.5 * min(sigma_3d, sigma_2d)
                    
                    # Negative Sigma Guard
                    if sigma < 0.0:
                        continue
                    
                    # Alpha Calculation
                    alpha = min(opacities[c][gid] * math.exp(-sigma), max_alpha)
                    
                    # Alpha Culling
                    if alpha < alpha_threshold:
                        continue
                    
                    # Transmittance Culling
                    if T < transmittance_threshold:
                        break
                    
                    # Compositing
                    weight = T * alpha
                    render_colors[c][pyf][pxf][0] += weight * colors[c][gid][0]
                    render_colors[c][pyf][pxf][1] += weight * colors[c][gid][1]
                    render_colors[c][pyf][pxf][2] += weight * colors[c][gid][2]
                    
                    render_normals[c][pyf][pxf][0] += weight * normals[c][gid][0]
                    render_normals[c][pyf][pxf][1] += weight * normals[c][gid][1]
                    render_normals[c][pyf][pxf][2] += weight * normals[c][gid][2]
                    
                    T *= 1.0 - alpha
                
                render_alphas[c][pyf][pxf][0] = 1.0 - T
    
    # Background Addition
    if background is not None:
        for c in range(C):
            bg = background[c]
            for pyf in range(H):
                for pxf in range(W):
                    alpha_val = render_alphas[c][pyf][pxf][0]
                    render_colors[c][pyf][pxf][0] += (1.0 - alpha_val) * bg[0]
                    render_colors[c][pyf][pxf][1] += (1.0 - alpha_val) * bg[1]
                    render_colors[c][pyf][pxf][2] += (1.0 - alpha_val) * bg[2]
                    
    return render_colors, render_normals, render_alphas
```

**Edge Cases and Pitfalls:**
*   **Depth Zero:** If `tmp[2]` is near zero, division by zero occurs. The check `abs(tmp[2]) < EPSILON` handles this [S1, unofficial].
*   **Negative Sigma:** Although unlikely with squared terms, a check `if sigma < 0.0` is included as a safeguard [S1, unofficial].
*   **Numerical Stability:** The hybrid sigma ensures that even if the 3D projection is inaccurate, the 2D fallback provides a reasonable bound [S1, unofficial].

## Subtopics

### [3D Gaussian Splatting Differentiable Rasterizer > Backward Pass](8352-3d-gaussian-splatting-differentiable-rasterizer-backward-pas.md)
Computes gradients for all input parameters (means, colors, opacities, scales, rotations, covariances, and SH coefficients) with respect to the output color gradient. It enables end-to-end differentiable training by propagating loss gradients from the rendered image back to the 3D scene representation. Choose this when gradient flow through the hybrid rasterization variant is required for optimization.

### [Image-Based Gaussian Splatting (IBGS)](8764-image-based-gaussian-splatting-ibgs.md)
Augments standard 3D Gaussian Splatting by predicting a color residual from neighboring training images to capture high-frequency details and view-dependent effects that low-degree spherical harmonics cannot represent. Choose this when rendering quality needs improvement without increasing storage footprint.

### [3D Gaussian Splatting Rendering with Language Features](12439-3d-gaussian-splatting-rendering-with-language-features.md)
Extends the standard rasterizer to simultaneously render a language feature image alongside the RGB image by passing precomputed per-Gaussian language features to the backend. Choose this when multi-modal feature rendering is required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Robust to projection errors; tighter alpha culling improves performance [S1, unofficial].
*   **Limitations:** Requires pre-computation of `means2d`; hybrid sigma calculation adds overhead per pixel [S1, unofficial].
*   **When to Use:** When standard rasterization suffers from artifacts due to inaccurate sigma estimation or when culling efficiency is critical [S1, unofficial].

## Background
This method originates from the `gsplat-mlx` repository, an unofficial implementation of 3D Gaussian Splatting for the MLX framework [S1, unofficial]. It introduces the hybrid sigma approach to improve robustness and culling [S1, unofficial].

## Sources
[S1] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
