# Gradient of 2D Gaussian PDF (Conic)

Also called: Gradient of 2D Gaussian Probability Density (Normalized/Unnormalized Factor Only), Gradient of 2D Gaussian Probability Density from Conic and Rescale

## Overview
Computes the probability density $p$ and its gradients with respect to the Gaussian mean ($d_p/d\_mean$) and covariance ($d_p/d\_cov$) for a 2D Gaussian [S1, unofficial]. It provides three variants: one including the normalization factor $1/(2\pi\sqrt{\det(\Sigma)})$, one excluding it, and one using the conic representation [S1, unofficial].

## How it works
**Inputs:**
- `xy`: 2D point coordinates (vector $\mathbb{R}^2$) [S1, unofficial].
- `gaussian_mean`: 2D mean vector $\mu$ (vector $\mathbb{R}^2$) [S1, unofficial].
- `gaussian_covariance`: 2x2 covariance matrix $\Sigma$ (matrix $\mathbb{R}^{2\times2}$) [S1, unofficial].
- `conic_and_rescale`: Optional 4D vector for the conic variant, where `x, y, z` form the conic matrix $C$ and `w` is the rescale factor $R$ [S1, unofficial].

**Outputs:**
- `p`: Scalar probability density value [S1, unofficial].
- `d_p_d_mean`: Gradient of $p$ with respect to `gaussian_mean` (vector $\mathbb{R}^2$) [S1, unofficial].
- `d_p_d_cov`: Gradient of $p$ with respect to `gaussian_covariance` or the conic matrix (matrix $\mathbb{R}^{2\times2}$) [S1, unofficial].

**Data Structures:**
- Vectors are 2D. Matrices are 2x2 [S1, unofficial].

**Steps:**
1. **Compute Displacement Vector:** Calculate $\Delta = xy - gaussian\_mean$ [S1, unofficial].
2. **Compute Inverse Covariance (Standard Variants):** For the Standard and Unnormalized variants, compute $\det(\Sigma)$ and $\Sigma^{-1}$ using the adjugate formula [S1, unofficial]. [G] Add a small epsilon to $\det(\Sigma)$ if it approaches zero to prevent division by zero.
3. **Compute Quadratic Form:** Calculate the exponent term $E = -0.5 \cdot \Delta^T \Sigma^{-1} \Delta$ [S1, unofficial].
4. **Compute Density $p$:** Depending on the variant: Normalized: $p = \exp(E) / (2\pi\sqrt{\det(\Sigma)})$; Unnormalized: $p = \exp(E)$; Conic: $p = \exp(E) \cdot R$ [S1, unofficial].
5. **Compute Gradient w.r.t. Mean ($d_p/d\_mean$):** Calculate $d_p/d\_mean = p \cdot \Sigma^{-1} \Delta$ (or $p \cdot C \Delta$ for the conic variant) [S1, unofficial].
6. **Compute Gradient w.r.t. Covariance/Conic ($d_p/d\_cov$):** Normalized: $d_p/d\_cov = -0.5 p (\Sigma^{-1} - \Sigma^{-1} \Delta \Delta^T \Sigma^{-1})$; Unnormalized: $d_p/d\_cov = 0.5 p (\Sigma^{-1} \Delta \Delta^T \Sigma^{-1})$; Conic: $d_p/d\_cov = 0.5 p (C \Delta \Delta^T C)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gradient_2d_gaussian_normalized(xy, gaussian_mean, gaussian_covariance):
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    det_cov = gaussian_covariance[0][0] * gaussian_covariance[1][1] - gaussian_covariance[0][1] * gaussian_covariance[1][0]
    # [G] Guard against zero determinant to prevent division by zero
    if det_cov == 0.0:
        return 0.0, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
    inv_cov = [
        [gaussian_covariance[1][1] / det_cov, -gaussian_covariance[0][1] / det_cov],
        [-gaussian_covariance[1][0] / det_cov, gaussian_covariance[0][0] / det_cov]
    ]
    v = [inv_cov[0][0] * delta[0] + inv_cov[0][1] * delta[1], inv_cov[1][0] * delta[0] + inv_cov[1][1] * delta[1]]
    exponent = -0.5 * (delta[0] * v[0] + delta[1] * v[1])
    p = math.exp(exponent) / (2.0 * math.pi * math.sqrt(det_cov))
    d_p_d_mean = [p * v[0], p * v[1]]
    delta_outer = [[delta[0]*delta[0], delta[0]*delta[1]], [delta[1]*delta[0], delta[1]*delta[1]]]
    temp = [[inv_cov[0][0]*delta_outer[0][0] + inv_cov[0][1]*delta_outer[1][0], inv_cov[0][0]*delta_outer[0][1] + inv_cov[0][1]*delta_outer[1][1]],
            [inv_cov[1][0]*delta_outer[0][0] + inv_cov[1][1]*delta_outer[1][0], inv_cov[1][0]*delta_outer[0][1] + inv_cov[1][1]*delta_outer[1][1]]]
    term1 = [[temp[0][0]*inv_cov[0][0] + temp[0][1]*inv_cov[1][0], temp[0][0]*inv_cov[0][1] + temp[0][1]*inv_cov[1][1]],
             [temp[1][0]*inv_cov[0][0] + temp[1][1]*inv_cov[1][0], temp[1][0]*inv_cov[0][1] + temp[1][1]*inv_cov[1][1]]]
    d_p_d_cov = [[-0.5 * p * (inv_cov[0][0] - term1[0][0]), -0.5 * p * (inv_cov[0][1] - term1[0][1])],
                 [-0.5 * p * (inv_cov[1][0] - term1[1][0]), -0.5 * p * (inv_cov[1][1] - term1[1][1])]]
    return p, d_p_d_mean, d_p_d_cov

def gradient_2d_gaussian_unnormalized(xy, gaussian_mean, gaussian_covariance):
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    det_cov = gaussian_covariance[0][0] * gaussian_covariance[1][1] - gaussian_covariance[0][1] * gaussian_covariance[1][0]
    if det_cov == 0.0:
        return 0.0, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
    inv_cov = [
        [gaussian_covariance[1][1] / det_cov, -gaussian_covariance[0][1] / det_cov],
        [-gaussian_covariance[1][0] / det_cov, gaussian_covariance[0][0] / det_cov]
    ]
    v = [inv_cov[0][0] * delta[0] + inv_cov[0][1] * delta[1], inv_cov[1][0] * delta[0] + inv_cov[1][1] * delta[1]]
    exponent = -0.5 * (delta[0] * v[0] + delta[1] * v[1])
    p = math.exp(exponent)
    d_p_d_mean = [p * v[0], p * v[1]]
    delta_outer = [[delta[0]*delta[0], delta[0]*delta[1]], [delta[1]*delta[0], delta[1]*delta[1]]]
    temp = [[inv_cov[0][0]*delta_outer[0][0] + inv_cov[0][1]*delta_outer[1][0], inv_cov[0][0]*delta_outer[0][1] + inv_cov[0][1]*delta_outer[1][1]],
            [inv_cov[1][0]*delta_outer[0][0] + inv_cov[1][1]*delta_outer[1][0], inv_cov[1][0]*delta_outer[0][1] + inv_cov[1][1]*delta_outer[1][1]]]
    term = [[temp[0][0]*inv_cov[0][0] + temp[0][1]*inv_cov[1][0], temp[0][0]*inv_cov[0][1] + temp[0][1]*inv_cov[1][1]],
            [temp[1][0]*inv_cov[0][0] + temp[1][1]*inv_cov[1][0], temp[1][0]*inv_cov[0][1] + temp[1][1]*inv_cov[1][1]]]
    d_p_d_cov = [[0.5 * p * term[0][0], 0.5 * p * term[0][1]],
                 [0.5 * p * term[1][0], 0.5 * p * term[1][1]]]
    return p, d_p_d_mean, d_p_d_cov

def gradient_2d_gaussian_conic(xy, gaussian_mean, conic_and_rescale):
    delta = [xy[0] - gaussian_mean[0], xy[1] - gaussian_mean[1]]
    C00, C01, C11, R = conic_and_rescale[0], conic_and_rescale[1], conic_and_rescale[2], conic_and_rescale[3]
    C = [[C00, C01], [C01, C11]]
    v = [C[0][0] * delta[0] + C[0][1] * delta[1], C[1][0] * delta[0] + C[1][1] * delta[1]]
    exponent = -0.5 * (delta[0] * v[0] + delta[1] * v[1])
    p = math.exp(exponent) * R
    d_p_d_mean = [p * v[0], p * v[1]]
    delta_outer = [[delta[0]*delta[0], delta[0]*delta[1]], [delta[1]*delta[0], delta[1]*delta[1]]]
    temp = [[C[0][0]*delta_outer[0][0] + C[0][1]*delta_outer[1][0], C[0][0]*delta_outer[0][1] + C[0][1]*delta_outer[1][1]],
            [C[1][0]*delta_outer[0][0] + C[1][1]*delta_outer[1][0], C[1][0]*delta_outer[0][1] + C[1][1]*delta_outer[1][1]]]
    term = [[temp[0][0]*C[0][0] + temp[0][1]*C[1][0], temp[0][0]*C[0][1] + temp[0][1]*C[1][1]],
            [temp[1][0]*C[0][0] + temp[1][1]*C[1][0], temp[1][0]*C[0][1] + temp[1][1]*C[1][1]]]
    d_p_d_conic = [[0.5 * p * term[0][0], 0.5 * p * term[0][1]],
                   [0.5 * p * term[1][0], 0.5 * p * term[1][1]]]
    return p, d_p_d_mean, d_p_d_conic
```

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
- **Zero Determinant:** If $\det(\Sigma) = 0$, the inverse is undefined [G]. A small epsilon should be added to the determinant or the covariance matrix should be regularized [G].
- **Rescale Factor Gradient:** The gradient with respect to the rescale factor $R$ (`conic_and_rescale.w`) is not computed [S1, unofficial].
- **Symmetry:** The covariance matrix is symmetric, and the computed gradients preserve this symmetry [S1, unofficial].

## Subtopics

### [Gradient of RBF Field](14702-gradient-of-rbf-field.md)
Computes the scalar field value and its spatial gradient analytically in a single fragment shader pass by evaluating a sum of Gaussian Radial Basis Functions (RBFs). It differs from its parent by operating in 3D model space using standard Gaussian RBFs rather than 2D conic projections, and by explicitly computing the gradient $\nabla f(x)$ in parallel with the field value $f(x)$. Choose it when reconstructing procedurally encoded scalar fields for interactive visualization and isosurface rendering via accurate normal estimation.

## Operating characteristics
Not given in the sources.

## Background
Implemented in the unofficial Taichi-based implementation of 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
