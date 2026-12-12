# Differentiable Surface Point Reparameterization


## Overview
This method reparameterizes the surface intersection equation to ensure the computed surface point is differentiable with respect to the parameters of the implicit Signed Distance Function (SDF) MLP [S1]. It builds on [Edge Point Re-parametrization](10270-edge-point-re-parametrization.md) and solves the problem of non-differentiable surface locations in inverse rendering and optimization, where standard root-finding or ray-marching yields points that do not propagate gradients back to the network weights [S1].

## How it works
**Inputs:**
*   $x$: The 3D point on the ray (typically the last sample before or at the estimated intersection) [S1].
*   $\Theta_g$: The parameters of the SDF MLP [S1].
*   $S_{\Theta_g}(x)$: The SDF value at $x$ [S1].

**Outputs:**
*   $x_{\Theta_g}$: The reparameterized surface point, differentiable w.r.t. $\Theta_g$ [S1].

**Data Structures:**
*   No persistent data structures. The method is a point-wise operation [S1].

**Steps:**
1.  Compute the surface normal $n$ at point $x$ by evaluating the gradient of the SDF: $n = \nabla S_{\Theta_g}(x)$ [S1].
2.  Compute the reparameterized surface point $x_{\Theta_g}$ using the Newton step along the gradient: $x_{\Theta_g} = x - \frac{S_{\Theta_g}(x)}{\|n\|^2} n$ [S1].
3.  Return $x_{\Theta_g}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reparameterize_surface_point(x, sdf_mlp_params):
    # [G] Evaluate SDF value and gradient using the MLP parameters.
    S_val, grad_S = 0.0, [0.0, 0.0, 0.0]
    # Framework-specific SDF and gradient evaluation goes here.
    
    # 2. Compute the squared norm of the gradient
    grad_norm_sq = sum(g * g for g in grad_S)
    
    # 3. Apply the reparameterization formula
    correction = [(S_val / grad_norm_sq) * g for g in grad_S]
    x_new = [x[i] - correction[i] for i in range(3)]
    
    return x_new
```

**Parameters:**
*   Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** If $\nabla S_{\Theta_g}(x) \approx 0$, the denominator becomes zero, causing numerical instability [G]. This occurs at critical points of the SDF (minima, maxima, saddles) which are not on the surface [G]. A guard should check for $\|n\|^2 < \epsilon$ and fall back to $x$ or handle the error [G].
*   **Non-unit Normal:** The formula assumes the correction is along the gradient [G]. If the gradient is not normalized, the step size is scaled by the gradient magnitude [G].

## Subtopics

### Implicit Function Theorem for Discontinuities
A method to differentiate discontinuities caused by object silhouettes or interior edges in implicitly defined geometry, extending the implicit function theorem from points on the zero set to discontinuities [S2]. It is chosen when the geometry involves non-smooth features like silhouettes or interior edges where standard differentiability fails [S2]. Unlike the smooth reparameterization, this method does not explicitly compute the discontinuity location $x_d$ in the forward pass; instead, the compiler expands a ray marching loop to approach the zero set, and in the backward pass, it samples the discontinuity by evaluating Boolean conditions and applies the implicit function theorem based on whether the ray intersects locally $C^1$ smooth geometry or not [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Enables end-to-end differentiable optimization of SDF parameters in inverse rendering tasks [S1].
*   **Limitations:** Only applicable to smooth surfaces (zero set of SDF) [S1]. Does not handle discontinuities without the extension described in Subtopics [S2].

## Background
The method originates from work on Photometric Inverse Rendering with Shading Cues, specifically in the context of optimizing SDF-based representations for material decoupling and surface reconstruction [S1]. It builds on previous works [76, 85] cited in [S1] for differentiable surface point computation. The extension to discontinuities via the Implicit Function Theorem is motivated by [Yariv et al. 2020] and [Li et al. 2020], and extends results from [Gargallo et al. 2007] which were limited to $C^1$ continuous geometry [S2].

## Sources
[S1] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S2] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
