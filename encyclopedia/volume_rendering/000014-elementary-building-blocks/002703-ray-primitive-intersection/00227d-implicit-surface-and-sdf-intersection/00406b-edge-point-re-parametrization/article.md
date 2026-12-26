# Edge Point Re-parametrization

Also called: Implicit Surface Deformation via Re-parametrization, Learned Surface Displacement

## Overview
Edge Point Re-parametrization adjusts an initial edge point $x$ along its surface normal $n$ to satisfy the zero-level set constraint of a parameterized implicit surface $S_{\Theta_s}$ [S1]. It provides an unbiased first-order gradient with respect to the surface parameters $\Theta_s$, making it suitable for gradient-based optimizers in inverse rendering [S1].

## How it works
**Inputs and Outputs**
- Input: Initial edge point $x \in \mathbb{R}^3$, surface normal $n \in \mathbb{R}^3$ at $x$, implicit surface function $S_{\Theta_s}: \mathbb{R}^3 \to \mathbb{R}$, and initial parameters $\Theta_s^{(0)}$ [S1].
- Output: Re-parameterized point $x_{\Theta_s} \in \mathbb{R}^3$ lying on the zero-level set of $S_{\Theta_s}$ [S1].

**Data Structures**
- $x$: 3D vector representing the initial edge point [S1].
- $n$: 3D vector representing the surface normal at $x$ [S1].
- $\Theta_s$: Set of learnable parameters defining the implicit surface [S1].
- $t_{\Theta_s}$: Scalar displacement along $n$ [S1].

**Steps**
1. Define the deformation direction by moving $x$ along $n$: $x_{\Theta_s} = x + t_{\Theta_s} \cdot n$ [S1].
2. Enforce the initialization condition where displacement is zero at $\Theta_s^{(0)}$: $t_{\Theta_s} \big|_{\Theta_s = \Theta_s^{(0)}} = 0$ [S1].
3. Enforce the zero-level set constraint during deformation: $S_{\Theta_s}(x_{\Theta_s}) = 0$ [S1].
4. Implicitly differentiate the constraint with respect to $\Theta_s$ and evaluate at $\Theta_s^{(0)}$ to derive the gradient update rule: $\frac{\partial t}{\partial \Theta_s} \big|_{\Theta_s = \Theta_s^{(0)}} = -\frac{1}{n^T n} \cdot \frac{\partial S}{\partial \Theta_s}(x) \big|_{\Theta_s = \Theta_s^{(0)}}$ [S1].
5. Compute the first-order approximation for the scalar displacement: $t_{\Theta_s} = -\frac{1}{n^T n} \cdot S_{\Theta_s}(x)$ [S1].
6. Substitute the approximation into the deformation equation to obtain the final re-parametrization: $x_{\Theta_s} = x - \frac{n}{n^T n} \cdot S_{\Theta_s}(x)$ [S1].

**Formulas**
- Deformation equation: $x_{\Theta_s} = x + t_{\Theta_s} \cdot n$ [S1].
- Zero-level set constraint: $S_{\Theta_s}(x_{\Theta_s}) = 0$ [S1].
- Gradient update rule: $\frac{\partial t}{\partial \Theta_s} \big|_{\Theta_s = \Theta_s^{(0)}} = -\frac{1}{n^T n} \cdot \frac{\partial S}{\partial \Theta_s}(x) \big|_{\Theta_s = \Theta_s^{(0)}}$ [S1].
- Final re-parametrization: $x_{\Theta_s} = x - \frac{n}{n^T n} \cdot S_{\Theta_s}(x)$ [S1].
- Symbols: $x$ is the initial edge point, $n$ is the surface normal, $t_{\Theta_s}$ is the learned scalar displacement, $S_{\Theta_s}$ is the implicit surface function, and $\Theta_s$ are the surface parameters [S1].

**Parameters**
- $n$: Surface normal at $x$, typically computed as $\nabla S_{\Theta_s}(x)$ [G].
- $S_{\Theta_s}(x)$: The value of the implicit function at $x$ [S1].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls**
- Degenerate normal: If $n^T n \approx 0$, the division becomes unstable, requiring a guard clause that returns the original $x$ [G].
- First-order approximation: The method provides an unbiased first-order gradient with respect to $\Theta_s$ but does not capture higher-order surface curvature effects [S1].
- Initialization: The derivation assumes initialization at $\Theta_s^{(0)}$ where $t=0$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_point_reparametrization(x, n, S, theta_s):
    """
    Computes the differentiable edge point re-parametrization.
    
    Args:
        x: Initial edge point (3D vector).
        n: Surface normal at x (3D vector).
        S: Implicit surface function S_theta_s(x) returning scalar value.
        theta_s: Current parameters of the implicit surface.
        
    Returns:
        x_theta_s: Re-parameterized point on the zero-level set.
    """
    s_val = S(x, theta_s)
    n_dot_n = n[0]*n[0] + n[1]*n[1] + n[2]*n[2]
    if n_dot_n < 1e-8:
        return x
    t = - (1.0 / n_dot_n) * s_val
    x_theta_s = x[0] + t * n[0], x[1] + t * n[1], x[2] + t * n[2]
    return x_theta_s
```

## Subtopics

### [Differentiable Surface Point Reparameterization](15363-differentiable-surface-point-reparameterization.md)
Differentiable Surface Point Reparameterization reparameterizes the surface intersection equation to make the surface point differentiable with respect to the SDF MLP parameters. It sets itself apart from standard ray marching by explicitly reparameterizing the intersection equation via the surface normal or using linear interpolation between sampled points to create a smooth, differentiable path for gradients. Choose it when training neural implicit surfaces via gradient descent in inverse rendering.

## Operating characteristics
- Time complexity: $O(1)$ per point, assuming $S_{\Theta_s}(x)$ evaluation is constant time [G].
- Memory complexity: $O(1)$ auxiliary memory, storing only the displacement scalar and the re-parameterized point [G].
- Measured performance with hardware, resolution, and scene: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Provides a closed-form differentiable solution that avoids iterative root-finding [S1].
- Limitations: Only provides a first-order approximation and may be inaccurate for large displacements or highly non-linear surfaces [S1].
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
The method was introduced in the IRON (Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images) system [S1]. It addresses limitations of prior methods like PhySG by removing the requirement for input object segmentation masks and supporting spatially-varying specular roughness instead of constant uniform lobes [S1].

## Sources
[S1] IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images, https://doi.org/10.1109/cvpr52688.2022.00548, fetched 2026-10-26
