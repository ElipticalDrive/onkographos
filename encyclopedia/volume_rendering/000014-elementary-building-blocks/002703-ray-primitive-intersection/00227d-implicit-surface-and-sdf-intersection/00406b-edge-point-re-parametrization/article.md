# Edge Point Re-parametrization

Also called: Implicit Surface Deformation via Re-parametrization, Learned Surface Displacement

## Overview
Edge Point Re-parametrization adjusts an initial edge point $x$ along its surface normal $n$ to satisfy the zero-level set constraint of a parameterized implicit surface $S_{\Theta_s}$ [S1]. It solves the problem that standard root-finding for intersection is non-differentiable with respect to the surface parameters $\Theta_s$, preventing gradient backpropagation in inverse rendering [S1]. It explicitly reparameterizes the displacement scalar $t$ to ensure the gradient is unbiased and suitable for gradient-based optimizers [S1].

## How it works
**Inputs and Outputs**
- Input: Initial edge point $x \in \mathbb{R}^3$, surface normal $n \in \mathbb{R}^3$ at $x$, implicit surface function $S_{\Theta_s}: \mathbb{R}^3 \to \mathbb{R}$ parameterized by $\Theta_s$, and initial parameters $\Theta_s^{(0)}$ [S1].
- Output: Re-parameterized point $x_{\Theta_s} \in \mathbb{R}^3$ that lies on the zero-level set of $S_{\Theta_s}$ and enables differentiable updates to $\Theta_s$ [S1].

**Data Structures**
- $x$: 3D vector representing the initial edge point [S1].
- $n$: 3D vector representing the surface normal at $x$ [S1].
- $\Theta_s$: Set of learnable parameters defining the implicit surface [S1].
- $t_{\Theta_s}$: Scalar displacement along $n$ [S1].

**Steps**
1. **Define Deformation Direction**: The method moves $x$ along the surface normal $n$ using the equation $x_{\Theta_s} = x + t_{\Theta_s} \cdot n$ [S1].
2. **Initialize Displacement**: At initialization $\Theta_s = \Theta_s^{(0)}$, the displacement must be zero so that $x_{\Theta_s} = x$, implying $t_{\Theta_s} \big|_{\Theta_s = \Theta_s^{(0)}} = 0$ [S1].
3. **Enforce Zero-Level Set Constraint**: The deformed point must satisfy the implicit surface equation $S_{\Theta_s}(x_{\Theta_s}) = 0$ [S1].
4. **Derive Gradient for Optimization**: Implicit differentiation of the constraint with respect to $\Theta_s$ yields $\frac{\partial S}{\partial \Theta_s}(x) + n^T n \frac{\partial t}{\partial \Theta_s} = 0$ when evaluated at $\Theta_s^{(0)}$ [S1]. Solving for the displacement gradient gives $\frac{\partial t}{\partial \Theta_s} \big|_{\Theta_s = \Theta_s^{(0)}} = -\frac{1}{n^T n} \cdot \frac{\partial S}{\partial \Theta_s}(x) \big|_{\Theta_s = \Theta_s^{(0)}}$ [S1].
5. **Compute First-Order Approximation**: Using the gradient and the constraint, the scalar displacement is approximated as $t_{\Theta_s} = -\frac{1}{n^T n} \cdot S_{\Theta_s}(x)$ [S1].
6. **Final Re-parametrization**: Substituting the approximation back into the deformation equation yields $x_{\Theta_s} = x - \frac{n}{n^T n} \cdot S_{\Theta_s}(x)$ [S1].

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
    # Compute the implicit function value at the initial point
    s_val = S(x, theta_s)
    
    # Compute the squared norm of the normal vector
    n_dot_n = dot(n, n)
    
    # Guard for degenerate normal to prevent division by zero [G]
    if n_dot_n < 1e-8:
        return x
        
    # Compute the scalar displacement t using the first-order approximation
    t = - (1.0 / n_dot_n) * s_val
    
    # Compute the re-parameterized point
    x_theta_s = x + t * n
    
    return x_theta_s
```

**Parameters**
- $n$: Surface normal at $x$, typically computed as $\nabla S_{\Theta_s}(x)$ [S1].
- $S_{\Theta_s}(x)$: The value of the implicit function at $x$ [S1].

**Edge Cases and Pitfalls**
- **Degenerate Normal**: If $n^T n \approx 0$, the division in the displacement formula becomes unstable, requiring a guard clause that returns the original $x$ [G].
- **First-Order Approximation**: The method provides an unbiased first-order gradient with respect to $\Theta_s$ but does not capture higher-order surface curvature effects [S1].
- **Initialization Sensitivity**: The derivation assumes initialization at $\Theta_s^{(0)}$ where $t=0$, and accuracy degrades if the initial guess is far from the surface due to reliance on a first-order approximation [S1].

## Subtopics

### [Differentiable Surface Point Reparameterization](15363-differentiable-surface-point-reparameterization.md)
Differentiable Surface Point Reparameterization makes the surface intersection point differentiable with respect to implicit surface parameters, solving the non-differentiability of standard root-finding. It sets itself apart by explicitly reparameterizing the intersection equation or using linear interpolation to create a smooth gradient path. Choose it when training neural implicit surfaces via gradient descent in inverse rendering.

## Operating characteristics
- **Time Complexity**: $O(1)$ per point, assuming $S_{\Theta_s}(x)$ evaluation is constant time [G].
- **Memory Complexity**: $O(1)$ auxiliary memory, storing only the displacement scalar and the re-parameterized point [G].
- **Strengths**: Provides a closed-form differentiable solution that avoids iterative root-finding [S1].
- **Limitations**: Only provides a first-order approximation and may be inaccurate for large displacements or highly non-linear surfaces [S1].
- **When to Use**: Inverse rendering and neural implicit surface optimization where differentiable intersection is required [S1].
- **When Not to Use**: When high geometric accuracy is required for complex surfaces without iterative refinement [S1].

## Background
The method was introduced in the IRON (Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images) system [S1]. It addresses limitations of prior methods like PhySG by removing the requirement for input object segmentation masks and supporting spatially-varying specular roughness instead of constant uniform lobes [S1]. The technique enables differentiable optimization of neural SDFs from photometric images [S1].

## Sources
[S1] IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images, https://doi.org/10.1109/cvpr52688.2022.00548, fetched 2026-10-26
