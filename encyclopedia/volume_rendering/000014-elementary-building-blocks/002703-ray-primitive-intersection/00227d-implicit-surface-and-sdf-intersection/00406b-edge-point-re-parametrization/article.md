# Edge Point Re-parametrization

Also called: Implicit Surface Deformation via Re-parametrization, Learned Surface Displacement

## Overview
Edge Point Re-parametrization is a technique for differentiable ray-surface intersection that reparameterizes the surface point location to ensure gradients propagate correctly to the parameters of an implicit Signed Distance Function (SDF) MLP [S1]. It provides a closed-form update rule for the intersection point that yields an unbiased first-order gradient with respect to the SDF parameters, suitable for gradient-based optimization in inverse rendering [S1]. It builds on [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) [G].

## How it works
**Inputs and Outputs**
*   **Input**: An initial edge point $x \in \mathbb{R}^3$, the SDF function $S_{\Theta_s}$ with learnable parameters $\Theta_s$, and the surface normal $n$ at $x$ [S1].
*   **Output**: A reparameterized surface point $x_{\Theta_s}$ that lies on the zero-level set of $S_{\Theta_s}$ and allows for unbiased gradient computation with respect to $\Theta_s$ [S1].

**Data Structures**
*   $x \in \mathbb{R}^3$: The initial 3D point [S1].
*   $n \in \mathbb{R}^3$: The surface normal, defined as the gradient of the SDF with respect to position evaluated at the current parameters: $n = \nabla_x S_{\Theta_s}(x)$ [S1].
*   $\Theta_s$: The parameters of the SDF MLP [S1].
*   $t_{\Theta_s} \in \mathbb{R}$: A learned scalar displacement parameter [S1].

**Steps**
1.  **Re-parameterize the edge point**: Define the deformed point $x_{\Theta_s}$ as the initial point $x$ displaced along the normal direction $n$ by a scalar $t_{\Theta_s}$ [S1]:
    $$x_{\Theta_s} = x + t_{\Theta_s} \cdot n \quad (14)$$
2.  **Initialize displacement**: At initialization $\Theta_s = \Theta_s^{(0)}$, the displacement is zero, ensuring $x_{\Theta_s} = x$ [S1]:
    $$t_{\Theta_s} \Big|_{\Theta_s = \Theta_s^{(0)}} = 0 \quad (16)$$
3.  **Enforce zero-level set constraint**: The reparameterized point must satisfy the SDF zero-level set constraint [S1]:
    $$S_{\Theta_s}(x_{\Theta_s}) = 0 \quad (17)$$
4.  **Derive gradient update rule**: Implicitly differentiate Eq. (17) with respect to $\Theta_s$ and use the chain rule on Eq. (14) to solve for $\frac{\partial t}{\partial \Theta_s}$ [S1]. Evaluating at initialization $\Theta_s^{(0)}$ and substituting $n = \nabla_x S_{\Theta_s}(x)$ yields [S1]:
    $$\frac{\partial t}{\partial \Theta_s} \Big|_{\Theta_s = \Theta_s^{(0)}} = -\frac{1}{n^T n} \cdot \frac{\partial S}{\partial \Theta_s}(x) \Big|_{\Theta_s = \Theta_s^{(0)}} \quad (22)$$
5.  **Compute first-order approximation**: Using the gradient from Step 4, derive the first-order approximation for the displacement $t_{\Theta_s}$ [S1]:
    $$t_{\Theta_s} = -\frac{1}{n^T n} \cdot S_{\Theta_s}(x) \quad (23)$$
6.  **Calculate final point**: Substitute Eq. (23) into Eq. (14) to obtain the final reparameterized point [S1]:
    $$x_{\Theta_s} = x - \frac{n}{n^T n} \cdot S_{\Theta_s}(x) \quad (24)$$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_point_reparametrization(x, SDF, theta_s):
    """
    Computes the differentiable surface point x_theta_s given an initial point x.
    
    Args:
        x: Initial 3D point (tensor).
        SDF: Differentiable SDF function taking (points, theta_s).
        theta_s: Current SDF parameters.
        
    Returns:
        x_theta_s: Reparameterized point on the zero-level set.
    """
    # Evaluate SDF at x
    sdf_val = SDF(x, theta_s)
    
    # Compute gradient of SDF w.r.t. x (surface normal n)
    # [G] Standard automatic differentiation of SDF w.r.t. spatial coordinates
    n = gradient(SDF, x, theta_s)
    
    # Compute squared norm of normal
    n_dot_n = dot(n, n)
    
    # Avoid division by zero if normal is zero (degenerate case)
    # [G] In practice, add a small epsilon to n_dot_n to prevent numerical instability
    epsilon = 1e-8
    n_dot_n_safe = max(n_dot_n, epsilon)
    
    # Compute displacement t_theta_s using Eq. 23
    t_theta_s = - (1.0 / n_dot_n_safe) * sdf_val
    
    # Compute reparameterized point using Eq. 14
    x_theta_s = x + t_theta_s * n
    
    return x_theta_s
```

**Parameters**
*   $\Theta_s$: SDF MLP parameters. Initialized such that $t_{\Theta_s} = 0$ [S1].
*   $x$: Initial edge point [S1].
*   $n$: Surface normal. Computed as $\nabla_x S_{\Theta_s}(x)$ [S1].

**Edge Cases and Pitfalls**
*   **Zero Normal**: If $n^T n = 0$, the denominator in Eq. (23) becomes zero. This occurs at critical points of the SDF [G]. A small epsilon should be added to the denominator for numerical stability [G].
*   **First-Order Approximation**: The reparameterization only provides an unbiased first-order gradient with respect to $\Theta_s$ [S1]. It does not capture higher-order surface curvature effects, which may limit accuracy for highly curved surfaces [S1].

## Subtopics

### [Differentiable Surface Point Reparameterization](15363-differentiable-surface-point-reparameterization.md)
This method reparameterizes the surface intersection equation to ensure the computed surface point is differentiable with respect to the parameters of the implicit Signed Distance Function (SDF) MLP. It builds on [Edge Point Re-parametrization](10270-edge-point-re-parametrization.md) and solves the problem of non-differentiable surface locations in inverse rendering and optimization, where standard root-finding or ray-marching yields points that do not propagate gradients back to the network weights.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [G].
*   **Memory Complexity**: Not given in the sources [G].
*   **Strengths**: Provides a closed-form differentiable update rule, enabling gradient-based optimization of SDF parameters in inverse rendering [S1].
*   **Limitations**: First-order approximation may not capture higher-order surface curvature effects [S1]. Requires the SDF to be differentiable [S1].
*   **When to use**: When performing inverse rendering or optimization where SDF parameters need to be updated via gradient descent [S1].
*   **When not to use**: When higher-order surface curvature effects are critical for the application [S1].

## Background
Edge Point Re-parametrization was introduced in the IRON (Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images) system [S1]. It addresses the challenge of differentiable ray-surface intersection in the context of inverse rendering, where the goal is to recover 3D geometry and materials from 2D images [S1]. The method was developed to overcome limitations of previous approaches like PhySG, which required input object segmentation masks and assumed constant specular lobe shapes [S1].

## Sources
[S1] IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images, https://doi.org/10.1109/cvpr52688.2022.00548, fetched 2026-10-26
