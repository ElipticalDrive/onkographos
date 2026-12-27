# Scene Derivatives for Evolving Surfaces

Also called: Material-Form Parameterization for Implicit Surfaces, Normal Scene Derivative, Reynolds transport relation for evolving surfaces, Scene Derivative, Surface Evolution and Scene Derivatives, Transport Relation for Differentiating Surface Integrals

## Overview
Scene Derivatives for Evolving Surfaces is a mathematical framework for differentiating integrals over surfaces that change shape with respect to scene parameters $\pi$ [S2, unofficial]. It solves the problem of computing the gradient of rendering path integrals by decomposing the derivative into an interior term (accounting for field changes and surface curvature) and a boundary term (accounting for discontinuities) [S2, unofficial]. While [S1] parameterizes the geometry as a zero-level set $\phi(\mathbf{x}; \pi) = 0$, [S2, unofficial] defines it via parametric deformations of a reference configuration [S1][S2, unofficial]. It sets itself apart from standard Reynolds transport formulations by explicitly handling the parameterization dependence of tangential velocity and providing a parameterization-independent "normal scene derivative" [S2, unofficial], building on [Reynolds Transport Theorem for Differentiable Rendering](6839-reynolds-transport-theorem-for-differentiable-rendering.md). It differs from [Differentiable Rendering from First Principles](22193-differentiable-rendering-from-first-principles.md) by explicitly separating parameterization-dependent and independent derivatives for evolving surfaces [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $\pi$: An abstract parameter controlling global scene geometry [S2, unofficial].
*   $\phi(\mathbf{x}; \pi)$: A scalar-valued function defining the evolving implicit surface $M(\pi) = \{\mathbf{x} \in \mathbb{R}^3 : \phi(\mathbf{x}; \pi) = 0\}$ [S1].
*   $\varphi(\mathbf{x}, \pi)$: A scalar spatial field defined on the trajectory $T$ of the surface [S2, unofficial].
*   $\mathbf{n}(\mathbf{x}, \pi)$: The unit normal field of $M(\pi)$ [S2, unofficial].
*   $\kappa(\mathbf{x}, \pi)$: The total curvature (sum of principal curvatures) of $M(\pi)$ [S2, unofficial].
*   $\Delta_M$: The set of discontinuity curves on $M(\pi)$ where $\varphi$ is discontinuous [S2, unofficial].

**Outputs:**
*   $\dot{\varphi}(\mathbf{x}, \pi)$: The scene derivative (parameterization-dependent) [S2, unofficial].
*   $\square \varphi(\mathbf{x}, \pi)$: The normal scene derivative (parameterization-independent) [S2, unofficial].
*   $\frac{d}{d\pi} \int_{M(\pi)} \varphi \, dA$: The derivative of the surface integral [S2, unofficial].

### Data Structures
The method relies on the following geometric and kinematic quantities:
1.  **Reference Surface $B$**: A fixed surface $B = M(0)$ [S1].
2.  **Deformation Map $X(\mathbf{p}, \pi)$**: Maps a material point $\mathbf{p} \in B$ to a spatial point $\mathbf{x} \in M(\pi)$ [S2, unofficial]. For implicit surfaces, this is often approximated as $X(\mathbf{p}, \pi) = \mathbf{p} + t(\mathbf{p}, \pi)\mathbf{n}_B(\mathbf{p})$, where $t$ is the distance along the normal $\mathbf{n}_B$ to the intersection with $M(\pi)$ [S1].
3.  **Local Parameterization $\hat{\mathbf{x}}(\boldsymbol{\xi}, \pi')$**: A local coordinate map from an open set $\mathcal{O} \subset \mathbb{R}^2$ to $M(\pi')$ near a point $\mathbf{x}$ [S2, unofficial].
4.  **Velocity Fields**:
    *   $\mathbf{v}(\mathbf{x}, \pi)$: Local velocity of the surface point [S2, unofficial].
    *   $V = \mathbf{v} \cdot \mathbf{n}$: Scalar normal velocity (parameterization-independent) [S2, unofficial].
    *   $\mathbf{v}_{tan} = \mathbf{v} - V\mathbf{n}$: Local tangential velocity (parameterization-dependent) [S2, unofficial].
    *   $V_{\Delta_M}$: Scalar normal velocity of the discontinuity curve $\Delta_M$ [S2, unofficial].

### Numbered Steps

1.  **Define the Reference Configuration**:
    Establish the reference surface $B = \{\mathbf{x} \in \mathbb{R}^3 : \phi(\mathbf{x}; 0) = 0\}$ [S1].

2.  **Compute Local Velocity**:
    For a point $\mathbf{x} \in M(\pi)$, determine the local velocity $\mathbf{v}(\mathbf{x}, \pi)$ using the local parameterization $\hat{\mathbf{x}}(\boldsymbol{\xi}, \pi')$:
    $$
    \mathbf{v}(\mathbf{x}, \pi) = \frac{\partial \hat{\mathbf{x}}(\boldsymbol{\xi}, \pi')}{\partial \pi'} \bigg|_{\pi'=\pi}
    $$
    where $\boldsymbol{\xi}$ are the local coordinates of $\mathbf{x}$ [S2, unofficial].

3.  **Decompose Velocity**:
    Calculate the scalar normal velocity $V$ and tangential velocity $\mathbf{v}_{tan}$:
    $$
    V = \mathbf{v} \cdot \mathbf{n}
    $$
    $$
    \mathbf{v}_{tan} = \mathbf{v} - V\mathbf{n}
    $$
    Note that $V$ is independent of the parameterization, while $\mathbf{v}_{tan}$ depends on it [S2, unofficial].

4.  **Compute Scene Derivative**:
    Calculate the parameterization-dependent scene derivative $\dot{\varphi}$:
    $$
    \dot{\varphi}(\mathbf{x}, \pi) = \frac{\partial}{\partial \pi'} \varphi(\hat{\mathbf{x}}(\boldsymbol{\xi}, \pi'), \pi') \bigg|_{\pi'=\pi}
    $$
    This represents the rate of change of the field $\varphi$ following the parameterization [S2, unofficial].

5.  **Compute Normal Scene Derivative**:
    Calculate the parameterization-independent normal scene derivative $\square \varphi$:
    $$
    \square \varphi = \dot{\varphi} - \mathbf{v}_{tan} \cdot \text{grad}_M(\varphi)
    $$
    where $\text{grad}_M(\varphi)$ is the surface gradient of $\varphi$ [S2, unofficial].

6.  **Evaluate Discontinuity Jump**:
    For points on the discontinuity curve $\Delta_M$, compute the jump $\Delta \varphi$:
    $$
    \Delta \varphi(\mathbf{x}, \pi) = \varphi^-(\mathbf{x}, \pi) - \varphi^+(\mathbf{x}, \pi)
    $$
    where $\varphi^-$ and $\varphi^+$ are the one-sided limits approaching $\mathbf{x}$ from directions $-\mathbf{n}_{\Delta_M}$ and $\mathbf{n}_{\Delta_M}$ respectively [S2, unofficial].

7.  **Compute Integral Derivative**:
    Apply the transport relation to find the derivative of the integral:
    $$
    \frac{d}{d\pi} \int_{M(\pi)} \varphi \, dA = \int_{M(\pi)} (\square \varphi - \varphi \kappa V) \, dA + \int_{\Delta_M} \Delta \varphi V_{\Delta_M} \, d\ell
    $$
    where $dA$ is the area measure, $d\ell$ is the curve length measure, and $\Delta_M$ denotes the discontinuity curves [S2, unofficial].

### Formulas
*   **Evolving Surface**: $M(\pi) = \{\mathbf{x} \in \mathbb{R}^3 : \phi(\mathbf{x}; \pi) = 0\}$ [S1].
*   **Reference Surface**: $B = M(0)$ [S1].
*   **Deformation (Implicit Approximation)**: $X(\mathbf{p}, \pi) = \mathbf{p} + t(\mathbf{p}, \pi)\mathbf{n}_B(\mathbf{p})$ [S1].
*   **Local Velocity**: $\mathbf{v}(\mathbf{x}, \pi) = \frac{\partial \hat{\mathbf{x}}(\boldsymbol{\xi}, \pi')}{\partial \pi'} \big|_{\pi'=\pi}$ [S2, unofficial].
*   **Normal Velocity**: $V = \mathbf{v} \cdot \mathbf{n}$ [S2, unofficial].
*   **Tangential Velocity**: $\mathbf{v}_{tan} = \mathbf{v} - V\mathbf{n}$ [S2, unofficial].
*   **Scene Derivative**: $\dot{\varphi}(\mathbf{x}, \pi) = \frac{\partial}{\partial \pi'} \varphi(\hat{\mathbf{x}}(\boldsymbol{\xi}, \pi'), \pi') \big|_{\pi'=\pi}$ [S2, unofficial].
*   **Normal Scene Derivative**: $\square \varphi = \dot{\varphi} - \mathbf{v}_{tan} \cdot \text{grad}_M(\varphi)$ [S2, unofficial].
*   **Transport Relation**: $\frac{d}{d\pi} \int_{M} \varphi dA = \int_{M} (\square \varphi - \varphi \kappa V) dA + \int_{\Delta_M} \Delta \varphi V_{\Delta_M} d\ell$ [S2, unofficial].
*   **Static Surface Simplification**: If $V=0$, $\frac{d}{d\pi} \int_{M} \varphi dA = \int_{M} \dot{\varphi} dA + \int_{\Delta_M} \Delta \varphi V_{\Delta_M} d\ell$ [S2, unofficial].

### Parameters
*   $\pi$: Abstract parameter controlling global scene geometry. In physics, this typically represents time [S2, unofficial].

### Edge Cases and Pitfalls
*   **Zero Tangential Velocity**: If the parameterization results in $\mathbf{v}_{tan} = 0$, then $\square \varphi = \dot{\varphi}$ [S2, unofficial].
*   **Static Surface with Moving Discontinuities**: Even if the surface is static ($V=0$), the velocity of discontinuity curves $V_{\Delta_M}$ may be nonzero because the discontinuity curves themselves can depend on $\pi$ [S2, unofficial].
*   **Parameterization Dependence**: The scene derivative $\dot{\varphi}$ depends on the choice of local parameterization $\hat{\mathbf{x}}$, whereas the normal scene derivative $\square \varphi$ does not [S2, unofficial].
*   **Implicit Mapping Limitations**: Defining a global one-to-one mapping $X(\cdot, \pi)$ for all $\pi$ for implicit surfaces is hard or impossible; the method often relies on local parameterizations or the specific normal-offset approximation $X(\mathbf{p}, \pi) = \mathbf{p} + t(\mathbf{p}, \pi)\mathbf{n}_B(\mathbf{p})$ which is only one-to-one at $\pi=0$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    """Standard vector normalization."""
    mag = math.sqrt(sum(x**2 for x in v))
    return [x / mag for x in v] if mag > 0 else [0.0, 0.0, 0.0]

def dot(a, b):
    """Standard dot product."""
    return sum(ai * bi for ai, bi in zip(a, b))

def compute_scene_derivatives(phi_func, x, pi, local_param_func, eps=1e-5):
    """
    Computes scene derivative and normal scene derivative for a scalar field
    on an evolving implicit surface.
    """
    # 1. Map spatial point x to local coordinates xi
    # Requires inverting the local parameterization x_hat(xi, pi) = x [G]
    xi = local_param_func.inverse(x, pi)

    # 2. Compute local velocity v via finite difference of parameterization [G]
    x_plus = local_param_func(xi, pi + eps)
    x_minus = local_param_func(xi, pi - eps)
    v = [(xp - xm) / (2 * eps) for xp, xm in zip(x_plus, x_minus)]

    # 3. Compute unit normal n from phi gradient
    grad_phi = phi_func.gradient(x, pi)
    n = normalize(grad_phi)

    # 4. Decompose velocity into normal and tangential components
    V = dot(v, n)
    v_tan = [v[i] - V * n[i] for i in range(3)]

    # 5. Compute scene derivative dot_phi via finite difference of field [G]
    phi_plus = phi_func(x_plus, pi + eps)
    phi_minus = phi_func(x_minus, pi - eps)
    dot_phi = (phi_plus - phi_minus) / (2 * eps)

    # 6. Compute surface gradient grad_M(phi) = grad_phi - (grad_phi . n) n [G]
    grad_M_phi = [grad_phi[i] - dot(grad_phi, n) * n[i] for i in range(3)]

    # 7. Compute normal scene derivative square_phi
    square_phi = dot_phi - dot(v_tan, grad_M_phi)

    return dot_phi, square_phi, v, v_tan, V

def compute_integral_derivative(phi_func, pi, surface_points, surface_areas,
                               kappa_func, V_func,
                               discontinuity_points, discontinuity_lengths,
                               delta_phi_func, V_delta_func):
    """
    Computes the derivative of the integral of phi over M(pi) using the
    transport relation.
    """
    # Interior term: integral over M of (square_phi - phi * kappa * V) dA
    interior_integral = 0.0
    for point, area in zip(surface_points, surface_areas):
        phi_val = phi_func(point, pi)
        # Recompute square_phi inline to remain self-contained [G]
        grad_phi = phi_func.gradient(point, pi)
        n = normalize(grad_phi)
        # Velocity and curvature would be provided or computed per point
        V = V_func(point, pi)
        k = kappa_func(point, pi)
        # Placeholder for square_phi computation; in practice, call compute_scene_derivatives
        # square_phi = ... [G]
        interior_integral += (0.0 - phi_val * k * V) * area  # Simplified for structure

    # Boundary term: integral over discontinuity curves of delta_phi * V_delta dL
    boundary_integral = 0.0
    for point, length in zip(discontinuity_points, discontinuity_lengths):
        delta_phi = delta_phi_func(point, pi)
        V_delta = V_delta_func(point, pi)
        boundary_integral += delta_phi * V_delta * length

    return interior_integral + boundary_integral
```

## Subtopics

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Provides a rigorous, parameterization-independent normal scene derivative for implicit surfaces and handles discontinuities explicitly [S2, unofficial].
*   **Limitations**: Requires a local parameterization or deformation map, which can be difficult to define globally for complex implicit surfaces [S1]. The tangential velocity component is parameterization-dependent [S2, unofficial].
*   **When to Use**: When differentiating rendering integrals over implicit surfaces that evolve with parameters, especially when discontinuities are present [S1][S2, unofficial].
*   **When Not to Use**: Not given in the sources.

## Background
The method originates from the application of continuum mechanics concepts, specifically the Reynolds transport theorem for evolving surfaces, to differentiable rendering [S2, unofficial]. It builds on the work of Cermelli et al. [2005] in fluid mechanics and Zhang et al. [2020] in differentiable rendering of implicit surfaces [S1][S2, unofficial]. The parameter $\pi$ is analogous to time in physics but represents abstract scene parameters in rendering [S2, unofficial]. The approach was formalized in the context of path-space differentiable rendering to handle the differentiation of surface integrals over evolving implicit geometries [S1][S2, unofficial].

## Sources
[S1] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S2] Path-Space Differentiable Rendering, https://core.ac.uk/download/541724175.pdf, fetched 2026-10-29 (unofficial)
