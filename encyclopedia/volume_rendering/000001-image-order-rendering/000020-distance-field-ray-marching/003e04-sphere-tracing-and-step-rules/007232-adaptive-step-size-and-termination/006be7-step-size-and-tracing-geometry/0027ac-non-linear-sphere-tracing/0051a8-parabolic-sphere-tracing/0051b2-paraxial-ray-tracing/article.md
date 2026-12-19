# Paraxial Ray Tracing

Also called: Perturbation ray tracing, Two-point tracing component

## Overview
Paraxial ray tracing is a method for tracing rays in the vicinity of a central ray by computing first-order perturbations $\delta \mathbf{x}$ and $\delta \mathbf{p}$, allowing for the estimation of caustics and light transport [S1]. It builds on [Parabolic Sphere Tracing](14525-parabolic-sphere-tracing.md) by leveraging the analytical solution of rays in media with linear squared refractive index to propagate a bundle of nearby rays efficiently [S1].

## How it works
**Inputs:**
- Central ray state at entry of a cell: position $\mathbf{x}_0$, direction $\mathbf{p}_0$ (where $\|\mathbf{p}_0\| = \eta(\mathbf{x}_0)$) [S1].
- Gradient of squared refractive index: $\boldsymbol{\gamma} = \nabla \eta^2$ (constant within the cell) [S1].
- Cell boundary normal: $\mathbf{n}$ (unit vector) [S1].
- Paraxial perturbations at entry: $\delta \mathbf{x}_0, \delta \mathbf{p}_0$ [S1].
- Propagation distance $\tau$ within the cell [S1].

**Outputs:**
- Central ray state at $\tau$: $\mathbf{x}(\tau), \mathbf{p}(\tau)$ [S1].
- Paraxial perturbations at $\tau$: $\delta \mathbf{x}(\tau), \delta \mathbf{p}(\tau)$ [S1].
- Updated paraxial state at cell exit (if crossing boundary) [S1].

**Data Structures:**
- Ray state vector $\mathbf{y} = [\mathbf{x}, \mathbf{p}]^T \in \mathbb{R}^6$ [S1].
- Paraxial state vector $\mathbf{d}\mathbf{y} = [\delta \mathbf{x}, \delta \mathbf{p}]^T \in \mathbb{R}^6$ [S1].
- Propagator matrix $\mathcal{P}_0(\tau) \in \mathbb{R}^{6 \times 6}$ [S1].
- Transformation matrix $\Pi \in \mathbb{R}^{6 \times 6}$ [S1].

**Formulas:**
The central ray trajectory is a second-order polynomial [S1]:
$$
\begin{aligned}
\mathbf{x}(\tau) &= \frac{1}{4}\boldsymbol{\gamma} \tau^2 + \mathbf{p}_0\tau + \mathbf{x}_0 \\
\mathbf{p}(\tau) &= \frac{1}{2}\boldsymbol{\gamma} \tau + \mathbf{p}_0
\end{aligned}
$$
The paraxial perturbations are computed by first-order perturbation of the ray tracing equations [S1]:
$$
\begin{aligned}
\delta \mathbf{x}(\tau) &= \delta \mathbf{x}_0 + \tau \cdot \delta \mathbf{p}_0 \\
\delta \mathbf{p}(\tau) &= \delta \mathbf{p}_0
\end{aligned}
$$
The propagator matrix $\mathcal{P}_0(\tau)$ maps the initial paraxial state to the state at $\tau$ within the cell [S1]:
$$
\mathcal{P}_0(\tau) = \begin{pmatrix} I_3 & \tau \cdot I_3 \\ O_3 & I_3 \end{pmatrix}
$$
where $I_3$ is the $3 \times 3$ identity matrix and $O_3$ is the $3 \times 3$ null matrix [S1].

When a ray crosses a cell boundary at $\tau_i$, the paraxial continuity condition must be enforced [S1]:
$$
\mathbf{d}\mathbf{y}^+(\tau_i) = \Pi \cdot \mathcal{P}_0(\tau_i) \cdot \mathbf{d}\mathbf{y}(0)
$$
The transformation matrix $\Pi$ is defined as [S1]:
$$
\Pi = \begin{pmatrix} I_3 - \frac{\mathbf{p}_0 \otimes \mathbf{n}}{\mathbf{p}_0 \cdot \mathbf{n}} & O_3 \\ -\frac{1}{2} \frac{\boldsymbol{\gamma} \otimes \mathbf{n}}{\mathbf{p}_0 \cdot \mathbf{n}} & I_3 \end{pmatrix}
$$
where $\otimes$ is the exterior product $(\mathbf{u} \otimes \mathbf{v})_{ij} = u_i v_j$ [S1]. The upper-left block of $\Pi$ projects the $\delta \mathbf{x}$ component onto the interface boundary [S1].

**Parameters:**
- $\mathbf{p}_0$: Initial ray direction vector when entering the current cell. Used in the denominator of the $\Pi$ matrix transformation [S1].
- $\mathbf{n}$: Normal vector of the intersected cell boundary. Used in the $\Pi$ matrix transformation [S1].
- $\boldsymbol{\gamma}$: Gradient of squared RIF. Constant within the cell [S1].

**Pitfalls:**
- The RIF has $C^1$ discontinuities at cell boundaries [S1]. While the ray trajectory remains continuous, the paraxial perturbations must be updated using $\Pi$ to maintain continuity of the paraxial ray bundle [S1].
- Division by $\mathbf{p}_0 \cdot \mathbf{n}$ in $\Pi$ requires $\mathbf{p}_0$ not to be parallel to the boundary (grazing incidence) [G]. In practice, check for near-zero dot product and fall back to standard sphere tracing or perturb $\mathbf{n}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def paraxial_trace_cell(x0, p0, gamma, dx0, dp0, tau, n, cross_boundary):
    """
    Trace a central ray and its paraxial perturbations through a single cell.
    
    Args:
        x0: Initial position (3,)
        p0: Initial direction (3,)
        gamma: Gradient of squared RIF (3,)
        dx0: Initial position perturbation (3,)
        dp0: Initial direction perturbation (3,)
        tau: Propagation distance within cell
        n: Cell boundary normal at exit (3,)
        cross_boundary: Boolean, whether the ray exits the cell at tau
        
    Returns:
        x_end, p_end: Central ray end state
        dx_end, dp_end: Paraxial perturbations at end state
    """
    # 1. Compute central ray trajectory (second-order polynomial) [S1]
    x_end = 0.25 * gamma * tau**2 + p0 * tau + x0
    p_end = 0.5 * gamma * tau + p0
    
    # 2. Compute paraxial perturbations within the cell (free propagation) [S1]
    dx_propagated = dx0 + tau * dp0
    dp_propagated = dp0
    
    # 3. Apply boundary transformation if crossing cell boundary [S1]
    if cross_boundary:
        dy_propagated = np.concatenate([dx_propagated, dp_propagated])
        
        # Compute Pi transformation matrix [S1]
        p0_n_outer = np.outer(p0, n)
        gamma_n_outer = np.outer(gamma, n)
        dot_p0_n = np.dot(p0, n)
        
        # Check for grazing incidence [G]
        if np.abs(dot_p0_n) < 1e-8:
            return x_end, p_end, dx_propagated, dp_propagated
            
        inv_dot = 1.0 / dot_p0_n
        I3 = np.eye(3)
        
        # Upper left block: I3 - (p0 outer n) / (p0 . n)
        upper_left = I3 - p0_n_outer * inv_dot
        # Upper right block: O3
        upper_right = np.zeros((3, 3))
        # Lower left block: -0.5 * (gamma outer n) / (p0 . n)
        lower_left = -0.5 * gamma_n_outer * inv_dot
        # Lower right block: I3
        lower_right = I3
        
        Pi = np.block([
            [upper_left, upper_right],
            [lower_left, lower_right]
        ])
        
        # Apply Pi to the propagated paraxial state: dy+(tau_i) = Pi * P0(tau_i) * dy(0) [S1]
        dy_end = Pi @ dy_propagated
        dx_end = dy_end[:3]
        dp_end = dy_end[3:]
    else:
        dx_end = dx_propagated
        dp_end = dp_propagated
        
    return x_end, p_end, dx_end, dp_end
```

## Subtopics

### [Unbiased Estimation of Transmitted Lighting](14564-unbiased-estimation-of-transmitted-lighting.md)
This method estimates transmitted caustics by finding direct light paths between a receptor point and a light source using Fermat’s principle, handling both refractive interfaces and heterogeneous media. It characterizes curved light paths inside heterogeneous materials, allowing unified estimation of surface and volume-induced caustics.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables efficient estimation of caustics and light transport in heterogeneous media by tracking ray bundles [S1].
- **Limitations:** Requires the squared RIF to be linear within each cell [S1]. Accuracy degrades if the linear approximation is poor over large distances [G]. Requires handling of $C^1$ discontinuities at boundaries [S1].
- **When to use:** When estimating caustics or light transport in media with smoothly varying refractive index (approximated by piecewise linear squared RIF) [S1].
- **When not to use:** When high-precision ray trajectories are required in media with highly non-linear index variations, or when the linear approximation of squared RIF is invalid [G].

## Background
Paraxial ray tracing is introduced in the context of parabolic sphere tracing for rendering [S1]. It leverages the analytical solution of ray tracing equations in media with linear squared refractive index to compute first-order perturbations, enabling the estimation of caustics and light transport [S1]. The method was developed to handle the complexity of light transport in heterogeneous media, where traditional ray tracing methods struggle with caustic estimation [S1].

## Sources
[S1] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
