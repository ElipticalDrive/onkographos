# Differential Form of RTE

Also called: Analytical Differential Expression for Transmittance, Reynolds Transport Theorem for Single Scattering

## Overview
The Differential Form of the Radiative Transfer Equation (RTE) provides an analytical method to compute gradients of radiance with respect to medium parameters by differentiating the continuous integral forms directly [S1]. It solves the problem of efficient gradient computation in differentiable rendering by replacing automatic differentiation on discrete ray-marching loops with closed-form expressions for transmittance and single-scattering derivatives [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   $\kappa_t(x_u)$: Extinction coefficient at position $x_u$, typically stored as a function of density [S1].
    *   $J_{ss}(x_u, \omega)$: Single-scattering source term representing reduced incident radiance [S1].
    *   $D_a, D_b$: Distances from the viewpoint $x$ to the volume boundary points $x_a, x_b$ [S1].
    *   $\Delta d$: Step size in the voxel grid [S1].
    *   $\dot{\kappa}_t$: Derivative of the extinction coefficient with respect to density, equal to the extinction cross-section $\sigma_t$ [S1].
*   **Outputs:**
    *   $\dot{\tau}$: Derivative of transmittance along the ray segment [S1].
    *   $\dot{J}_{ss}$: Derivative of the single-scattering source term [S1].

**Data Structures**
*   **Voxel Grid:** Stores $\kappa_t$ and density $\rho$ values at discrete grid points [S1].
*   **Ray Parameters:** Stores position $x_u$, direction $\omega$, and integration bounds $D_a, D_b$ for the current ray [S1].
*   **Continuity Assumption:** The Reynolds transport theorem application assumes continuity of $L_{ri}$ in $S^2$ [S1].
*   **Step Size:** The derivative formula relies on $\Delta d$ [S1].

**Steps**
1. Compute the optical depth integral $\int \kappa_t du$ along the ray segment from the viewpoint to the boundary [S1].
2. Compute transmittance $\tau = e^{-\text{optical depth}}$ [S1].
3. Compute the transmittance derivative $\dot{\tau}$ by summing the products of $\dot{\kappa}_t$ and $\Delta d$ over the path, then multiplying by $-\tau$ [S1].
4. Evaluate the single-scattering source term $J_{ss}(v_p, \omega)$ at the voxel grid position $v_p$ [S1].
5. Compute $\dot{J}_{ss}$ using the Reynolds transport theorem under the continuity assumption for $L_{ri}$ in $S^2$ [S1].
6. Combine $\dot{\tau}$ and $\dot{J}_{ss}$ to compute the total derivative of the single-scattering radiance $\dot{L}_{ss}$ [S1].

**Formulas**
1. **Transmittance:**
   The transmittance $\tau(x_0, x_1)$ from $x_0$ to $x_1$ is defined as:
   $$ \tau(x_0, x_1) = e^{-\int_{D_1}^{D_0} \kappa_t(x_u) du} $$
   The derivative of transmittance $\dot{\tau}$ from $v_{x_0}$ to $v_{x_1}$ is the negative product of $\tau$ and the sum of extinction coefficient derivatives $\dot{\kappa}_t$ times step size $\Delta d$ [S1]:
   $$ \dot{\tau} = -\tau \cdot \sum (\dot{\kappa}_t \cdot \Delta d) $$
   Where $\dot{\kappa}_t = \sigma_t$ [S1].

2. **Single-Scattering Radiance:**
   The single-scattering radiance $L_{ss}(x, \omega)$ is:
   $$ L_{ss}(x, \omega) = \int_{D_b}^{D_a} \tau(x_u, x_b) \kappa_t(x_u) J_{ss}(x_u, \omega) du $$
   The derivative $\dot{J}_{ss}$ is calculated using the Reynolds transport theorem, assuming continuity of $L_{ri}$ in $S^2$ [S1].

**Parameters**
*   $\dot{\kappa}_t$: Derivative of the extinction coefficient, equal to the extinction cross-section $\sigma_t$ [S1].
*   $\Delta d$: Length of the sampling step in the voxel grid [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_transmittance_derivative(kappa_t, kappa_t_dot, delta_d):
    """
    Computes transmittance and its derivative along a ray segment.
    kappa_t: list of extinction coefficients along the path.
    kappa_t_dot: list of derivatives of extinction coefficients (sigma_t).
    delta_d: step size.
    """
    tau_integral = sum(k * delta_d for k in kappa_t)
    tau = math.exp(-tau_integral)
    kappa_t_dot_sum = sum(d * delta_d for d in kappa_t_dot)
    tau_dot = -tau * kappa_t_dot_sum
    return tau, tau_dot

def compute_single_scattering_derivative(kappa_t, kappa_t_dot, J_ss, J_ss_dot, tau, tau_dot, delta_d):
    """
    Computes the derivative of single-scattering radiance.
    J_ss_dot is computed via Reynolds transport theorem assuming continuity of L_ri in S^2 [S1]
    """
    integrand_derivative = []
    for i in range(len(kappa_t)):
        term1 = tau_dot * kappa_t[i] * J_ss[i]
        term2 = tau * kappa_t_dot[i] * J_ss[i]
        term3 = tau * kappa_t[i] * J_ss_dot[i]
        integrand_derivative.append((term1 + term2 + term3) * delta_d)
    L_ss_dot = sum(integrand_derivative)
    return L_ss_dot
```

**Edge Cases and Pitfalls**
*   **Precision:** The exponential decay in transmittance can lead to underflow for large optical depths. Clamping or using log-space arithmetic may be necessary [G].
*   **Continuity Assumption:** The Reynolds transport theorem application assumes continuity of $L_{ri}$ in $S^2$. Discontinuities in incoming radiance (e.g., sharp light sources) may violate this assumption [S1].
*   **Step Size:** The derivative formula relies on $\Delta d$. Variable step sizes require weighted summation to maintain accuracy [G].

## Subtopics

### [Forward Scattering Dipole Model](10173-forward-scattering-dipole-model.md)
Analytical subsurface scattering for highly anisotropic media using a forward-peaked Gaussian phase function. It sets itself apart from isotropic diffusion models by explicitly capturing the full behavior from unscattered straight-line propagation to the diffusive limit without separate Monte Carlo solutions. Choose it for optically dense, highly anisotropic media like skin or snow.

### [Differential Ray Marching](18152-differential-ray-marching.md)
Solves the RTE differential form as an initial value problem using numerical ODE methods. It sets itself apart from traditional ray marching by avoiding the double integral computation and enabling higher-order numerical methods. Choose it when reducing sample count or increasing accuracy via adaptive step sizing is required.

### [Riccati Equation for Boundary Conditions](20199-riccati-equation-for-boundary-conditions.md)
Converts two-point boundary value problems for vegetation into initial value problems using a BRDF matrix. It sets itself apart from iterative shooting methods by deriving a non-linear ODE for the reflection matrix, allowing incremental integration. Choose it for vegetation rendering with complex boundary interactions.

### [Anisotropic Radiative Transfer Equation](24194-anisotropic-radiative-transfer-equation.md)
Generalizes RTE for media with direction-dependent scattering coefficients and phase functions. It sets itself apart from the isotropic RTE by allowing the phase function to depend on two independent directions and coefficients to vary with direction. Choose it for media with aligned non-spherical particles like fibers or flakes.

### [Micro-flake Diffusion Approximation](24199-micro-flake-diffusion-approximation.md)
Applies diffusion approximation to micro-flake scattering models for highly anisotropic, mirror-like media. It sets itself apart by explicitly deriving the anisotropic diffusion tensor and vanishing vector specific to micro-flake geometry. Choose it for efficiently computing light transport in mirror-like participating media.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Provides exact analytical gradients for density, avoiding the numerical instability and high cost of automatic differentiation on discrete ray-marching loops [S1].
*   **Limitations:** Derived primarily for single-scattering models; extension to multiple scattering requires additional terms not detailed in the primary source [S1]. Relies on the continuity assumption for $L_{ri}$ [S1].
*   **When to Use:** Differentiable rendering applications requiring precise density gradients for participating media [S1].

## Background
The method originates from physics-based differentiable rendering for fluid modeling [S1]. It builds on the conservation of energy principles for participating media [G] and applies the Reynolds transport theorem to derive analytical derivatives of the RTE [S1]. It is used in differentiable rendering pipelines to estimate density directly from monocular video [S1].

## Sources
[S1] Physics-Based Differentiable Rendering for Efficient and Plausible Fluid Modeling from Monocular Video, https://doi.org/10.3390/e25091348, fetched 2026-10-26
