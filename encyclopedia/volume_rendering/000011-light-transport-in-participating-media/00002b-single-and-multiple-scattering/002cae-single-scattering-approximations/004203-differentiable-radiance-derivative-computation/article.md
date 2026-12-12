# Differentiable Radiance Derivative Computation
Also called: Analytical radiance derivatives, Direct radiance derivative computation

## Overview
A method to compute radiance derivatives with respect to volume density analytically, avoiding the gradient tracking and redundant operations inherent in automatic differentiation (AD) [S1, unofficial]. It derives an analytical form of the radiance transfer equation to enable direct and efficient computation of gradients for optimizing dynamic volumetric densities [S1, unofficial]. Unlike AD, which propagates gradients through long computational graphs, this approach calculates derivatives directly from the derived analytical forms [S1, unofficial].

## How it works
**Inputs:**
- Volume density field $\kappa_t(x)$ (extinction coefficient) [S1, unofficial].
- Integration path endpoints $x_0, x_1$ inside the participating medium [S1, unofficial].
- Distances $D_0, D_1$ from viewpoint to $x_0, x_1$ [S1, unofficial].
- Incident radiance $L_r(v_p, \omega')$ at voxel position $v_p$ [S1, unofficial].
- Phase function $p(\omega, \omega')$ [S1, unofficial].

**Outputs:**
- Transmittance $\tau(x_0, x_1)$ [S1, unofficial].
- Single-scattering radiance $L_{ss}$ [S1, unofficial].
- Analytical derivatives $\frac{\partial L}{\partial \kappa_t}$ [S1, unofficial].

**Data Structures:**
- Discrete voxel grid representing $\kappa_t$ [S1, unofficial].

**Steps:**
1. **Discretize Transmittance:** Convert the continuous transmittance integral into a discrete form suitable for implementation. The continuous form is $\tau(x_0, x_1) = e^{-\int_{D_0}^{D_1} \kappa_t(x_u) du}$, where $x_u$ is a position along the ray parameterized by distance $u$ [S1, unofficial].
2. **Discretize Single-Scattering Radiance:** Convert the continuous single-scattering term $J_{ss}$ into a discrete form. The continuous form for reduced incident radiance is $J_{ss}(v_p, \omega) = \frac{\Omega}{4\pi} \int_{S^2} L_r(v_p, \omega') p(\omega, \omega') d\omega'$, where $S^2$ is the unit sphere solid angle [S1, unofficial]. Monte Carlo integration is used to estimate $J_{ss}$ in the discrete domain [S1, unofficial].
3. **Compute Forward Pass:** Calculate $\tau$ and $L_{ss}$ using the discrete forms [S1, unofficial].
4. **Compute Analytical Derivatives:** Derive the analytical gradient of the radiance transfer equation with respect to $\kappa_t$ [S1, unofficial]. This avoids constructing a computational graph for AD [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_analytical_derivative(kappa_t, D0, D1, L_r_samples, p_func):
    # Step 1: Discretize and compute optical depth
    num_steps = len(kappa_t)
    delta_u = (D1 - D0) / num_steps
    optical_depth = 0.0
    for i in range(num_steps):
        optical_depth += kappa_t[i] * delta_u

    # Step 2: Compute Transmittance
    tau = math.exp(-optical_depth)

    # Step 3: Compute Single-Scattering Radiance (J_ss) via Monte Carlo
    num_samples = len(L_r_samples)
    j_ss_sum = 0.0
    for i in range(num_samples):
        u1 = random.random()
        u2 = random.random()
        theta = math.acos(1.0 - 2.0 * u1)
        phi = 2.0 * math.pi * u2
        sin_theta = math.sin(theta)
        omega_prime = (sin_theta * math.cos(phi), sin_theta * math.sin(phi), math.cos(theta))
        j_ss_sum += L_r_samples[i] * p_func(omega_prime)
    j_ss = (1.0 / (4.0 * math.pi)) * (j_ss_sum / num_samples)

    # Step 4: Compute Analytical Derivative
    # The exact analytical gradient formula with respect to kappa_t is derived
    # from the radiance transfer equation in the source, but the explicit
    # closed-form expression is not provided in the notes [S1, unofficial].
    dL_dkappa = 0.0

    return tau, j_ss, dL_dkappa
```

**Edge Cases and Pitfalls:**
- Precision: Not given in the sources [G].
- Discretization: The choice of discretization for the integral affects accuracy, but the exact numerical integration scheme is not specified in the sources [S1, unofficial].
- Boundary Conditions: Not given in the sources [G].

## Subtopics

### Single Scattering Radiance and Gradient Estimation
Computes single scattering radiance $L_s$ at position $\mathbf{x}$ and its gradient $\nabla L_s$ with respect to $\mathbf{x}$ by integrating over scene surfaces $A$, accounting for phase function $p$, reduced radiance $L_r$, visibility $V$, and geometry term $H$ [S2]. The probability density function for sampling is $p df(\mathbf{x}') = \frac{\vec{\mathbf{n}}(\mathbf{x}') \cdot \frac{\mathbf{x}_0 - \mathbf{x}'}{\|\mathbf{x}_0 - \mathbf{x}'\|}}{\|\mathbf{x}_0 - \mathbf{x}'\|^2}$, where $\mathbf{x}_0$ is the location for spherical distribution and $\vec{\mathbf{n}}(\mathbf{x}')$ is the surface normal [S2]. The visibility function $V$ is discontinuous, so its gradient is not computed; constant visibility is assumed [S2].

### Multiple Scattering Radiance and Gradient Estimation
Computes multiple scattering radiance $L_m$ and its gradient $\nabla L_m$ using standard Monte Carlo path tracing, integrating over directions $\vec{\omega}'$ and distance $r'$ from $\mathbf{x}$ [S2]. The gradient is computed by differentiating the multiple scattering integral with respect to $\mathbf{x}$ [S2].

### [Many-Worlds Derivative Transport](23178-many-worlds-derivative-transport.md)
Many-Worlds Derivative Transport computes analytical radiance derivatives with respect to density parameters in differentiable volume rendering, forming the core mechanism of Many-Worlds Inverse Rendering. It solves gradient computation for surface-based optimization by treating potential surface interactions along a ray as mutually exclusive events rather than independent Poisson processes. Unlike Exponential Volume Rendering, which models multiple scattering events and shadowing between microflakes, this method ensures only one surface interaction occurs per ray realization, unifying visibility and shading derivatives in an extended parameter space.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G]. However, it is stated to be more efficient than Automatic Differentiation (AD) by avoiding gradient tracking overhead [S1, unofficial].
- **Memory Complexity:** Not given in the sources [G]. Requires storing intermediate forward rendering outputs for the backward pass [S1, unofficial].
- **Performance:** Achieves excellent performance for differentiating rendered images with respect to volume densities, particularly for optimizing dynamic volumetric densities such as in fluid reconstruction tasks [S1, unofficial].
- **Strengths:** Direct computation avoids the overhead of long computational graphs inherent in AD. Efficient for dynamic volumetric density optimization [S1, unofficial].
- **Limitations:** Requires careful derivation of analytical forms for the radiance transfer equation [S1, unofficial].
- **When to Use:** When optimizing dynamic volumetric densities (e.g., fluid reconstruction) and performance is critical, and the radiance transfer equation can be analytically differentiated [S1, unofficial].

## Background
Originated from research into physics-based differentiable rendering for efficient and accurate volumetric simulation [S1, unofficial]. The work builds upon insights from previous AD-based differentiable rendering methods, which demonstrated that careful design of the backward pass can achieve excellent performance [S1, unofficial]. However, the authors identified that AD still fundamentally relies on propagating gradients through long computational graphs, carrying inherent overhead [S1, unofficial]. This method was developed to further improve performance by deriving an analytical form of the radiance transfer equation [S1, unofficial].

## Sources
[S1] Physics-Based Differentiable Rendering for Efficient and ... - MDPI, https://www.mdpi.com/1099-4300/25/9/1348, fetched 2026-10-27 (unofficial)
[S2] Radiance caching for participating media, https://doi.org/10.1145/1330511.1330518, fetched 2026-10-26
