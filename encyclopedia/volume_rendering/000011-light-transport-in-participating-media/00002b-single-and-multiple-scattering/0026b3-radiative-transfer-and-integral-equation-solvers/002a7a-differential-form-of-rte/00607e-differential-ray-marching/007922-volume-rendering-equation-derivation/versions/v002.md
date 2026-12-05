# Volume Rendering Equation Derivation

Also called: Derivation of the Volume Rendering Equation, RTE to ODE Derivation

## Overview
This method derives the Volume Rendering Equation (VRE) by rewriting the scattering equation, which contains both derivatives and integrals, into a form solvable via Ordinary Differential Equations (ODEs), specifically a Linear 1st-order ODE, to isolate integrals for Monte Carlo evaluation [S1, unofficial]. The evidence does not specify how it differs from [Differential Ray Marching](18152-differential-ray-marching.md) or its relationship to that technique.

## How it works
**Inputs:**
*   Ray origin $y$ and direction $\omega_0$ [S1, unofficial].
*   Medium properties along the ray: extinction coefficient $\sigma_t$, scattering coefficient $\sigma_s$, absorption coefficient $\sigma_a$ (where $\sigma_t = \sigma_a + \sigma_s$), emission $\epsilon$, and phase function $p$ [S1, unofficial].
*   Boundary radiance $L_e$ at the ray origin [S1, unofficial].

**Outputs:**
*   Radiance $L(x, \omega)$ at a point $x$ along the ray [S1, unofficial].

**Data Structures:**
*   Not specified in the sources. [S1, unofficial]

**Steps:**

1.  **Parameterize the Ray:**
    Define the position $x$ along the ray as a function of distance $t$ from the origin $y$:
    $$x(t) = y + t\omega_0$$
    Reduce all spatial functions to 1D functions of $t$:
    $$L(t, \omega') = L(x(t), \omega')$$
    $$\sigma_t(t) = \sigma_t(x(t))$$
    $$\sigma_s(t) = \sigma_s(x(t))$$
    $$\sigma_a(t) = \sigma_a(x(t))$$
    $$\epsilon(t) = \epsilon(x(t))$$
    $$p(t, \omega') = p(x(t), \omega_0, \omega')$$
    [S1, unofficial]

2.  **Formulate the 1D ODE:**
    Substitute the parameterized functions into the scattering equation (RTE):
    $$(\omega \cdot \nabla)L(x, \omega) + \sigma_t(x)L(x, \omega) = \epsilon(x, \omega) + \sigma_s(x) \int_{4\pi} p(x, \omega, \omega')L(x, \omega')d\omega'$$
    Along the ray direction $\omega_0$, the directional derivative becomes $d/dt$ [S1, unofficial]. The equation becomes a Linear 1st-order ODE:
    $$L'(t) + \sigma_t(t)L(t) = \epsilon(t) + \sigma_s(t) \int_{4\pi} p(t, \omega')L(t, \omega')d\omega'$$
    This maps to the standard ODE form $y'(t) + p(t)y(t) = q(t)$ where $y=L(t)$, $p=\sigma_t(t)$, and $q$ is the source term [S1, unofficial].

3.  **Define Attenuation Factor:**
    For a purely absorbing medium ($\epsilon=0, \sigma_s=0$), the solution is:
    $$L(t) = L_e(y, \omega_0) e^{-\int_0^t \sigma_a(t') dt'}$$
    Define the attenuation factor $\alpha(x, y)$ as the exponential decay of radiance due to absorption between points $y$ and $x$:
    $$\alpha(x, y) = e^{-\int_y^x \sigma_a(x') dx'}$$
    The source notes that $\alpha(x, y) = \alpha(y, x)$ in this context [S1, unofficial].

4.  **Solve for Absorption and Emission:**
    For a medium with emission but no scattering ($\sigma_s=0$), the ODE is:
    $$L'(t) + \sigma_t(t)L(t) = \epsilon(t)$$
    The solution is:
    $$L(t) = \int_0^t \epsilon(t') e^{-\int_{t'}^t \sigma_a(t'') dt''} dt' + L_e(y, \omega_0) e^{-\int_0^t \sigma_a(t') dt'}$$
    In 3D form:
    $$L(x, \omega) = \int_y^x \alpha(x', x) \epsilon(x', \omega) dx' + \alpha(y, x) L_e(y, \omega)$$
    [S1, unofficial]

5.  **Derive the Full Volume Rendering Equation:**
    For a medium with scattering, emission, and absorption, the 3D solution to the ODE is:
    $$L(x, \omega) = \int_y^x \alpha(x', x) \left( \epsilon(x', \omega) + \sigma_s(x') \int_{4\pi} p(x', \omega', \omega) L(x', \omega') d\omega' \right) dx' + \alpha(x, y) L_e(y, \omega)$$
    [S1, unofficial]

6.  **Integral Operator Form:**
    Separate the equation into a source term $L^0$ and a scattering kernel $K$:
    $$L(x, \omega) = L^0(x, \omega) + \int_y^x \int_{4\pi} K(x, x', \omega, \omega') L(x', \omega') d\omega' dx'$$
    Where:
    $$L^0(x, \omega) = \alpha(y, x) L_e(y, \omega) + \int_y^x \alpha(x', x) \epsilon(x') dx'$$
    $$K(x, x', \omega, \omega') = \alpha(x', x) \sigma_s(x') p(x', \omega', \omega)$$
    [S1, unofficial]

**Parameters:**
*   Integration bounds: $y$ to $x$ along the ray [S1, unofficial].
*   Solid angle: $4\pi$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential attenuation factor can underflow for large optical depths [G].
*   **Boundaries:** The boundary radiance $L_e(y, \omega)$ must be correctly identified as the radiance entering the medium at the ray origin [S1, unofficial].
*   **Degenerate Input:** If $\sigma_t=0$, the ODE becomes trivial ($L'=q$) [G].

## Operating characteristics
Not given in the sources. [S1, unofficial]

## Background
The derivation is presented in CS667 Lecture 9 on Volume Rendering, taught at Cornell University in February 2005 [S1, unofficial]. It follows the introduction of the scattering equation and utilizes Ordinary Differential Equation (ODE) theory to rewrite the equation for Monte Carlo evaluation [S1, unofficial].

## Sources
[S1] CS667 Lecture 9: Volume Rendering Equation 22 February 2005, https://www.cs.cornell.edu/courses/cs667/2005sp/notes/09wang.pdf, fetched 2026-10-27 (unofficial)
