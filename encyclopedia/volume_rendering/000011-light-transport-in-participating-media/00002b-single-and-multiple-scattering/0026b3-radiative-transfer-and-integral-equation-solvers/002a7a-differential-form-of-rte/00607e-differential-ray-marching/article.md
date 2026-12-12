# Differential Ray Marching

Also called: Differential Form RTE Solver, ODE-based Volume Rendering

## Overview
Differential Ray Marching solves the Radiative Transfer Equation (RTE) in its differential form as an initial value problem, rather than approximating its integral form [S1]. This approach allows the application of numerical methods from differential equations to determine sampling steps, reducing sample count or increasing accuracy compared to traditional ray marching [S1]. Unlike traditional ray marching which approximates integrals using the rectangle method (equivalent to Euler's method), Differential Ray Marching solves the differential form directly, avoiding the computation of the double integral (inner transmittance) required in the integral form and enabling higher-order numerical methods [S1].

## How it works
**Inputs and Outputs**
*   **Input:** The Radiative Transfer Equation (RTE) parameters at position $x$ and direction $\omega$: absorption coefficient $\sigma_a(x)$, scattering coefficient $\sigma_s(x)$, extinction coefficient $\sigma_t(x) = \sigma_a(x) + \sigma_s(x)$, emission $L_e(x, \omega)$, phase function $p(x, \omega_0, \omega)$, and incoming radiance distribution $L(x, \omega_0)$ [S1].
*   **Input:** Initial radiance $y_0 = L(x_0, \omega)$ at the entry point $x_0$ of the medium, derived from surface material properties and light distribution [S1].
*   **Output:** Radiance $L(x, \omega)$ at the target position along the path [S1].

**Data Structures**
The method treats the radiance $L$ as the state variable $y$ and the distance along the light path $t$ as the independent variable [S1]. No specific complex data structures are mandated by the core differential formulation itself, though standard volume density grids are required to evaluate $\sigma_a, \sigma_s, L_e$ at arbitrary $x$ [S1].

**Mathematical Formulation**
The RTE is defined as [S1]:
$$
\frac{\partial L(x, \omega)}{\partial t} = \sigma_a(x)L_e(x, \omega) - \sigma_t(x)L(x, \omega) + \sigma_s(x) \int_{\Omega} p(x, \omega_0, \omega)L(x, \omega_0) d\omega_0
$$
This is formulated as an initial value problem for an Ordinary Differential Equation (ODE) [S1]:
$$
y'(t) = f(y, t)
$$
Where:
*   $t$ is the distance along the path of light [S1].
*   $y$ is the radiance $L(x, \omega)$ [S1].
*   $f(y, t)$ represents the right-hand side of the RTE [S1].
*   The initial value $y_0 = L(x_0, \omega)$ is known [S1].

**Algorithm Steps**
1.  **Initialize:** Set the current position $x$ to the entry point $x_0$ and current radiance $y$ to $y_0 = L(x_0, \omega)$ [S1].
2.  **Evaluate Derivative:** Compute the derivative $y' = f(y, t)$ using the current position $x$ and radiance $y$ [S1]. This involves evaluating $\sigma_a, \sigma_t, \sigma_s, L_e$ at $x$ and computing the in-scattering integral term $\sigma_s(x) \int_{\Omega} p(x, \omega_0, \omega)L(x, \omega_0) d\omega_0$ [S1].
3.  **Step:** Advance the distance $t$ by a step size $\Delta t$ and update the radiance $y$ using a chosen numerical integration method (e.g., Euler, Runge-Kutta) [S1].
    *   *Note:* The sources state that traditional ray marching uses the rectangle method (Euler's method) [S1]. Differential Ray Marching allows for "smarter ways of choosing the samples" via higher-order methods, but does not specify a single mandatory algorithm beyond the ODE framework [S1].
4.  **Iterate:** Repeat steps 2-3 until the ray exits the medium or reaches the target distance [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def differential_ray_marching(entry_point, direction, max_distance, step_size, 
                              sigma_a_fn, sigma_s_fn, L_e_fn, L_i_fn, y0):
    # direction is assumed to be a unit vector
    t = 0.0
    # y is radiance (vector, e.g., RGB)
    y = list(y0)  # Initialize with surface/background radiance
    T = 1.0       # Transmittance, initialized to 1.0 [G]

    current_pos = entry_point

    while t < max_distance:
        # Evaluate volume coefficients at current position
        sa = sigma_a_fn(current_pos)
        ss = sigma_s_fn(current_pos)
        st = sa + ss
        le = L_e_fn(current_pos, direction)
        li = L_i_fn(current_pos, direction)

        # Derivative for radiance: dL/dt = sigma_a * L_e - sigma_t * L + sigma_s * L_i
        dLdt = [sa * le[i] - st * y[i] + ss * li[i] for i in range(len(y))]

        # Derivative for transmittance: dT/dt = -sigma_t * T [G]
        dTdt = -st * T

        # Euler integration step
        y = [y[i] + dLdt[i] * step_size for i in range(len(y))]
        T = T + dTdt * step_size

        # Clamp transmittance to prevent negative values from discretization error [G]
        T = max(0.0, T)

        current_pos = [current_pos[i] + direction[i] * step_size for i in range(3)]
        t = t + step_size

    return y + [T]
```

**Parameters**
*   **Step size ($\Delta t$):** Not given in the sources. The source notes that increasing the number of segments $n$ (reducing $\Delta s$) improves image quality but increases simulation time [S1].
*   **Numerical Method:** Not given in the sources. The source mentions applying "different numerical methods" and "higher-order numerical methods" but does not specify which ones are implemented or their typical values [S1].

**Edge Cases and Pitfalls**
*   **In-scattering Integral:** The term $\int_{\Omega} p(x, \omega_0, \omega)L(x, \omega_0) d\omega_0$ is part of the source term $f(y,t)$ in the differential form, avoiding the double integral (inner transmittance $T_r$) required in the integral form [S1]. Accurate evaluation of this term is critical for image quality [G].
*   **Precision:** Standard ODE stability limits apply; step sizes must be small enough to resolve high-frequency extinction or emission variations [G].

## Subtopics

### [Volume Rendering Equation Derivation](24141-volume-rendering-equation-derivation.md)
Derives the Volume Rendering Equation (VRE) by rewriting the scattering equation into a Linear 1st-order ODE to isolate integrals for Monte Carlo evaluation. It is unclear how this differs from Differential Ray Marching or its relationship to that technique.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. The source states that the technique reduces the number of needed samples (and therefore rendering time) and/or increases accuracy [S1].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Reduces sample count or increases accuracy compared to traditional ray marching [S1]. Avoids computing the double integral (inner transmittance $T_r$) required in the integral form [S1]. Allows for higher-order numerical methods [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When higher accuracy or fewer samples are desired compared to traditional rectangle-method ray marching [S1].

## Background
*   **Origin:** The method is presented in the paper "Differential Ray Marching" [S1].
*   **History:** The concept revisits ray marching not as an integration technique, but as the application of a numerical method to solve an initial value differential equation [S1]. It builds on the work of Cha (1960) for the RTE [S1], and numerical methods references (Gea71, CL85, Pre07) [S1].
*   **Usage:** Applicable to any participating media rendering algorithm based on ray marching [S1].

## Sources
[S1] Differential Ray Marching, https://doi.org/10.2312/localchapterevents/ceig/ceig12/091-098, fetched 2026-10-26
