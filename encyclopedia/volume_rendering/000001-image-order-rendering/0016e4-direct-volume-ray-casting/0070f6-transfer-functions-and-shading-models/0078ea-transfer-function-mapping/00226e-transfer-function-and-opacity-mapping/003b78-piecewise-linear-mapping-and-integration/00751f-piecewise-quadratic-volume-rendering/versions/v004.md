# Piecewise Quadratic Volume Rendering

Also called: Piecewise Quadratic Model, Quadratic Opacity Interpolation

## Overview
Piecewise Quadratic Volume Rendering is a method for computing the integral of opacity along a ray by interpolating the opacity function $\tau(s)$ using piecewise quadratic polynomials defined by three consecutive sample points [S1]. It solves the problem of approximating the volume rendering integral with higher-order continuity than linear methods, but introduces significant numerical instability due to the rational nature of the resulting integrals [S1]. Unlike [Piecewise Linear Mapping and Integration](9000-piecewise-linear-mapping-and-integration.md), which yields polynomial integrals, this method produces rational functions that can result in negative opacity and exploding gradients when samples are clustered [S1].

## How it works
**Inputs:**
- Ray parameter positions $s_j, s_{j+1}, s_{j+2}$ for three consecutive samples [S1].
- Opacity values $\tau_j, \tau_{j+1}, \tau_{j+2}$ at these positions, derived from the transfer function $T(V(\mathbf{p}))$ [S1].

**Outputs:**
- The integral of opacity $\int \tau(s) ds$ over the intervals $[s_j, s_{j+1}]$ and $[s_{j+1}, s_{j+2}]$ [S1].

**Data Structures:**
- Scalar values for positions $s$ and opacities $\tau$ [S1].
- Interval parameters $\alpha_j, \beta_j, \gamma_j$ computed from positions [S1].

**Parameters:**
- No free parameters; the method is determined by the sample positions and opacity values [S1].

**Steps:**

1.  **Compute Interval Parameters:**
    Calculate the distances between consecutive samples:
    $$ \alpha_j = s_{j+1} - s_j $$
    $$ \beta_j = s_{j+2} - s_{j+1} $$
    $$ \gamma_j = s_{j+2} - s_j $$
    Note that $\gamma_j = \alpha_j + \beta_j$ [S1].

2.  **Construct Quadratic Interpolant:**
    The opacity $\tau(s)$ is interpolated using Lagrange basis polynomials over the three points:
    $$ \tau(s) = \frac{\tau_j}{\beta_j \gamma_j} (s - s_{j+1})(s - s_{j+2}) - \frac{\tau_{j+1}}{\alpha_j \beta_j} (s - s_j)(s - s_{j+2}) + \frac{\tau_{j+2}}{\alpha_j \gamma_j} (s - s_j)(s - s_{j+1}) $$
    [S1]

3.  **Integrate Over $[s_j, s_{j+1}]$:**
    Compute the integral of the interpolant over the first interval:
    $$ \int_{s_j}^{s_{j+1}} \tau(s) ds = \frac{\tau_j}{\gamma_j} \left[ \frac{\alpha_j^2}{3} + \frac{\alpha_j \beta_j}{2} \right] - \frac{\tau_{j+1}}{\beta_j} \left[ \frac{\alpha_j^2}{3} - \frac{\alpha_j \gamma_j}{2} \right] + \frac{\tau_{j+2}}{\beta_j \gamma_j} \left[ -\frac{\alpha_j^3}{6} \right] $$
    [S1]

4.  **Integrate Over $[s_{j+1}, s_{j+2}]$:**
    Compute the integral of the interpolant over the second interval:
    $$ \int_{s_{j+1}}^{s_{j+2}} \tau(s) ds = \frac{\tau_j}{\alpha_j \gamma_j} \left[ \frac{-\beta_j^3}{6} \right] - \frac{\tau_{j+1}}{\alpha_j} \left[ \frac{\beta_j^2}{3} - \frac{\beta_j \gamma_j}{2} \right] + \frac{\tau_{j+2}}{\gamma_j} \left[ \frac{\beta_j^2}{3} + \frac{\beta_j \alpha_j}{2} \right] $$
    [S1]

5.  **Compute Transmittance:**
    Use the integrals to compute transmittance $T$ for front-to-back compositing [G]. If the integral is negative, $T = e^{-\int \tau}$ may exceed 1 [S1].

**Edge Cases and Pitfalls:**
- **Negative Opacity:** Due to negative terms in the rational function, if denominators ($\alpha_j, \beta_j, \gamma_j$) approach zero or sample spacing is uneven (e.g., $\beta_j \ll \alpha_j$), the integral can become negative [S1]. This implies physically implausible negative opacity [S1].
- **Transmittance > 1:** Negative opacity integrals lead to transmittance $> 1$, violating the probabilistic interpretation of light transport [S1].
- **Instability from Sample Proximity:** As $\beta_j \to 0$, terms with $\beta_j$ in the denominator cause the opacity integral to explode, leading to exploding gradients during training, especially in stratified or importance sampling [S1].
- **Limit Behavior:** As $s_{j+2} \to s_{j+1}^+$, the integral over $[s_j, s_{j+1}]$ approaches $\frac{\tau_j \alpha_j}{3} + \frac{2\tau_{j+1} \alpha_j}{3} - \frac{\alpha_j^2}{6} h'(s_{j+1})$, where $h$ is the network outputting opacity [S1]. If $h'(s_{j+1}) > \frac{2\tau_j + 4\tau_{j+1}}{\alpha_j}$, the integral becomes negative [S1].
- **Importance Sampling Complexity:** For piecewise quadratic opacity, transmittance is the exponential of a cubic polynomial [S1]. Inverse transform sampling requires solving a cubic equation, which is complex and numerically unstable during gradient computation [S1].

## Operating characteristics
- **Time Complexity:** Higher than piecewise linear due to the evaluation of rational functions and potential need to solve cubic equations for importance sampling [S1].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Numerical instability due to rational function denominators; prone to negative opacity and exploding gradients when samples are close [S1].
- **When to use:** Generally not recommended due to instability [S1].
- **When not to use:** When using stratified or importance sampling, or when sample spacing is uneven [S1].

## Background
The method is analyzed in the context of Neural Radiance Fields (NeRF) and volume rendering quadrature stability [S1]. It is contrasted with piecewise linear interpolation, which yields polynomial integrals [S1]. The instability of higher-order polynomial interpolation (degree $d \ge 2$) in volume rendering is a known issue, as it results in rational functions for the opacity integral [S1].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
