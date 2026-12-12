# Analytical Refractive Index Gradient and Hessian for Acousto-Optic Modulation

Also called: Acousto-Optic Analytical Derivatives, Analytical GRIN Gradient/Hessian

## Overview
This method computes the scalar refractive index gradient and Hessian analytically for in-situ acousto-optic spatial modulation, avoiding spline interpolation or finite differences by leveraging known analytical expressions for the refractive index profile [S1]. It is specifically designed for media where the refractive index follows a Bessel function profile in cylindrical coordinates [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Cartesian coordinates $(x, y)$, time $t$ (implicit in the profile model), and physical parameters $n_0, n_{\max}, m, K_r$ [S1].
*   **Output:** Gradient vector $\nabla n = (\frac{\partial n}{\partial x}, \frac{\partial n}{\partial y})$ and Hessian matrix entries $\frac{\partial^2 n}{\partial x^2}$, $\frac{\partial^2 n}{\partial x \partial y}$, and $\frac{\partial^2 n}{\partial y^2}$ [S1].

**Data Structures:**
Standard floating-point variables for coordinates, parameters, Bessel function values, and trigonometric terms [S1].

**Step-by-Step Derivation and Computation:**
1.  **Coordinate Transformation:** Convert Cartesian coordinates $(x, y)$ to cylindrical coordinates $(r, \phi)$ [S1]:
    $$r = \sqrt{x^2 + y^2}, \quad \phi = \tan^{-1}\left(\frac{y}{x}\right)$$
2.  **First-Order Partial Derivatives of Coordinates:** Compute derivatives needed for the chain rule [S1]:
    $$\frac{\partial r}{\partial x} = \frac{x}{r}, \quad \frac{\partial r}{\partial y} = \frac{y}{r}, \quad \frac{\partial \phi}{\partial x} = -\frac{y}{r^2}, \quad \frac{\partial \phi}{\partial y} = \frac{x}{r^2}$$
3.  **Second-Order Partial Derivatives of $r$:** Compute derivatives needed for the Hessian [S1]:
    $$\frac{\partial^2 r}{\partial x^2} = \frac{y^2}{r^4}, \quad \frac{\partial^2 r}{\partial x \partial y} = -\frac{xy}{r^4}, \quad \frac{\partial^2 r}{\partial y^2} = \frac{x^2}{r^4}$$
4.  **Evaluate Bessel Functions:** Compute $J_m(K_r r)$ and $J_{m+1}(K_r r)$, and the derivative $J'_m(K_r r)$ using the identity [S1]:
    $$J'_m(K_r r) = \frac{m}{K_r r} J_m(K_r r) - J_{m+1}(K_r r)$$
    Compute $J'_{m+1}(K_r r)$ using the same identity with order $m+1$ [G].
5.  **Compute Gradient Components:** Evaluate the refractive index gradient [S1]:
    $$\frac{\partial n}{\partial x} = n_{\max} \left[ \frac{m}{r} \cos\{(m-1)\phi\} J_m(K_r r) - K_r \cos \phi \cos m\phi J_{m+1}(K_r r) \right]$$
    $$\frac{\partial n}{\partial y} = -n_{\max} \left[ \frac{m}{r} \sin\{(m-1)\phi\} J_m(K_r r) + K_r \sin \phi \cos m\phi J_{m+1}(K_r r) \right]$$
6.  **Compute Hessian Components:** Evaluate the scaled second derivatives [S1]:
    $$\frac{1}{n_{\max}} \frac{\partial^2 n}{\partial x^2} = J_m(K_r r) \left[ -\frac{m}{r^2} \cos\{(m-2)\phi\} + \frac{m^2}{r^2} \sin\{(m-1)\phi\} \sin\phi \right] + J'_m(K_r r) \left[ \frac{m}{r} K_r \cos\{(m-1)\phi\} \cos\phi \right] - J_{m+1}(K_r r) \frac{K_r y}{r^2} [\sin\phi \cos m\phi + m \cos\phi \sin m\phi] - J'_{m+1}(K_r r) [K_r^2 \cos^2\phi \cos m\phi]$$
    $$\frac{1}{n_{\max}} \frac{\partial^2 n}{\partial x \partial y} = -J_m(K_r r) \left[ -\frac{m}{r^2} \sin\{(m-2)\phi\} + \frac{m^2}{r^2} \sin\{(m-1)\phi\} \cos\phi \right] + J'_m(K_r r) \left[ \frac{m K_r}{r} \cos\{(m-1)\phi\} \sin\phi \right] + J_{m+1}(K_r r) \frac{K_r x}{r^2} [\sin\phi \cos m\phi + m \cos\phi \sin m\phi] - J'_{m+1}(K_r r) [K_r^2 \cos\phi \sin\phi \cos m\phi]$$
    $$-\frac{1}{n_{\max}} \frac{\partial^2 n}{\partial y^2} = J_m(K_r r) \left[ -\frac{m}{r^2} \cos\{(m-2)\phi\} + \frac{m^2}{r^2} \cos\{(m-1)\phi\} \cos\phi \right] + J'_m(K_r r) \left[ \frac{m K_r}{r} \sin\{(m-1)\phi\} \sin\phi \right] + J_{m+1}(K_r r) \frac{K_r x}{r^2} [\cos\phi \cos m\phi - m \sin\phi \sin m\phi] + J'_{m+1}(K_r r) [K_r^2 \sin^2\phi \cos m\phi]$$
    Multiply the computed scaled values by $n_{\max}$ to obtain the actual second derivatives [S1].

**Parameters:**
*   $n_0$: Base refractive index constant [S1].
*   $n_{\max}$: Maximum refractive index amplitude constant [S1].
*   $m$: Angular mode number (integer) [S1].
*   $K_r$: Radial wavenumber or scaling factor [S1].
*   $J_m$: Bessel function of the first kind of order $m$ [S1].

**Edge Cases and Pitfalls:**
The origin $r=0$ causes division by zero in terms containing $1/r$ [G]. At $r=0$, the gradient is zero for $m \ge 1$, and the Hessian requires limit analysis or a dedicated guard [G]. Handle $r=0$ separately in implementation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_acousto_optic_derivatives(x, y, n0, n_max, m, Kr):
    # 1. Coordinate transformation
    r = math.sqrt(x*x + y*y)
    phi = math.atan2(y, x)
    
    # Handle origin singularity to avoid division by zero
    if r < 1e-12:
        return {'grad_x': 0.0, 'grad_y': 0.0, 'hess_xx': 0.0, 'hess_xy': 0.0, 'hess_yy': 0.0}

    # 2. Bessel functions and derivatives
    zr = Kr * r
    # [G] Compute Bessel function J_m(zr) using standard numerical method
    jm = 0.0 
    # [G] Compute Bessel function J_{m+1}(zr)
    jm1 = 0.0
    jm_prime = (m / zr) * jm - jm1
    # [G] Compute Bessel function J_{m+2}(zr)
    jm2 = 0.0
    jm1_prime = ((m + 1) / zr) * jm1 - jm2
    
    # 3. Trigonometric terms
    cos_m_phi = math.cos(m * phi)
    sin_m_phi = math.sin(m * phi)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    cos_m_minus_1_phi = math.cos((m - 1) * phi)
    sin_m_minus_1_phi = math.sin((m - 1) * phi)
    cos_m_minus_2_phi = math.cos((m - 2) * phi)
    sin_m_minus_2_phi = math.sin((m - 2) * phi)
    
    # 4. Gradient
    grad_x = n_max * ((m / r) * cos_m_minus_1_phi * jm - Kr * cos_phi * cos_m_phi * jm1)
    grad_y = -n_max * ((m / r) * sin_m_minus_1_phi * jm + Kr * sin_phi * cos_m_phi * jm1)
    
    # 5. Hessian helpers
    term_factor_C = (Kr / (r*r)) * (sin_phi * cos_m_phi + m * cos_phi * sin_m_phi)
    term_factor_C_yy = (Kr * x / (r*r)) * (cos_phi * cos_m_phi - m * sin_phi * sin_m_phi)
    
    # Scaled Hessian components (as derived in source)
    h_xx_scaled = (jm * (- (m / (r*r)) * cos_m_minus_2_phi + (m*m / (r*r)) * sin_m_minus_1_phi * sin_phi) 
                   + jm_prime * ((m / r) * Kr * cos_m_minus_1_phi * cos_phi) 
                   - jm1 * (Kr * y / (r*r)) * (sin_phi * cos_m_phi + m * cos_phi * sin_m_phi) 
                   - jm1_prime * (Kr*Kr * cos_phi * cos_phi * cos_m_phi))
    
    h_xy_scaled = (-jm * (- (m / (r*r)) * sin_m_minus_2_phi + (m*m / (r*r)) * sin_m_minus_1_phi * cos_phi) 
                   + jm_prime * ((m * Kr / r) * cos_m_minus_1_phi * sin_phi) 
                   + jm1 * (Kr * x / (r*r)) * (sin_phi * cos_m_phi + m * cos_phi * sin_m_phi) 
                   - jm1_prime * (Kr*Kr * cos_phi * sin_phi * cos_m_phi))
    
    h_yy_scaled_neg = (jm * (- (m / (r*r)) * cos_m_minus_2_phi + (m*m / (r*r)) * cos_m_minus_1_phi * cos_phi) 
                       + jm_prime * ((m * Kr / r) * sin_m_minus_1_phi * sin_phi) 
                       + jm1 * (Kr * x / (r*r)) * (cos_phi * cos_m_phi - m * sin_phi * sin_m_phi) 
                       + jm1_prime * (Kr*Kr * sin_phi * sin_phi * cos_m_phi))
    
    # 6. Scale back to actual derivatives
    hess_xx = n_max * h_xx_scaled
    hess_xy = n_max * h_xy_scaled
    hess_yy = -n_max * h_yy_scaled_neg  # Negate because source gives -1/n_max * d2n/dy2
    
    return {'grad_x': grad_x, 'grad_y': grad_y, 'hess_xx': hess_xx, 'hess_xy': hess_xy, 'hess_yy': hess_yy}
```

## Subtopics

### Analytical Refractive Index Gradient Computation
This variant computes the spatial index of refraction $\eta(x)$ and its gradient to define the refractive isosurface normal for refraction calculations [S2]. It derives $\eta(x)$ from physical quantities using the Hauf-Grigull relation: $\eta(x) - 1 = \frac{3}{2} \frac{rMP(x)}{RT(x)}$, where $r$ is gas refractivity, $M$ is molar mass, $R$ is the ideal gas constant, $P$ is pressure, and $T$ is temperature [S2]. The change in IOR between two states is $\eta_2(x) = 1 + (\eta_1(x) - 1) \frac{P_2(x)T_1(x)}{P_1(x)T_2(x)}$ [S2]. Ambient air constants are $\eta_1 = 1.000292$, $P_1 = 101325$ Pa, $T_1 = 300$ K [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Measured Performance:** Not given in the sources [S1, S2].
*   **Scaling:** Not given in the sources [S1, S2].
*   **Strengths and Limitations:** Not given in the sources [S1, S2].
*   **When to use / not to use:** Not given in the sources [S1, S2].

## Background
This method originates from research on refractive radiative transfer estimators, specifically for in-situ acousto-optic spatial modulation [S1]. It was developed to avoid spline interpolation by using known analytical expressions for the refractive index profile [S1]. The numerical integration context using 100 $\theta$ values mentioned in the source was for comparing other estimators, not for this analytical approach [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
[S2] Can You See the Heat? A Null-Scattering Approach for Refractive Volume Rendering, https://doi.org/10.1145/3587421.3595427, fetched 2026-11-01
