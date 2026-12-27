# Analytical Single Scattering via Piecewise Linear Approximation

Also called: Analytical Single Scattering Integration via Piecewise Linear Approximation, Forward Scattering Approximation, sec-tan approximation

## Overview
This method computes the single scattering airlight integral analytically in real time by approximating the geometric term $\sec(\theta) - \tan(\theta)$ with piecewise linear functions, thereby avoiding numerical integration or precomputed lookup tables [S1, unofficial]. It sets itself apart from its parent [Analytic Single Scattering Model for Airlight](23327-analytic-single-scattering-model-for-airlight.md) by providing a closed-form solution for the integral rather than a specific case for homogeneous media without boundaries, and it incurs less numerical error than the precomputed 2D table method of Sun and Ramamoorthi (2005) and significantly less error than the polynomial approximation of Biri et al. (2006) [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $I_s$: Intensity of the point light source [S1, unofficial].
*   $\beta$: Scattering coefficient of the homogeneous medium [S1, unofficial].
*   $D_s$: Distance from the viewer to the light source [S1, unofficial].
*   $D_p$: Distance from the viewer to the closest surface point along the view direction, or $\infty$ if no surface exists [S1, unofficial].
*   $\theta_s$: Angle between the view direction and the direction to the light source [S1, unofficial].
*   $g$: Asymmetry parameter for the Henyey-Greenstein phase function, ranging from $0$ (little scattering) to $1$ (dense media like haze and fog) [S1, unofficial].

**Outputs:**
*   $L_a$: The single scattering radiance (airlight) component [S1, unofficial].

### Data Structures
Not given in the sources.

### Steps
1.  **Decompose Radiance:** Decompose the total single scattering radiance $L_a$ into a forward scattering component $L_1$ and a backward scattering component $L_2$ [S1, unofficial].
2.  **Compute Forward Scattering ($L_1$):** Evaluate the forward scattering integral:
    $$L_1(\theta_s, D_s, D_p, \beta) = \frac{\beta I_s}{4\pi R} \int_0^{\theta_s} e^{-\beta R(\sec \theta - \tan \theta)} d\theta$$
    where $R = D_s \cos(\theta_s)$ [S1, unofficial].
3.  **Approximate Geometric Term:** Approximate $\sec \theta - \tan \theta$ using a piecewise linear function defined by three segments [S1, unofficial]:
    *   $0 \leq \theta \leq 0.3959$: $-0.84050 + 0.9915\theta$
    *   $0.3959 \leq \theta \leq 0.8395$: $-0.63310 + 0.9094\theta$
    *   $0.8395 \leq \theta \leq \frac{\pi}{2}$: $-0.52160 + 0.8158\theta$
4.  **Integrate Forward Component:** Integrate the exponential term $e^{-\kappa(A + B\theta)}$ analytically over the respective $\theta$ ranges, where $\kappa = \beta R$ [S1, unofficial]. The definite integral from $t_0$ to $t_1$ is $\frac{e^{-\kappa(A+Bt_0)} - e^{-\kappa(A+Bt_1)}}{\kappa B}$ [S1, unofficial].
5.  **Compute Backward Scattering ($L_2$):** Evaluate the backward scattering integral:
    $$L_2(\theta_s, D_s, D_p, \beta) = \frac{I_s \beta}{4\pi R} e^{-\beta d_1} \int_0^{\theta_1} e^{-\beta R(\sec \theta + \tan \theta)} d\theta$$
    where $d_1 = D_s \sin(\theta_s)$ and $\theta_1$ is the angle made by the vector from the light to the surface and the perpendicular to the direction of view [S1, unofficial]. If no surface exists ($D_p = \infty$), set $\theta_1 = \pi/2$ [S1, unofficial].
6.  **Approximate Backward Integral:** Approximate the ratio of the backward integral to the forward integral as $f(\theta_1) e^{-g(\theta_1) \kappa^{1/2}}$ [S1, unofficial]. Calculate $f(\theta_1)$ and $g(\theta_1)$ by multiplying the vector $[\theta_1^{-1}, \theta_1^{-2}, \theta_1^{-3}, \theta_1^{-4}]$ by the coefficient rows [S1, unofficial]:
    *   Row $f$: $[-0.096, 0.106, 0.5774, 0.0587]$
    *   Row $g$: $[-0.1299, 0.4204, 0.3811, 0.0593]$
    *(Note: The source lists a row $h$ but does not use it in the ratio formula shown.)* [S1, unofficial].
7.  **Handle Anisotropic Scattering:** Replace the isotropic phase function $P(\alpha)=1/4\pi$ with the Henyey-Greenstein phase function $P(\alpha) = (1-g^2)/(1+g^2-2g\cos\alpha)^{3/2}$ [S1, unofficial]. Approximate $P(\alpha)$ using a Gaussian-like form $ae^{-bx}$, where $a$ and $b$ are quadratic functions of $g$ [S1, unofficial]. Specific coefficients $a_i$ and $b_i$ are chosen to provide the best fit with bounded error for different ranges of $g$, but their exact values are not provided in the source text snippet [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_sec_tan(theta):
    """Approximates sec(theta) - tan(theta) using piecewise linear functions."""
    if theta < 0.3959:
        return -0.84050 + 0.9915 * theta
    elif theta < 0.8395:
        return -0.63310 + 0.9094 * theta
    else:
        return -0.52160 + 0.8158 * theta

def integrate_piecewise_sec_tan(theta_max, kappa):
    """Computes the integral of exp(-kappa * (sec(theta) - tan(theta))) from 0 to theta_max."""
    segments = [
        (0.0, 0.3959, -0.84050, 0.9915),
        (0.3959, 0.8395, -0.63310, 0.9094),
        (0.8395, math.pi / 2, -0.52160, 0.8158)
    ]
    
    total_integral = 0.0
    current_theta = 0.0
    
    for start, end, A, B in segments:
        if current_theta >= theta_max:
            break
            
        limit = min(end, theta_max)
        
        # Integral of exp(-kappa * (A + B * theta)) dtheta
        # = [-1 / (kappa * B) * exp(-kappa * (A + B * theta))]
        val_start = math.exp(-kappa * (A + B * current_theta))
        val_limit = math.exp(-kappa * (A + B * limit))
        
        if B != 0:
            segment_integral = (val_start - val_limit) / (kappa * B)
        else:
            segment_integral = (limit - current_theta) * math.exp(-kappa * A)
            
        total_integral += segment_integral
        current_theta = limit
        
    return total_integral

def compute_backward_ratio(theta_1, kappa):
    """Computes the ratio approximation for backward scattering."""
    inv_t = 1.0 / theta_1
    v = [inv_t, inv_t**2, inv_t**3, inv_t**4]
    
    row_f = [-0.096, 0.106, 0.5774, 0.0587]
    row_g = [-0.1299, 0.4204, 0.3811, 0.0593]
    
    f_theta1 = sum(v[i] * row_f[i] for i in range(4))
    g_theta1 = sum(v[i] * row_g[i] for i in range(4))
    
    return f_theta1 * math.exp(-g_theta1 * math.sqrt(kappa))

def analytical_single_scattering_piecewise_linear(I_s, beta, D_s, D_p, theta_s, g=0.0):
    """Computes single scattering radiance using piecewise linear approximation."""
    pi = math.pi
    
    R = D_s * math.cos(theta_s)
    d1 = D_s * math.sin(theta_s)
    
    if R < 1e-6:
        R = 1e-6
        
    kappa = beta * R
    
    # 1. Compute Forward Scattering L1
    integral_L1 = integrate_piecewise_sec_tan(theta_s, kappa)
    prefactor_L1 = (beta * I_s) / (4 * pi * R)
    L1 = prefactor_L1 * integral_L1
    
    # 2. Compute Backward Scattering L2
    if D_p == float('inf'):
        theta_1 = pi / 2
    else:
        # theta_1 is the angle between the light-to-surface vector and the view perpendicular
        # Geometry: light at (Ds*sinθs, 0, Ds*cosθs), surface at (0, 0, Dp)
        # Vector L->S: (-Ds*sinθs, 0, Dp - Ds*cosθs)
        # Angle with X-axis (perpendicular to view): atan2(|Z|, |X|)
        theta_1 = math.atan2(D_p - R, D_s * math.sin(theta_s))
        
    ratio = compute_backward_ratio(theta_1, kappa)
    Integral_Full_Fwd = integrate_piecewise_sec_tan(pi / 2, kappa)
    Integral_Backward = Integral_Full_Fwd * ratio
    
    prefactor_L2 = (I_s * beta / (4 * pi * R)) * math.exp(-beta * d1)
    L2 = prefactor_L2 * Integral_Backward
    
    # 3. Anisotropic Scattering Adjustment
    # If g > 0, replace isotropic phase function with Henyey-Greenstein P(α) = (1-g²)/(1+g²-2g cos α)^(3/2)
    # Approximate P(α) ≈ a*e^(-bx) where a and b are quadratic in g.
    # [S1, unofficial] Specific coefficients a_i and b_i are not provided in the source snippet.
    # [G] In practice, scale L1 and L2 by the phase function ratio P(α)/P(0) or apply a/g scaling factor.
    
    L_a = L1 + L2
    return L_a
```

### Edge Cases and Pitfalls
*   **Precision:** The piecewise linear approximation has low error, but precision issues may arise if $\kappa = \beta R$ is very large or very small [S1, unofficial]. Ensure floating-point stability in the exponential terms [S1, unofficial].
*   **Boundaries:** The piecewise function is defined for $\theta \in [0, \pi/2]$ [S1, unofficial]. If $\theta_s$ exceeds $\pi/2$, the method may not be valid without extension [S1, unofficial].
*   **No Surface:** If $D_p = \infty$, $\theta_1$ is set to $\pi/2$ [S1, unofficial].
*   **Anisotropic Coefficients:** The specific coefficients $a_i$ and $b_i$ for the Henyey-Greenstein approximation are not provided in the source text snippet [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel/light, as it involves a fixed number of arithmetic operations and a small number of exponential evaluations [S1, unofficial].
*   **Memory Complexity:** $O(1)$, requiring only scalar storage for coefficients [S1, unofficial].
*   **Measured Performance:** The method allows for real-time generation of images, significantly faster than numerical integration or Monte Carlo techniques [S1, unofficial].
*   **Strengths:** Analytical solution avoids precomputed tables and numerical integration errors, with lower error than polynomial approximations [S1, unofficial].
*   **Limitations:** Approximation error exists, though small [S1, unofficial]. Anisotropic scattering requires additional coefficients not fully detailed in the snippet [S1, unofficial]. Assumes homogeneous medium [S1, unofficial].
*   **When to Use:** Real-time rendering of atmospheric effects (fog, haze) with point light sources where performance is critical and high accuracy is needed without the overhead of tables [S1, unofficial].
*   **When Not to Use:** Non-homogeneous media, complex lighting (environment maps) without further adaptation, or when anisotropic scattering coefficients are unavailable [S1, unofficial].

## Background
The method was proposed in a paper published by SCITEPRESS [S1, unofficial]. It builds on earlier analytical models of light transport in participating media, such as those by Max (1986) and Nishita et al. (1987) [S1, unofficial]. It addresses the limitations of numerical integration and precomputed table methods (Sun and Ramamoorthi, 2005) and polynomial approximations (Biri et al., 2006) by providing a more accurate and efficient analytical approximation [S1, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2011/33739/, fetched 2026-12-26 (unofficial)
