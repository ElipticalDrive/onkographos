# Analytical Single Scattering in Homogeneous Media

Also called: Analytical solution to single scattering, Closed-form air-light integral

## Overview
This method computes the single scattering air-light integral for homogeneous participating media illuminated by isotropic point light sources, providing a closed-form solution without pre-computation or storage [S1]. It sets itself apart from Monte Carlo siblings like [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md) by eliminating sampling noise through an exact analytical evaluation of the integral using the exponential integral function [S1].

## How it works
**Inputs:**
- $x_a, x_b$: Entry and exit scalar coordinates of the ray segment through the medium [S1].
- $h$: Distance from the light source to the ray line, constant for a given ray orientation [S1].
- $x_h$: Coordinate of the light's projection onto the ray line, constant for a given ray orientation [S1].
- $I$: Intensity of the isotropic point light source [S1].
- $\kappa_t$: Total extinction coefficient of the homogeneous medium [S1].
- $\kappa_s$: Scattering coefficient of the homogeneous medium [S1].
- $\Phi_c$: Phase function expressed in terms of the cosine of the scattering angle [S1].
- $L_b(x_b, \vec{\omega})$: Background radiance at the exit point, computed via surface shading [S1].

**Outputs:**
- $L(x_a, \vec{\omega})$: Total radiance at the entry point $x_a$, comprising the attenuated background radiance and the in-scattered medium radiance [S1].

**Data Structures:**
No specific data structures are required [S1]. The method relies on scalar arithmetic and special functions [S1].

**Steps:**

1.  **Compute Geometric Parameters:**
    Calculate the optical distance from the light source to the ray:
    $$ H = \kappa_t h $$
    Calculate the bounds $v_a$ and $v_b$ for the transformed integral variable $v$:
    $$ v(x) = \frac{x - x_h}{h} + \sqrt{1 + \left(\frac{x - x_h}{h}\right)^2} $$
    $$ v_a = v(x_a), \quad v_b = v(x_b) $$

2.  **Evaluate the Isotropic Integral Term:**
    For an isotropic phase function, the phase function constant is $\Phi_c = 1/(4\pi)$ [S1]. The medium radiance $L_m$ is derived from the integral:
    $$ L_m = I \frac{\kappa_s}{h} e^{\kappa_t (x_a - x_h)} \frac{2}{4\pi} \int_{v_a}^{v_b} \frac{e^{-Hv}}{1 + v^2} dv $$
    The antiderivative of $\frac{e^{av}}{1+v^2}$ is defined as $i_0(a, v)$:
    $$ i_0(a, v) = \sin(a) \Re(Ei(av + ia)) - \cos(a) \Im(Ei(av + ia)) $$
    where $Ei$ is the exponential integral function and $i$ is the imaginary unit ($i^2 = -1$) [S1].
    
    The definite integral value $I_0(-H, v_a, v_b)$ is:
    $$ I_0(-H, v_a, v_b) = i_0(-H, v_b) - i_0(-H, v_a) $$
    
    Substitute this into the expression for $L_m$:
    $$ L_m = I \frac{\kappa_s}{h} e^{\kappa_t (x_a - x_h)} \frac{2}{4\pi} I_0(-H, v_a, v_b) $$
    
    Expanded explicitly:
    $$ L_m = I \frac{\kappa_s}{h} e^{\kappa_t (x_a - x_h)} \frac{2}{4\pi} \left[ \sin(-H) \left( \Re(Ei(-H(v_b + i))) - \Re(Ei(-H(v_a + i))) \right) - \cos(-H) \left( \Im(Ei(-H(v_b + i))) - \Im(Ei(-H(v_a + i))) \right) \right] $$

3.  **Compute Background Radiance:**
    Calculate the radiance reaching the exit point $x_b$ from the surface, accounting for extinction through the medium:
    $$ L_b(x_b, \vec{\omega}) = I \frac{e^{-\kappa_t d(x_b, \vec{\omega})}}{d(x_b, \vec{\omega})^2} \beta(\vec{\omega}, \vec{\omega}_i, \vec{n}) (\vec{\omega}_i \cdot \vec{n}) $$
    where $\vec{n}$ is the surface normal at $x_b$, $\vec{\omega}_i$ is the vector directed towards the light source, and $\beta$ is the BRDF [S1].

4.  **Compute Total Radiance:**
    Combine the attenuated background and the in-scattered medium radiance:
    $$ L(x_a, \vec{\omega}) = e^{-\kappa_t (x_b - x_a)} L_b(x_b, \vec{\omega}) + L_m $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from cmath import exp, log, pi

def exponential_integral(z):
    """
    Computes the exponential integral Ei(z) using a standard series expansion [G].
    Ei(z) = gamma + ln(z) + sum_{k=1}^inf z^k / (k * k!)
    """
    gamma = 0.5772156649015328606065120900824024310421
    if abs(z) < 1e-5:
        return complex(gamma + math.log(abs(z)), 0)
    s = complex(0, 0)
    term = complex(1, 0)
    for k in range(1, 100):
        term *= z / k
        s += term / k
        if abs(term) < 1e-15:
            break
    return complex(gamma + math.log(abs(z)), 0) + s

def compute_analytical_single_scattering(x_a, x_b, h, x_h, I, kappa_t, kappa_s, L_b_func):
    """
    Computes the single scattering radiance at x_a for a homogeneous medium.
    
    Parameters:
    x_a, x_b: Entry and exit coordinates along the ray.
    h: Distance from light to ray.
    x_h: Projection of light onto ray.
    I: Light intensity.
    kappa_t: Total extinction coefficient.
    kappa_s: Scattering coefficient.
    L_b_func: Function that computes background radiance L_b(x_b, omega).
    
    Returns:
    L: Total radiance at x_a.
    """
    
    # Step 1: Geometric Parameters
    H = kappa_t * h
    
    # Helper for v(x)
    def v_of_x(x):
        u = (x - x_h) / h
        return u + math.sqrt(1 + u * u)
    
    v_a = v_of_x(x_a)
    v_b = v_of_x(x_b)
    
    # Step 2: Evaluate Integral Term i_0(a, v)
    # i_0(a, v) = sin(a) * Re(Ei(a*v + i*a)) - cos(a) * Im(Ei(a*v + i*a))
    
    def i_0(a, v):
        # Argument for Ei is a*v + i*a
        arg = complex(a * v, a)
        ei_val = exponential_integral(arg)
        sin_a = math.sin(a)
        cos_a = math.cos(a)
        return sin_a * ei_val.real - cos_a * ei_val.imag

    # Calculate I_0 = i_0(-H, v_b) - i_0(-H, v_a)
    i_0_b = i_0(-H, v_b)
    i_0_a = i_0(-H, v_a)
    I_0 = i_0_b - i_0_a
    
    # Calculate L_m
    # L_m = I * (kappa_s / h) * exp(kappa_t * (x_a - x_h)) * (2 / 4pi) * I_0
    prefactor = I * (kappa_s / h) * math.exp(kappa_t * (x_a - x_h)) * (2.0 / (4.0 * math.pi))
    L_m = prefactor * I_0
    
    # Step 3: Background Radiance
    # L_b is computed externally or via the provided function
    L_b = L_b_func(x_b)
    
    # Step 4: Total Radiance
    # Attenuation from x_a to x_b
    attenuation = math.exp(-kappa_t * (x_b - x_a))
    
    L = attenuation * L_b + L_m
    
    return L
```

**Edge Cases and Pitfalls:**
- **Anisotropy:** The closed-form solution provided is specifically for isotropic phase functions [S1]. For anisotropic media, the transformed integral does not simplify to $i_0$ and requires numerical integration or further approximation [S1].
- **Precision:** The exponential integral $Ei$ of complex arguments can be numerically sensitive, requiring careful implementation [G].
- **Boundary Conditions:** The formulation assumes $h > 0$ [S1]. The sources do not explicitly provide the limit case for $h \to 0$ [S1].

## Operating characteristics
- **Time Complexity:** The method runs in $O(1)$ time per ray segment because it involves a fixed number of arithmetic operations and special function evaluations [S1].
- **Memory Complexity:** The method uses $O(1)$ memory because it requires no pre-computation or storage [S1].
- **Strengths:** The method provides an exact, noise-free solution for isotropic homogeneous media and eliminates sampling variance [S1].
- **Limitations:** The method is only applicable to isotropic phase functions and homogeneous media [S1]. It requires the exponential integral function, which may not be available in all hardware or software environments [S1]. It handles anisotropic scattering only via numerical integration of the transformed integral [S1].
- **When to use:** The method should be used when high accuracy is required for simple homogeneous media with isotropic scattering and noise-free results are desired [S1].
- **When not to use:** The method should not be used for anisotropic media, heterogeneous media, or when the exponential integral function is unavailable [S1].

## Background
This method was introduced by V. Peyret et al. in the paper "An Analytical Solution to Single Scattering in Homogeneous Media" presented at Eurographics 2009 [S1]. It represents the first closed-form solution to the air-light integral in isotropic media and extends previous numerical approaches [S1]. The technique relies on the exponential integral function $Ei$ [S1].

## Sources
[S1] An Analytical Solution to Single Scattering in Homogeneous Media, https://www.sci.utah.edu/~vpegorar/research/2009_EG.pdf, fetched 2026-11-02
