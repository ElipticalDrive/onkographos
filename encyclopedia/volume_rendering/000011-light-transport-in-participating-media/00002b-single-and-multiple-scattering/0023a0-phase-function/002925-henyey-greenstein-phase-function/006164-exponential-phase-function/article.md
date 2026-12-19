# Exponential Phase Function
Also called: Log-polynomial phase function

## Overview
The Exponential Phase Function is a parametric model for light scattering in participating media that guarantees non-negative values by construction, solving the instability issues of standard polynomial phase functions in inverse rendering [S1, unofficial]. It differs from standard polynomial phase functions by exponentiating a polynomial sum rather than using a linear combination, which avoids negative values and local minima during optimization [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Scattering angle cosine $\mu = \cos \theta$, where $\theta$ is the angle between the incident and scattered direction [S1, unofficial].
*   **Input:** Polynomial coefficients $b_0, b_1, \dots, b_M$ [S1, unofficial].
*   **Input:** Basis functions $Q_i(\mu)$, which are polynomials of degree $i$ in $\mu$ [S1, unofficial].
*   **Output:** Phase function value $p(\mu)$, representing the probability density of scattering into direction $\mu$ [S1, unofficial].

**Data Structures**
The method requires storing $M+1$ coefficients $b_i$ [S1, unofficial]. The coefficient $b_0$ is not a free parameter; it is computed to satisfy the normalization constraint [S1, unofficial]. The remaining $M$ coefficients ($b_1 \dots b_M$) are the free parameters [S1, unofficial].

**Formulas**
The phase function is defined as:
$$
p(\mu) = \exp\left( \sum_{i=0}^{M} b_i Q_i(\mu) \right)
$$
[S1, unofficial]

**Normalization Constraint**
The phase function must integrate to $2\pi$ over the domain:
$$
\int_{-1}^{1} p(\mu) d\mu = 2\pi
$$
[S1, unofficial]
The coefficient $b_0$ is fixed by this constraint to ensure the total probability density is 1:
$$
b_0 = \ln\left( \frac{2\pi}{\int_{-1}^{1} \exp\left( \sum_{i=1}^{M} b_i Q_i(\mu) \right) d\mu} \right)
$$
[S1, unofficial]
Thus, $b_0$ is computed after $b_1 \dots b_M$ are chosen [S1, unofficial].

**Special Cases**
1.  **Zero-degree ($M=0$):** Set $b_i = 0$ for $i > 0$ [S1, unofficial]. The phase function becomes constant, representing an isotropic phase function [S1, unofficial].
2.  **One-degree ($M=1$):** Set $b_i = 0$ for $i > 1$ and $b_1 \neq 0$ [S1, unofficial]. The phase function corresponds to the von Mises-Fisher (vMF) distribution:
    $$
    p_{vMF}(\mu) = \frac{\kappa \exp(\kappa \mu)}{2\pi \sinh(\kappa)}
    $$
    where $\kappa$ is the shape parameter [S1, unofficial]. This can be reformulated to match the exponential form as $p_{vMF} = \exp(\alpha + \kappa \mu)$, where $\alpha$ is set so that $\exp(\alpha) = \frac{\kappa}{2\pi \sinh(\kappa)}$ [S1, unofficial].
3.  **Two-degree ($M=2$):** Set $b_i = 0$ for $i > 2$, with $b_1 \neq 0$ and $b_2 \neq 0$ [S1, unofficial]. The phase function resembles the Fisher-Bingham distribution [S1, unofficial]. A two-degree exponential phase function fits the Rayleigh phase function with parameters $(b_1, b_2) = (0, 0.68)$, where $b_0$ is fixed by the normalization constraint [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def exponential_phase_function(mu, b, Q_func):
    """
    Computes the Exponential Phase Function value.
    
    Args:
        mu (float): Cosine of the scattering angle, in [-1, 1].
        b (list of float): Coefficients [b_0, b_1, ..., b_M].
        Q_func (callable): Function Q(i, mu) returning the i-th basis polynomial value.
        
    Returns:
        float: The phase function value p(mu).
    """
    exponent = 0.0
    for i in range(len(b)):
        exponent += b[i] * Q_func(i, mu)
    return math.exp(exponent)

def compute_b0(b_free, Q_func, num_integration_steps=1000):
    """
    Computes b_0 to satisfy the normalization constraint:
    integral_{-1}^{1} p(mu) dmu = 2*pi
    
    Args:
        b_free (list of float): Coefficients [b_1, ..., b_M].
        Q_func (callable): Basis function.
        num_integration_steps (int): Number of steps for numerical integration.
        
    Returns:
        float: The computed b_0.
    """
    integral = 0.0
    mu_min = -1.0
    mu_max = 1.0
    step = (mu_max - mu_min) / num_integration_steps
    
    for k in range(num_integration_steps):
        mu = mu_min + k * step
        exponent = 0.0
        for i in range(1, len(b_free) + 1):
            exponent += b_free[i-1] * Q_func(i, mu)
        integral += math.exp(exponent) * step
        
    if integral <= 0:
        raise ValueError("Integral must be positive for normalization.")
        
    b0 = math.log(2 * math.pi) - math.log(integral)
    return b0
```

**Parameters**
*   $M$: Degree of the polynomial. The number of free parameters is $M$ [S1, unofficial].
*   $b_1 \dots b_M$: Free coefficients determining the shape [S1, unofficial].
*   Typical values: For fitting Rayleigh scattering, $(b_1, b_2) = (0, 0.68)$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Negative Values:** Standard polynomial phase functions can exhibit negative values, which is physically invalid for a phase function [S1, unofficial]. The exponential form avoids this by construction [S1, unofficial].
*   **Optimization:** Enforcing non-negativity constraints on standard polynomial coefficients is computationally expensive and limits representation capability, introducing local minima in optimization [S1, unofficial].
*   **Normalization:** $b_0$ must be recomputed whenever other coefficients change to maintain the integral constraint [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Guaranteed non-negativity; flexible representation of various phase functions (isotropic, vMF, Rayleigh-like); suitable for inverse rendering optimization due to a smooth, unconstrained parameter space for $b_1 \dots b_M$ [S1, unofficial].
*   **Limitations:** Requires numerical integration for normalization unless analytical solutions exist for specific bases [S1, unofficial].
*   **When to use:** When accurate fitting of measured or theoretical phase functions (like Mie or Rayleigh) is required, or when using inverse rendering techniques where polynomial positivity constraints are problematic [S1, unofficial].
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
The Exponential Phase Function was introduced by Thanh-Trung Ngo and Hajime Nagahara in "A General Scattering Phase Function for Inverse Rendering" (2022) [S1, unofficial]. It addresses the limitations of polynomial phase functions in inverse rendering, where enforcing positivity constraints is difficult [S1, unofficial]. The one-degree case relates to the von Mises-Fisher distribution used by Gkioulekas et al. [13], and the two-degree case relates to the Fisher-Bingham distribution [24] [S1, unofficial]. The method was evaluated against Mie scattering theory datasets [S1, unofficial].

## Sources
[S1] A General Scattering Phase Function for Inverse Rendering, https://doi.org/10.48550/arxiv.2209.13875, fetched 2026-10-26 (unofficial)
