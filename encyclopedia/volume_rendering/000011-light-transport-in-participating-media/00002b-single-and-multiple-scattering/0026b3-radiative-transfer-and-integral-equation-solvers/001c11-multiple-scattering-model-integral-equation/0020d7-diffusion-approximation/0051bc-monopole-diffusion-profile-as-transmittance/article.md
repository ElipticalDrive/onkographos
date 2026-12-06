# Monopole Diffusion Profile as Transmittance

Also called: Approximate multiple scattering, Erlang-2 transmittance

## Overview
This method approximates multiple-scattered light transport by interpreting a classical monopole diffusion profile as a free-flight transmittance distribution for single-scattering simulations [S1]. It sets itself apart from standard single-scattering methods by allowing light to penetrate deeper into the medium per bounce, thereby reducing the number of explicitly simulated bounces required to approximate the all-bounce monopole diffusion result [S1].

## How it works
**Inputs:**
- Albedo $\alpha$ (scalar, $0 \le \alpha \le 1$) [S1].
- Average cosine of the phase function $\bar{g}$ (scalar, typically $-1 < \bar{g} < 1$) [S1].
- Distance $r$ along the ray [G].

**Outputs:**
- Transmittance $T(r)$ along the ray, used to weight scattering contributions [S1].

**Data Structures:**
- No complex data structures required; the method relies on closed-form scalar calculations per ray segment [G].

**Steps:**
1. **Calculate the rate parameter $\lambda$:** Compute the rate parameter for the Erlang-2 distribution using the medium's albedo and average cosine:
   $$
   \lambda = \sqrt{3(1 - \alpha)(1 - \bar{g}\alpha)}
   $$
   Here, $\alpha$ is the single-scattering albedo, and $\bar{g}$ is the mean cosine of the scattering phase function [S1].
2. **Define the Transmittance Profile:** The transmittance $T(r)$ as a function of distance $r$ along the ray is derived from the Erlang-2 probability density function (PDF) [G]. The radial falloff of the classical monopole is proportional to this distribution [S1]. The transmittance is given by:
   $$
   T(r) = (1 + \lambda r) e^{-\lambda r}
   $$
   This formula represents the survival function of the Erlang-2 distribution, modeling the cumulative effect of multiple scattering events [G]. Standard Beer-Lambert transmittance $e^{-\sigma_t r}$ is replaced or modulated by this profile to account for the diffusion approximation's prediction of light spread [G].
3. **Simulate Single Scattering with Modified Transmittance:** When integrating scattering contributions along a ray, use $T(r)$ instead of the standard exponential transmittance [G]. This allows the simulation to approximate the all-bounce monopole diffusion result using fewer explicit bounces [S1].

**Parameters:**
- $\alpha$: Single-scattering albedo. Not given in the sources.
- $\bar{g}$: Average cosine. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Albedo $\alpha = 1$:** If $\alpha = 1$, then $\lambda = 0$ [G]. The transmittance becomes $T(r) = 1$, implying no attenuation, which is physically unrealistic for finite media but consistent with the diffusion limit of infinite scattering [G].
- **$\bar{g} = 1$:** If $\bar{g} = 1$ and $\alpha < 1$, $\lambda = \sqrt{3(1-\alpha)(1-\alpha)}$ [G]. This represents highly forward-scattering media [G].
- **Precision:** Ensure $\lambda$ is computed with sufficient precision when $\alpha$ is close to 1, as the term $(1-\alpha)$ becomes small [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def monopole_diffusion_transmittance(r, alpha, g_bar):
    """
    Calculate transmittance using the Monopole Diffusion Profile as Transmittance.
    
    Args:
        r (float): Distance along the ray.
        alpha (float): Single-scattering albedo.
        g_bar (float): Average cosine of the phase function.
        
    Returns:
        float: Transmittance value.
    """
    # Calculate rate parameter lambda
    term1 = 1.0 - alpha
    term2 = 1.0 - g_bar * alpha
    
    # Guard against negative values due to floating point errors
    if term1 < 0: term1 = 0.0
    if term2 < 0: term2 = 0.0
    
    lambda_val = math.sqrt(3.0 * term1 * term2)
    
    # Transmittance T(r) = (1 + lambda * r) * exp(-lambda * r)
    if lambda_val == 0:
        return 1.0
    
    return (1.0 + lambda_val * r) * math.exp(-lambda_val * r)
```

## Subtopics

### [Anisotropic Monopole Solution](24178-anisotropic-monopole-solution.md)
The Anisotropic Monopole Solution provides an analytical solution to the anisotropic diffusion equation for a point source in an infinite homogeneous medium. It solves the problem of computing light transport in anisotropic participating media by transforming the spatial coordinates to a skewed system where the diffusion matrix becomes the identity matrix, thereby reducing the anisotropic problem to the known isotropic monopole solution. It sets itself apart from direct numerical solvers by providing a closed-form analytical pathway that leverages isotropic solutions for anisotropic media, provided the medium is homogeneous and the diffusion matrix is constant.

## Operating characteristics
- **Time Complexity:** $O(1)$ per ray segment for transmittance calculation, as it involves only basic arithmetic and exponential functions [G].
- **Memory Complexity:** $O(1)$, no additional data structures required [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Physically motivated profile derived from diffusion theory; simple to implement; improves penetration depth in scattering media [G, S1].
- **Limitations:** Assumes homogeneous medium; approximates multiple scattering rather than solving it exactly; may not capture complex boundary effects or heterogeneous media variations without modification [G].
- **When to use:** When approximating multiple-scattered transport with fewer explicit bounces is preferred over exact diffusion solving [S1].
- **When not to use:** When exact boundary handling or heterogeneous media variations are required [G].

## Background
The method is based on the observation that the radial falloff of a classical monopole diffusion profile is proportional to an Erlang-2 distribution [S1]. Wrenninge et al. [2013] originally used this falloff for shadow rays to allow light to penetrate deeper, approximating multiple scattering [S1]. The current framework incorporates this idea consistently for arbitrary bounces and light transport algorithms, interpreting the monopole profile as a free-flight distribution [S1]. The theoretical foundation draws from earlier work on monopole diffusion profiles by Habel et al. [2013] and Jensen et al. [2001] [S1].

## Sources
[S1] A radiative transfer framework for non-exponential media, https://doi.org/10.1145/3272127.3275103, fetched 2026-11-08
