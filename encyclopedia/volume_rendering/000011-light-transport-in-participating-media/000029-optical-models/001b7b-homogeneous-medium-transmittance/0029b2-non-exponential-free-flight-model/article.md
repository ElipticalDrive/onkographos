# Non-Exponential Free Flight Model

Also called: Davis and Xu model, Generalized Boltzmann Equation (GBE) for non-exponential media, Generalized linear transport model for spatially correlated stochastic media

## Overview
The Non-Exponential Free Flight Model simulates light transport in homogeneous, spatially-correlated participating media where scattering particles are positively correlated, resulting in free-path distributions with longer tails than the standard exponential decay of Beer's Law [S2, unofficial]. Unlike [Exponential Fog (Beer-Lambert)](3968-exponential-fog-beer-lambert.md), which assumes uncorrelated particle distributions, this model introduces "memory" into the photon transport process, allowing artists to control the depth of light bleeding into subsurface media [S2, unofficial]. It builds on [Homogeneous Medium Transmittance](1022-homogeneous-medium-transmittance.md) by replacing the exponential transmittance function with a power-law variant derived from the Generalized Boltzmann Equation [S1].

## How it works
The model defines the probability of a photon traveling a distance $s$ without interaction using a specific power-law distribution [S2, unofficial]. It requires the extinction coefficient $\sigma_e$, the scattering coefficient $\sigma_s$, and a shape parameter $a$ (or its inverse, the 'bleed' parameter $b$) [S2, unofficial].

**Inputs:**
*   $\sigma_e$: Extinction coefficient (scalar, $>0$) [S2, unofficial].
*   $\sigma_s$: Scattering coefficient (scalar, $0 \le \sigma_s \le \sigma_e$) [S2, unofficial].
*   $b$: Bleed parameter (scalar, $>0$) [S2, unofficial]. The shape parameter is derived as $a = 1/b$ [S2, unofficial].
*   $\xi$: Uniform random variable in $[0, 1]$ [S2, unofficial].

**Outputs:**
*   $s$: Sampled free-flight distance [S2, unofficial].
*   $T_a(s)$: Transmittance at distance $s$ [S2, unofficial].
*   $S(s)$: Effective scattering probability coefficient at distance $s$ [S2, unofficial].

**Data Structures:**
No complex data structures are required for the core sampling logic [G]. The model assumes a homogeneous medium where coefficients are constant [S1].

**Formulas:**
The transmittance $T_a$ is defined as [S2, unofficial]:
$$ T_a(s) = \frac{1}{(1 + \frac{\sigma_e s}{a})^a} $$

The probability density function (PDF) for sampling the distance $s$ is [S2, unofficial]:
$$ p(s) = \frac{\sigma_e}{(1 + \frac{\sigma_e s}{a})^{a+1}} $$

The cumulative distribution function (CDF) is [S2, unofficial]:
$$ c(s) = \frac{1}{(1 + \frac{\sigma_e s}{a})^a} $$

To sample a distance $s$ from a uniform random variable $\xi$, the inverse CDF is used [S2, unofficial]:
$$ s(\xi) = \frac{a \cdot (\xi^{-1/a} - 1)}{\sigma_e} $$

The scattering coefficient $\sigma_s$ is modified to depend on the distance traveled, effectively reducing the scattering probability as the photon travels further without interaction [S2, unofficial]:
$$ S(s) = \frac{\sigma_s}{1 + \frac{\sigma_e s}{a}} $$

**Parameters:**
*   $a$: Shape parameter. Controls the tail of the distribution [S2, unofficial].
*   $b$: Bleed parameter. User-friendly mapping where $a = 1/b$ [S2, unofficial]. Higher $b$ (lower $a$) results in longer tails and deeper light penetration [S2, unofficial].

**Pseudocode:**
The following Python-like code implements the sampling and transmittance calculation for a single step in a Monte Carlo random walk [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_non_exponential_free_flight(sigma_e, sigma_s, bleed, xi):
    """
    Samples a free-flight distance and computes transmittance/scattering coeff
    for a non-exponential medium.
    
    Args:
        sigma_e (float): Extinction coefficient.
        sigma_s (float): Scattering coefficient.
        bleed (float): User-defined bleed parameter (b).
        xi (float): Uniform random number in [0, 1].
        
    Returns:
        tuple: (distance_s, transmittance, scattering_coefficient_at_s)
    """
    if sigma_e <= 0:
        raise ValueError("Extinction coefficient must be positive.")
    if bleed <= 0:
        raise ValueError("Bleed parameter must be positive.")
    if not (0.0 <= xi <= 1.0):
        raise ValueError("Random variable xi must be in [0, 1].")
        
    a = 1.0 / bleed
    
    if xi == 0.0:
        distance_s = float('inf')
    else:
        exponent = -1.0 / a
        xi_power = math.pow(xi, exponent)
        distance_s = (a * (xi_power - 1.0)) / sigma_e
        
    term = 1.0 + (sigma_e * distance_s) / a
    if term <= 0:
        transmittance = 0.0
    else:
        transmittance = 1.0 / (math.pow(term, a))
        
    if term <= 0:
        scattering_coeff = 0.0
    else:
        scattering_coeff = sigma_s / term
        
    return distance_s, transmittance, scattering_coeff

# Note: The sources do not specify the exact Russian Roulette or scattering 
# decision logic required by the renderer's main loop for this model [G].
```

**Edge Cases and Pitfalls:**
*   **Singularity at $\xi=0$:** The inverse CDF formula yields infinity when $\xi=0$ [G]. In practice, random number generators should be clamped to a small epsilon or handled to return a maximum distance [G].
*   **Parameter Intuition:** The raw shape parameter $a$ has an unintuitive range [S2, unofficial]. The model maps it to 'bleed' $b$ where $a=1/b$ to provide a meaningful unit range for artists [S2, unofficial].
*   **Heterogeneous Media:** While the theory supports heterogeneous media, it does not provide a feasible solution for rendering, nor explain reciprocity and path integral form, so it cannot be applied to general light transport methods beyond homogeneous cases [S1].
*   **Boundary Conditions:** The original Generalized Boltzmann Equation has limitations regarding boundaries [S1]. The computer graphics adaptation eliminates the no-boundary limit to apply to rendering [S1].

## Subtopics

### Fractional Gaussian Field (FGF) Framework
A general, physically-based framework for modeling and rendering spatially-correlated media with non-exponential decay of transmittance, addressing both short-range and long-range correlations [S1]. It describes spatial correlations by introducing the fractional Gaussian field (FGF), a mathematical tool for modeling high-frequency noise-like fluctuations and k-th order fractional Brownian motion (fBm) with stochastic continuity [S1]. This method simulates different extents of randomness, resulting in a smooth transition in appearance from exponential falloff to complete transparency [S1]. It is the first method to address both short-range and long-range correlations using physically-based fluctuation models [S1].

### Averaging Formulae Method
A method that converts non-exponential medium rendering into the average over a series of participating media with different indexes, guaranteeing reciprocity and supporting non-uniform media [S1]. It uses averaging formulae for different participating media to lead to an approximate solution [S1]. It relies on two hypotheses: (1) the phase function of the medium and the scattering albedo do not depend on distance, and (2) the free-flights of photons only depend on the last scattering event [S1].

### Phenomenological free-flight PDF design
A top-down approach where the free-flight PDF is directly prescribed to a non-exponential distribution, allowing artistic control over light transport appearance [S3]. The steps are: 1. Select a statistical distribution defined on the positive real line [S3]. 2. Set the free-flight PDF $f_p(\tau)$ equal to the distribution's PDF $pdf(\tau)$ [S3]. 3. Calculate the transmittance $f_f(\tau) = 1 - cdf(\tau)$ [S3]. 4. Derive other functions ($pf, pp$) using the relationships in Figure 4 (integration, normalization, differentiation) [S3]. Unlike physically based methods, this approach provides high-level artistic controls but may not correspond to any physically realizable distribution of scattering particles [S3]. It is used to approximate multiple scattering by allowing light to penetrate deeper, similar to Wrenninge et al. [2013] using sum of two exponentials for shadow rays [S3].

## Operating characteristics
*   **Time Complexity:** Sampling is $O(1)$ per step, involving basic arithmetic and a power function [G].
*   **Memory Complexity:** $O(1)$, as no spatial data structures are required for the homogeneous model [G].
*   **Strengths:** Provides intuitive artistic control over light bleeding depth via the 'bleed' parameter [S2, unofficial]. Captures the effect of positively correlated particle distributions (structural "holes") which allow photons to travel deeper than Beer's Law predicts [S2, unofficial].
*   **Limitations:** Limited to homogeneous media in its feasible rendering form; heterogeneous support lacks reciprocity and path integral formulation [S1]. The "memory" effect means scattering probability depends on distance traveled, where past non-interactions influence the probability of future interactions [S2, unofficial].
*   **When to use:** When simulating subsurface scattering in materials like skin or wax where light penetration depth needs artistic control beyond what exponential decay allows, and the medium can be approximated as homogeneous [S2, unofficial].
*   **When not to use:** For heterogeneous media requiring rigorous reciprocity, or when physically accurate particle distribution modeling is required over artistic control [S1, S3].

## Background
The model originates from the Generalized Boltzmann Equation (GBE) in neutron transfer, which solves neutron transfer in non-exponential media [S1]. It was adapted for computer graphics by Davis and Xu in 2014, published in 'A generalized linear transport model for spatially correlated stochastic media' in the Journal of Computational and Theoretical Transport [S2, unofficial]. The computer graphics theory [71] eliminates limitations like the no-boundary limit to apply to rendering [S1]. It is used primarily in production path tracing for subsurface scattering to provide controllable light bleeding [S2, unofficial].

## Sources
[S1] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S2] Path Traced Subsurface Scattering Model, https://www.scribd.com/document/965284472/Pixar-Path-Traced-SSS-Paper, fetched 2026-10-29 (unofficial)
[S3] A radiative transfer framework for non-exponential media, https://doi.org/10.1145/3272127.3275103, fetched 2026-11-08
