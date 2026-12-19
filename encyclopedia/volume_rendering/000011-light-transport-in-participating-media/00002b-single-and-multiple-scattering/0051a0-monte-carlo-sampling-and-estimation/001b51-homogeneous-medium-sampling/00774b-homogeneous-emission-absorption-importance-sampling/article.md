# Homogeneous Emission + Absorption (Importance Sampling)
Also called: Homogeneous Medium Sampling with Emission, Infinite/Finite Homogeneous Medium Estimator

## Overview
Estimates the radiance contribution from a participating medium that emits light and absorbs it, but does not scatter ($\sigma_s = 0$) [S1, unofficial]. It solves the line integral of the emission coefficient weighted by transmittance [S1, unofficial]. It sets itself apart from [Free-path sampling](1844-free-path-sampling.md) by assuming no scattering events (single interaction only) and from [Constant Distance Sampling](12250-constant-distance-sampling.md) by using importance sampling with respect to the transmittance function to reduce variance in dense media [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{x}$ and direction $\omega$ [S1, unofficial].
- Total extinction coefficient $\sigma_t$ (here $\sigma_t = \sigma_a$ since $\sigma_s=0$) [S1, unofficial].
- Emission coefficient function $\varepsilon(\mathbf{x}', \omega)$ [S1, unofficial].
- For finite media: maximum distance $s_{\max}$ and background radiance $L_0$ (radiance from behind the medium) [S1, unofficial].

**Outputs:**
- Estimated radiance $L$ [S1, unofficial].

**Data Structures:**
- No complex structures required. A single scalar random number $\xi \in [0, 1]$ [S1, unofficial].

**Steps:**
1. Generate a uniform random number $\xi \in [0, 1]$ [S1, unofficial].
2. Sample the distance $s$ along the ray using the inverse cumulative distribution function (CDF) of the transmittance [S1, unofficial]. The probability density function (PDF) is chosen to match the transmittance decay:
   $$ p(s) = \sigma_t e^{-\sigma_t s} $$
   The inverse transform yields:
   $$ s = -\frac{\ln \xi}{\sigma_t} $$
   Note: Since $1-\xi$ has the same distribution as $\xi$, $s = -\ln(1-\xi)/\sigma_t$ is equivalent [S1, unofficial].
3. Calculate the sample position $\mathbf{x}' = \mathbf{x} - s\omega$ (following the source convention where $\omega$ points from the sample toward the ray origin) [S1, unofficial].
4. Evaluate the estimator. The integrand is $f(\mathbf{x}') = \tau(\mathbf{x}, \mathbf{x}') \varepsilon(\mathbf{x}')$ [S1, unofficial]. The estimator is $g(\mathbf{x}') = f(\mathbf{x}') / p(\mathbf{x}')$ [S1, unofficial]. This simplifies to:
   $$ g(\mathbf{x}') = \frac{e^{-\sigma_t s} \varepsilon(\mathbf{x}')}{\sigma_t e^{-\sigma_t s}} = \frac{\varepsilon(\mathbf{x}')}{\sigma_t} $$
   [S1, unofficial].
5. Handle boundaries:
   - If the medium is infinite, return $g(\mathbf{x}')$ [S1, unofficial].
   - If the medium is finite with boundary $s_{\max}$:
     - If $s < s_{\max}$, return $g(\mathbf{x}')$ [S1, unofficial].
     - If $s \ge s_{\max}$, return $L_0$ [S1, unofficial]. The probability of this event is $\exp(-\sigma_t s_{\max})$, which correctly weights the background radiance contribution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def homogeneous_emission_absorption_estimator(x, omega, sigma_t, epsilon_func, s_max=None, L_0=0.0):
    # 1. Generate random number
    xi = random.random()
    
    # 2. Sample distance using inverse CDF of transmittance
    # s = -ln(xi) / sigma_t
    if sigma_t == 0:
        # Sources do not specify handling for sigma_t == 0.
        return epsilon_func(x)
        
    s = -math.log(xi) / sigma_t
    
    # 3. Determine sample position
    # Follows source convention: sample at x - s * omega
    x_prime = x - s * omega
    
    # 4. Evaluate estimator
    epsilon_val = epsilon_func(x_prime)
    estimator_val = epsilon_val / sigma_t
    
    # 5. Handle finite boundary
    if s_max is not None:
        if s < s_max:
            return estimator_val
        else:
            return L_0
            
    return estimator_val
```

**Parameters:**
- $\sigma_t$: Must be $> 0$. If $\sigma_t = 0$, the method is undefined in this form [G].
- $\xi$: Uniform random in $(0, 1]$. If $\xi=0$, $s \to \infty$. In practice, clamp $\xi$ to $[\epsilon, 1]$ [G].

**Edge Cases:**
- **$\sigma_t = 0$**: The PDF is undefined. The integral becomes $\int \varepsilon dx$ [G]. Uniform sampling is required [G].
- **$\xi = 0$**: Results in infinite distance. Clamp $\xi$ to a small positive value like $10^{-7}$ [G].
- **Finite Boundary**: The probability of sampling beyond $s_{\max}$ is $e^{-\sigma_t s_{\max}}$ [S1, unofficial]. Returning $L_0$ in this case is mathematically correct because the expected value of the background contribution is $L_0 \cdot e^{-\sigma_t s_{\max}}$ [S1, unofficial].

## Subtopics

### [Homogeneous Emission Estimator](23698-homogeneous-emission-estimator.md)
Computes radiance for a medium with emission but no absorption or scattering ($\sigma_a = \sigma_s = 0$). It assumes zero optical depth ($\tau=1$), allowing a simplified uniform sampling estimator that achieves zero variance when emission is spatially constant. Choose it when the medium is purely emissive.

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample [G]. One log, one division, one function evaluation [S1, unofficial].
- **Memory Complexity**: $O(1)$ [G].
- **Variance**: Significantly lower than uniform sampling in dense media. Uniform sampling variance grows with optical depth; this estimator's variance depends only on the variance of $\varepsilon(\mathbf{x}')$ [S1, unofficial].
- **Strengths**: Simple implementation, low variance for dense homogeneous media, elegant cancellation of transmittance terms [S1, unofficial].
- **Limitations**: Only applicable to homogeneous media with no scattering. Requires $\sigma_t > 0$ [S1, unofficial].
- **When to use**: When rendering fog, smoke, or clouds that are homogeneous and emit light, where scattering is negligible or handled separately [G].

## Background
Originated in the context of volumetric path tracing and Monte Carlo integration for participating media [S1, unofficial]. The specific importance sampling strategy for emission + absorption is detailed in Cornell CS6630 lecture notes on volumetric path tracing [S1, unofficial]. It is a standard technique in offline renderers for handling emissive volumes [G].

## Sources
[S1] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
