# Distance Sampling

Also called: Distance Sampling for Free Paths, Inverse CDF sampling for transmittance, Monte Carlo with Distance Sampling (MCDS)

## Overview
Distance sampling is a Monte Carlo technique used to estimate the Volume Rendering Equation (VRE) by importance sampling the medium extinction transmittance to determine the free flight distance (distance to the next collision) [S2, unofficial]. It distributes samples along the current path segment according to the local transmittance, ignoring the overall shape of the medium [S1]. It is primarily applied to homogeneous media where the extinction coefficient is constant [S2, unofficial]. Compared to [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md), which accounts for global geometry, distance sampling relies on simple local assumptions, leading to higher variance in complex occluded scenes but good performance at very low sample counts [S1].

## How it works
**Inputs:**
- Homogeneous medium extinction coefficient $\mu_t$ (constant throughout the volume) [S2, unofficial].
- A uniform random number $\xi \in [0, 1]$ [S2, unofficial].

**Outputs:**
- Sampled free path distance $t$ [S2, unofficial].

**Data Structures:**
- No complex data structures are required for the basic homogeneous case. The method relies on scalar arithmetic [G].

**Steps:**
1. Generate a uniform random number $\xi$ in the interval $[0, 1]$ [S2, unofficial].
2. Define the probability density function (PDF) for the free path distance $t$ by normalizing the transmittance function $T(t)$ [S2, unofficial]:
   $$ p(t) = \mu_t e^{-\mu_t t} = \mu_t T(t) $$
   where $T(t) = e^{-\mu_t t}$ is the transmittance over distance $t$ [S2, unofficial].
3. Compute the Cumulative Distribution Function (CDF) $F(t)$ by integrating the PDF from $0$ to $t$:
   $$ F(t) = \int_0^t p(t') dt' = \int_0^t \mu_t e^{-\mu_t t'} dt' = 1 - e^{-\mu_t t} $$
4. Invert the CDF to solve for $t$ given $\xi = F(t)$:
   $$ \xi = 1 - e^{-\mu_t t} $$
   $$ e^{-\mu_t t} = 1 - \xi $$
   $$ -\mu_t t = \ln(1 - \xi) $$
   $$ t = \frac{-\ln(1 - \xi)}{\mu_t} $$
5. Return $t$ as the sampled distance to the next collision [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_distance_homogeneous(mu_t: float, xi: float) -> float:
    """
    Sample the free path distance in a homogeneous medium.
    
    Args:
        mu_t: Homogeneous medium extinction coefficient (constant).
        xi: Uniform random number in [0, 1].
        
    Returns:
        Sampled distance t to the next collision.
    """
    # Guard against log(0) if xi is exactly 1.0 [G].
    if xi >= 1.0:
        xi = 0.9999999999
        
    # Formula: t = -ln(1 - xi) / mu_t
    # Note: Since xi is uniform in [0,1), 1-xi is also uniform in (0,1].
    # Some implementations use -ln(xi)/mu_t directly for efficiency,
    # as the distribution of xi and 1-xi is identical [G].
    t = -math.log(1.0 - xi) / mu_t
    return t
```

**Parameters:**
- $\mu_t$: Homogeneous medium extinction coefficient. Typical values depend on the specific medium and are not given in the sources [G].

**Edge Cases and Pitfalls:**
- **Heterogeneous Media:** This method assumes $\mu_t$ is constant [S2, unofficial]. For heterogeneous media, $\mu_t$ varies with position, making the transmittance non-invertible in closed form [S2, unofficial]. This method is not applicable without modification.
- **Precision:** If $\xi$ is exactly 1.0, $\ln(0)$ is undefined. Implementation should clamp $\xi$ or use $-\ln(\xi)/\mu_t$ which is statistically equivalent for uniform distributions [G].
- **Variance in Occlusion:** Distance sampling ignores the overall shape of the medium and global geometry [S1]. In scenes with complex occluders, it distributes samples proportional to the distance to the observer rather than the true transmittance integrand, leading to higher variance compared to methods like [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md) [S1].

## Subtopics

### [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md)
Importance samples the integration domain according to the geometry-dependent transmittance of the entire participating medium. Choose when global geometry significantly affects transmittance and variance reduction in occluded areas is critical.

### [Closed-form Tracking](9223-closed-form-tracking.md)
Uses inverse transform sampling for simple volumes (constant, polynomial, or exponential extinction). Choose when the extinction profile allows analytical inversion of the CDF.

### [Rejection Sampling for Arbitrary Media](9576-rejection-sampling-for-arbitrary-media.md)
Unbiased Monte Carlo technique using a constant upper bound for rejection steps. Choose for heterogeneous media where arbitrary non-exponential extinction distributions exist and closed-form inversion is impossible.

### [Parametric Transmittance Sampling](14526-parametric-transmittance-sampling.md)
Models extinction transmittance with statistical distributions. Choose for non-exponential media where local parametric families are suitable approximations.

### [Free-path Sampling Methods](20177-free-path-sampling-methods.md)
General family of Monte Carlo techniques for determining the distance to the next interaction. Choose when dealing with heterogeneous media lacking closed-form CDFs, requiring specific algorithms to invert the transmittance integral [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, involving a logarithm and division [S2, unofficial].
- **Memory Complexity:** $O(1)$, requiring only scalar storage for $\mu_t$ and $\xi$ [G].
- **Measured Performance:** In benchmarks on an RTX 8000 GPU, distance sampling (MCDS) performed worse than [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md) (MCWVDS) in terms of convergence rate [S1]. It performs well at very low sample counts but exhibits lower convergence at higher sample counts due to simple geometry assumptions [S1].
- **Strengths:** Simple to implement and efficient for homogeneous media [S2, unofficial]; low variance at very low sample counts [S1].
- **Limitations:** High variance in complex occluded scenes; not applicable to heterogeneous media without modification; ignores global geometry [S1][S2, unofficial].
- **When to use:** Homogeneous media with simple geometry or when computational cost per sample is a primary constraint and low sample counts are acceptable [S1][S2, unofficial].
- **When not to use:** Heterogeneous media; scenes with complex occluders where variance reduction is critical [S1][S2, unofficial].

## Background
Distance sampling is a foundational technique in Monte Carlo volume rendering, derived from the statistical description of light transport in participating media [S2, unofficial]. It is based on the principle that the probability of a photon traveling a distance $t$ without collision is governed by the exponential decay of transmittance $T(t) = e^{-\mu_t t}$ in homogeneous media [S2, unofficial]. The method was discussed in the context of comparing various integrators, including ray marching and whole volume distance sampling, in studies of collimated whole volume light scattering [S1]. It is often referred to as "closed form tracking" when applied to homogeneous media due to the analytical invertibility of the transmittance CDF [S2, unofficial].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S2] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
