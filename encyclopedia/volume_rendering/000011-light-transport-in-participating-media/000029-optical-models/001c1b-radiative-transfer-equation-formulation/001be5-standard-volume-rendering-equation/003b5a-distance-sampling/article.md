# Distance Sampling
Also called: Distance Sampling for Free Paths, Inverse CDF sampling for transmittance, Monte Carlo with Distance Sampling (MCDS)

## Overview
Distance sampling is a Monte Carlo technique used to estimate the Volume Rendering Equation (VRE) by importance sampling the non-recursive terms, specifically the medium extinction transmittance, to determine the free flight distance (distance to the next collision) [S2, unofficial]. It distributes samples according to the transmittance along the current path segment, ignoring the overall shape of the medium [S1]. Unlike [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md), which accounts for global geometry, distance sampling relies on simple local geometry assumptions [S1].

## How it works
**Inputs:**
*   Homogeneous medium extinction coefficient $\mu_t$ (constant throughout the volume) [S2, unofficial].
*   A uniform random number $\xi$ drawn from $[0, 1)$ [S2, unofficial].

**Outputs:**
*   The sampled free path distance $t$ [S2, unofficial].

**Data Structures:**
*   Not specified in the sources. The method operates on scalar values [G].

**Steps:**
1.  Generate a uniform random number $\xi \in [0, 1)$ [S2, unofficial].
2.  Define the probability density function (PDF) for the free path distance $t$ by normalizing the transmittance function $T(t)$ [S2, unofficial]:
    $$ p(t) = \mu_t e^{-\mu_t t} = \mu_t T(t) $$
    where $T(t) = e^{-\mu_t t}$ is the transmittance for a homogeneous medium [S2, unofficial].
3.  Compute the Cumulative Distribution Function (CDF) $F(t)$ by integrating the PDF from $0$ to $t$:
    $$ F(t) = \int_0^t p(t') dt' = 1 - e^{-\mu_t t} $$
4.  Set the CDF equal to the random number $\xi$ and solve for $t$:
    $$ \xi = 1 - e^{-\mu_t t} $$
5.  Invert the equation to find the sampled distance $t$:
    $$ t = \frac{-\ln(1 - \xi)}{\mu_t} $$
    [S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_distance_sampling(mu_t: float, xi: float) -> float:
    """
    Samples the free path distance t for a homogeneous medium using distance sampling.
    
    Args:
        mu_t: Homogeneous medium extinction coefficient (constant).
        xi: Uniform random number in [0, 1).
        
    Returns:
        The sampled distance t to the next collision.
    """
    # Guard against xi == 1.0 to avoid math domain error [G]
    if xi >= 1.0:
        xi = 1.0 - 1e-9
        
    t = -math.log(1.0 - xi) / mu_t
    return t
```

**Parameters:**
*   $\mu_t$: Homogeneous medium extinction coefficient. It is constant throughout the volume [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Heterogeneous Media:** This method assumes $\mu_t$ is constant [S2, unofficial]. For heterogeneous media where $\mu_t$ varies with position, the transmittance is not invertible in closed form, and this specific technique does not work directly [S2, unofficial]. Other strategies are required for heterogeneous media [S2, unofficial].
*   **Random Number Boundary:** If $\xi = 1$, $\ln(1-\xi)$ is undefined [G]. Implementation must handle $\xi \in [0, 1)$ or clamp $\xi$ [G].

## Subtopics

### [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md)
Importance samples the integration domain according to the geometry-dependent transmittance of the entire participating medium rather than limiting sampling to a single ray. Sets apart by accounting for global geometry instead of local transmittance. Choose when global occlusion dominates variance and whole-volume integration is feasible.

### [Closed-form Tracking](9223-closed-form-tracking.md)
Samples free paths in simple volumes (constant, polynomial, or exponentially varying extinction) via inverse transform sampling. Sets apart by providing an analytical or semi-analytical solution for the distance to the next collision. Choose when the extinction profile allows closed-form CDF inversion.

### [Rejection Sampling for Arbitrary Media](9576-rejection-sampling-for-arbitrary-media.md)
An unbiased Monte Carlo technique to sample the distance to the next interaction point in heterogeneous participating media, avoiding the bias of classic ray marching. Sets apart by using a constant upper bound for rejection steps to handle heterogeneity without relying on parametric approximations. Choose when media lacks closed-form inversion but has a known extinction upper bound.

### [Parametric Transmittance Sampling](14526-parametric-transmittance-sampling.md)
Uses parametric approximations for transmittance sampling. Sets apart by relying on statistical distribution fitting rather than direct inversion or rejection bounds. Choose when media properties align well with parametric distributions.

### [Free-path Sampling Methods](20177-free-path-sampling-methods.md)
A family of Monte Carlo techniques determining the distance to the next interaction along a ray in participating media. Sets apart by focusing specifically on heterogeneous media where extinction lacks closed-form CDFs. Choose when the specific inversion or bounding strategy of a sibling method best matches the medium's spatial variation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1][S2, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1][S2, unofficial]
*   **Performance:** Distance sampling performs well at very low sample counts [S1]. However, it has a lower convergence rate at higher sample counts compared to methods like MCWVDS because it relies on simple geometry assumptions and does not perfectly match the transmittance integrand in complex scenes [S1].
*   **Strengths:** Simple to implement for homogeneous media; provides an unbiased estimator for the free path distance [S2, unofficial].
*   **Limitations:** Applicable only to homogeneous media where $\mu_t$ is constant [S2, unofficial]. Higher variance in complex, occluded scenes compared to whole-volume techniques [S1].
*   **When to use:** When rendering homogeneous participating media and computational simplicity is prioritized over variance reduction in complex geometries [S2, unofficial].
*   **When not to use:** For heterogeneous media where $\mu_t$ varies spatially, or when high sample counts are needed in complex, occluded scenes [S1][S2, unofficial].

## Background
Distance sampling is a fundamental technique in Monte Carlo volume rendering, derived from the statistical description of light transport in participating media [S2, unofficial]. It is based on the principle that the probability of a photon traveling a distance $t$ without collision is governed by the extinction coefficient $\mu_t$ [S2, unofficial]. The method is often referred to as "closed form tracking" when applied to homogeneous media because it allows for the direct inversion of the transmittance CDF [S2, unofficial].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S2] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
