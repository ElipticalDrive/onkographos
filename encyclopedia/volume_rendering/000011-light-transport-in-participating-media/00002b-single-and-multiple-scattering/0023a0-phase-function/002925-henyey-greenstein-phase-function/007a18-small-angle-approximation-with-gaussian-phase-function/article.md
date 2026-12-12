# Small Angle Approximation with Gaussian Phase Function

Also called: Gaussian Phase Function Approximation, Small Parameter Perturbation for Gaussian Phase Function

## Overview
This method approximates light transport in participating media where the phase function is sharply peaked in the forward scattering direction [S1, unofficial]. It models the phase function transform as a Gaussian and uses perturbation theory with a small parameter $\mu$ to simplify the path integral, allowing for efficient evaluation of multiple scattering contributions [S1, unofficial]. It sets itself apart from the parent [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md) by providing an analytical approximation for the path integral rather than just a sampling distribution, and differs from [Schlick Approximation](1442-schlick-approximation.md) by focusing on the small-angle limit rather than a general algebraic fit [S1, unofficial].

## How it works
**Inputs:**
- Optical depth $\ell$ along the path [S1, unofficial].
- Phase function angular width parameter $\mu$ [S1, unofficial].
- Path direction history $\hat{\beta}(\ell')$ for $\ell' \in [0, \ell]$ [S1, unofficial].
- Incident radiance $L_0$ (potentially blurred) [S1, unofficial].

**Outputs:**
- Approximated multiple scattering contribution $L_{2+}$ [S1, unofficial].

**Data Structures:**
- Path history: A sequence of direction vectors $\hat{\beta}(\ell')$ sampled along the ray [S1, unofficial].
- Blurred radiance field: A 3D mip-map structure storing $L_{blur}$ at various spatial scales [S1, unofficial].

**Parameters:**
- $\mu$: The square of the angular width of the phase function. Typical value: $\mu \approx 0.01$ for deep ocean optics situations [S1, unofficial].
- $\mu_\ell$: A path-dependent scaling factor defined as $\mu_\ell = \mu \frac{\ell}{(1 - e^{-\ell})}$ [S1, unofficial].

**Steps:**

1.  **Gaussian Phase Function Transform:**
    Define the phase function transform $\tilde{Z}$ as a Gaussian function of the direction deviation $\mathbf{p}$:
    $$ \tilde{Z}(\mathbf{p}) = \exp \left\{ -\frac{\mu}{2} p^2 \right\} $$
    where $p = |\mathbf{p}|$ [S1, unofficial].

2.  **Perturbation Expansion:**
    Approximate the term $\exp \left\{ \int_0^\ell d\ell' \tilde{Z}(\mathbf{p}(\ell')) \right\} - 1$ by expanding for small $\mu$:
    $$ \rightarrow (e^\ell - 1) \exp \left\{ -\frac{\mu}{2(1 - e^{-\ell})} \int_0^\ell d\ell' p^2(\ell') \right\} $$
    This approximation relies on $\mu$ being small, justifying the truncation of higher-order terms [S1, unofficial].

3.  **Path Integral Evaluation:**
    Substitute the Gaussian form into the path integral. The integral evaluates to:
    $$ (e^\ell - 1) \exp \left\{ -\frac{\ell}{2\mu_\ell} \int_0^\ell d\ell' \left| \frac{d\hat{\beta}(\ell')}{d\ell'} \right|^2 \right\} $$
    where $\mu_\ell = \mu \frac{\ell}{(1 - e^{-\ell})}$ [S1, unofficial].

4.  **Primary Path Mip Mapping Approximation:**
    Decouple the incident radiance $L_0$ from the fluctuating path integral by replacing $L_0$ with a spatially blurred version $L_{blur}$ evaluated along the primary path $\hat{\beta}_0$:
    $$ L_0 \left( \mathbf{x} - \int_0^s ds' \hat{\beta}(s'), \hat{\mathbf{n}}' \right) \rightarrow L_{blur} \left( s, \mathbf{x} - \int_0^s ds' \hat{\beta}_0(s'), \hat{\mathbf{n}}' \right) $$
    The blur scale $s$ should smooth out all structure smaller than $s\sqrt{24\mu_\ell}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def small_angle_approximation_gaussian(mu, path_derivatives, optical_depth, step_size):
    """
    Computes the small angle approximation for a given path.
    
    Args:
        mu (float): Square of the angular width of the phase function.
        path_derivatives (list of vec3): Derivatives d(beta)/d(l') along the path.
        optical_depth (float): Total optical depth l.
        step_size (float): Sampling interval d(l') for the Riemann sum.
        
    Returns:
        float: The approximated scattering term.
    """
    import math
    
    # Calculate mu_l
    if optical_depth < 1e-6:
        mu_l = mu
    else:
        mu_l = mu * optical_depth / (1.0 - math.exp(-optical_depth))
        
    # Calculate the integral of squared curvature along the path
    # Discretization of the integral is not given in the sources; using a Riemann sum here.
    curvature_integral = 0.0
    for d_beta in path_derivatives:
        curvature_integral += (d_beta.x**2 + d_beta.y**2 + d_beta.z**2) * step_size
        
    # Compute the exponential term: exp( - (l / (2 * mu_l)) * integral(|d_beta|^2) )
    exponent = -(optical_depth / (2.0 * mu_l)) * curvature_integral
    
    # Compute the pre-factor: (e^l - 1)
    pre_factor = math.exp(optical_depth) - 1.0
    
    return pre_factor * math.exp(exponent)
```

**Edge Cases and Pitfalls:**
- **Small Optical Depth:** When $\ell \to 0$, the term $\frac{\ell}{1 - e^{-\ell}}$ approaches 1 [S1, unofficial].
- **Large $\mu$:** The approximation assumes $\mu$ is small, justifying the truncation of higher-order terms [S1, unofficial].

## Subtopics

### Primary Path Mip Mapping Approximation
An approximation that decouples the incident radiance $L_0$ from the fluctuating path integral by replacing $L_0$ with a spatially blurred version $L_{blur}$ evaluated along the primary path [S1, unofficial]. It is chosen when efficient evaluation of the incident radiance is required for many fluctuating paths [S1, unofficial]. Implementation involves precomputing blurred data at various blur levels using 3D mip mapping and interpolating during ray marching [S1, unofficial]. The blur scale $s$ must smooth out structure smaller than $s\sqrt{24\mu_\ell}$ [S1, unofficial].

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths and limitations: Valid only for small $\mu$ and forward-peaked scattering [S1, unofficial]. Accuracy degrades for large scattering angles [S1, unofficial].
- When to use: Deep ocean optics and similar media with strong forward scattering [S1, unofficial].
- When not to use: Not given in the sources.

## Background
The method originates from the work of Justin Tessen on volume rendering concepts, specifically in the context of simplifying the path integral for participating media with forward-peaked phase functions [S1, unofficial]. It is detailed in "Concepts for Volume Rendering" [S1, unofficial]. The approach leverages perturbation theory to handle the complexity of multiple scattering in the small-angle limit [S1, unofficial].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
