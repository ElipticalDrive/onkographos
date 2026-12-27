# Prefiltering
Also called: Adaptive Prefiltering, Anisotropy Prefiltering

## Overview
Prefiltering is a technique used in discrete ordinates rendering to remove singularity-like artifacts and avoid discretization errors, particularly for participating media with insufficient optical thickness to naturally blur sampled illumination [S1]. It differs from naive prefiltering of source illumination by being adaptive, allowing the perception of background illumination features while smoothing out high-frequency noise caused by sparse sampling [S1].

## How it works
**Inputs:**
*   $N$: Total number of ordinates [S1].
*   $w_n$: Importance of ordinate $n$, mapped from the solid angle proportion $\Omega_n$ [S1].
*   $\beta$: Scalar factor defining proportionality, $\beta > 0$ [S1].

**Outputs:**
*   $a_{n,i}$: Initial anisotropy parameter for ordinate $n$ and spatial dimension $i$ [S1].

**Data Structures:**
The method operates on a set of directional ordinates, each with an associated importance weight $w_n \in (0, 1)$ [S1]. The anisotropy is stored per ordinate to influence the shape or spread of the scattering kernel in the directional domain [S1].

**Steps:**
1.  **Calculate Importance:** Determine the importance $w_n$ for each ordinate $n$, which is proportional to the solid angle $\Omega_n$ subtended by the ordinate [S1].
2.  **Map Anisotropy:** Compute the initial anisotropy $a_{n,i}$ for each ordinate $n$ and dimension $i$ using the heuristic formula:
    $$ a_{n,i} = \left(1 - \frac{w_n}{N}\right)^\beta $$
    where $w_n$ is the importance of ordinate $n$, $N$ is the total number of ordinates, and $\beta > 0$ is a scalar factor [S1].
3.  **Interpretation:** Important ordinates (high $w_n$) are denser in the directional domain, have smaller solid angles, and result in higher anisotropy values. Less important ordinates are sparser, have larger solid angles, and yield lower anisotropy [S1].
4.  **Clamping:** Apply clamping to the resulting anisotropy values to reduce any remaining singularities [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_prefilter_anisotropy(ordinates, beta):
    """
    Computes initial anisotropy for prefiltering.
    
    Args:
        ordinates: List of importance weights w_n for each ordinate.
        beta: Scalar factor beta > 0.
        
    Returns:
        List of anisotropy values a_n for each ordinate.
    """
    N = len(ordinates)
    anisotropies = []
    
    for w_n in ordinates:
        # Formula: a_n,i = (1 - w_n / N)^beta
        a_n = (1.0 - w_n / N) ** beta
        
        # Clamp to [0, 1] to reduce remaining singularities [G]
        a_n = max(0.0, min(1.0, a_n))
        
        anisotropies.append(a_n)
        
    return anisotropies
```

**Parameters:**
*   $\beta$: Scalar factor defining the proportionality. Value: Tuned empirically once for each environment map [S1].

**Edge Cases and Pitfalls:**
*   **Singularity Artifacts:** Without prefiltering, singularity-like artifacts appear in thin, strongly-scattering media with high anisotropy and low ordinate counts [S1].
*   **Naive Prefiltering:** Naive prefiltering of source illumination removes artifacts but also removes background illumination features, whereas adaptive prefiltering preserves them [S1].
*   **Clamping:** Clamping is necessary to handle remaining singularities after the anisotropy mapping [S1].

## Subtopics

### Quasi-Interpolation Prefilter
A prefilter applied to reduce aliasing artifacts, specifically preventing 'valleys' of rims from becoming shallower due to oversmoothing [S2].

## Operating characteristics
*   **Time Complexity:** The anisotropy calculation and clamping step are $O(N)$, where $N$ is the number of ordinates [G]. The method is described as "simple and quick" to tune and implement [S1].
*   **Memory Complexity:** Requires storage for $N$ anisotropy values, one per ordinate [G].
*   **Performance:** In the Principal-Ordinates Propagation pipeline, related steps run in milliseconds (e.g., 2 ms for residuum propagation, 4 ms for grid merging and upsampling, 5 ms for ray-marching) on a PC with a 3.7 GHz CPU [S1].
*   **Strengths:** Removes singularity-like artifacts in thin media; adaptive to preserve background illumination features; handles high anisotropy scattering [S1].
*   **Limitations:** Requires empirical tuning of $\beta$ for each environment map [S1].

## Background
Prefiltering in the context of discrete ordinates rendering was proposed by Elek et al. in 2014/2015 as part of the Principal-Ordinates Propagation (POP) method [S1]. The method was motivated by the shortcomings of current methods in handling highly anisotropic scattering, which is common in natural and artificial media [S1]. The technique is used to compute direct illumination and low-order scattering effects (light shafts) as well as arbitrary multiple scattering from directional, local, and environment illumination [S1].

## Sources
[S1] Principal-Ordinates Propagation for Real-Time Rendering ..., https://cg.ivd.kit.edu/publications/2015/principal-ordinates/ElekCAG2014.pdf, fetched 2026-10-29
[S2] PDF GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
