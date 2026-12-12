# Empirical PSF Factorization

Also called: Amplitude-Angular PSF Factorization, NPSF Factorization

## Overview
Empirical PSF Factorization decomposes the Airlight Point Spread Function (PSF) into a purely angular component (NPSF) and an amplitude component dependent on optical thickness [S1]. This separation allows interactive modification of medium parameters without recomputing volumetric convolutions, addressing the performance bottleneck of real-time multiple scattering approximations [S1]. It sets itself apart from direct PSF lookup methods by decoupling the angular scattering profile from the medium's attenuation properties [S1].

## How it works
**Inputs and Outputs:**
*   Input: Optical thickness $T_{sv}$, scattering angle $\gamma$.
*   Output: PSF value $\text{PSF}(\gamma)_{D_{sv}, \infty}$.

**Data Structures:**
*   Precomputed texture or function for the special function $F$ used in the NPSF calculation [S1].
*   No runtime recomputation of the PSF shape is required; only the amplitude scaling is applied [S1].

**Steps:**
1.  Calculate the amplitude component $A(T_{sv})$ based on the optical thickness $T_{sv}$:
    $$ A(T_{sv}) = T_{sv} e^{-T_{sv}} $$
2.  Calculate the normalized angular component $\text{NPSF}(\gamma)$ using the angle $\gamma$ and the special function $F$:
    $$ \text{NPSF}(\gamma) = \frac{F(\sin(\gamma), \frac{\pi}{2}) - F(\sin(\gamma), \frac{\gamma}{2})}{2\pi \sin \gamma \cdot e^{(\cos \gamma - 1)}} $$
3.  Compute the final PSF by multiplying the amplitude and angular components:
    $$ \text{PSF}(\gamma)_{D_{sv}, \infty} = T_{sv} e^{-T_{sv}} \cdot \text{NPSF}(\gamma) $$

**Parameters:**
*   $T_{sv}$: Optical thickness. Validated range: 0.1 to 3.1 [S1].
*   $\gamma$: Scattering angle.

**Edge Cases and Pitfalls:**
*   **Small Angles:** The approximation error increases for smaller angles $\gamma$ [S1].
*   **Precision:** The absolute approximation error remains well below 0.05 across the tested range of optical thicknesses [S1].
*   **Singularity:** The denominator contains $\sin \gamma$. Care must be taken when $\gamma \to 0$ to avoid division by zero, handled by a small epsilon guard [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def empirical_psf_factorization(T_sv, gamma):
    """
    Computes the PSF using empirical factorization.
    
    Args:
        T_sv (float): Optical thickness.
        gamma (float): Scattering angle in radians.
        
    Returns:
        float: The PSF value.
    """
    import math
    
    # Step 1: Amplitude component
    amplitude = T_sv * math.exp(-T_sv)
    
    # Step 2: Angular component (NPSF)
    # Handle singularity at gamma = 0 [G]
    if gamma == 0.0:
        sin_gamma = 1e-9
    else:
        sin_gamma = math.sin(gamma)
        
    # F is a special function precomputed in textures [S1]. 
    # The sources do not give its explicit definition.
    # term1 = F(sin_gamma, math.pi / 2)
    # term2 = F(sin_gamma, gamma / 2)
    term1 = 0.0  # Replace with texture lookup for F
    term2 = 0.0  # Replace with texture lookup for F
    
    numerator = term1 - term2
    denominator = 2.0 * math.pi * sin_gamma * math.exp(math.cos(gamma) - 1.0)
    
    npsf = numerator / denominator if denominator != 0.0 else 0.0
        
    # Step 3: Combine
    return amplitude * npsf
```

## Subtopics

### [Environment Map Convolution with PSF](23366-environment-map-convolution-with-psf.md)
This method handles complex lighting from environment maps by convolving the map with the medium's Point Spread Function (PSF), assuming all light sources are equidistant. It produces characteristic glows and blurriness around light sources in foggy conditions without requiring per-pixel volumetric integration.

## Operating characteristics
*   **Performance:** Enables interactive parameter changes without recomputing convolutions, significantly reducing runtime cost compared to non-factorized PSF methods [S1].
*   **Accuracy:** Absolute approximation error is well below 0.05 for optical thicknesses between 0.1 and 3.1 [S1].
*   **Limitations:** Error increases for smaller scattering angles $\gamma$ [S1]. The method relies on the empirical observation that the normalized PSF is independent of medium parameters, which may not hold for all scattering regimes [S1].

## Background
The method was introduced in "A Practical Analytic Single Scattering Model for Real Time Rendering" by Ramamoorthi et al. [S1]. It is based on the empirical observation that normalizing the PSF by $T_{sv}e^{-T_{sv}}$ makes it largely independent of the medium's physical parameters (optical thickness) [S1]. This allows the angular component to be precomputed and stored, while the amplitude component is calculated on the fly [S1].

## Sources
[S1] A Practical Analytic Single Scattering Model for Real Time Rendering, https://cseweb.ucsd.edu/~ravir/papers/singlescat/scattering.pdf, fetched 2026-10-29
