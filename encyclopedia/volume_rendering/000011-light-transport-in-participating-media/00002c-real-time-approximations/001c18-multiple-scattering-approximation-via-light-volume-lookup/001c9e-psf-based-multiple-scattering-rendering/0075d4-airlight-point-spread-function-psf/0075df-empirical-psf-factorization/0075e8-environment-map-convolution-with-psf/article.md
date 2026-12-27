# Environment Map Convolution with PSF

Also called: Distant Environment Map Convolution, Spherical Harmonics PSF Convolution

## Overview
This method handles complex lighting from environment maps by convolving the map with the medium's Point Spread Function (PSF), assuming all light sources are equidistant [S1]. It produces characteristic glows and blurriness around light sources in foggy conditions without requiring per-pixel volumetric integration [S1].

## How it works
**Inputs:**
*   Original environment map $L^{\text{original}}$, represented as Spherical Harmonic (SH) coefficients $L_{lm}^{\text{original}}$ [S1].
*   PSF coefficients $PSF_l$ derived from the medium's optical thickness $T_{sv}$ [S1].

**Outputs:**
*   Final surface radiance $L^{\text{final}}$ [S1].

**Data Structures:**
*   **SH Coefficients:** The environment map is stored as coefficients $L_{lm}$, where $l$ is the band index and $m$ is the order [S1].
*   **PSF Coefficients:** The PSF is represented by radial coefficients $PSF_l$, one per band $l$, independent of $m$ due to rotational symmetry [S1].

**Steps:**
1.  Represent the distant environment map as SH coefficients $L_{lm}^{\text{original}}$ [S1].
2.  Compute the radial PSF coefficients $PSF_l$ for the current medium parameters [S1].
3.  Convolve the environment map in the frequency domain using the formula [S1]:
    $$L_{lm}^{\text{convolved}} = \sqrt{\frac{4\pi}{2l+1}} PSF_l L_{lm}^{\text{original}}$$
4.  Compute the attenuated direct transmission by scaling the original coefficients by the optical thickness [S1]:
    $$L_{lm}^{\text{attenuated}} = L_{lm}^{\text{original}} e^{-T_{sv}}$$
5.  Combine the attenuated direct lighting and the convolved airlight to compute the final surface shading [S1]:
    $$L^{\text{final}} = L^{\text{attenuated}} + L^{\text{convolved}}$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def convolve_env_map_sh(L_original, PSF_coeffs, T_sv):
    # L_original: nested list of SH coefficients [band_l][order_m]
    # PSF_coeffs: list of radial PSF coefficients [PSF_l]
    # T_sv: optical thickness along the view ray
    L_convolved = []
    L_attenuated = []
    for l, coeffs_l in enumerate(L_original):
        psf_l = PSF_coeffs[l]
        norm_factor = math.sqrt(4 * math.pi / (2 * l + 1))
        # Convolve: scale each coefficient in band l by PSF_l and normalization
        L_convolved.append([norm_factor * psf_l * c for c in coeffs_l])
        # Attenuate: scale by extinction factor
        L_attenuated.append([c * math.exp(-T_sv) for c in coeffs_l])
    # Final radiance is the sum of attenuated direct and convolved airlight
    L_final = []
    for l in range(len(L_original)):
        L_final.append([a + c for a, c in zip(L_attenuated[l], L_convolved[l])])
    return L_final
# Note: SH basis function evaluation Y_lm(omega_v) to reconstruct radiance from coefficients is assumed [G].
```

**Parameters:**
*   **SH Order ($N$):** Determines the frequency detail of the environment map and PSF [G].
*   **Optical Thickness ($T_{sv}$):** The integral of extinction along the view ray, driving the attenuation $e^{-T_{sv}}$ and the PSF coefficients [S1].

**Edge Cases and Pitfalls:**
*   **Distant Assumption:** The method assumes all light sources are equidistant (distant environment map) [S1].
*   **SH Reconstruction:** Evaluating SH basis functions at the view direction reconstructs radiance; insufficient order may lose high-frequency detail [G].
*   **PSF Validity:** The PSF coefficients must correspond to the correct medium parameters to avoid physically inaccurate scattering [S1].

## Subtopics

### Precomputed Radiance Transfer with Participating Media
This variant adds participating media effects to precomputed radiance transport methods by convolving the lighting (environment map) with the PSF before inputting it to existing transfer techniques [S1]. The convolved lighting is used as input to techniques like separable BRDF approximation to render complex shadows and interreflections [S1].

## Operating characteristics
Not given in the sources.

## Background
The method originates from the "Practical Analytic Single Scattering Model for Real Time Rendering" by Ramamoorthi et al. [S1]. It leverages the property that convolution with a rotationally symmetric function is diagonal in the Spherical Harmonics domain, enabling efficient handling of complex lighting and integration with precomputed radiance transfer techniques [S1].

## Sources
[S1] A Practical Analytic Single Scattering Model for Real Time Rendering, https://cseweb.ucsd.edu/~ravir/papers/singlescat/scattering.pdf, fetched 2026-10-29
