# One-pass Spectral Rendering Integral

Also called: Bergner Spectral Rendering, Spectral Volume Rendering Integral

## Overview
The One-pass Spectral Rendering Integral is a real-time approximation for light transport in participating media that generalizes the RGB color model to arbitrary spectral bands [S1, unofficial][S3, book]. It solves the problem of interactive rendering with spectral accuracy by simplifying the multiple scattering model: it removes global illumination elements, assigns a constant volumetric shadow ratio of 1, and factors the illumination term out of the integral [S2, book]. This allows for post-illumination with different light sources, enabling users to emphasize or merge structures by varying spectral light intensities [S3, book]. It builds on [Multiple Scattering Approximation via Light Volume Lookup](1188-multiple-scattering-approximation-via-light-volume-lookup.md) but operates in spectral space rather than RGB, distinguishing it from RGB-based Fourier series approaches like [Kaneda et al.](1297-psf-based-multiple-scattering-rendering.md) [S1, unofficial][S3, book].

## How it works
**Inputs:**
- Spectral extinction coefficient $\tau(x, \lambda)$ for all positions $x$ and wavelengths $\lambda$ [S2, book].
- Light source spectral power distribution $L(\lambda)$ [S2, book].
- Viewing ray direction $\omega$ and origin [S2, book].
- Local material reflectance properties (used for scattered radiance approximation) [S2, book].

**Outputs:**
- Spectral irradiance $I_i(x, \omega, \lambda)$ at each sample point along the ray [S2, book].

**Data Structures:**
- The method relies on a 3D grid or texture for $\tau(x, \lambda)$ and a local illumination model for $\tilde{I}_r$ [S2, book]. For spectral precomputation variants, an array of 4D textures is used to emulate a spectral texture with $M$ spectral channels, requiring $\lceil (M+1)/4 \rceil$ textures (the +1 accounts for storing $I_{SM}$) [S4].

**Steps:**
1. **Simplification Assumptions:** Set the volumetric shadow ratio to 1 for all voxels and directions [S2, book]. Consider only irradiance and radiance with the same direction as the viewing ray [S2, book]. Approximate radiance at each point by the reflectance of local materials [S2, book].
2. **Compute Proportion of Light Arriving ($\tilde{I}_i$):** For a sampling position $x$ reached from a light ray of direction $\omega$, let $D$ be the distance from $x$ to the point $d$ where the light ray first enters the volume [S2, book]. The proportion of light $\tilde{I}_i(x, \omega, \lambda)$ is computed as:
   $$\tilde{I}_i(x, \boldsymbol{\omega}, \boldsymbol{\lambda}) = \tilde{I}_i(x - D\boldsymbol{\omega}, \boldsymbol{\omega}, \boldsymbol{\lambda}) \cdot T(x, \boldsymbol{\omega}, \boldsymbol{\lambda}, D) + \int_0^D \tilde{I}_r(x - s\boldsymbol{\omega}, \boldsymbol{\omega}, \boldsymbol{\lambda}) \cdot T(x, \boldsymbol{\omega}, \boldsymbol{\lambda}, s) ds$$
   where $\tilde{I}_i(x - D\boldsymbol{\omega}, \boldsymbol{\omega}, \boldsymbol{\lambda})$ is the irradiance at the entry point $d$ [S2, book], $T(x, \omega, \lambda, s)$ is the spectral extinction function [S2, book], and $\tilde{I}_r$ is the scattered radiance from external illumination, computed using a local illumination model based on the Phong model [S2, book].
3. **Compute Spectral Extinction Function:**
   $$T(x, \omega, \lambda, s) = \exp\left(-\int_0^s \tau(x-t\omega, \lambda) dt\right)$$
   where $\tau$ is the spectral extinction coefficient [S2, book].
4. **Compute Irradiance:**
   $$I_i(x, \omega, \lambda) = L(\lambda) \cdot \tilde{I}_i(x, \omega, \lambda, D)$$
   where $L(\lambda)$ is the light source spectral power distribution [S2, book].
5. **Post-Illumination:** Factor the illumination term $L(\lambda)$ out of the integral computation [S2, book]. Compute $\tilde{I}_i$ once (or for a base illumination) and multiply by $L(\lambda)$ during rendering or post-processing to allow interactive changes to light sources [S2, book][S3, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def one_pass_spectral_rendering_integral(x, omega, D, lambda_vals, tau_grid, L_lambda, phong_reflectance):
    """
    Computes the one-pass spectral rendering integral for a single sample point x.
    
    Args:
        x: 3D position of the sample point.
        omega: 3D direction vector of the light ray.
        D: Distance from x to the volume entry point along omega.
        lambda_vals: Array of wavelengths.
        tau_grid: Function or grid lookup for spectral extinction coefficient tau(x, lambda).
        L_lambda: Array of light source spectral power distribution values at lambda_vals.
        phong_reflectance: Function or value for local material reflectance (Phong model).
        
    Returns:
        I_i: Irradiance at x for each wavelength.
    """
    num_lambdas = len(lambda_vals)
    I_i_entry = 0.0  # Irradiance at entry point d (x - D*omega)
    I_i_prop = [0.0] * num_lambdas
    
    # [G] Numerical integration parameters not specified in sources.
    num_samples = 64
    ds = D / num_samples
    
    for i, lam in enumerate(lambda_vals):
        # Compute T(x, omega, lambda, D) = exp(-int_0^D tau(x - t*omega, lambda) dt)
        tau_integral_D = 0.0
        for k in range(num_samples):
            t = k * ds
            pos = x - t * omega
            tau_integral_D += tau_grid(pos, lam) * ds
        T_D = math.exp(-tau_integral_D)
        
        # Compute scattered radiance I_r at x using local Phong approximation
        I_r = phong_reflectance(x, lam)
        
        # Compute integral term: int_0^D I_r(x - s*omega) * T(x, omega, lambda, s) ds
        integral_term = 0.0
        for k in range(num_samples):
            s = (k + 0.5) * ds
            pos = x - s * omega
            # Compute T for distance s
            tau_integral_s = 0.0
            for j in range(k + 1):
                t = j * ds
                tau_integral_s += tau_grid(x - t * omega, lam) * ds
            T_s = math.exp(-tau_integral_s)
            integral_term += I_r * T_s * ds
        
        # Combine terms per formula: I_i_prop = I_i_entry * T_D + integral_term
        I_i_prop[i] = I_i_entry * T_D + integral_term
    
    # Factor out illumination: I_i = L(lambda) * I_i_prop
    I_i = [L_lambda[i] * I_i_prop[i] for i in range(num_lambdas)]
    return I_i
```

**Parameters:**
- $D$: Distance from sample point to volume entry. Not given in the sources as a fixed value; depends on ray intersection [G].
- $\tau(x, \lambda)$: Spectral extinction coefficient. Not given in the sources as a specific function; depends on material [S2, book].
- $L(\lambda)$: Light source spectral power distribution. Not given in the sources as a specific function; depends on light [S2, book].
- Phong model parameters: Not given in the sources. [G] Standard Phong parameters (ambient, diffuse, specular coefficients, shininess) would be needed.

**Edge Cases and Pitfalls:**
- **Boundaries:** The distance $D$ to the volume entry point must be correctly calculated. If the ray starts inside the volume, $D=0$ and the first term vanishes [S2, book].
- **Degenerate Input:** If $\tau=0$, the extinction function $T=1$, and the integral simplifies to a linear accumulation of scattered radiance [S2, book].

## Subtopics

### Spectral Precomputation
Uses full spectral computation instead of RGB to simulate light scattering, resulting in smoother, less saturated, and more natural colors [S4]. It uses an array of 4D textures to emulate a spectral texture with $M$ spectral channels, requiring $\lceil (M+1)/4 \rceil$ textures (the +1 is for storing $I_{SM}$) [S4]. All constants must be spectral (sampled at more than three wavelengths) [S4]. Incident light intensity is calculated as blackbody radiation at 5778K according to Planck's law [S4]. All textures in the array are fetched using exactly the same texture coordinates for both reading and writing [S4]. Spectral color values are converted to CIE XYZ space using standard XYZ primaries, then moved to sRGB gamut and converted to sRGB by multiplication with an XYZ→sRGB conversion matrix [S4]. The final sRGB result is stored in a single 4D texture for use in rendering [S4]. A pitfall is that RGB precomputation values cannot be used directly as RGB color components; they must be treated as 3-sample spectra and converted via the spectral-to-RGB pipeline [S4].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G] The one-pass nature suggests $O(N)$ per pixel where $N$ is the number of samples along the ray, but spectral integration adds a factor of $M$ (number of spectral bands).
- **Memory Complexity:** Not given in the sources. [G] Spectral storage requires more memory than RGB, potentially $M$ times more, or $\lceil (M+1)/4 \rceil$ 4D textures for precomputation [S4].
- **Measured Performance:** Achieves interactive speeds [S1, unofficial][S3, book].
- **Scaling:** Not given in the sources.
- **Strengths:** Enables achromatic, elastic, and inelastic light scattering [S1, unofficial][S3, book]. Allows designers to specify lights and materials with spectral properties, enabling users to emphasize, de-emphasize, or merge structures by varying light source intensities [S3, book]. Facilitates rendering of inner structures through semi-transparent, yet solid exterior structures [S1, unofficial][S3, book].
- **Limitations:** Simplifications (constant shadow ratio, local illumination only) may reduce accuracy compared to full global illumination methods [S2, book].
- **When to use:** When interactive rendering with spectral accuracy is required, and global illumination effects are secondary or can be approximated locally [S2, book][S3, book].
- **When not to use:** Not given in the sources. [G] Typically avoided when high-fidelity global illumination is critical or when computational resources are extremely limited and spectral accuracy is unnecessary.

## Background
The One-pass Spectral Rendering Integral was developed by Bergner et al. [7, 8] (cited as [12] in [S1, unofficial] and [13] in [S3, book]) [S2, book]. It is based on a simplified multiple scattering model [S2, book]. It generalizes the RGB color model to spectral bands, a concept previously explored by Noordmans [189] (cited as [243] in [S3, book]) for enabling achromatic, elastic, and inelastic light scattering [S1, unofficial][S3, book]. A related technique in RGB space using a Fourier series approach was presented by Kaneda et al. [136] (cited as [99] in [S1, unofficial]) [S1, unofficial][S3, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] Real-time spectral scattering in large-scale natural participating media, https://doi.org/10.1145/1925059.1925074, fetched 2026-10-28
