# Frequency-domain aberration correction

Also called: Maimone et al. variant, Zernike polynomial aberration correction

## Overview
This method corrects optical aberrations in holographic displays by computing a corrected amplitude transfer function in the frequency domain, using Zernike polynomials to model system aberrations [S1]. It differs from spatial-domain corrections by operating on the Fourier transform of the point spread function, allowing for efficient filtering of occlusion-processed layers, though it is limited to spatially invariant aberrations or requires a spatial-domain fallback for strong spatially varying effects [S1].

## How it works
**Inputs:**
*   $\phi_{0d}$: Ideal sub-hologram in $\mathbb{C}^{R_x \times R_y}$ (zero-padded to frame resolution) that focuses a plane wave to a signed distance $d$ [S1].
*   $d$: Signed focal distance [S1].
*   $a_{jd}$: Zernike coefficients for order $j$ and distance $d$ [S1].
*   $R_x, R_y$: Frame resolution dimensions [S1].

**Outputs:**
*   $\Phi_d$: Corrected amplitude transfer function for distance $d$ [S1].

**Data Structures:**
*   The method operates on 2D complex arrays representing the sub-hologram and PSF [S1]. Exact memory layouts and bit packing are not given in the sources.

**Steps:**
1.  **Calibration**: Perform user calibration to adjust coefficients $a_{jd}$ until a camera images a tightly focused spot at distance $d$ from the corrected sub-hologram $\phi_d$ [S1].
2.  **Phase Correction**: Compute the corrected sub-hologram $\phi_d$ by applying the Zernike phase correction to the ideal sub-hologram $\phi_{0d}$ [S1].
3.  **PSF Propagation**: Propagate $\phi_d$ to its focal plane to obtain the point spread function $PSF_d$ [S1].
4.  **Frequency Domain Correction**: Compute the corrected amplitude transfer function $\Phi_d$ by taking the Fourier Transform of the PSF [S1].
5.  **Application**: Use $\Phi_d$ to perform frequency-domain aberration correction for the occlusion-processed layer [S1].

**Formulas:**
*   Zernike polynomials ($j=3$ to $7$) model aberrations using normalized polar radius $\rho$ and azimuthal angle $\theta$ [S1]:
    $$Z_3(\rho, \theta) = a_{3d}(2\rho^2 - 1) \quad \text{(focus)}$$
    $$Z_4(\rho, \theta) = a_{4d}\rho^2 \cos 2\theta \quad \text{(vertical astigmatism)}$$
    $$Z_5(\rho, \theta) = a_{5d}\rho^2 \sin 2\theta \quad \text{(oblique astigmatism)}$$
    $$Z_6(\rho, \theta) = a_{6d}(3\rho^2 - 2)\rho \cos \theta \quad \text{(horizontal coma)}$$
    $$Z_7(\rho, \theta) = a_{7d}(3\rho^2 - 2)\rho \sin \theta \quad \text{(vertical coma)}$$
*   Corrected sub-hologram: $\phi_d(\rho, \theta) = \phi_{0d}(\rho, \theta) e^{i \sum_{j=3}^{7} Z_j(\rho, \theta)}$ [S1].
*   Point spread function: $PSF_d = ASM(\phi_d, d)$, where $ASM$ denotes the angular spectrum method or equivalent propagation operator [S1].
*   Corrected amplitude transfer function: $\Phi_d = ATF_d = \mathcal{F}(PSF_d) = \mathcal{F}(ASM(\phi_d, d))$ [S1].

**Parameters:**
*   Number of Zernike polynomials: 5 ($Z_3$ to $Z_7$) [S1].
*   Calibration points for spatially varying aberrations: 15 points [S1].
*   Interpolation: Parameters can be piecewise linearly interpolated for different focal distances [S1].

**Pitfalls:**
*   For compact eyeglass-like setups with diffractive lenses causing strong spatially-varying aberrations, the correction must be performed in the spatial domain, not the Fourier domain [S1].
*   If spatially varying correction is required, the display must be calibrated at multiple points (e.g., 15 points), and the procedure updates by convolving a spatially varying $PSF_d(x,y)$ calculated by interpolating the nearest measured parameters [S1].

## Operating characteristics
GPUs can accelerate the spatial-domain convolution required for strong spatially varying aberrations, but speed is ultimately not critical for dataset generation [S1]. The method accurately addresses phase differences, resulting in more accurate color reproduction and deeper black levels compared to factory-provided global lookup tables [S1]. It cannot handle strong spatially varying aberrations in the Fourier domain and requires a spatial-domain convolution fallback in such cases [S1].

## Background
This method is a variant of the approach by Maimone et al. [S1]. It was developed for holographic display calibration to correct system and eye aberrations jointly [S1]. While the source discusses integrating the correction with a CNN that receives normalized xy coordinates to learn spatially varying aberrations, that learning extension is explicitly deferred to future work [S1].

## Sources
[S1] End-to-end learning of 3D phase-only holograms for holographic display, https://www.nature.com/articles/s41377-022-00894-6, fetched 2026-10-29
