# Photon Mapping for Participating Media

Also called: Jensen and Christensen, Nonlinear RTE photon mapping, Photon Maps for Participating Media, Volume Photon Map, nl-RTE PM

## Overview
Photon Mapping for Participating Media extends surface-based photon mapping to simulate light transport within volumetric media, specifically handling multiple scattering (indirect illumination) [S1][S4, unofficial]. It solves the problem of computing inscattered light in non-homogeneous or spatially varying media where analytical solutions are insufficient [S3, book]. It is distinguished from surface photon mapping by the introduction of a distinct "volume photon map" that stores photon interactions within the medium rather than on surfaces, and from direct ray-marching methods by its two-pass structure (particle tracing preprocess + final gather) which allows for efficient reuse of scattering data [S1][S3, book].

## How it works
The method operates in two distinct passes: a particle tracing preprocess to build the volume photon map, and a final gather pass to render the image [S1][S3, book].

### Inputs and Outputs
**Inputs:**
*   Participating medium definition: spatially varying extinction coefficient $\sigma_t(\mathbf{x})$, scattering coefficient $\sigma_s(\mathbf{x})$, absorption coefficient $\sigma_a(\mathbf{x})$, albedo $\omega(\mathbf{x}) = \sigma_s(\mathbf{x})/\sigma_t(\mathbf{x})$, and phase function $p(\boldsymbol{\omega}_i, \boldsymbol{\omega})$ [S3, book][S4, unofficial].
*   Light source definitions (position, direction, power) [G].
*   Camera/viewpoint definition [G].

**Outputs:**
*   A rendered image with direct and indirect (multiple scattered) illumination in the medium [G].
*   A volume photon map data structure containing stored photon events [S1].

### Data Structures
**Volume Photon Map:**
A spatial data structure (typically a k-d tree or grid) storing photon events [G]. Each entry (photon) contains:
1.  **Position:** $\mathbf{x}$, the 3D coordinates of the scattering event within the medium [G].
2.  **Incident Direction:** $\boldsymbol{\omega}_i$, the direction from which the photon arrived at $\mathbf{x}$ [S1]. This is required to recover source radiance toward the eye during anisotropic scattering [S1].
3.  **Power:** $W$, the remaining energy of the photon at the time of storage [G].

*Note: Photons are stored only after the first scattering event in the medium to avoid double-counting direct illumination [S4, unofficial]. Photons reflected or transmitted by surfaces before interacting with the media are also stored [S1].*

### Algorithm Steps

#### Pass 1: Particle Tracing (Preprocess)
1.  **Photon Emission:** Emit photons from each light source [S4, unofficial].
2.  **Transport:** Stochastically choose the distance $s$ each photon travels in the volume before the next interaction according to the extinction coefficient $\sigma_t(\mathbf{x})$ [S4, unofficial]. Update position: $\mathbf{x}_{new} = \mathbf{x}_{old} + s \cdot \boldsymbol{\omega}$ [G].
3.  **Interaction:** At $\mathbf{x}_{new}$, determine the probability of scattering vs absorption using the albedo $\omega(\mathbf{x}_{new})$ [S4, unofficial]. Sample a uniform random number $v \in [0, 1]$. If $v < \omega(\mathbf{x}_{new})$, scattering occurs. If $v \ge \omega(\mathbf{x}_{new})$, absorption occurs and the photon terminates [S4, unofficial].
4.  **Storage:** Store the photon at each point of interaction after the first scatter to avoid double-counting direct illumination [S4, unofficial].
5.  **Scattering Direction:** Compute the direction of a scattered photon by importance-sampling the phase function $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ [S4, unofficial]. The Schlick phase function is commonly used [S1][S4, unofficial].
6.  **Russian Roulette:** Use Russian roulette instead of generating multiple descendent photons with scaled-down powers to maintain approximately equal photon power [S4, unofficial]. Sample survival probability $q$; if $u < q$, continue with $W_{new} = W_{new} / q$; else terminate [G].
7.  Repeat steps 2–6 until the photon is absorbed or terminated [G].

#### Pass 2: Final Gather (Rendering)
1.  **Ray Tracing:** For each pixel, cast a primary ray from the camera into the scene [G].
2.  **Marching:** Ray-march along the view ray through the participating medium [G].
3.  **Gathering:** During ray tracing, gather an irradiance estimate from stored photons using a spherical region about each differential ray segment [S4, unofficial]. Use density estimation for radiance estimation [S1]. For anisotropic scattering, use the stored incident direction $\boldsymbol{\omega}_i$ at hit points to recover source radiance toward the eye during rendering [S1].
4.  **Accumulation:** Accumulate direct and indirect contributions along the ray, applying Beer-Lambert attenuation for the path from the camera to each point [G].

### Parameters
*   **Number of Photons:** High number required for accurate convergence due to the sparsity of interactions in large volumes [S3, book].
*   **Search Radius ($r$):** Radius of the spherical region for photon gathering. Smaller $r$ yields higher resolution but more noise; larger $r$ yields smoother but blurrier results [S4, unofficial].
*   **Phase Function:** Schlick phase function is a common choice [S1][S4, unofficial].
*   **Survival Probability ($q$):** Used in Russian roulette [G].

### Edge Cases and Pitfalls
*   **Energy Conservation:** The method may overestimate radiance inside the participating medium because energy conservation is not enforced within the volume, only at the surface via a nonsymmetric BTDF [S2].
*   **Performance:** The method can be slow because many photons are required for accurate convergence [S3, book].
*   **Boundary Issues:** Defining the volumetric body as the region enclosed by boundary surfaces causes ray tracing issues (e.g., epsilon hacks missing surfaces when boundaries are close or photons interact near boundaries) [S4, unofficial].
*   **Anisotropy:** Failure to store the incident direction $\boldsymbol{\omega}_i$ leads to incorrect phase function evaluation for anisotropic scattering [S1].

## Subtopics

### [Photon Mapping for Hair Multiple Scattering](23862-photon-mapping-for-hair-multiple-scattering.md)
A physically accurate, two-pass method for rendering hair assemblies that simulates multiple scattering by generating a photon map via particle tracing and then ray tracing the hair geometry to compute direct illumination and look up indirect radiance from the map. It differs from traditional volumetric photon mapping by depositing photons uniformly along particle paths (rather than only at scattering events) to store radiance directly, and by using a 5D position-direction data structure to capture the strongly directional nature of light transport in hair, which remains anisotropic even after multiple interactions.

### Photon Mapping for Refractive Media
A photon mapping variant that stores photons after the first bounce to handle single-scattered light in continuously refractive media, where straight shadow rays cannot be used [S2]. It differs from standard volumetric photon mapping by storing photons after at least one bounce (first bounce included) in refractive media, whereas in nonrefractive media they are stored after at least two bounces [S2]. The radiance estimation involves a nonlinear dependency on the squared refractive index $n^2$: $\tilde{L}_i(\mathbf{x}, \boldsymbol{\omega}, v, t) = \frac{1}{n^2} L_i(\mathbf{x}, \boldsymbol{\omega}_i, v, t)$ [S2]. A key pitfall is that the squared refractive index $n^2$ creates a strong nonlinear dependency that cannot be compensated by simple rescaling of light source fluxes [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(N_p)$ to store the volume photon map [G].
*   **Performance:** Can be slow because many photons are required for accurate convergence [S3, book].
*   **Strengths:** Handles complex multiple scattering in non-homogeneous media; efficient reuse of photon data; handles anisotropic scattering correctly if incident directions are stored [S1][S3, book].
*   **Limitations:** Overestimates radiance in some cases due to lack of volume energy conservation; high memory usage for large volumes; slow convergence [S2][S3, book].
*   **When to Use:** Scenes with complex participating media where multiple scattering is significant and analytical solutions are intractable [S3, book].
*   **When Not to Use:** Homogeneous media with simple scattering where ray marching is sufficient; real-time applications requiring high performance [S3, book].

## Background
Photon mapping for participating media was introduced by Henrik Wann Jensen and Per Christensen [S1][S3, book]. It extends the original photon mapping algorithm, which was limited to surface interactions, to handle volumetric scattering [S1]. The method uses Monte Carlo simulation of photon transport from light sources, accounting for spatially varying optical properties and general phase functions [S3, book]. The approach has been used in various rendering systems and research projects, including the Stanford CS348B project [S4, unofficial] and studies on fog and refractive media [S1, S2].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] Refractive radiative transfer equation, https://doi.org/10.1145/2557605, fetched 2026-10-31
[S3] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S4] 348B Project Report, http://www-graphics.stanford.edu/courses/cs348b-competition/cs348b-02/ong/, fetched 2026-10-30 (unofficial)
