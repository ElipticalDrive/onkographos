# Multiple Scattering Approximations


## Overview
Multiple scattering approximations estimate the contribution of light that has scattered two or more times in participating media [G]. They are distinguished from sibling methods like [Single Scattering Approximations](5340-single-scattering-approximations.md) by their focus on higher-order terms, and from [Photon-based Methods](5620-photon-based-methods.md) by their reliance on analytic integration, precomputed tables, or deterministic solvers rather than stochastic particle transport [G].

## Shared principles
All methods in this family operate on the principle that multiple scattering contributes to the in-scattering term of the Radiative Transfer Equation (RTE) [G]. The core challenge is evaluating the integral of light arriving from all directions after $n \ge 2$ scattering events [G]. Common mechanisms include:
1.  **Decoupling or Precomputation:** Separating the spatial density variations from the angular scattering distribution, often by assuming homogeneous media for the scattering kernel [G].
2.  **Analytic Integration:** Using approximations (e.g., WKB, Legendre expansions) to solve the path integrals for scattered light without Monte Carlo sampling [G].
3.  **Deterministic Solvers:** Discretizing the medium into voxels and solving linear systems for energy exchange, bypassing the randomness of path tracing [G].
4.  **Probability Weighting:** Modeling the number of scattering events as a stochastic process (e.g., Poisson distribution) to weight single-scattering phase function convolutions [Poisson Scattering Probability and Phase Function Convolution](9986-poisson-scattering-probability-and-phase-function-convolutio.md).

## Subtopics

### [Zonal Method](1891-zonal-method.md)
A deterministic technique for computing multiple scattering in participating media by extending classical diffuse radiosity from surfaces to volumetric elements (voxels). It assumes isotropic scattering, transforming the radiative transfer equation into a linear system for voxel source terms, and is distinct from sibling methods like [Unidirectional Importance Sampling for Double-Scattering](2151-unidirectional-importance-sampling-for-double-scattering.md) or [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by relying on explicit form factors between all voxel pairs. It targets high-albedo media like atmospheric clouds where multiple scattering dominates.

### [Unidirectional Importance Sampling for Double-Scattering](2151-unidirectional-importance-sampling-for-double-scattering.md)
A fully analytic method to importance sample the geometry terms along 3-segment paths (double-scattering) in isotropic participating media. It provides a closed-form joint PDF for the double-scattering path without requiring precomputed tables or numerical integration, contrasting with methods like [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) or [Tabulated Importance Sampling for Anisotropic Scattering](4542-tabulated-importance-sampling-for-anisotropic-scattering.md). The method generalizes and complements Kulla and Fajardo's [2012] equiangular sampling for 2-segment paths by sampling the intermediate vertex and propagation distance proportionally to the inverse distance to the light source, whereas single-scattering methods sample proportionally to the inverse squared distance.

### [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md)
Precomputed Multiple Scattering Table (PMS) accelerates light transport in participating media by replacing the slow convergence of high-order scattering simulations with precomputed radiance data from an infinite homogeneous medium. It solves the problem of expensive Monte Carlo convergence for multiple scattering events by storing the material response in compact 4D tables, allowing existing global illumination algorithms (such as VRL, UPBP, and MEMLT) to handle single and double scattering while querying the table for higher-order effects. Unlike [Beam Spreading Width Model](1193-beam-spreading-width-model.md) which approximates the shape of the light beam, PMS stores the full angular radiance distribution (lobes). It differs from [Neural Network Multiple Scattering Representation](7796-neural-network-multiple-scattering-representation.md) by using discrete lookup tables rather than learned regression functions.

### [Art-Directable Multiple Volumetric Scattering](7442-art-directable-multiple-volumetric-scattering.md)
Art-Directable Multiple Volumetric Scattering is a path-tracing method that computes efficient, physically accurate multi-bounce diffusion in participating media while allowing independent artistic control over image contrast. It distinguishes itself from sibling methods like the [Zonal Method](1891-zonal-method.md) and [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by avoiding pre-computation or caching, making it suitable for animated volumes and independent of underlying volume resolution.

### [Poisson Scattering Probability and Phase Function Convolution](9986-poisson-scattering-probability-and-phase-function-convolutio.md)
This method approximates the contribution of multiple scattering events in participating media by combining a Poisson distribution of scattering counts with precomputed convolutions of the single-scattering phase function. It solves the problem of efficiently estimating radiance from light that has scattered two or more times, which is computationally expensive to simulate via path tracing. It differs from sibling methods like the [Zonal Method](1891-zonal-method.md) or [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by explicitly modeling the probability of the *number* of scattering events ($i$) rather than just the total optical depth or spatial zones, and by using analytical phase function convolution properties (specifically for Henyey-Greenstein) to avoid numerical integration at render time.

### [Analytic Multiple Scattering Model](23910-analytic-multiple-scattering-model.md)
The Analytic Multiple Scattering Model computes the total radiance in a spherical participating medium surrounding a point light source by solving the spherical Radiative Transfer Equation (RTE). It differs from plane-parallel approximations by providing a direct solution for total intensity without separating reduced and diffuse components, and uses Legendre polynomial expansions rather than spherical harmonics to exploit spherical symmetry.

### [WKB Path Integration Rendering](23997-wkb-path-integration-rendering.md)
WKB Path Integration Rendering is a multiple scattering approximation that computes total radiance by analytically integrating scattered light along "most probable paths" (MPPs) using the WKB approximation, rather than relying on brute-force Monte Carlo ray tracing. It separates radiance into unscattered, singly scattered, and multiply scattered components, handling the exponential growth of scattered rays via analytic integration to efficiently simulate dense participating media.

### [WKB Approximation for Propagator](24013-wkb-approximation-for-propagator.md)
The WKB (Wentzel–Kramers–Brillouin) approximation for the propagator is a method for estimating the multiple-scattering component of light transport in participating media by approximating the path integral of the Green's function. It solves the problem of computing radiance transfer in spatially varying media where the density changes smoothly but the phase function remains uniform. It is distinguished from sibling methods by its reliance on the stationary phase approximation of the path integral formulation, specifically targeting the "most probable path" (MPP) to decouple the extinction integral from the scattering phase function. Unlike the Zonal Method which relies on precomputed tables or the Unidirectional Importance Sampling which focuses on variance reduction for specific paths, the WKB propagator provides an analytical approximation of the propagator itself.

### Multi-Scattering for Ray-Traced Volumes
**Definition:** A technique that simulates multiple light interactions within a medium via optimized ray entry/exit searches and phase function evaluations to yield more physically accurate renders of translucent materials [S1, unofficial].
**Step:** Perform optimized ray entry/exit searches and evaluate phase functions to simulate multiple light interactions [S1, unofficial].

### Multiple scattering approximation
**Definition:** A crude, non-physically based term added to approximate multiple scattering effects [S2, unofficial].
**Formula:** Multiple scattering term: $C_{mul} = \frac{\sigma_t \left( \frac{z_{min} + z_{max}}{2} \right)}{\sigma} \times \rho R p(L, V) \times 0.001 \times m$ where $m$ is intensity control parameter [S2, unofficial].
**Parameter:** $m$: Multiple scattering intensity parameter. Range $[0, 1]$. Mapped to 'Multi-Scattering Factor' UI control [S2, unofficial].

## Background
The problem of multiple scattering in participating media has been a long-standing challenge in computer graphics due to the exponential growth of light paths [G]. Early approaches relied on single-scattering approximations, which fail to capture the soft, diffuse appearance of high-albedo media [G]. The Zonal Method, originating from radiosity research, adapted deterministic surface techniques to volumes [G]. Precomputed methods like PMS emerged to accelerate Monte Carlo convergence by leveraging the homogeneity of scattering kernels [G]. More recent analytic approaches, such as WKB approximations and Legendre expansions, exploit mathematical properties of the RTE to provide closed-form or semi-analytic solutions for specific geometries [G]. Modern implementations, such as those in Autodesk VRED 2025, integrate these approximations with hardware-accelerated ray tracing to achieve interactive rates for complex translucent materials [S1, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
