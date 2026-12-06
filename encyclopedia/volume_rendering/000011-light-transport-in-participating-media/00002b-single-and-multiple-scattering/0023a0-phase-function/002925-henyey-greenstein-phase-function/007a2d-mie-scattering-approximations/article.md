# Mie Scattering Approximations
## Overview
Mie scattering approximations model the angular distribution of light scattered by spherical particles like water droplets in fog and clouds [G]. They address the computational cost of rigorous Lorenz-Mie theory and the lack of analytic sampling in simpler models [G]. This family focuses on approximating the sharp forward-scattering lobe using either analytic blends of simpler phase functions or precomputed textures for real-time evaluation [G].
## Shared principles
The family shares the goal of approximating the Mie phase function $F_M(\theta, g)$, which exhibits a high gradient at small scattering angles $\theta$ [G]. Common principles include:
- **Parametric Dependence:** Models are typically parameterized by mean droplet diameter $d$ or the anisotropy parameter $g$ [G].
- **Evaluation & Sampling:** Methods provide either closed-form analytic expressions for evaluation and importance sampling, or use precomputed 2D textures for shader evaluation [G].
- **Forward Scattering Focus:** All variants target the accurate representation of the forward scattering lobe that dominates light transport in fog and clouds [G].
## Subtopics

### [HG-Draine Blend Mie Approximation](10011-hg-draine-blend-mie-approximation.md)
The HG-Draine Blend Mie Approximation is a parametric phase function model designed to approximate Mie scattering for water droplets in fog and clouds. It solves the problem of accurately simulating light transport in participating media without the computational cost of rigorous Lorenz-Mie theory or the lack of analytic sampling in previous approximations like Cornette-Shanks. It sets itself apart by providing a fully analytic evaluation and importance sampling method, fitting 95% of the energy of the forward Mie scattering lobe using a linear combination of a Henyey-Greenstein (HG) phase function and a Draine phase function. Choose this method when analytic sampling is required for water droplets with diameters between 5 and 50 $\mu m$.

### [Jendersie-d’Eon Phase Function](10716-jendersie-d-eon-phase-function.md)
The Jendersie-d’Eon phase function is a model that approximates actual Mie scattering by water droplets, providing a more realistic forward scattering peak than the Henyey-Greenstein phase function. It is specifically used in Redshift for cloud rendering to model the optical properties of water droplets. Choose this method when a more realistic forward peak is needed than HG provides, particularly in commercial renderers like Redshift.

### Mie Scattering Similarity Theory Approximation
- **Definition:** A technique to handle the high gradient of the Mie phase function $F_M(\theta, g)$ at small angles between view $V$ and light $L$ by treating Mie scattering as isotropic during precomputation and using an effective scattering coefficient [S1].
- **Steps:** Precompute Mie scattering assuming it is isotropic, i.e., $F_M(\theta, g) = 1$ [S1]. Precompute the actual Mie phase function $F_M(\theta, g)$ into a small 2D texture [S1]. Evaluate $F_M(\theta, g)$ from the 2D texture in the fragment shader during rendering [S1].
- **Formula:** $\sigma'_M = (1-g)\sigma_M$ where $\sigma'_M$ is the effective scattering coefficient, $g$ is the anisotropy parameter, and $\sigma_M$ is the original Mie scattering coefficient [S1].
- **Parameters:** The anisotropy parameter $g$ can be changed in real-time, although it is partially hardwired in the effective coefficient $\sigma'_M$ [S1].
- **Pitfalls:** The approach is mathematically incorrect but reproduces effects well due to the dominance of the first order of Mie scattering [S1].

## Background
The need for efficient Mie scattering models arises from the computational cost of rigorous Lorenz-Mie theory and the limitations of simpler approximations like Henyey-Greenstein at small angles [G]. The similarity theory approach, citing Wyman et al. 1989, was introduced to address the high gradient of the Mie phase function by using an effective scattering coefficient and precomputed textures [S1]. Subsequent developments include the HG-Draine blend, which provides a fully analytic evaluation and importance sampling method, and the Jendersie-d’Eon model, which is used in commercial renderers like Redshift for cloud rendering [G].
## Sources
[S1] Real-time spectral scattering in large-scale natural participating media, https://doi.org/10.1145/1925059.1925074, fetched 2026-10-28
