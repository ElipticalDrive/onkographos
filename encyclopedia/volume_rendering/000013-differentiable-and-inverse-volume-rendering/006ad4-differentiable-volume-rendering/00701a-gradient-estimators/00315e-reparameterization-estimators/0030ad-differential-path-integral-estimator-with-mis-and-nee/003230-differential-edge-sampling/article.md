# Differential Edge Sampling

Also called: Boundary Path Integral Estimation via Edge Sampling, Differential Spherical Integral / Edge Sampling, LADL18, Li et al, Monte Carlo edge sampling, Stochastic Monte Carlo Gradient Estimation

## Overview
Differential Edge Sampling is a stochastic Monte Carlo method for computing the gradient of physically-based rendered images with respect to arbitrary scene parameters (camera pose, light positions, material properties, geometry) [S1, S2, unofficial]. It solves the problem of discontinuities in the rendering integrand caused by object silhouettes and occlusions, where standard automatic differentiation fails [S1, S2, unofficial]. Unlike reparameterization-based alternatives that transform the integration domain to smooth out discontinuities [S1, unofficial], it explicitly decomposes the gradient into an interior integral (estimated via auto-diff) and a boundary integral (estimated by explicitly sampling visibility discontinuities at triangle edges) [S1, S2, unofficial].

## How it works
The method estimates both the pixel value and its gradient by splitting the rendering integral into smooth and discontinuous regions [S1, S2, unofficial].

**Inputs:**
*   Scene geometry (triangle meshes).
*   Scene parameters $\theta$ (camera pose, light positions, material properties) [S1, S2, unofficial].
*   Pixel filter domain.

**Outputs:**
*   Rendered pixel value $I$.
*   Gradient $\nabla_\theta I$ [S1, S2, unofficial].

**Data Structures:**
*   **Mesh Hierarchy:** A bounding volume hierarchy (BVH) or similar structure to accelerate edge visibility queries and reject interior edges [S2, unofficial].
*   **Edge List:** For primary boundaries, a list of visible screen-space edges derived from projecting and clipping all meshes [S2, unofficial].

**Steps:**
1.  **Decomposition:** Split the rendering integral into a smooth interior part and a discontinuous boundary part [S1, S2, unofficial].
2.  **Interior Estimation:** For smooth regions, use traditional area sampling and compute the gradient using automatic differentiation [S1, S2, unofficial].
3.  **Primary Boundary Sampling:** For the boundary directly observed by the detector (primary boundaries):
    *   Project and clip all meshes onto screen space [S2, unofficial].
    *   Identify the set of visible triangle edges [S2, unofficial].
    *   Sample points uniformly or proportionally along these visible edges [S2, unofficial].
    *   Estimate the boundary integral contribution from these samples [S2, unofficial].
4.  **Secondary Boundary Sampling:** For boundaries occurring at light bounces (secondary boundaries):
    *   Since the silhouette depends on the shading point, per-bounce projection is inefficient [S2, unofficial].
    *   Use an importance sampling scheme with a hierarchy to quickly reject interior edges and identify the silhouette edges [S2, unofficial].
    *   Sample the identified silhouette edges to estimate the boundary contribution [S2, unofficial].
5.  **Gradient Accumulation:** Sum the gradients from the interior and boundary estimators [S1, S2, unofficial].

**Formulas:**
The total gradient is the sum of the interior gradient and the boundary gradient:
$$ \nabla_\theta I = \nabla_\theta I_{\text{interior}} + \nabla_\theta I_{\text{boundary}} $$
Where $\nabla_\theta I_{\text{interior}}$ is computed via auto-diff on the smooth integrand [S1, S2, unofficial], and $\nabla_\theta I_{\text{boundary}}$ is estimated by Monte Carlo sampling of the edges [S2, unofficial].

**Parameters:**
*   Number of samples per edge: Not given in the sources [S1, S2, unofficial].
*   Hierarchy depth: Not given in the sources [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Interpenetration:** The method assumes meshes do not interpenetrate [S1, S2, unofficial].
*   **Light Sources:** The method assumes no point light sources [S1, S2, unofficial].
*   **Specularity:** The method assumes no perfectly specular surfaces [S1, S2, unofficial].
*   **Static Scene:** The method assumes the scene is static [S1, S2, unofficial].
*   **Variance:** Finding all object edges and sampling them requires many samples, leading to large variance in estimated gradients [S1, S2, unofficial].
*   **Performance:** Rendering speed is slow due to the computational cost of edge identification and sampling [S1, S2, unofficial].
*   **Secondary Boundary Efficiency:** For secondary boundaries, the dependency of the silhouette on the shading point makes per-bounce projection inefficient [S2, unofficial].

## Subtopics

### [Boundary Sampling Methods](21571-boundary-sampling-methods.md)
A category of physics-based differentiable rendering techniques that handle discontinuities by partitioning the domain and explicitly sampling geometric boundaries (edges) where discontinuities occur, rather than reparameterizing the integral domain. They solve the problem of computing gradients for scenes with triangle meshes where automatic differentiation fails due to discontinuous visibility and shading. Unlike reparameterization methods, which transform the integration domain to smooth out discontinuities, boundary sampling methods decompose the gradient into an interior integral (estimated via auto-diff) and a boundary integral (estimated by explicitly sampling visibility discontinuities). Choose this approach when unbiased gradient estimation is required for mesh scenes with smooth shading and no point lights or perfect specularities, and reparameterization is unsuitable.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Measured Performance:** Rendering speed is slow and estimated gradients have large variance due to the challenging task of finding all object edges and sampling them [S1, S2, unofficial].
*   **Scaling:** Not given in the sources [S1, S2, unofficial].
*   **Strengths:** First work to compute derivatives of scalar functions over physically-based rendered images with respect to arbitrary input parameters using a stochastic Monte Carlo ray tracing approach [S1, S2, unofficial]. Achieves unbiased differentiation of the rendering equation for the first time [S2, unofficial].
*   **Limitations:** High variance, slow speed, and assumptions against interpenetration, point lights, perfect specularity, and dynamic scenes [S1, S2, unofficial].
*   **When to use:** When unbiased gradient estimation is required for mesh scenes with smooth shading and no point lights/specularities, and reparameterization is not suitable [S1, S2, unofficial].
*   **When not:** For scenes with interpenetrating geometry, point lights, perfect speculars, or dynamic scenes [S1, S2, unofficial].

## Background
Differential Edge Sampling, introduced by Li et al. [LADL18], was the first work to compute derivatives of scalar functions over physically-based rendered images with respect to arbitrary input parameters (camera, lights, materials, geometry) using a stochastic Monte Carlo ray tracing approach [S1, S2, unofficial]. It achieved unbiased differentiation of the rendering equation [Kaj86] for the first time [S2, unofficial]. Zhang et al. [ZWZ* 19] later extended this method to support participating media by differentiating the radiative transfer equation [S2, unofficial]. Zhang et al. [ZMY* 20] then proposed a more general framework known as path-space differentiable rendering (PSDR), which differentiates the path integral formulation [Vea97] and introduces methods to track discontinuities in light paths, significantly improving performance [S2, unofficial].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
