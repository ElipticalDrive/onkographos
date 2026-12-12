# Inverse Rendering and Optical Properties


## Overview
Inverse rendering and optical properties refers to the family of methods that estimate physical scene parameters—such as volume density, scattering coefficients, phase functions, and illumination—from observed images by minimizing the difference between rendered and target views [S1, S2]. Unlike standard neural radiance field methods that treat appearance as a black-box function, this family enforces physical consistency by optimizing explicit optical properties, neural fields, or environmental illumination [S1, S2]. It is distinguished from its siblings by its reliance on differentiable physical simulators (path tracers, adjoint derivatives, or residual minimization) to compute gradients with respect to material and lighting parameters, rather than relying solely on photometric loss on raw pixel values without physical constraints [G].

## Shared principles
All methods in this family share the core objective of minimizing a loss function $\mathcal{L}$ between a rendered image $I_{\text{render}}$ and a target image $I_{\text{target}}$:
$$ \mathcal{L} = \| I_{\text{render}}(\theta) - I_{\text{target}} \|^2 $$
where $\theta$ represents the set of optimizable parameters, which may include physical quantities (e.g., extinction coefficient $\sigma_t$, scattering coefficient $\sigma_s$, BRDF coefficients) or neural network weights representing these properties [S1, S2].

The rendering process $I_{\text{render}}(\theta)$ is governed by the radiative transfer equation (RTE) or the rendering equation, which relates incoming radiance, scattering, absorption, and emission [S1, S2]. The key differentiator is the computation of the gradient $\nabla_\theta \mathcal{L}$:
1. **Differentiable Simulation:** Gradients are propagated through a differentiable forward renderer, which may involve differentiable path tracing, adjoint derivatives, or direct minimization of the rendering equation residual [G].
2. **Physical Priors:** The representation $\theta$ is constrained to physical quantities (e.g., non-negative density, energy-conserving BRDFs) or neural fields that explicitly model these quantities [S1, S2].
3. **Optimization:** Parameters are updated using gradient-based optimizers [G].

## Subtopics

### [Volumetric Inverse Rendering with Differentiable Path Tracing](1523-volumetric-inverse-rendering-with-differentiable-path-tracin.md)
Optimizes a 3D volume density grid using differentiable path tracing with path replay backpropagation. It differs from neural field approaches by operating on physical grid-based parameters, allowing re-rendering under novel illumination. Choose this when explicit volumetric density reconstruction is required and novel view synthesis under different lighting is needed.

### [Inverse Rendering with Adjoint Derivatives](5520-inverse-rendering-with-adjoint-derivatives.md)
Estimates optical properties using adjoint derivatives to compute gradients via reverse-mode automatic differentiation. It distinguishes itself by propagating gradients through refractive interfaces and complex scattering events, enabling the optimization of geometric parameters like lens heightfields where detached gradients fail. Choose this for high-precision estimation of geometric and optical parameters in transparent or scattering media.

### [Neural Radiosity](6755-neural-radiosity.md)
Solves the rendering equation by representing outgoing radiance as a neural network and optimizing its parameters to minimize the residual between the LHS and RHS of the equation. It addresses the computational expense of global illumination by replacing explicit light transport simulation with self-supervised learning. Unlike adjoint methods, it avoids storing per-bounce paths or performing full differentiable path tracing during optimization. Choose this for solving global illumination problems in complex scenes without explicit light transport simulation.

### [NeRV (Neural Reflectance and Visibility Fields)](10246-nerv-neural-reflectance-and-visibility-fields.md)
Produces a relightable 3D representation from images under known, unconstrained lighting by training a neural visibility field to approximate visibility and termination depth. It solves the intractability of brute-force visibility queries in neural volumetric representations, reducing complexity from quadratic to linear for direct lighting. Unlike siblings relying on discrete structures, it uses neural fields for visibility. Choose this for relightable scene reconstruction from unconstrained lighting conditions.

### [Inverse Rendering with Exponential Phase Function](18392-inverse-rendering-with-exponential-phase-function.md)
Estimates scattering parameters of a homogeneous translucent slab using a physics-based differentiable renderer and a three-degree exponential phase function. It focuses on analytical parameter estimation for specific slab geometries rather than general scene reconstruction. It relies on explicit physical priors rather than neural field representations. Choose this for precise material parameter estimation in controlled slab geometries.

### Reflectance Fields
- **Definition:** A 3D representation for inverse rendering where the scene is represented as a field of volume density, surface normals, and Bidirectional Reflectance Distribution Functions (BRDFs) [S1].
- **Steps:** Augment NeRF with an additional MLP to model lighting; model BRDFs with spherical Gaussians; incorporate SDF-based representation; introduce regularization to stabilize normals from NeRF's foggy geometry [S1].
- **Pitfall:** These methods suffer from extremely time-consuming optimization and slow rendering speed [S1].

### Light Reconstruction
- **Definition:** Optimizes environmental illumination instead of volume properties to match desired volume appearance. Volume properties (emission, albedo, extinction) are assumed spatially varying but fixed during this optimization [S2].

## Background
Inverse rendering and optical properties methods originated from the need to recover physical scene parameters from images. Recent work has adapted inverse rendering to neural fields and 3D Gaussian Splatting (3DGS) [S1]. In neural field representations, the scene is modeled as a field of volume density, surface normals, and BRDFs, often augmented with additional MLPs for lighting and regularized for stability [S1]. For volumetric scenes, methods also explore optimizing environmental illumination to match desired appearances while keeping volume properties fixed, leveraging the linearity of light transport [S2]. These approaches continue to evolve with 3DGS-based methods achieving rapid convergence, though neural field methods still face challenges with optimization time and rendering speed [S1].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S2] Property and Lighting Manipulations for Static Volume Stylization Using a Painting Metaphor, https://doi.org/10.1109/TVCG.2014.13, fetched 2026-10-26
