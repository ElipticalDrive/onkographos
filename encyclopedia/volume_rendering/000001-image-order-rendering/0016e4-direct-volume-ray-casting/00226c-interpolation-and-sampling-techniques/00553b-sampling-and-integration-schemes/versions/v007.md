# Sampling and Integration Schemes

Also called: Numerical Integration for Volume Rendering

## Overview
Sampling and Integration Schemes define the mathematical methods for approximating the continuous volume rendering integral along a ray, converting discrete or geometric data into pixel color [G]. This family solves the problem of accurately computing light transport (emission, absorption, and scattering) while managing computational cost and visual artifacts such as aliasing or noise [G]. It distinguishes itself from sibling methods like [Interpolation Methods](10526-interpolation-methods.md) by focusing on the quadrature of the optical depth and radiance accumulation rather than the spatial reconstruction of the scalar field itself [G].

## Shared principles
All methods in this family approximate the volume rendering equation, typically expressed as:
$$
C(\mathbf{p}) = \int_{t_{near}}^{t_{far}} \sigma_t(t) \mathbf{L}(t) e^{-\int_{t_{near}}^t \sigma_t(s) ds} dt
$$
where $\sigma_t$ is the extinction coefficient and $\mathbf{L}$ is the emitted or scattered radiance [G]. The core mechanism involves:
1. **Discretization**: Dividing the ray segment $[t_{near}, t_{far}]$ into sub-intervals or stochastic samples [G].
2. **Quadrature**: Applying a numerical integration rule (e.g., Trapezoidal, Simpson's) or stochastic estimator (Monte Carlo) to approximate the integral [G].
3. **Attenuation Handling**: Correctly computing the transmittance $T(t) = e^{-\int \sigma_t}$ to account for self-shadowing within the segment [G].

## Subtopics

### [Monte Carlo Volume Rendering](2060-monte-carlo-volume-rendering.md)
Uses stochastic sampling (exponential distance sampling, null-collision) to estimate radiance, avoiding uniform grid artifacts and handling complex participating media [G]. Choose when dealing with heterogeneous media or when deterministic sampling causes aliasing [G].

### [Ray Traversal and Integration Schemes](8341-ray-traversal-and-integration-schemes.md)
Traverses unstructured geometric primitives (polyhedra) using a VSBUFFER and integrates using barycentric interpolation and the trapezoidal rule [G]. Choose for unstructured volumetric data where grid-based marching is inefficient [G].

### [Pre-integration and Approximation Methods](12352-pre-integration-and-approximation-methods.md)
Pre-computes cumulative integral functions into lookup tables to analytically integrate non-linear transfer functions over linear scalar segments [G]. Choose to accelerate rendering with high-frequency transfer functions and coarse sampling [G].

### [Order-Dependent Sampling Strategies](16277-order-dependent-sampling-strategies.md)
Resolves illumination order-dependence through iterative processing or precomputation to ensure correct accumulation of light transport [G]. Choose when standard sampling order leads to incorrect lighting in complex volumetric scenes [G].

### [Simpson's Rule Integration](23099-simpson-s-rule-integration.md)
Applies Simpson's rule to approximate the extinction integral along rays in particle-based rendering, reducing aliasing compared to Taylor series methods [G]. Choose for particle-based volumes where high accuracy is needed with few samples [G].

## Background
The foundation of volume rendering integration lies in the work of [Pre-integration and Approximation Methods](12352-pre-integration-and-approximation-methods.md), which introduced pre-integration to handle non-linear transfer functions [G]. Unstructured volume rendering techniques, such as those using VSBUFFERs, are detailed in [Ray Traversal and Integration Schemes](8341-ray-traversal-and-integration-schemes.md) to handle unstructured grids efficiently [G]. Monte Carlo methods for participating media are covered in [Monte Carlo Volume Rendering](2060-monte-carlo-volume-rendering.md) [G]. Simpson's rule applications in particle rendering address specific aliasing issues in sparse volumetric data, as described in [Simpson's Rule Integration](23099-simpson-s-rule-integration.md) [G].

## Sources
