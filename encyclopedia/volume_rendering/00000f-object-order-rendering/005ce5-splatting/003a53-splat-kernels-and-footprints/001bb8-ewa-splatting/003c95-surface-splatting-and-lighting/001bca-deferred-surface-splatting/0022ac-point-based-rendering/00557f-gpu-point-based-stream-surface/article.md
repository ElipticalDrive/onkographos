# GPU Point-Based Stream Surface
Also called: Schafhitzel's Point-Based Method
## Overview
GPU Point-Based Stream Surface is a method for visualizing integral surfaces in vector fields by advecting a dense set of particles and rendering them directly as point primitives, bypassing explicit mesh generation [S1]. It distinguishes itself from sibling methods like [Iso-splatting](12054-iso-splatting.md) by relying on particle advection and point-based rendering techniques rather than implicit surface extraction, enabling interactive speeds for large datasets [S1].
## How it works
**Inputs and Outputs:**
**Data Structures:**
**Steps:**
1. Advect a very dense set of particles at interactive speeds [S1].
2. Render the particles using point-based rendering techniques [S1].
**Formulas:**
**Parameters:** Particle density is described as "very dense" [S1].
**Edge Cases and Pitfalls:**
## Subtopics

### [Texture Acquisition for Point-Based Objects](25052-texture-acquisition-for-point-based-objects.md)
Pre-computes texture coefficients to define a continuous texture function for point-sampled geometry, optimizing for $L_2$ error minimization to yield sharper approximations during magnification compared to standard EWA filtering.

## Operating characteristics
- **Performance:** The method enables interactive speeds for large CFD datasets due to GPU-based parallel processing [S1].
- **Time Complexity:**
- **Memory Complexity:**
- **Strengths:** It requires no explicit mesh generation and is suitable for real-time visualization [S1].
- **Limitations:** It requires very dense particle sets for a smooth appearance [S1].
- **When to Use:** It is used for real-time visualization of stream surfaces in large vector fields where explicit mesh generation is too slow or complex [S1].
- **When Not to Use:**
## Background
The method was presented by Schafhitzel et al. [S1] using a GPU-based approach. It is part of a broader paradigm of point-based rendering that avoids explicit mesh representations by using dense particle sets [S1]. This approach allows for incremental time line approximation schemes, keeping particle integration localized in time, which is particularly useful for time-varying CFD datasets [S1].
## Sources
[S1] IRIS: Illustrative Rendering for Integral Surfaces, https://doi.org/10.1109/tvcg.2010.173, fetched 2026-10-27
