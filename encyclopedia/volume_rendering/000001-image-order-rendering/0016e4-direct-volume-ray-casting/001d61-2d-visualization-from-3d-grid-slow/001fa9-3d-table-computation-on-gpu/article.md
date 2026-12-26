# 3D Table Computation on GPU

Also called: 3D Texture Lookup Volume Rendering, GPU-based 3D Texture Volume Rendering

## Overview
This method computes a 3D pre-integration table for volume rendering by rasterizing 2D slices on the GPU, where each pixel represents a specific triplet of scalar values along a ray [S1]. It solves the problem of efficiently evaluating the volume rendering integral for transfer functions defined on 8-bit scalar domains by pre-computing the integration results into a texture [S1]. It is distinguished from its parent method, [2D Visualization from 3D Grid (Slow)](1507-2d-visualization-from-3d-grid-slow.md), by utilizing GPU rasterization and pre-integration to accelerate the evaluation of the volume rendering equation, rather than performing per-ray sampling in software or on the CPU [S1].

## How it works
**Inputs and Outputs:**
- Input: A transfer function mapping scalar values to color and opacity, defined on an 8-bit domain [S1].
- Output: A 3D texture (pre-integration table) of size $256 \times 256 \times 256$ [S1].

**Data Structures:**
- **Pre-integration Table:** A 3D texture with dimensions $256 \times 256 \times 256$ [S1]. Each texel stores the accumulated color and opacity for a ray segment traversing a specific scalar triplet [S1].
- **Viewport:** $256 \times 256$ pixels [S1].
- **Projection:** Orthogonal projection matrix [S1].

**Algorithm Steps:**
1. **Setup:** Configure an orthogonal projection matrix and a viewport of size $256 \times 256$ [S1]. Initialize the 3D texture for the pre-integration table [S1].
2. **Slice Rendering Loop:** For each depth index $k$ from 0 to 255 (representing the back sample $s_b$):
   a. Set a uniform variable in the fragment shader to the current back sample value $s_b = k$ [S1].
   b. Render a quadrilateral parallel to the projection plane, filling the viewport [S1].
   c. **Fragment Shader Execution:** For each pixel $(x, y)$ in the viewport:
      i. Map screen coordinates to scalar values: $s_f = x$ (front sample), $s_m = y$ (middle sample) [S1].
      ii. Determine the coefficients $A, B, C$ for the second-order polynomial approximation according to equation (2) in the source [S1].
      iii. Initialize accumulated color and accumulated opacity to zero [G].
      iv. Iterate a fixed number of steps over the interval $[0, 1]$ [S1]. For each step $t$:
          1. Compute the scalar value $s$ at the current step using Horner's rule: $s = (A \cdot t + B) \cdot t + C$ [S1].
          2. Fetch the color $c(s)$ and opacity $\alpha(s)$ from the transfer function for scalar $s$ [S1].
          3. Composite the result using a back-to-front algorithm with the previous accumulated color and opacity [S1].
      v. Write the final accumulated color and opacity to the frame buffer [S1].
   d. Perform a copy-to-texture operation to store the rendered 2D slice into the $k$-th slice of the 3D pre-integration table [S1].

**Parameters:**
- **Number of Iterations:** User-defined [S1]. Determines the quality of the pre-integration [S1].
- **Scalar Domain:** 8-bit [S1].

**Edge Cases and Pitfalls:**
- **Precision:** Accumulation is performed in floating-point registers to maintain precision during compositing [S1].
- **Polynomial Approximation:** The method relies on a second-order polynomial approximation for the transfer function integration [S1].
- **Coordinate Mapping:** Screen coordinates map directly to front and middle sample values, while the back sample is controlled via a uniform variable [S1].

## Subtopics

### [3D Table Animation](2531-3d-table-animation.md)
3D Table Animation is a method for controlling the movement and shape of volumetric gases by storing control values in a 3D table surrounding the gas volume in world space. It solves the problem of directing gas flow by interpolating values from lattice points to determine sample-specific control parameters. It is distinguished from its parent method, [3D Table Computation on GPU](2083-3d-table-computation-on-gpu.md), by its specific application to gas animation via functional flow fields and vector fields, rather than general volume shadowing or density computation.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method leverages GPU parallelism for rasterization and compositing [G]. The fixed iteration count and polynomial evaluation allow for efficient shader execution [S1].
- **Strengths:** Pre-computation enables fast rendering during the final volume rendering pass by replacing integration with texture lookups [G].
- **Limitations:** The method is restricted to 8-bit scalar domains and second-order polynomial approximations [S1]. Quality depends on the user-defined iteration count [S1].

## Background
This method is described in the paper "Second Order Pre-Integrated Volume Rendering" [S1]. It builds on the concept of pre-integrated volume rendering, adapting it for GPU implementation using rasterization techniques [S1]. The approach was presented at PacificVis 2008 [S1].

## Sources
[S1] Second Order Pre-Integrated Volume Rendering, https://people.freedesktop.org/~marcheu/pacificvis08.pdf, fetched 2026-10-29
