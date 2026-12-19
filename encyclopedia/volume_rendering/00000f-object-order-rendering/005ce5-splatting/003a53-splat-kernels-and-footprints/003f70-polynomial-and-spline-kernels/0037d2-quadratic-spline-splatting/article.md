# Quadratic Spline Splatting

Also called: Max, Crawfis and Max, Quadratic Spline Splatting (Max

## Overview
Quadratic Spline Splatting replaces the standard Gaussian reconstruction kernel with a quadratic spline function to improve rendering accuracy, particularly under perspective projection [S1, unofficial]. It builds on [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md) by using a piecewise quadratic analytic weight function instead of an exponential Gaussian, maintaining compact support for exact footprint culling [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume data (voxels), camera parameters (view matrix, projection matrix), and kernel parameters [G].
- Output: A 2D raster image [G].

**Data Structures:**
- Voxel: Contains 3D position $(x, y, z)$, density $\rho$, and color $(r, g, b)$ [G].
- Splat Footprint: Defined by the projected kernel support radius $R$ on the screen plane [G].

**Method:**
1. **Projection:** Transform each voxel's 3D position into screen space $(u, v)$ using the view and projection matrices [G]. Calculate the projected footprint size based on depth and camera frustum [G].
2. **Kernel Definition:** Define the weight function $W(r)$ using a quadratic spline function dependent on the distance $r$ from the splat center [S1, unofficial]. The kernel has compact support, meaning $W(r) = 0$ for $r > R$, where $R$ is the support radius [G].
3. **Footprint Calculation:** Determine the 2D footprint of the splat on the screen [G]. For perspective projection, the footprint shape is mapped to a circular or elliptical generic shape for efficient processing [S1, unofficial].
4. **Rasterization:** For each pixel within the footprint, calculate the distance $r$ from the pixel center to the voxel's projected center [G]. Evaluate $W(r)$ to determine the contribution weight [S1, unofficial].
5. **Compositing:** Accumulate the weighted color and density of the splat into the pixel buffer using standard front-to-back alpha compositing [G]:
   $$ C_{out} = C_{in} + W \cdot \rho \cdot C_{voxel} \cdot (1 - A_{in}) $$
   $$ A_{out} = A_{in} + W \cdot \rho \cdot (1 - A_{in}) $$
   where $C$ is color, $A$ is accumulated alpha, and $\rho$ is voxel density [G].

**Parameters:**
- Support Radius $R$: Not given in the sources [G].
- Optimization Conditions: The source mentions the spline is "optimized for certain conditions" but does not specify them [S1, unofficial].

**Edge Cases:**
- **Boundary Handling:** Pixels near the edge of the screen or outside the support radius must be correctly culled to avoid artifacts [G].

## Subtopics

### [Smoothness Splines](9886-smoothness-splines.md)
Smoothness Splines (SS) is a scattered data approximation method for recovering volume rendered images from sparse pixel measurements by finding a smooth solution in a shift-invariant spline space. It minimizes a least-squares norm that penalizes non-smooth solutions using the second-order Beppo-Levi seminorm, distinguishing it from compressed sensing methods that rely on sparsity in wavelet or gradient domains. SS is more resilient to missing information and computationally less expensive than compressed sensing pursuit strategies.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Performance:** The source notes that other kernel types can generate higher quality images than Gaussians [S1, unofficial]. It does not provide specific performance benchmarks or hardware details [S1, unofficial].
- **Strengths:** Improved accuracy with perspective projection compared to Gaussian kernels [S1, unofficial].
- **Limitations:** The source states the spline is "optimized for certain conditions" but does not specify them, making direct performance comparison difficult [S1, unofficial].

## Background
Quadratic Spline Splatting was proposed by Max and Crawfis and Max as an alternative to the widely used Gaussian reconstruction kernel [S1, unofficial]. The method was introduced to address accuracy issues, particularly in perspective projection scenarios [S1, unofficial]. It is part of the broader family of splatting techniques that use analytic kernels for volume rendering [S1, unofficial].

## Sources
[S1] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
