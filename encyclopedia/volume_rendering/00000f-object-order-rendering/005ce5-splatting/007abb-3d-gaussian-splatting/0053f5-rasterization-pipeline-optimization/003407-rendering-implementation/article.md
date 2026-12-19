# Rendering Implementation

Also called: CPU-Sorted Instanced Rendering, TBO-Based Gaussian Rasterization

## Overview
This method renders trained 3D Gaussian Splatting scenes by projecting 3D Gaussian distributions into 2D screen-space quads, sorting them by camera-space depth on the CPU, and compositing them using hardware-instanced drawing with standard alpha blending [G]. It solves the problem of visualizing large-scale, photorealistic radiance fields on general-purpose hardware (including mobile and web) without requiring specialized GPU compute shaders or tile-based rasterization [G]. It sets itself apart from its sibling [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by performing the expensive depth sorting on the CPU rather than the GPU, and from [Gaussian Splat Rendering (Screen-Space Quad)](2075-gaussian-splat-rendering-screen-space-quad.md) by explicitly defining the instanced draw call and texture buffer object (TBO) architecture required for high-performance rendering [G].

## Shared principles
This method builds on [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md). It shares the core mechanism of projecting 3D Gaussians to 2D quads and rendering via alpha blending [G]. Key shared principles include:
1. **Projection:** Mapping 3D Gaussian parameters to 2D screen space using the Jacobian of the projective transformation [G].
2. **Culling and Binning:** Computing axis-aligned bounding boxes (AABB) for each projected Gaussian [G].
3. **Sorting:** Sorting Gaussians within each tile by their camera-space depth ($z$) to ensure correct front-to-back compositing [G].
4. **Rasterization:** Iterating through the sorted Gaussians for each pixel in the tile and updating the color and transmittance buffers via alpha compositing [G].

## Subtopics

### [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md)
Renders scenes by sorting splats on the CPU and using instanced draws. Chose for general-purpose hardware compatibility.

## Background
Originating from the 3D Gaussian Splatting framework, this implementation approach was developed to enable real-time rendering on standard graphics APIs (OpenGL/Vulkan) without relying on custom compute shaders [G]. It is widely used in web-based viewers and mobile applications where GPU compute support may be limited or inconsistent [G].

## Sources
Not given in the sources.
