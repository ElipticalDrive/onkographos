# Surface Splatting and Lighting


## Overview
Surface Splatting and Lighting is a family of rendering techniques that represent 3D geometry as unstructured point clouds (surfels), where each point carries position, normal, and color attributes [G]. It solves the problem of rendering continuous, shaded surfaces from sparse or irregular samples without requiring explicit mesh connectivity or topological reconstruction [G]. Unlike standard point rendering which produces aliased dots, surface splatting projects each point as a spatially extended kernel (splat) that covers the surface area, enabling per-pixel shading and antialiasing [G]. It sets itself apart from volume splatting by operating on surface-attached kernels rather than volumetric density fields, and from mesh rendering by avoiding the overhead of mesh generation and maintenance [G].

## Shared principles
The family shares the following core mechanism:
1. **Surfel Representation:** Each sample $p_i$ is defined by position $\mathbf{p}_i$, normal $\mathbf{n}_i$, and color $\mathbf{c}_i$ [G].
2. **Kernel Projection:** Each surfel is projected into screen space as an elliptical footprint. The shape is determined by the Jacobian of the projection mapping applied to the local tangent plane basis [G].
3. **Rasterization:** The footprints are rasterized as point sprites or quads. A low-pass filter (typically Gaussian) is applied to suppress aliasing [G].
4. **Accumulation:** Overlapping splats are accumulated in screen space. This can be done via alpha blending, depth peeling, or deferred G-buffer accumulation [G].
5. **Lighting:** Illumination is computed per-pixel using the interpolated or reconstructed normal field within the splat, enabling Phong or similar shading models without surface connectivity [G].

## Subtopics

### [Deferred Surface Splatting](1072-deferred-surface-splatting.md)
Uses a deferred rendering pipeline with G-buffers to accumulate depth, normals, and color separately, allowing flexible screen-space shading. Best for complex lighting scenarios where geometry is static.

### [Phong Splatting](2802-phong-splatting.md)
Assigns a linearly varying normal field to each elliptical splat, enabling per-pixel Phong shading. Best for high-quality visual appearance with smooth shading on point clouds.

### [EWA Surface Splatting](8199-ewa-surface-splatting.md)
Uses Elliptical Weighted Average (EWA) filtering for high-quality antialiasing and hole-free reconstruction. Best for general-purpose high-fidelity point rendering.

### [Differentiable Surface Splatting](18910-differentiable-surface-splatting.md)
Supports backward rendering to compute gradients for optimization. Best for 3D reconstruction and editing tasks where differentiability is required.

### [Object Space EWA Surface Splatting with Per-Surfel Normalization](23913-object-space-ewa-surface-splatting-with-per-surfel-normaliza.md)
Performs EWA filtering in object space with pre-computed normalization weights. Best for hardware-accelerated rendering on older GPUs where per-pixel normalization is too expensive.

## Background
Surface splatting was introduced by Zwicker et al. in 2001 as "Surface Splatting" [G]. It extended Heckbert's EWA texture filtering to 3D point-sampled surfaces [EWA Surface Splatting](8199-ewa-surface-splatting.md). The method was developed to address the limitations of point-based rendering, specifically aliasing and transparency artifacts, by treating points as surface elements with spatial extent [G]. It has been widely used in point-based graphics, 3D reconstruction, and real-time rendering of large datasets [G].

## Sources
