# Rasterization and Hardware Primitives


## Overview
This family encompasses methods that render isosurfaces by projecting volume elements or derived geometric primitives onto the screen using standard graphics hardware rasterization pipelines, rather than marching rays through the volume data [G]. It solves the problem of efficient visibility determination and shading for implicit surfaces by leveraging fixed-function or programmable GPU hardware for depth testing, alpha testing, and fragment processing [G]. What sets this family apart from sibling methods like [Algebraic Surface Raycasting](1601-algebraic-surface-raycasting.md) or [Direct Surface Rendering with Intersection Buffer](2211-direct-surface-rendering-with-intersection-buffer.md) is the avoidance of explicit ray-volume intersection logic in favor of hardware-accelerated primitive rasterization, often using clever buffer manipulations (stencil, alpha) to handle occlusion and opacity without explicit mesh generation or sorting [G].

## Shared principles

## Subtopics

### [Multiple Flat Shaded Opaque Isosurfaces](1498-multiple-flat-shaded-opaque-isosurfaces.md)
This method renders multiple flat-shaded opaque isosurfaces from an unstructured tetrahedral mesh without requiring explicit visibility sorting of the cells. It uses a texture map to identify isosurface fragments and combines the OpenGL alpha test with the z-test to guarantee correct occlusion without sorting. Unlike [Upson-Keller Polygon Method](2041-upson-keller-polygon-method.md), which relies on polygonal approximations, this approach operates directly on the tetrahedral faces using hardware-accelerated fragment processing.

### [Upson-Keller Polygon Method](2041-upson-keller-polygon-method.md)
The Upson-Keller Polygon Method is an early image-order volume rendering technique that rasterizes intersection polygons derived from volume elements to extract isosurfaces, leveraging fixed-function graphics hardware features such as alpha testing and stencil buffers. It distinguishes itself from sibling methods by avoiding explicit mesh generation or programmable shaders, instead relying on hardware-accelerated depth and stencil operations to resolve visibility and opacity through a two-pass process.

### [OpenGL Point Rendering for Isosurfaces](8433-opengl-point-rendering-for-isosurfaces.md)
This method renders isosurfaces by projecting volume elements as point primitives (`GL_POINTS`) onto the screen, where points are rasterized as discs. It is distinguished from sibling methods by its use of single-vertex primitives, which eliminates backface culling and causes overlap, making it prone to fill-rate limitations but offering lower geometry pipeline requirements.

### [Parallax Occlusion Mapping](9926-parallax-occlusion-mapping.md)
Parallax Occlusion Mapping (POM) is a technique performed after rasterizing brick bounding boxes to reveal Signed Distance Field (SDF) iso-surfaces within each brick, providing depth detail without the computational cost of full raymarching. In the context of the Voxel Displacement Renderer, it is a real-time rendering method that applies voxel-scale surface details to conventional low-poly triangle meshes using displacement maps, producing a retro 3D aesthetic without converting the entire scene into a voxel grid. Unlike conventional displacement mapping, which struggles with hard edges and requires high polygon counts, this method produces voxel-like results even along sharp edges of the original mesh. It differs from standard POM by physically changing the silhouette and geometry, thereby avoiding the illusion breakdown at object edges that plagues texture-based parallax techniques. It also avoids the high-curvature struggles of shell mapping and the hard-edge limitations of multiple flat shaded opaque isosurfaces [1498-multiple-flat-shaded-opaque-isosurfaces.md].

### [Differentiable Bitmap Splatting](13624-differentiable-bitmap-splatting.md)
Differentiable Bitmap Splatting (DiffBMP) is a scalable rendering engine that optimizes the position, rotation, scale, color, and opacity of thousands of bitmap primitives by computing exact gradients via custom CUDA kernels. It distinguishes itself from vector-based differentiable renderers (e.g., DiffVG) by supporting raster image primitives and from prior bitmap methods by enabling full differentiability and parallel optimization of diverse, non-repetitive patterns.

### [Screen-Space Feature Buffer Rasterization & Convolution Shader](24135-screen-space-feature-buffer-rasterization-convolution-shader.md)
This method synthesizes view-dependent RGB frames in real-time by rasterizing mesh-attached features into screen-space buffers and applying learned convolution weights via fragment shaders. It differs from sibling methods by replacing explicit ray-marching or geometric intersection logic with a two-pass CNN inference pipeline that operates directly on rasterized feature textures, leveraging hardware rasterization for visibility and a shader-based CNN for shading.

### Hardware Rasterization
- **Definition**: Replaces the CUDA software rasterizer with a GPU hardware rasterizer to separate pipeline overhead from primitive efficiency [S1, unofficial].
- **Step**: Port the rendering pipeline to Vulkan; sort surfels globally instead of per tile; draw each primitive as a quad through the graphics pipeline [S1, unofficial].
- **Pitfall**: Quality-wise, the GPU hardware rasterizer matches the CUDA software rasterizer on all 13 scenes, with at most 0.05 dB and 0.0007 LPIPS deviation [S1, unofficial].
- **Number**: Mean frame rates rise to 2698, 3016, and 4413 FPS on Mip-NeRF 360, Tanks & Temples, and Deep Blending, respectively, representing a 1.8× speedup over the CUDA implementation [S1, unofficial]. 77% of fragments generated by the hardware rasterizer survive support and opacity tests on average (53–86% across 13 scenes), compared to 17% for software tile evaluation [S1, unofficial].

### Analytic Wavelet Rasterization (Haar)
- **Definition**: A method for analytically calculating antialiased rasterization of oriented triangle meshes using wavelets, specifically the Haar basis, which is equivalent to performing a box-filter on the rasterized image [S2, unofficial].
- **Step**: Calculate wavelet coefficients by using the divergence theorem to relate the integral over the triangle mesh to the integral over the boundary of the mesh, because wavelet coefficients are non-zero only where the boundary intersects the basis function [S2, unofficial].
- **Formula**: Indicator function for object interior $M$: $\chi_M(p) = 1$ if $p \in M$, else $0$ [S2, unofficial]. Haar scaling function: $\phi(t) = 1$ if $0 \leq t < 1$, else $0$ [S2, unofficial]. Haar basis function: $\psi(t) = \phi(2t) - \phi(2t - 1)$ [S2, unofficial].
- **Pitfall**: Integrating over the domain of a triangle mesh is difficult; handled by using the divergence theorem to convert surface integrals to boundary integrals [S2, unofficial].

### Real-time multiview synthesis via radiance manifolds
- **Definition**: A rendering technique for GRAM-generated objects that achieves real-time free-view rendering by pre-extracting surface manifolds and storing radiance on them, then rasterizing the resulting mesh [S3].
- **Step**: Pre-extract the surface manifolds using marching cubes [37]. Store the radiance on the extracted surface manifolds [S3]. Render the mesh using an efficient mesh rasterizer [33] to achieve real-time performance [S3].
- **Parameter**: Performance metric: 180 FPS achieved for free-view rendering of $256^2$ images on a Nvidia Tesla V100 GPU [S3].
- **Pitfall**: Under constrained sampling budgets, shared surfaces across the whole class can cause artifacts and limit the method to object categories sharing similar geometry [S3].

## Background
The use of hardware rasterization for volume isosurfaces dates back to the early days of 3D graphics, where fixed-function pipelines were exploited to perform complex visibility calculations without CPU intervention [G]. Modern variations, such as Differentiable Bitmap Splatting [S1, unofficial] and Screen-Space Feature Buffer Rasterization [S1, unofficial], leverage programmable shaders and CUDA to extend these concepts to differentiable rendering and neural synthesis, while methods like Hardware Rasterization [S1, unofficial] focus on optimizing the throughput of surfel-based representations.

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S3] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27
