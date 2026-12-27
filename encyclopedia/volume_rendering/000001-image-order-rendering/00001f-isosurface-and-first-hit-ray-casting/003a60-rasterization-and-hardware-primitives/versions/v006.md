# Rasterization and Hardware Primitives
## Overview
This family covers methods that render isosurfaces and surface features by projecting volume elements or mesh primitives directly onto the screen using hardware rasterization, bypassing explicit per-pixel ray marching [G]. Unlike sibling methods that compute intersections via ray traversal or algebraic solvers, these techniques rely on the graphics pipeline's fixed-function or programmable rasterization stages to resolve visibility, depth, and shading [G].
## Shared principles
Builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md).
## Subtopics

### [Multiple Flat Shaded Opaque Isosurfaces](1498-multiple-flat-shaded-opaque-isosurfaces.md)
This method renders multiple flat-shaded opaque isosurfaces from an unstructured tetrahedral mesh without requiring explicit visibility sorting of the cells. It uses a texture map to identify isosurface fragments and combines the OpenGL alpha test with the z-test to guarantee correct occlusion without sorting. Unlike [Upson-Keller Polygon Method](2041-upson-keller-polygon-method.md), which relies on polygonal approximations, this approach operates directly on the tetrahedral faces using hardware-accelerated fragment processing.

### [Upson-Keller Polygon Method](2041-upson-keller-polygon-method.md)
The Upson-Keller Polygon Method is an early image-order volume rendering technique that rasterizes intersection polygons derived from volume elements to extract isosurfaces, leveraging fixed-function graphics hardware features such as alpha testing and stencil buffers. It distinguishes itself from sibling methods by avoiding explicit mesh generation or programmable shaders, instead relying on hardware-accelerated depth and stencil operations to resolve visibility and opacity through a two-pass process.

### [OpenGL Point Rendering for Isosurfaces](8433-opengl-point-rendering-for-isosurfaces.md)
This method renders isosurfaces by projecting volume elements as point primitives (`GL_POINTS`) onto the screen, where points are rasterized as discs. It is distinguished from sibling methods by its use of single-vertex primitives, which eliminates backface culling and causes overlap, making it prone to fill-rate limitations but offering lower geometry pipeline requirements.

### [Parallax Occlusion Mapping](9926-parallax-occlusion-mapping.md)
Parallax Occlusion Mapping (POM) is a technique used to reveal Signed Distance Field (SDF) iso-surfaces within rasterized brick bounding boxes, providing depth detail without the computational cost of full raymarching. In the context of the Voxel Displacement Renderer, it is a real-time rendering method that applies voxel-scale surface details to conventional low-poly triangle meshes using displacement maps, producing a retro 3D aesthetic without converting the entire scene into a voxel grid. Unlike conventional displacement mapping, which struggles with hard edges and requires high polygon counts, this method produces voxel-like results even along sharp edges of the original mesh. It differs from standard POM by physically changing the silhouette and geometry, thereby avoiding the illusion breakdown at object edges that plagues texture-based parallax techniques.

### [Differentiable Bitmap Splatting](13624-differentiable-bitmap-splatting.md)
Differentiable Bitmap Splatting (DiffBMP) is a scalable rendering engine that optimizes the position, rotation, scale, color, and opacity of thousands of bitmap primitives by computing exact gradients via custom CUDA kernels. It distinguishes itself from vector-based differentiable renderers (e.g., DiffVG) by supporting raster image primitives and from prior bitmap methods by enabling full differentiability and parallel optimization of diverse, non-repetitive patterns.

### [Screen-Space Feature Buffer Rasterization & Convolution Shader](24135-screen-space-feature-buffer-rasterization-convolution-shader.md)
This method synthesizes view-dependent RGB frames in real-time by rasterizing mesh-attached features into screen-space buffers and applying learned convolution weights via fragment shaders. It differs from sibling methods by replacing explicit ray-marching or geometric intersection logic with a two-pass CNN inference pipeline that operates directly on rasterized feature textures, leveraging hardware rasterization for visibility and a shader-based CNN for shading.

### Hardware Rasterization
- **Definition**: Replaces the CUDA software rasterizer with a GPU hardware rasterizer to separate pipeline overhead from primitive efficiency [S1, unofficial].
- **Step**: Port the rendering pipeline to Vulkan; sort surfels globally instead of per tile; draw each primitive as a quad through the graphics pipeline [S1, unofficial].
- **Pitfall**: Quality-wise, the GPU hardware rasterizer matches the CUDA software rasterizer on all 13 scenes, with at most 0.05 dB and 0.0007 LPIPS deviation [S1, unofficial].
- **Metrics**: Mean frame rates rise to 2698, 3016, and 4413 FPS on Mip-NeRF 360, Tanks & Temples, and Deep Blending, respectively, representing a 1.8× speedup over the CUDA implementation [S1, unofficial]. 77% of fragments generated by the hardware rasterizer survive support and opacity tests on average (53–86% across 13 scenes), compared to 17% for software tile evaluation [S1, unofficial].

### Analytic Wavelet Rasterization (Haar)
- **Definition**: A method for analytically calculating antialiased rasterization of oriented triangle meshes using wavelets, specifically the Haar basis, which is equivalent to performing a box-filter on the rasterized image [S2, unofficial].
- **Step**: Calculate wavelet coefficients by using the divergence theorem to relate the integral over the triangle mesh to the integral over the boundary of the mesh, because wavelet coefficients are non-zero only where the boundary intersects the basis function [S2, unofficial].
- **Formula**: Indicator function for object interior $M$: $\chi_M(p) = 1$ if $p \in M$, else $0$ [S2, unofficial]. Haar scaling function: $\phi(t) = 1$ if $0 \leq t < 1$, else $0$ [S2, unofficial]. Haar basis function: $\psi(t) = \phi(2t) - \phi(2t - 1)$ [S2, unofficial].
- **Pitfall**: Integrating over the domain of a triangle mesh is difficult; handled by using the divergence theorem to convert surface integrals to boundary integrals [S2, unofficial].

## Background
The Upson-Keller method rasterizes intersection polygons derived from volume elements to extract isosurfaces, leveraging fixed-function graphics hardware features such as alpha testing and stencil buffers [S2, unofficial]. The use of point primitives for isosurfaces was explored to reduce geometry pipeline overhead, though it introduced fill-rate bottlenecks [S1, unofficial]. More recently, techniques like Differentiable Bitmap Splatting and Screen-Space Feature Buffer Rasterization have adapted rasterization principles for differentiable rendering and neural rendering pipelines, respectively [G]. Analytic wavelet rasterization provides a mathematical foundation for antialiased rasterization of triangle meshes, linking geometric boundaries to frequency domain representations [S2, unofficial]. Hardware rasterization variants replace software tile evaluation with Vulkan pipelines to sort surfels globally, achieving significant frame rate improvements [S1, unofficial].
## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
