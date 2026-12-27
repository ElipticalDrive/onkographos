# Image-order rendering
## Overview
Image-order rendering synthesizes a 2D image from 3D volumetric data by casting a ray through each pixel and integrating optical properties along the ray path. It solves the problem of visualizing semi-transparent, complex internal structures without converting the data into explicit surface geometry, allowing all voxels to potentially contribute to the final image. Unlike [Object-order rendering](22-object-order-rendering.md), which processes data elements and projects them onto the image plane, image-order rendering ensures one output sample per pixel by casting rays from the camera, inherently handling occlusion and transparency through integration.

## Shared principles
All image-order methods share the fundamental loop structure: for each pixel $(u, v)$ in the image plane, a viewing ray $r(t) = \mathbf{o} + t\mathbf{d}$ is defined, intersected with the volume domain, and sampled/composited along its path [G]. The ray origin $\mathbf{o}$ and direction $\mathbf{d}$ are derived from the camera projection matrix and pixel coordinates [G]. The traversal order is determined by the pixel's position in the image plane [G].

The core computational mechanism involves sequential stages applied to each sample point along the ray [G]:
1. **Sampling/Reconstruction**: The continuous scalar field $V(\mathbf{p})$ is approximated at the ray sample position $\mathbf{p}$ using interpolation of discrete voxel values [G]. Common methods include trilinear interpolation [G] or higher-order splines [G].
2. **Classification (Transfer Function)**: The sampled scalar value $s$ is mapped to optical properties: color $\mathbf{c}$ and opacity $\alpha$ (or absorption coefficient $\sigma$) [G]. This is typically done via a transfer function $T(s) \rightarrow (\mathbf{c}, \alpha)$ [G].
3. **Shading**: Lighting models (e.g., Blinn-Phong, gradient-based shading) may be applied to the sample to enhance depth perception and material distinction [G]. This often requires computing the gradient $\nabla V$ at the sample point [G].
4. **Compositing (Integration)**: The optical properties are integrated along the ray using the volume rendering equation [G]. The standard approach is front-to-back alpha compositing [G].

The discrete volume rendering equation for front-to-back compositing is given by:

$$
C_o = \sum_{i=1}^{N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
$$

where $c_i$ and $\alpha_i$ are the color and opacity of the $i$-th sample, and $C_o$ is the accumulated color. The accumulated opacity $A_o$ is:

$$
A_o = 1 - \prod_{i=1}^{N} (1 - \alpha_i)
$$

Alternatively, using density $\sigma$ and step size $\delta_i$, the opacity of a sample is computed as $\alpha_i = 1 - e^{-\sigma_i \delta_i}$ [G]. The compositing update rules for color $C_d$ and alpha $\alpha_d$ given a source sample $(C_s, \alpha_s)$ are:

$$
C_d = C_d + (1 - \alpha_d) C_s
$$
$$
\alpha_d = \alpha_d + (1 - \alpha_d) \alpha_s
$$

Note that opacity must be corrected for the sampling step size $\Delta t$ if the raw voxel opacity $\alpha_{\text{voxel}}$ is not density-based, typically using $a' = 1 - (1 - a)^{\Delta t \cdot k}$ where $k$ is a scaling factor related to the voxel size [G].

## Subtopics

### [Ray-grid traversal](17-ray-grid-traversal.md)
Determines the exact sequence of grid cells intersected by a ray, enabling efficient sampling by advancing analytically from one cell boundary to the next. It solves the inefficiency of fixed-step ray marching, which may miss thin structures or waste computation in empty space. Choose this when precise voxel access is required for regular grids.

### [Acceleration](18-acceleration.md)
Reduces computational cost by minimizing redundant ray evaluations, empty space traversal, and unnecessary sample computations. It encompasses techniques like early termination, caching, and resolution adaptation. Choose this when interactive performance is critical and the volume contains large empty or transparent regions.

### [Direct volume ray casting](19-direct-volume-ray-casting.md)
Synthesizes images by integrating optical properties along the entire ray path using front-to-back compositing. It visualizes semi-transparent structures without surface extraction. Choose this when the goal is to view internal density variations and material properties simultaneously.

### [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md)
Visualizes a specific scalar value by finding the first intersection between the viewing ray and the isosurface, terminating traversal immediately. It sets itself apart from direct volume ray casting by ignoring voxels behind the surface. Choose this when a clean, opaque surface representation is preferred over transparency.

### [Distance-field ray marching](21-distance-field-ray-marching.md)
Finds surface intersections by marching along rays with step sizes determined by a Signed Distance Function (SDF). It allows rendering of complex, procedural, or fractal geometry without explicit mesh geometry. Choose this when working with implicit surfaces or procedural volumes where analytical boundaries are defined by distance fields.

## Background
Not given in the sources.

## Sources
