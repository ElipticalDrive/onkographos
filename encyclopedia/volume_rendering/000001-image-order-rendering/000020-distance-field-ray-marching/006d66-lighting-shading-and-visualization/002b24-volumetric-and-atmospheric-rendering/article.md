# Volumetric and Atmospheric Rendering

Also called: Standard 3ds Max atmospheric

## Overview
Volumetric and Atmospheric Rendering is a family of image-order techniques that visualize 3D scalar fields by integrating light and density along camera rays [G]. It solves the problem of representing non-surface-based geometry by accumulating color and opacity from front to back, allowing for accurate transparency and complex internal lighting effects that surface-based methods cannot capture [G]. This family is distinguished from its siblings, such as [SDF Cloud Rendering](2064-sdf-cloud-rendering.md) (which uses implicit signed distance fields) and [Lighting and Shading Models](2055-lighting-and-shading-models.md) (which focus on surface material properties), by its explicit handling of volumetric absorption, emission, and scattering within a single traversal pass [G].

## Shared principles
The core mechanism common to all methods in this family is the discretization of the volume rendering integral along a view ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [G]. The process generally follows these steps:

1.  **Ray Casting**: For each pixel, a ray is generated from the camera through the volume bounds [G].
2.  **Intersection**: The ray is intersected with the volume bounding box to determine the valid marching segment $[t_{start}, t_{end}]$ [G].
3.  **Sampling**: The ray is marched in discrete steps [G]. At each step, the scalar density $\rho$ (or other volumetric properties) is sampled from a 3D texture, a procedural function, or a sparse grid [G].
4.  **Transfer Function**: The sampled scalar value is mapped to color and opacity using a transfer function or colormap [G].
5.  **Compositing**: Color and opacity are accumulated from front to back using the standard alpha blending approximation:
    $$ C_{out} = \sum_{i=0}^{N-1} T_i \cdot \alpha_i \cdot C_i $$
    $$ T_{i+1} = T_i \cdot (1 - \alpha_i) $$
    where $T_i$ is the transmittance at step $i$, $\alpha_i$ is the sample opacity, and $C_i$ is the sample color [G].
6.  **Early Termination**: If accumulated transmittance $T$ drops below a threshold (or accumulated opacity exceeds a threshold), the ray march terminates to save computation [G].

Common parameters include step size (often relative to voxel size or cell size), sampling filters (Box, Linear, Spherical), and early termination thresholds [S1].

## Subtopics

### [SDF Cloud Rendering](2064-sdf-cloud-rendering.md)
SDF Cloud Rendering is a technique for rendering volumetric clouds using Signed Distance Fields (SDFs) via ray marching in a fragment shader, utilizing warped sphere primitives and smooth unions to create complex shapes. It differs from sampled volume renderers by defining geometry procedurally, allowing for infinite resolution and smooth blending of primitives without voxel artifacts.

### [Primary Ray Integrator](4401-primary-ray-integrator.md)
A single-function ray integrator that resolves a complete ray by compositing terrain, water, or sky, with cloud volume composited in front and aerial perspective applied. It distinguishes itself from pure volume renderers by explicitly managing the compositing order of distinct geometric layers against volumetric layers within a single traversal pass.

### [Volumetric Rendering with Spherical Harmonics](4962-volumetric-rendering-with-spherical-harmonics.md)
A CUDA-based method that traces rays through a sparse grid represented by spherical harmonic (SH) coefficients to compute view-dependent color output and optional log-transmittance for background compositing. It solves the problem of efficiently storing and integrating complex directional light transport by projecting high-frequency angular data into a compact set of coefficients, where integrals become dot products and convolutions become matrix-vector multiplications. It differs from its siblings, such as [SDF Cloud Rendering](2064-sdf-cloud-rendering.md) (which uses signed distance fields for geometry) and [Primary Ray Integrator](4401-primary-ray-integrator.md) (which typically uses scalar or RGB transfer functions), by encoding view-dependent appearance directly into the volume's density field via SH basis functions, allowing for smooth, differentiable relighting without per-vertex or per-pixel normal calculations.

### [X-Ray Visualization](8174-x-ray-visualization.md)
A volume rendering technique that projects n-dimensional data onto a 2D image by computing the average density along viewing rays. It simplifies the user interface for high-dimensional (n>3) data exploration by making depth ordering irrelevant, thereby eliminating the need for occlusion exploration. The method produces a grey-scale image where pixel intensity corresponds to the computed average density.

### [fBm Noise Generation](13393-fbm-noise-generation.md)
A technique to simulate the irregular density of water droplets in clouds by generating fractal Brownian motion (fBm) noise from a pre-computed 3D noise cube. It transforms uniform random noise into a Gaussian-like distribution suitable for atmospheric vapour simulation, distinct from procedural Perlin noise implementations by relying on a static lookup texture.

### [Single-pass WebGPU volume raymarching](13914-single-pass-webgpu-volume-raymarching.md)
A single-pass volume raymarcher that renders plasma simulation data (e.g., magnetic field magnitude $|B|$) using WebGPU. It performs analytic ray-box intersection, early-alpha termination, and optional central-difference Phong shading. It differs from [WebGL2 Volume Raycasting](15994-webgl2-volume-raycasting.md) by leveraging the WebGPU compute pipeline for parallel ray processing and from [SDF Cloud Rendering](2064-sdf-cloud-rendering.md) by operating on sampled 3D textures rather than implicit signed distance fields.

### [Volume Ray Casting with Marching](14353-volume-ray-casting-with-marching.md)
Volume Ray Casting with Marching is an image-order rendering technique that integrates color and opacity along rays cast from the camera through a scalar field volume. It solves the problem of visualizing 3D volumetric data (such as medical CT scans or atmospheric clouds) by accumulating light contribution from front to back. It is distinguished from splatting and 3D texture mapping by its explicit integration along ray paths, allowing for accurate handling of transparency and complex transfer functions, while being simpler to implement than path-tracing methods.

### [WebGL2 Volume Raycasting](15994-webgl2-volume-raycasting.md)
WebGL2 Volume Raycasting is a lightweight, web-based volumetric data explorer that renders 3D scalar fields using WebGL2 raymarching within a fragment shader. It supports 8-bit, 16-bit, and float data types, with optional segmentation masks and clipping planes. Unlike general-purpose renderers, this method is implemented as a single-pass fragment shader that samples a 3D texture, applies a colormap, segmentation lookup, or scalar alpha blending, and handles an optional inversion mode. It builds on the standard front-to-back compositing principles of [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md).

### [Atmospheric scattering models](19067-atmospheric-scattering-models.md)
Atmospheric scattering models render the interaction of light with a planetary atmosphere, solving the Radiative Transfer Equation (RTE) to produce inscattered sunlight, shadowing, and sky color. This family is distinguished from general volumetric rendering by its reliance on analytical density profiles (e.g., exponential falloff) and specific phase functions (Rayleigh or Henyey-Greenstein) rather than arbitrary scalar fields. It sets itself apart from [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) by explicitly modeling the spherical geometry of a planet and the physical scattering properties of gas molecules, whereas the sibling focuses on procedural cloud density.

### [Ray Marching Volumetric Rendering with Henyey-Greenstein Scattering](21910-ray-marching-volumetric-rendering-with-henyey-greenstein-sca.md)
This method renders volumetric scenes by marching rays through a procedural signed distance field (SDF) and computing lighting contributions using the Henyey-Greenstein phase function for anisotropic scattering. It differs from standard isotropic volume rendering by explicitly modeling the directional preference of light scattering (forward or backward) and uses a procedural fractal SDF for density generation rather than sampled voxel data. It is primarily used in real-time shader environments (GLSL/WebGL) for artistic or atmospheric effects where procedural generation is preferred over texture lookups.

### Wax Volume Raymarching
A specialized variant for rendering translucent materials like wax or glass [S2, unofficial]. It raymarches the interior volume of a container, computing surface normals using the gradient of the density field, and sets fragment depth explicitly using `gl_FragDepth` in the opaque pass [S2, unofficial]. The shading model includes wrap lighting, soft Fresnel, fake subsurface scattering based on traversed thickness, and emission driven by temperature and proximity to a light source [S2, unofficial]. Artifacts are minimal, with 0.00% of surface voxels causing a round-trip to the threshold, even at 60 Hz with ±30% jitter [S2, unofficial].

## Background
The term "Volumetric and Atmospheric Rendering" is also known as "Standard 3ds Max atmospheric" [S1]. In the context of 3ds Max and Phoenix FD, this mode visualizes grid content (such as fire and smoke) as a standard atmospheric volume without generating a mesh surface [S1]. Because it does not generate surfaces, 3ds Max and V-Ray materials cannot be used for shading; instead, shading is handled by Volumetric Render Settings using color gradients and graphs [S1]. This distinguishes it from surface render modes (like Isosurface) which generate a mesh and allow standard material assignment [S1].

Key parameters defined in this context include:
*   **Step % (`rendstep`)**: The ray marching step of camera rays as a percentage of cell size [S1]. Values >100 skip cells causing artifacts [S1]. Values <90% are needed for render curves/texture maps to capture sub-voxel details but increase render time [S1].
*   **Shadow Step % (`rendshadstep`)**: Ray marching step for shadow rays, usually higher than Step % as shadows need less detail [S1].
*   **Border Fade (`borderFade`)**: Distance from grid boundaries where content becomes transparent to prevent sharp edges [S1].
*   **Sampler Type (`sampler`)**: Blending method between adjacent voxels [S1]. Options include Box (fastest, no blending), Linear (20-30% faster than Spherical, may show grid structure), and Spherical (smoothest, weight-based sampling) [S1].

This method is used primarily for fire and smoke simulations, as well as liquid simulations in some contexts, though liquids are often rendered using surface modes for better material integration [S1].

## Sources
[S1] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S2] Étape 4 : surface de cire raymarchée et liquide volumique, https://github.com/nathanddrl/lava-lamp/pull/4, fetched 2026-10-27 (unofficial)
