# Atmospheric scattering models
## Overview
Atmospheric scattering models render volumetric clouds and planetary atmospheres using raymarching as the primary technique [S1, unofficial]. This family sets itself apart from general volumetric rendering by integrating precomputed look-up tables (LUTs) for atmospheric effects with procedural noise for cloud density into a unified real-time pipeline [S1, unofficial]. It links to [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) and [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md) for specific implementations [G].
## Shared principles
The family builds on the parent's core mechanism of discretizing the Radiative Transfer Equation (RTE) along a ray $r(t) = \mathbf{o} + t\mathbf{d}$ [Parent](4968-volumetric-and-atmospheric-rendering.md) [G]. All methods in this family use raymarching to compute inscattered light and shadowing, combining atmospheric effects with volumetric clouds [S1, unofficial]. Specific implementations diverge on density generation (analytical exponential falloff vs procedural noise) and phase functions (Rayleigh vs Henyey-Greenstein), which are detailed in the child articles [G].
## Subtopics

### [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md)
A real-time volumetric rendering technique using OpenGL/WebGL ray marching, procedural noise for density, and physically-based single scattering illumination to render volumetric clouds. It solves the problem of generating dynamic, three-dimensional cloudscapes with configurable types and densities by combining procedural 3D noise, a weather map for large-scale control, and a physically-based lighting model. It sets itself apart from [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md) by explicitly separating the density generation into a weather map (coverage/type) and procedural noise layers (structure/edge detail), and by using a specific single-scattering approximation with a Henyey-Greenstein phase function optimized for water droplets [G].

### [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md)
Atmospheric Ray Marching is a technique for rendering planetary atmospheres using single scattering, exponential density falloff, and the Rayleigh phase function. It solves the problem of visualizing the sky and atmospheric glow by discretizing the Radiative Transfer Equation along view rays [G]. It differs from [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) by explicitly incorporating ozone absorption into the extinction coefficient and using a specific shadow-ray optimization to mitigate banding artifacts at sunset.

### Atmosphere and Cloud Rendering
A unified rendering implementation for volumetric clouds and atmosphere using raymarching as the main method [S1, unofficial]. It renders the atmosphere using an approach with multiple precomputed Look-up tables (LUTs) proposed by Sébastien Hillaire, and volumetric clouds using a pre-computed three dimensional texture setup storing procedurally generated noise described by Andrew Schneider [S1, unofficial]. The pipeline renders images in high dynamic range before applying post-processing effects and uses adaptive luminance to transform the image into LDR for presentation [S1, unofficial].

### Octree-Based LOD Lightning Scattering
A method where atmospheric scattering effects are precomputed and stored, using an octree-based LOD to provide cloud density for lightning scattering [S2].

## Background
The foundational work for unified real-time atmosphere and cloud rendering was presented by Matěj Sakmary in 2022, combining Sébastien Hillaire's LUT-based atmosphere approach with Andrew Schneider's procedural cloud noise [S1, unofficial]. The use of octree-based Level of Detail (LOD) for precomputed atmospheric scattering and lightning effects is discussed in the survey of cloud modeling [S2].
## Sources
[S1] Atmosphere and Cloud Rendering in Real-time | DCGI, https://dcgi.fel.cvut.cz/en/theses/2022/sakmamat/, fetched 2026-10-30 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
