# Atmospheric scattering models
Also called: Atmospheric scattering, Planetary atmosphere rendering, Volumetric atmospheric rendering

## Overview
Atmospheric scattering models render light interaction within planetary atmospheres or volumetric cloud layers by discretizing the Radiative Transfer Equation (RTE) along view rays using raymarching [G]. This family is distinguished from generic volume rendering by its reliance on analytical density profiles (e.g., exponential falloff) and specific phase functions (Rayleigh, Henyey-Greenstein) tailored to gaseous or particulate media, rather than arbitrary voxel densities [G]. It differs from billboard-based methods by providing true volumetric depth and internal shadowing [G].

## Shared principles
Builds on the shared principles of [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md) [G].

## Subtopics

### [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md)
A real-time technique for rendering volumetric clouds by discretizing the RTE along view rays and approximating light transport with a single scattering event [G]. It combines procedural noise for density generation with a physically-based lighting model to produce dynamic, three-dimensional cloudscapes [G]. It is distinguished from multi-scattering methods by its computational efficiency, trading physical accuracy for performance, and from billboard-based methods by its ability to render volumetric depth and internal structure [G]. See [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md).

### [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md)
A technique for rendering planetary atmospheres using single scattering, exponential density falloff, and the Rayleigh phase function [G]. It solves the RTE for a spherical atmosphere by marching along view rays and light rays to compute inscattered sunlight and shadowing [G]. It is distinguished from [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) by its specific application to planetary spheres with analytical density profiles and its handling of shadow rays for occlusion [G]. See [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md).

### Atmosphere and Cloud Rendering
A unified rendering implementation for volumetric clouds and atmosphere using raymarching as the main method [S1, unofficial]. It renders the atmosphere using an approach with multiple precomputed Look-up tables (LUTs) proposed by Sébastien Hillaire, and volumetric clouds using a pre-computed three-dimensional texture setup storing procedurally generated noise described by Andrew Schneider [S1, unofficial]. Images are rendered in high dynamic range before applying post-processing effects and using adaptive luminance to transform the image into LDR for presentation [S1, unofficial].

### Octree-Based LOD Lightning Scattering
A method where atmospheric scattering effects are precomputed and stored, using an octree-based LOD to provide cloud density for lightning scattering [S2].

## Background
The unified approach of combining atmosphere LUTs and cloud noise textures was presented by Matěj Sakmary in a 2022 bachelor thesis [S1, unofficial]. The underlying survey of cloud modeling and rendering techniques, including precomputation methods, was published in a 2020 survey [S2].

## Sources
[S1] Atmosphere and Cloud Rendering in Real-time | DCGI, https://dcgi.fel.cvut.cz/en/theses/2022/sakmamat/, fetched 2026-10-30 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
