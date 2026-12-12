# Voxel-Specific Shading Pipelines
## Overview
Voxel-Specific Shading Pipelines are image-order rendering techniques that compute lighting and color directly from 3D voxel grid data, bypassing the need for explicit polygonal mesh extraction [G]. They solve the problem of shading volumetric or discrete grid-based assets by integrating material properties, geometry normals, and lighting models into the ray-marching or grid-iteration loop [G]. This family is distinguished from sibling methods by its reliance on discrete grid coordinates and voxel-specific data structures (such as palette indices, simulation channels, or material atlases) rather than continuous Signed Distance Functions (SDFs) or standard triangle meshes [G]. It encompasses [Voxel Shading Pipeline](3898-voxel-shading-pipeline.md), [Fast Shading for Voxel Engines](5606-fast-shading-for-voxel-engines.md), [Voxel Shader Volumetric Ray Marching](16930-voxel-shader-volumetric-ray-marching.md), and [Voxmat Path Tracer](21082-voxmat-path-tracer.md) [G].

## Shared principles
Builds on [Custom Shading Models](3660-custom-shading-models.md) [G].

## Subtopics

### [Voxel Shading Pipeline](3898-voxel-shading-pipeline.md)
Computes final color by combining albedo sampling, Lambertian diffuse lighting, rim lighting, emissive handling, and compact microfacet specular integration. It distinguishes itself by using voxel-space coordinate offsets for shadow ray origins and a fixed roughness/F0 specular model. Choose it for real-time voxel rendering requiring direct lighting with basic specular highlights.

### [Fast Shading for Voxel Engines](5606-fast-shading-for-voxel-engines.md)
A CPU-based algorithm that simulates directional lighting by directly modifying voxel palette indices in memory. It distinguishes itself by operating on discrete tone groups (blocks of 32 indices) and subtracting shading values based on neighbor occupancy. Choose it for CPU-driven voxel engines with pre-baked or simple gradient palettes.

### [Voxel Shader Volumetric Ray Marching](16930-voxel-shader-volumetric-ray-marching.md)
Handles volumetric shading for Fire/Smoke simulations by reading specific simulation cache channels (Temperature, Smoke, Speed, Fuel) directly into the ray marching loop. It distinguishes itself by integrating emission, scattering, and opacity from grid data while supporting features like heat haze and render cutters. Choose it for simulating volumetric effects in software like Maya or V-Ray.

### [Voxmat Path Tracer](21082-voxmat-path-tracer.md)
A real-time, image-order path tracer implemented in GLSL that renders voxel models with physically based rendering (PBR) and global illumination. It distinguishes itself by computing full path-traced lighting including indirect bounces via an irradiance cache, supporting transmission and refraction. Choose it for high-quality real-time voxel rendering requiring accurate global illumination.

## Background
Not given in the sources.

## Sources
