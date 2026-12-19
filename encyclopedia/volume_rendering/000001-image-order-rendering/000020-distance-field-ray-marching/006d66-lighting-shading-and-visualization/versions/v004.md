# Lighting, Shading, and Visualization


## Overview
This family defines the photometric evaluation of scenes rendered via Signed Distance Fields (SDFs) and related implicit representations [G]. It solves the problem of determining the color and illumination of a surface or volume point once its geometric position has been identified by a traversal algorithm like sphere tracing [G]. Unlike rasterization, which relies on pre-computed buffers, these models evaluate lighting directly from the geometric representation during the ray-marching process [G]. It is distinguished from its siblings by focusing on the material and lighting response at the hit point rather than the traversal mechanics or acceleration structures [G].

## Shared principles

## Subtopics

### [FBM Sphere Tracing with BVH Acceleration](1728-fbm-sphere-tracing-with-bvh-acceleration.md)
Accelerates sphere tracing of Fractal Brownian Motion (FBM) isosurfaces by using a BVH to bound remaining octaves and enable early termination of the octave sum. Chosen when performance is critical for complex procedural noise fields.

### [Lighting and Shading Models](2055-lighting-and-shading-models.md)
Computes color and illumination for surface points derived from SDFs or voxel data. Distinguished by focusing on photometric evaluation (normals, reflectance) rather than traversal.

### [Lidar Sphere Tracing](3889-lidar-sphere-tracing.md)
Detects surface intersections to store in a point cloud, projecting points onto the framebuffer for visualization rather than rendering the full scene. Chosen for occlusion-based shading or neural feature aggregation inputs.

### [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md)
Visualizes 3D scalar fields by integrating light and density along rays. Distinguished by explicit handling of volumetric absorption, emission, and scattering, targeting non-surface-based geometry.

### [Sphere Tracing with Represent Hit](6684-sphere-tracing-with-represent-hit.md)
A deferred technique tracking a primary hit and a 'represent' hit (proxy for surface at pixel radius) to handle transparency and aliasing at edges. Chosen for high-quality edge rendering in SDFs.

## Background
The integration of lighting and shading into distance-field ray marching emerged alongside the popularization of sphere tracing in real-time graphics [G]. Early implementations focused on simple diffuse shading using finite-difference normals [G]. As SDFs gained traction for procedural modeling, more complex shading models, including ambient occlusion and deferred rendering techniques for SDFs, were developed to handle transparency and aliasing artifacts at object boundaries [G].

## Sources
