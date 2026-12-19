# Lighting, Shading, and Visualization


## Overview
This family covers the computation of visual properties (color, opacity, lighting) for surfaces and volumes defined by Signed Distance Functions (SDFs) during the ray marching process [G]. While the parent [Distance-field ray marching](21-distance-field-ray-marching.md) defines the geometric traversal, this family defines how the traversed data is converted into pixels [G]. It differs from sibling methods like [Raymarching with Depth Buffer Occlusion](1880-raymarching-with-depth-buffer-occlusion.md) by relying on implicit geometry evaluation rather than explicit depth buffers, and from [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md) by focusing primarily on surface-based SDF shading, though it shares the marching infrastructure [G].

## Shared principles

## Subtopics

### [FBM Sphere Tracing with BVH Acceleration](1728-fbm-sphere-tracing-with-bvh-acceleration.md)
Accelerates sphere tracing for Fractal Brownian Motion (FBM) isosurfaces by computing Sphere Distance Bounds (SDB) and adaptive step sizes using a dynamic, implicit Bounding Volume Hierarchy (BVH) derived from the FBM structure. Unlike naive sphere tracing which evaluates the full FBM sum at every step, this approach progressively evaluates octaves while bounding the remaining potential contribution to determine if the total function value can exceed the isosurface threshold, allowing for early termination and larger step sizes. It builds on [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md) by replacing explicit spatial acceleration structures with a procedural hierarchy that reduces the average evaluation cost in empty space from $O(N)$ to $O(k)$, where $k \ll N$ is the number of octaves required to prove emptiness.

### [Lighting and Shading Models](2055-lighting-and-shading-models.md)
Computes the color of surface points identified by distance-field ray marching by estimating surface normals and applying reflectance models to determine how light interacts with the geometry [G]. This family solves the problem of shading ray-marched geometry without explicit mesh topology, distinguishing itself from [Distance Color Blending](791-distance-color-blending.md) by calculating geometric lighting contributions (diffuse/specular) rather than relying solely on distance-based color mapping, and from [Ray-marched Shadows](1087-ray-marched-shadows.md) by focusing on local reflectance properties rather than global occlusion calculations [G].

### [Lidar Sphere Tracing](3889-lidar-sphere-tracing.md)
Adapts distance-field ray marching to simulate LiDAR sensor data by detecting surface intersections from a camera viewpoint and projecting them onto a framebuffer as a sparse point cloud, rather than rendering a continuous geometric or volumetric surface. It differs from standard sphere tracing by discarding surface shading and normal estimation in favor of storing hit positions in a bounded point cloud buffer and rendering them with an occlusion-aware color map.

### [Sphere Tracing with Represent Hit](6684-sphere-tracing-with-represent-hit.md)
A deferred rendering technique for Signed Distance Fields (SDF) that tracks both a primary surface hit and a 'represent' hit (a proxy for the surface at the pixel radius) to handle transparency and aliasing at object edges. It writes results to two render targets: index 0 for the surface and index 1 for the represent hit.

### [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md)
A family of techniques that visualize participating media by integrating light transport along view rays through a density field [G]. It solves the problem of rendering non-surface-based phenomena such as smoke, fire, clouds, and planetary atmospheres, which lack explicit geometric boundaries [G]. It is distinguished from sibling methods like [SDF Cloud Rendering](2064-sdf-cloud-rendering.md) by its reliance on sampled density fields or explicit atmospheric models rather than implicit Signed Distance Fields, and from [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) by its broader scope encompassing global atmospheric scattering and temporal accumulation strategies [G].

## Background
The integration of lighting and shading into sphere tracing was pioneered by Inigo Quilez in the mid-2000s, who demonstrated how to compute normals and apply lighting models directly within the SDF evaluation loop [G]. The specific techniques for FBM acceleration [1728-fbm-sphere-tracing-with-bvh-acceleration.md] and represent hits [6684-sphere-tracing-with-represent-hit.md] are more recent developments in procedural rendering, aimed at improving performance and visual quality for complex noise-based geometries [G].

