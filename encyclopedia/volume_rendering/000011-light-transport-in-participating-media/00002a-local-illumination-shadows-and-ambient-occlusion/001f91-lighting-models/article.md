# Lighting Models


## Overview
Lighting models evaluate visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume to enhance the perception of three-dimensional shape and depth cues [G]. They solve the problem of flat volume appearance by calculating diffuse and specular contributions based on scalar field values and their gradients [S1, unofficial]. What sets this family apart from [Direct Light Sampling](3337-direct-light-sampling.md) and [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) is the restriction to local illumination: shading is computed per sample or surface point independently of the rest of the scene, ignoring global effects like inter-reflection, which makes it significantly cheaper to compute [S3, unofficial].

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. Usually, a simple absorption and emission model is used because it is relatively cheap to evaluate and gives good enough results [S3, unofficial].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Shading models](837-shading-models.md)
Shading models for volume rendering enhance the perception of three-dimensional shape and surface orientation by calculating diffuse and specular illumination contributions based on scalar field values and their gradients. This approach applies local lighting models to volume data, significantly improving feature visibility and depth cues compared to unshaded rendering. It differs from [Shading for Semi-Transparent Volumes](2144-shading-for-semi-transparent-volumes.md) by using standard ray-casting accumulation rather than fixed-function combiners, and from [Cook-Torrance BRDF](2509-cook-torrance-brdf.md) by using empirical Phong/Blinn-Phong approximations rather than microfacet theory. Choose this method for general-purpose volume visualization where interactive performance is required and simple diffuse/specular cues are sufficient.

### [Shading for Semi-Transparent Volumes](2144-shading-for-semi-transparent-volumes.md)
This method enables local diffuse illumination for semi-transparent volume rendering by utilizing multi-stage rasterization hardware (specifically register combiners) to compute lighting in a single pass. It solves the problem of achieving interactive frame rates for shaded volumes on early PC hardware by offloading the dot product calculation to fixed-function units. It differs from isosurface shading by using alpha blending instead of alpha testing, and from methods requiring 3D textures or multi-pass techniques by sacrificing real trilinear interpolation to fit gradient and color data into separate 2D textures.

### [Cook-Torrance BRDF](2509-cook-torrance-brdf.md)
The Cook-Torrance BRDF is a physically based rendering model that represents the appearance of real-world opaque materials by combining diffuse and specular components based on microfacet theory. It distinguishes itself from simpler models like Phong by strictly conserving energy and using a statistical approximation of surface roughness to accurately simulate specular highlights, self-shadowing, and Fresnel effects. Unlike [Shading models](837-shading-models.md) which may use empirical approximations, this method decomposes reflectance into physically meaningful terms: Normal Distribution, Geometry, and Fresnel.

### [Two-sided Lighting](3578-two-sided-lighting.md)
Two-sided lighting is a shading mode for surface displays that illuminates both the front and back faces of a surface geometry, rather than restricting illumination to the exterior. It differs from standard one-sided lighting by treating the specified light direction $\mathbf{l}$ and its opposite $-\mathbf{l}$ as active sources, allowing the interior or back-facing surfaces of a volume boundary to receive direct illumination. This method builds on [Lighting Models](2056-lighting-models.md).

### [Whitted-Style Shading with Diffuse/Glossy Materials](4896-whitted-style-shading-with-diffuse-glossy-materials.md)
Whitted-Style Shading with Diffuse/Glossy Materials evaluates local illumination at a surface point by combining ambient lighting with direct illumination from light sources, using shadow rays to determine visibility. It models surfaces where apparent brightness is independent of observer and light source positions (Lambertian) or rough specular highlights (Glossy).

### [3D Lookup Table Illumination Model](6930-3d-lookup-table-illumination-model.md)
The 3D Lookup Table (LUT) Illumination Model is a local shading technique for volume rendering that precomputes the angular dependence of anisotropic scattering into a 3D texture indexed by geometric angles. It solves the problem of efficiently evaluating light-particle interactions without performing expensive per-pixel ray-marching integrations. Unlike [Shading models](837-shading-models.md) which often use isotropic approximations, or [Shading for Semi-Transparent Volumes](2144-shading-for-semi-transparent-volumes.md) which rely on simpler transmittance, this method explicitly captures the directional relationship between the light source, the viewer, and the local surface normal via a 3D parameterization.

### [Atmospheric Lighting Model](8363-atmospheric-lighting-model.md)
The Atmospheric Lighting Model is a volume shading technique designed for multi-field data visualization that avoids the ambiguity and instability of surface normals derived from multi-variate gradients. Unlike traditional lighting models that approximate a surface normal via the eigenvector of the largest eigenvalue of a metric tensor, this method attenuates light through the volume and modulates the voxel's initial color by the summed attenuation. It provides simple, robust lighting cues for shape and curvature without relying on directional surface approximations that may flip or be undefined when eigenvalues are similar.

### [Spot Light with Cone Falloff](8712-spot-light-with-cone-falloff.md)
This method computes the attenuation factor for a spotlight emitting within a specific cone direction, applying smooth angular and distance falloff to the light intensity at a shading point. It treats the source as a delta light, optionally modulating the geometric falloff with a photometric IES profile. It builds on [Lighting Models](2056-lighting-models.md) by adding directional cone constraints and pipeline-compatible parameter passing.

### Shading
Shading aims to enhance appearance by modeling effects like shadows, light scattering, and absorption [S3, unofficial]. It depends on the chosen optical model [S3, unofficial]. A simple absorption and emission model is usually used because it is relatively cheap to evaluate and gives good enough results [S3, unofficial]. Local illumination shades each sample independently, ignoring the rest of the scene, so it cannot produce shadows or scattering but is cheap to compute [S3, unofficial]. Global lighting simulates any effect for better results but is expensive and seldom used in real time [S3, unofficial].

### Uniform Update for Lighting and Camera
Computes and sets shader uniforms for up to 4 lights, eye position, and eye look direction in object space [S4, unofficial]. It computes the inverse of the actor's world matrix, converts light positions to object space, and computes the eye look direction in object space [S4, unofficial].

### Day Lighting Model
Applies a simple day lighting model with sun, sky, and ambient components to a base color [S5, unofficial]. The sky factor $S$ is $0$ if $n_z < -0.5$, $1$ if $n_z > 0.5$, else $0.5$ [S5, unofficial]. The direct component is $D = \max(n \cdot s, 0) \cdot V$ [S5, unofficial]. The result is $C = B \cdot (A + S \cdot C_{sky} + D \cdot C_{sun})$ [S5, unofficial]. Sun direction is normalized `(-0.45, 0.35, 0.82)`, ambient color is `vec3(0.17, 0.20, 0.27)`, sky color is `vec3(0.23, 0.24, 0.21)`, and direct sun color is `vec3(0.88, 0.76, 0.61)` [S5, unofficial].

## Background
Direct volume rendering techniques perform shading as one of their core steps to enhance appearance [S3, unofficial]. The distinction between local and global illumination was established, with local methods favored for real-time performance [S3, unofficial]. Specific implementations like the Atmospheric Lighting Model were developed to handle multi-field data where traditional gradient-based normals are unstable [8363-atmospheric-lighting-model.md]. The use of hardware combiners for semi-transparent shading emerged with the rise of PC graphics in the late 1990s and early 2000s [S1, S2, unofficial].

## Sources
[S1] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S2] Sample - Ray Marching and Signed Distance Functions, https://github.com/ComputeNode/cyfra/pull/13, fetched 2026-10-27 (unofficial)
[S3] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S4] RaycastVolume.cpp, https://visualizationlibrary.org/documentation/_raycast_volume_8cpp_source.html, fetched 2026-10-27 (unofficial)
[S5] aivv73/bend-voxel, https://github.com/aivv73/bend-voxel, fetched 2026-10-28 (unofficial)
