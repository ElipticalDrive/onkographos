# Lighting and Shading Models


## Overview
Lighting and Shading Models in volume rendering compute the color and illumination of surface points or volumetric samples derived from Signed Distance Fields (SDFs) or voxel data [G]. Unlike rasterization, which relies on pre-computed buffers, these models evaluate lighting directly from the geometric representation during the ray-marching process [G]. This family is distinguished from Distance-field ray marching by focusing on the photometric evaluation of the hit point rather than the traversal algorithm itself, and from [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md) by typically targeting surface-like interactions (via SDFs) or specific depth-cueing effects rather than full participating media integration [G].

## Shared principles
All methods in this family operate on a surface point $\mathbf{p}$ and its associated geometric data, primarily the surface normal $\mathbf{n}$ [G]. The normal is typically derived from the Signed Distance Function (SDF) $f(\mathbf{x})$ using the gradient:
$$ \mathbf{n} = \frac{\nabla f(\mathbf{p})}{\|\nabla f(\mathbf{p})\|} $$
where $\nabla f(\mathbf{p})$ is estimated via finite differences, such as solving a linear system based on values at vertices of a tetrahedron, or via back-propagation [G].

The core shading computation generally follows this structure:
1. **Geometric Setup:** Determine the view direction $\mathbf{v}$ (from $\mathbf{p}$ to camera) and light direction $\mathbf{l}$ (from $\mathbf{p}$ to light source) [G].
2. **Occlusion/Ambient Occlusion:** Calculate shadow factors or ambient occlusion values to determine how much light reaches $\mathbf{p}$ from the environment or specific lights [G].
3. **Reflectance Model:** Compute the diffuse and specular components based on the angle between $\mathbf{n}$, $\mathbf{l}$, and the reflection vector $\mathbf{r}$ [G].
4. **Color Accumulation:** Combine the base material color with the lighting contributions, often modulated by depth cueing or atmospheric effects [G].

## Subtopics

### [Distance Color Blending](791-distance-color-blending.md)
Enhances depth perception by blending voxel colors toward a background hue based on distance. Choose when depth ambiguity in dense volumes is a concern.

### [Ray-marched Shadows](1087-ray-marched-shadows.md)
Computes hard shadows by sphere tracing toward light sources. Choose for precise, geometry-accurate shadows without shadow maps.

### [Ambient Occlusion via SDF](1631-ambient-occlusion-via-sdf.md)
Approximates contact shadows by sampling the SDF along the normal. Choose for local occlusion without external passes.

### [Multi-Layer Shading / OmniShader](2511-multi-layer-shading-omnishader.md)
Computes eight visualization layers (e.g., normals, Laplacian) in a single pass. Choose for debugging or artistic control requiring multiple geometric attributes.

### [Ray Marching Dither](3269-ray-marching-dither.md)
Reduces banding by perturbing UV coordinates based on ray distance. Choose to mitigate sampling artifacts in smooth SDFs.

### [Custom Shading Models](3660-custom-shading-models.md)
Allows user-defined lighting logic. Choose for non-physical or artistic styles not covered by standard models.

### [Standard Lighting Models](18782-standard-lighting-models.md)
Approximates surface illumination using local components (ambient, diffuse, specular). Choose for foundational, deterministic shading.

### Material Evaluation Strategy
- [S1, unofficial] Write a material ID, the distance, and the local coordinate `p` into global variables whenever an object's distance is smaller than the stored distance.
- [S1, unofficial] At the end of the rendering process, evaluate the material to get color, roughness, etc., and perform shading.

### Local Distance Field Ambient Occlusion
#### definition
- [S2, unofficial] A modern approach offloading meshing and AO to compute shaders to achieve smooth, high-fidelity AO that avoids the rigid look of per-vertex discrete levels.
#### step
- [S2, unofficial] Voxel Neighborhood 3D Textures: Hold voxel chunk data in a 3D texture. A compute shader evaluates the local density field within a small spherical kernel (e.g., a 3x3x3 or 5x5x5 window) around each surface point.
- [S2, unofficial] Signed Distance Field (SDF) Tracing: If the procedural generation pipeline generates a distance field rather than raw block binaries, perform short-range cone tracing through the local SDF to provide smooth, realistic contact shadows baked directly into the output mesh buffers during the surface extraction pass (such as Marching Cubes or Surface Nets).
#### parameter
- [S2, unofficial] Kernel window sizes for local density field evaluation: 3x3x3 or 5x5x5.

### LEGOr Rendering Pipeline
#### definition
- [S3] The final rendering stage using Phong shading and Screen Space Ambient Occlusion (SSAO) to simulate global illumination and surface detail.
#### step
- [S3] Compute the mean direction of incident light, called the 'band normal', together with the ambient occlusion value.
- [S3] Apply bump mapping on the disk covering the cylinders to simulate the relief of the LEGOr symbol.
- [S3] Apply bump mapping over each vertical cube face to smooth the top corner normals, generating the appearance of interlocking pieces.
- [S3] Use HDR light probes to generate irradiance maps, which serve as the ambient color for the Phong equation, sampled by the band normal of the SSAO technique.
#### parameter
- [S3] Phong shading: Used as the base illumination model.
- [S3] Screen Space Ambient Occlusion (SSAO): An approximation to global illumination defined as the amount of occlusion neighboring occluders define over a point.
#### number
- [S3] Real-time performance achieved for resolutions up to 128^3 on the tested hardware.

### Intrinsic Decomposition with PBR
#### definition
- [S4] A rendering pipeline that decomposes the outgoing radiance into diffuse and specular components using a Cook-Torrance BRDF and split-sum approximation, leveraging baked occlusion and environment maps for real-time performance.
#### step
- [S4] Optimize material properties $\hat{M}$ (albedo $a$, metallic $m$, roughness $\rho$) stored in 3D Gaussians, environment map $\hat{E}$, and illumination volumes $\mathcal{V}_{illu}$.
- [S4] Minimize the decomposition loss $\mathcal{L}_d$ to recover the scene's intrinsic properties.
#### formula
- [S4] $f_r(l, v) = (1-m)\frac{a}{\pi} + \frac{D F G}{4(n \cdot l)(n \cdot v)}$, where $a$ is albedo, $m$ is metallic, $D$ is normal distribution, $F$ is Fresnel, $G$ is geometry, and $n, l, v$ are normal, incident, and view directions.
- [S4] $\mathcal{L}_d = \| I - \hat{I}_{shade}(\hat{M}, \hat{E}, \mathcal{V}_{illu}) \| + \lambda_M \text{TV}_{mat} + \lambda_E \text{TV}_{light}$, the decomposition loss minimizing the difference between captured image $I$ and rendered image $\hat{I}_{shade}$, plus material and lighting TV regularizations.
#### parameter
- [S4] $a \in [0, 1]^3$: Albedo (diffuse color).
- [S4] $m \in [0, 1]$: Metallic value.
- [S4] $\rho \in [0, 1]$: Roughness.

## Background
The integration of lighting models with distance-field ray marching emerged alongside the popularity of SDFs in real-time graphics [G]. Early applications like LEGOr rendering utilized Phong shading adapted for voxelized geometry [S3]. The development of compute shaders enabled more complex techniques like Local Distance Field Ambient Occlusion, allowing for high-fidelity AO without the rigidity of per-vertex methods [S2, unofficial]. More recently, differentiable rendering and intrinsic decomposition techniques have extended these models to inverse rendering problems, optimizing material and lighting properties from images [S4].

## Sources
[S1] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S2] Baking Dynamic Ambient Occlusion in Procedural Voxels, https://salivity.github.io/game-development/article/baking-dynamic-ambient-occlusion-in-procedural-voxels, fetched 2026-10-29 (unofficial)
[S3] Legolizer: A Real-Time System for Modeling and Rendering LEGO Representations of Boundary Models, https://doi.org/10.1109/sibgrapi.2009.18, fetched 2026-11-02
[S4] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
