# Local illumination, shadows and ambient occlusion


## Overview
Local illumination, shadows and ambient occlusion refers to a classification of volume rendering algorithms that compute lighting based solely on the immediate neighborhood of a voxel or surface point, ignoring global inter-reflections and distant scene geometry [S1]. These methods solve the problem of flat, unilluminated volume appearances by introducing direct lighting, self-shadowing, and ambient occlusion cues, which significantly enhance the perception of depth and structure [S1]. What sets this family apart from global illumination methods like [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) is the restriction to local visibility tests and direct light contributions, reducing rendering complexity from $O(n^2)$ to $O(n)$ by eliminating the need to consider other parts of the scene for indirect lighting [S1].

## Shared principles
All methods in this family share the core definitions, mechanisms, and mathematical foundations described in [Light transport in participating media](32-light-transport-in-participating-media.md).

## Subtopics

### [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md)
Computes direct lighting by casting shadow rays through the volume to evaluate attenuation, explicitly handling heterogeneous media between the surface and light source.

### [Lighting Models](2056-lighting-models.md)
Evaluates visibility or illumination at a specific point to enhance 3D shape perception using local gradients and simple absorption/emission models, ignoring global effects.

### [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md)
Decouples light transport into an illumination pass (propagating flux from light) and a gathering pass, amortizing shadowing costs over multiple frames.

### [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md)
Precomputes light intensities and shadows in a 3D texture using GPU compute shaders, using density thresholding to filter noise and simulate god rays.

### [Path Tracing and Sampling](2526-path-tracing-and-sampling.md)
A Monte Carlo method that traces paths from the camera; while it handles global illumination, it is listed here as a sibling for contrast, as it is not a local-only method.

### [Shadow Ray Casting](2796-shadow-ray-casting.md)
Focuses specifically on the geometric or volumetric transmission test (shadow determination) as a distinct step, rather than integrating the full light transport equation.

### [Shadow Mapping](2934-shadow-mapping.md)
Uses a pre-rendered depth texture (shadow map) for batched visibility tests in screen space, differing from object-space ray casting.

### [Direct Light Sampling](3337-direct-light-sampling.md)
Explicitly shoots a ray from an intersection point toward a light source to estimate direct illumination at runtime.

### [Direct Lighting and Shading](3953-direct-lighting-and-shading.md)
Computes illumination at a point using local visibility tests, distinguishing itself from global illumination by ignoring indirect bounces.

### [Light Propagation Volumes](4332-light-propagation-volumes.md)
Approximates first-bounce indirect lighting by propagating radiance through a 3D voxel grid, bridging local and global illumination.

### [Reflection Probes](4344-reflection-probes.md)
Computes environment-based reflections by sampling precomputed environment maps, trading spatial precision for angular resolution.

### [Ambient Occlusion via Geometry/Neighbors](5936-ambient-occlusion-via-geometry-neighbors.md)
Estimates local ambient occlusion by querying explicit geometric representations (SDFs, voxel grids) or neighboring voxels, ensuring accuracy for self-occluding structures.

### [Positional & Normal-Based Voxel Shadowing](6206-positional-normal-based-voxel-shadowing.md)
A heuristic method for per-face illumination in voxel environments using block coordinates and face normals, avoiding ray tracing.

### [Light Format](6789-light-format.md)
Defines the data structure for storing light source parameters in a CUDA-based raymarching engine for efficient host-to-device transfer.

### [Soft Shadows via Area Lights](7320-soft-shadows-via-area-lights.md)
Models shadows from light sources with spatial extent by area sampling, producing natural soft shadows instead of binary occlusion.

### [Gaussian Splatting Shadows](7956-gaussian-splatting-shadows.md)
Renders nearly-soft dynamic shadows for Gaussian splats by projecting splats into light-view space and using depth-based occlusion testing with Chebyshev’s inequality.

### [Minecraft-style Static Lighting Algorithm](10978-minecraft-style-static-lighting-algorithm.md)
Approximates global illumination in voxel environments by baking static lighting data into mesh vertices via direct sunlight and indirect diffusion passes.

### [Layered Polygonal Area Lights](11002-layered-polygonal-area-lights.md)
Computes indirect illumination of emissive participating media by decomposing the volume into parallel planar slices treated as virtual area lights.

### [Surface Shading Effects](11369-surface-shading-effects.md)
Evaluates visibility or illumination at a point to modulate scattered light or surface color based on local density, normals, and occlusion.

### [Primary Shading](12386-primary-shading.md)
Evaluates the final color of traced voxel materials by combining direct lighting, indirect lighting, environment lighting, and subsurface translucency.

### [Visible Light Collection](13202-visible-light-collection.md)
Gathers all visible, non-directional lights affecting the world for the current frame, acting as a preprocessing step for volumetric shading.

### [Topology-aware illumination perception contrast model](14645-topology-aware-illumination-perception-contrast-model.md)
Uses topological attributes from a contour tree to generate distinct illuminations for subregions, maximizing visual perception differences between neighboring objects.

### [Approximate Image-Space Multidirectional Occlusion Shading (ISMOS)](15202-approximate-image-space-multidirectional-occlusion-shading-i.md)
Computes multidirectional occlusion in screen space using rendered depth and normal buffers, simulating global illumination effects without preprocessing.

### [Ambient Volume Illumination](15225-ambient-volume-illumination.md)
Approximates light transport based on the local "ambient region" of each data point, introducing local shadows and indirect light cues for interactive performance.

### [Direct Sunlight Attenuation](15660-direct-sunlight-attenuation.md)
Simulates the reduction of solar intensity as light passes through a participating medium, typically using precomputed ray templates or eye-buffer transparency.

### [Light Initialization](17404-light-initialization.md)
Prepares the lighting state for a scene by defining light sources and initial geometric context, establishing a baseline illumination before rendering.

### [Smoke Self-Shadowing](17435-smoke-self-shadowing.md)
Calculates the illumination of smoke volumes by their own internal fire sources, addressing self-occlusion where smoke density attenuates fire light.

### [Occlusion-Aware Radiometric Derivatives in Media](19453-occlusion-aware-radiometric-derivatives-in-media.md)
Approximates radiance as a piecewise linear representation to enable derivative computation for radiance caching, accounting for transmittance in participating media.

### [Neural Relighting](19893-neural-relighting.md)
Uses neural networks to approximate light transport properties, such as visibility and shadowing, to enable relighting of 3D scenes under new lighting conditions.

### Cloud Shadow Rendering
A pass that renders cloud shadows onto terrain and objects by rendering a sky plane from the light source's perspective [S2, unofficial]. Shadow intensity is determined by the coverage value in the Weather map [S2, unofficial].

### Halfway Vector Slicing for Shadows
A shadow computation method that modifies the slice axis to be the direction halfway between the view and light directions, allowing the same slice to be rendered from both eye and light points of view [S3].
1. Calculate the dot product of light and view directions [S3].
2. If dot product > 0: Slice along vector halfway between light and view directions [S3]. Render front-to-back relative to observer [S3].
3. If dot product < 0: Slice along vector halfway between light and inverted view directions [S3]. Render back-to-front relative to observer [S3].
4. In both cases, render front-to-back relative to the light [S3].
Care must be taken to maintain slice spacing along view and light directions when light or eye positions change [S3]. The slice spacing $d_s$ relates to the desired view spacing $d_v$ and angle $\theta$ by $d_s = \cos\left(\frac{\theta}{2}\right) d_v$ [S3]. Differs from previous hardware shadow work by using an off-screen render buffer instead of a volumetric shadow map, and by modifying the slice axis to allow shared slicing [S3].

### Dynamic Shadow Region Approximation
A technique by Fernandez et al. that subdivides the scene and keeps a list of light sources that will be fully occluded, fully visible, or partially visible to each region of space, using an approximation based on shadow rays to build the data structure at run time for dynamic scenes [S4, unofficial].

### Grid Illumination Method
A method to compute the illumination at an object’s location for outdoor scenes [S5]. It calculates contributions of sky light intensities at grid elements of a movable parallelepiped and determines whether or not each grid element is obscured by obstacles using graphics hardware [S5].

### Sky Light Cloud Ambient Occlusion
Soft ambient shadowing provided by the Sky Light component that controls how much light clouds can block from sky and atmosphere lights, progressively reducing light multiple scattering [S6]. The "Cloud Ambient Occlusion Strength" property controls the strength of the ambient occlusion [S6].

### Light Transport Modeling with BVH Ray Tracing
A method to model incident lighting $L_i(\mathbf{x}, \boldsymbol{\omega}_i)$ by disentangling it into direct and indirect components, weighted by a binary self-occlusion term $O_{mesh}$ evaluated on the explicit mesh using BVH-accelerated ray tracing [S7]. It replaces the continuous Gaussian opacity accumulation occlusion term $O_{3dgs}$ with a binary mesh occlusion term $O_{mesh} \in \{0, 1\}$ [S7].
$$ L_i(\mathbf{x}, \boldsymbol{\omega}_i) = (1 - O(\mathbf{x}, \boldsymbol{\omega}_i)) L_{dir}(\boldsymbol{\omega}_i) + O(\mathbf{x}, \boldsymbol{\omega}_i) L_{ind}(\mathbf{x}, \boldsymbol{\omega}_i) $$
Using the mesh proxy for occlusion is efficient and accurate because MGadapter ensures shape alignment between 3DGS and the mesh, maintaining consistency between $O_{mesh}$ and ground truth $O_{3dgs}$ [S7].

### Puss in Boots Cloud Illumination
Illuminate clouds by dividing them into zones of first-order scattering (facing the light) and multiple-order scattering (facing away from the light) [S8]. Add an ambient occlusion pass to account for visibility with the help of spherical harmonics [S8].

### Shadow Volume on Segment Blocks
A variation of the shadow volume algorithm applied to segment blocks to calculate simplistic shadowing and sunlight scattering effects on clouds [S8].

### Light and Ambient Influence Multipliers
_LightInfluence/_AmbientInfluence multipliers to control how much scene lights affect the volume, independent of _Intensity (density) [S9, unofficial]. Fixes bug where lightColor was never applied to lightenergy accumulation [S9, unofficial]. Multiplies spotlight contributions by both lightInfluence and spotLightInfluence so the global Light Influence parameter also affects spot lights [S9, unofficial].

### Tile Lights as Local Ambient
Tile model's own lights (main lights and night windows) are treated as the ambient class everywhere, removing direction, shadow, and highlight, and removing them from the lightmap bake [S10, unofficial]. In the fog, tile lights add their surface curve without a phase or shadow [S10, unofficial]. Because these lights are no longer static, they leave the lightmap bake [S10, unofficial]. Torches, flame objects, and placed lamps stay real light sources [S10, unofficial].

### Final Composite Pass
Renders the final scene to the output target using an ambient lighting effect, combining camera and scene geometry [S11, unofficial]. Set Ambient effect parameters: World to identity translation, View and Projection to camera matrices, and AmbientIntensity to TEMP_Ambient [S11, unofficial]. Set render target to _outputTarget, clear to LightBlue, apply effect passes, render camera, and render all IRenderable objects [S11, unofficial].

### Ambient Lighting Pass
A simple pass that applies a uniform ambient color and intensity to geometry, ignoring lighting direction or normals [S11, unofficial]. Vertex Shader: Transform vertex position through World, View, and Projection matrices to clip space [S11, unofficial]. Pixel Shader: Multiply AmbientColor RGB by AmbientIntensity and set alpha from AmbientColor [S11, unofficial]. Uniforms: World (float4x4), View (float4x4), Projection (float4x4), AmbientColor (float4), AmbientIntensity (float) [S11, unofficial].

## Background
The classification of local region-based techniques emerged from the need to provide interactive volume rendering performance while improving upon the flat appearance of simple emission-absorption models [S1]. Early work, such as gradient-based shading [Lev88], exploited voxel gradients as surface normals to calculate local lighting effects similar to the Blinn-Phong model [S1]. Subsequent research expanded this to include dynamic ambient occlusion [RMSD* 08] and slice-based techniques [S1]. The Eurographics STAR 2012 survey [S1] formalized these into groups, highlighting that local techniques reduce complexity to $O(n)$ by ignoring distant scene interactions [S1]. Modern implementations continue to refine these methods, integrating them with real-time engines (e.g., Unreal Engine's Sky Light Cloud Ambient Occlusion [S6]) and novel representations like Gaussian Splatting [S7].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] [volumetric-clouds-v2][RenderEngine] 1:1 复刻 NadirRoGue/RenderEngine 体积云, https://github.com/ruochenhua/AetherEngine/issues/139, fetched 2026-10-28 (unofficial)
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
[S4] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S5] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S6] Volumetric Cloud Component in Unreal Engine | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
[S7] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30
[S8] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S9] Unify volume rendering architecture with cross-pipeline spotlight support, https://github.com/llcheesell/OpenVDBForUnity/pull/3, fetched 2026-10-26 (unofficial)
[S10] Volumetric fog: an opt-in fog that lights the air, and tile lights as local ambient, https://github.com/nwncxee/cx/pull/91, fetched 2026-10-26 (unofficial)
[S11] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
