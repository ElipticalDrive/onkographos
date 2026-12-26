# Local illumination, shadows and ambient occlusion


## Overview
Local illumination, shadows and ambient occlusion refers to a classification of volume rendering algorithms that compute lighting based only on the immediate neighborhood of a voxel or surface point, ignoring global scene interactions [S1]. These methods solve the problem of flat, unilluminated volume appearance by calculating direct lighting contributions and local occlusion cues, such as self-shadowing and ambient occlusion, without the computational cost of global illumination [S1]. What sets this family apart from [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) and other global methods is the restriction to local visibility tests and direct light evaluation, which reduces rendering complexity from $O(n^2)$ to $O(n)$ by eliminating the need to consider other parts of the scene [S1].

## Shared principles
See [Light transport in participating media](32-light-transport-in-participating-media.md).

## Subtopics

### [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md)
Direct Illumination with Shadow Rays computes the direct lighting contribution at a surface point within or on the boundary of a volume, accounting for attenuation by heterogeneous participating media between the surface and the light source. It builds on [Local illumination, shadows and ambient occlusion](34-local-illumination-shadows-and-ambient-occlusion.md) by explicitly evaluating directional light sources through volumetric transmittance rather than approximating indirect hemispherical illumination.

### [Lighting Models](2056-lighting-models.md)
Lighting models evaluate visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume to enhance the perception of three-dimensional shape and depth cues [G]. They solve the problem of flat volume appearance by calculating diffuse and specular contributions based on scalar field values and their gradients. What sets this family apart from [Direct Light Sampling](3337-direct-light-sampling.md) and [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) is the restriction to local illumination: shading is computed per sample or surface point independently of the rest of the scene, ignoring global effects like inter-reflection, which makes it significantly cheaper to compute.

### [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md)
The Two-Pass Shadow Casting method, introduced by Kajiya and Von Herzen, computes shadows in participating media by decoupling light transport into an illumination pass and a gathering pass. It solves the problem of realistic shadowing in volume rendering, where light is attenuated by the medium itself, by propagating flux from the light source through the volume layer-by-layer before scattering it to the viewpoint. Unlike recursive ray tracing, which sends individual "shadow feelers" to the light source for every point along the viewing ray, this method integrates the shadowing effect globally along the ray, allowing the illumination pass to be amortized over multiple frames if only the viewpoint moves.

### [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md)
This method precomputes light intensities and shadows within a 3D volume based on a global light source's direction, color, decay, and a density mask, storing the result in a 3D texture for use during rendering. It differs from its siblings by using a GPU compute shader to ray-march from each voxel in the light texture space towards the global light direction, accumulating density and applying exponential decay. Unlike [Light Propagation Volume](11130-light-propagation-volume-lpv-opacity-propagation-volume-opv.md) which propagates optical depth radially, or [Pseudo Volume Textures with Per-Voxel Lighting](7063-pseudo-volume-textures-with-per-voxel-lighting.md) which recomputes lighting per frame via secondary ray marches, this method performs a single precomputation pass per light source direction to generate a static light map volume.

### [Path Tracing and Sampling](2526-path-tracing-and-sampling.md)
Path Tracing and Sampling is a Monte Carlo method for estimating light transport by tracing sequences of connected rays (paths) from the camera into the scene, handling both surface scattering and volumetric interactions. It solves the rendering equation by stochastically sampling light paths that connect a pixel on the camera sensor to an emitter, accumulating radiance through throughput vectors updated at each interaction. Unlike bidirectional methods that connect camera and light subpaths, this approach constructs paths solely from the camera boundary to the light source, terminating via Russian Roulette. It sets itself apart from sibling methods like [Volumetric Path Tracing](1863-volumetric-path-tracing.md) by serving as the foundational unidirectional framework that can be extended with specific volume sampling strategies (e.g., delta tracking) or surface shading models, rather than being a specialized volume-only integrator itself.

### [Shadow Ray Casting](2796-shadow-ray-casting.md)
Shadow Ray Casting evaluates visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume by casting rays toward light sources to determine occlusion [G]. It differs from its siblings [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) and [Direct Lighting and Shading](3953-direct-lighting-and-shading.md) by focusing specifically on the geometric or volumetric transmission test (shadow determination) as a distinct step or component, rather than integrating the full light transport equation or shading model in a single pass [G]. It differs from [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md) by typically evaluating shadows per-shading-point or per-ray rather than using a global slice-based accumulation, and from [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md) by not relying on density thresholding for shadow boundaries but rather on explicit ray traversal or intersection tests [G].

### [Shadow Mapping](2934-shadow-mapping.md)
Shadow Mapping is a technique to detect cast shadows by rendering a depth map from the light's viewpoint and comparing it with the 3D points obtained from the camera's depth map. It solves the problem of determining visibility between a surface point and a light source without the computational cost of ray casting for every fragment [G]. It sets itself apart from [Shadow Ray Casting](2796-shadow-ray-casting.md) by using a pre-rendered depth texture (shadow map) for batched visibility tests, and from [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md) by operating in screen space rather than object space.

### [Direct Light Sampling](3337-direct-light-sampling.md)
Direct Light Sampling is a technique for visualizing shadows and light contributions in participating media by explicitly shooting a ray from an intersection point toward a light source. It estimates direct illumination at runtime, relying on the assumption that direct lighting can be computed separately from pre-computed indirect irradiance. The method handles different light types and ensures the path is not blocked by other geometry.

### [Direct Lighting and Shading](3953-direct-lighting-and-shading.md)
Direct Lighting and Shading computes the illumination at a specific point within or on the boundary of a volume by evaluating the direct contribution from light sources, typically using local visibility tests. It solves the problem of determining how much light reaches a surface or volume element from immediate sources, distinguishing itself from global illumination methods by ignoring indirect bounces. Unlike [Lighting Models](2056-lighting-models.md) which may define broader material responses, this method focuses on the calculation of the lighting term itself, often relying on shadow maps or ray-marching for visibility.

### [Light Propagation Volumes](4332-light-propagation-volumes.md)
Light Propagation Volumes (LPV) is a real-time global illumination technique that approximates first-bounce indirect lighting by discretizing the scene into a 3D grid of voxels, where each voxel stores a directional distribution of radiance encoded as Spherical Harmonics (SH). It solves the problem of dynamic indirect lighting and color bleeding in real-time engines by injecting light from Reflective Shadow Maps (RSM) into the volume and propagating it through neighbor interactions, avoiding the high cost of full path tracing or static lightmaps. Unlike Voxel Cone Tracing, which uses cone-based ray marching for specular reflections and soft shadows at higher performance cost, LPV focuses on diffuse indirect lighting via SH interpolation, making it more performant but less precise.

### [Reflection Probes](4344-reflection-probes.md)
Reflection probes solve the problem of computing environment-based reflections for surfaces by sampling precomputed or dynamically updated environment maps. They trade spatial precision for increased angular resolution by distributing a sparse set of environment maps throughout the scene.

### [Ambient Occlusion via Geometry/Neighbors](5936-ambient-occlusion-via-geometry-neighbors.md)
This family of methods estimates local ambient occlusion by querying explicit geometric representations (such as Signed Distance Fields or voxel grids) or by analyzing the spatial distribution of neighboring voxels, rather than relying on screen-space depth buffers or global ray tracing [G]. It differs from screen-space techniques like [SSAO](3980-screen-space-ambient-occlusion-ssao.md) by leveraging global geometric data to ensure accurate occlusion for self-occluding structures invisible to the camera, and from global methods like [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) by restricting queries to a local vicinity to reduce computational cost [G].

### [Positional & Normal-Based Voxel Shadowing](6206-positional-normal-based-voxel-shadowing.md)
Positional & Normal-Based Voxel Shadowing is a heuristic method for calculating per-face illumination multipliers in voxel-based environments without performing ray tracing or volume integration. It solves the problem of flat, unlit voxel aesthetics by simulating directional shading using only the block's world coordinates, its material type, and the geometric normal of the visible face. It differs from [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) and [Shadow Ray Casting](2796-shadow-ray-casting.md) by avoiding expensive visibility tests along light vectors, and from [Volume Ambient Occlusion](17885-volume-ambient-occlusion.md) by computing shading per-face based on discrete block properties rather than integrating a continuous density field.

### [Light Format](6789-light-format.md)
The Light Format defines the data structure for storing light source parameters in a CUDA-based raymarching engine. It enables efficient host-to-device memory transfer for local illumination evaluation in participating media.

### [Soft Shadows via Area Lights](7320-soft-shadows-via-area-lights.md)
This method models shadows cast by light sources with spatial extent, allowing points in space to be partially occluded rather than fully binary. It replaces a single boolean shadow test with area sampling to produce natural soft shadows.

### [Gaussian Splatting Shadows](7956-gaussian-splatting-shadows.md)
This method renders nearly-soft dynamic shadows for scenes represented by Gaussian splats by projecting the splats into a light-view space and performing depth-based occlusion testing. It differs from traditional volumetric shadow ray casting by leveraging the explicit Gaussian kernel representation to generate a depth image directly, avoiding the need for ray-marching through a density field. Unlike hard shadow mapping, it computes shadowing probabilities using Chebyshev’s inequality to approximate soft shadow edges, balancing performance and visual quality for dynamic particle systems.

### [Minecraft-style Static Lighting Algorithm](10978-minecraft-style-static-lighting-algorithm.md)
This method approximates global illumination in voxel-based environments by baking static lighting data directly into mesh vertices. It solves the problem of efficient indirect illumination in large, dense voxel worlds by decoupling direct sunlight calculation from indirect light diffusion. Unlike dynamic lighting systems that recalculate illumination every frame, this approach precomputes light values, offering a significant performance trade-off for static scenes at the cost of inability to handle dynamic light sources or moving geometry. It is distinct from [Light Propagation Volumes](4332-light-propagation-volumes.md) in its use of a discrete, iterative diffusion pass rather than continuous volume propagation, and from [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md) by operating on a discrete grid with integer light levels rather than continuous ray marching [G].

### [Layered Polygonal Area Lights](11002-layered-polygonal-area-lights.md)
Layered Polygonal Area Lights (LPAL) is a real-time rendering technique for computing the indirect illumination of emissive, inhomogeneous participating media as reflected off glossy surfaces. It solves the problem of efficiently evaluating the volume integral for light transport from a volume to a surface point by decomposing the volume into parallel planar slices, each treated as a virtual area light. Unlike Voxel Cone Tracing (VCT) or sparse VPL sampling, LPAL analytically integrates light contributions over these cutting sections while accounting for extinction within the intervals between slices, providing higher visual quality for glossy reflections at comparable computational costs.

### [Surface Shading Effects](11369-surface-shading-effects.md)
Surface Shading Effects evaluate visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, modulating scattered light or surface color based on local density, normals, and occlusion [G]. Unlike sibling methods that compute full light transport or complex shadow maps, this family focuses on lightweight per-sample attenuation factors or explicit surface shading models for voxel structures, prioritizing performance and visual plausibility [G].

### [Primary Shading](12386-primary-shading.md)
Primary Shading evaluates the final color of traced voxel materials by combining direct lighting, indirect lighting (global illumination/ambient), environment lighting, and subsurface translucency. It provides the core shading pipeline for voxel-based rendering engines, handling diverse material models and lighting modes.

### [Visible Light Collection](13202-visible-light-collection.md)
Visible Light Collection gathers all visible, non-directional lights affecting the world for the current frame. It acts as a preprocessing step that filters and formats light data for downstream volumetric shading systems [G].

### [Topology-aware illumination perception contrast model](14645-topology-aware-illumination-perception-contrast-model.md)
The Topology-aware illumination perception contrast model is a volume rendering framework that utilizes topological attributes derived from a contour tree to automatically generate distinct illuminations for subregions, allowing users to perceive structural differences such as importance and topological distance via lighting cues. It specifically addresses the problem of inner structures being obscured by outer structures in semi-transparent volumes by applying less illuminance to outside structures and higher illuminance to inner structures. Unlike standard lighting models that treat all geometry equally or rely solely on spatial distance, this method maximizes visual perception differences between neighboring objects by optimizing luminance contrast based on topological saliency and persistence.

### [Approximate Image-Space Multidirectional Occlusion Shading (ISMOS)](15202-approximate-image-space-multidirectional-occlusion-shading-i.md)
ISMOS is a screen-space shading technique that computes multidirectional occlusion at the end of a direct volume rendering pipeline using rendered depth and normal buffers, simulating global illumination effects such as shadows and ambient occlusion without preprocessing. It differs from previous image-space models by sampling along the pixel-to-light ray instead of a hemisphere, enabling multiple directional lights with minor overhead.

### [Ambient Volume Illumination](15225-ambient-volume-illumination.md)
Ambient Volume Illumination is a family of local illumination algorithms for direct volume rendering that approximates light transport based on the local "ambient region" of each data point, aiming to reproduce phenomenological illumination effects for interactive performance. It solves the problem of poor spatial depth perception and feature occlusion inherent in simple emission-absorption models by introducing local shadows and indirect light cues. What sets it apart from its siblings is the explicit use of ambient scattering to simulate complex light-matter interactions, providing stronger visual cues for spatial arrangement than ambient occlusion alone.

### [Direct Sunlight Attenuation](15660-direct-sunlight-attenuation.md)
Direct Sunlight Attenuation simulates the reduction of solar intensity as light passes through a participating medium, typically using precomputed ray templates or eye-buffer transparency to determine voxel brightness. It builds on [Local illumination, shadows and ambient occlusion](34-local-illumination-shadows-and-ambient-occlusion.md) by decoupling the direct light contribution into a separate pass that attenuates a distant light source based on integrated density, rather than computing scattering events along the view ray.

### [Light Initialization](17404-light-initialization.md)
Light Initialization prepares the lighting state for a scene by defining light sources, their parameters, and the initial geometric context (normals, directions) required for subsequent shading calculations. It establishes a consistent baseline illumination before iterative refinement or real-time rendering begins. It is distinguished from sibling methods like [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) by focusing on the setup phase—generating light entities and vertex attributes—rather than the per-pixel evaluation of light transport.

### [Smoke Self-Shadowing](17435-smoke-self-shadowing.md)
Smoke Self-Shadowing is a technique for calculating the illumination of smoke volumes by their own internal fire sources, specifically addressing how smoke obstructs light propagation from the fire to itself. It solves the problem of realistic self-occlusion in participating media where the smoke density attenuates the light emitted by the fire, preventing the "brightly lit" but physically incorrect appearance of non-obstructing smoke. It is distinct from general scene shadowing because it focuses on the interaction between the fire light sources and the smoke volume, offering a trade-off between physical accuracy (ray-traced) and performance/smoothness (grid-based).

### [Occlusion-Aware Radiometric Derivatives in Media](19453-occlusion-aware-radiometric-derivatives-in-media.md)
This method approximates the radiance $L(\mathbf{x}, \vec{\omega}_0)$ at a media point $\mathbf{x}$ as a piecewise linear representation of incoming radiance, enabling first- and second-order derivative computation for extrapolation. It extends surface-based radiometric derivative techniques to participating media by using concentric triangulations and geometry terms that explicitly account for transmittance. Unlike surface-only approaches, it models visibility changes as changes in the 3D geometry term between triangle points and the observer, providing a unified formulation for volumetric scenes.

### [Neural Relighting](19893-neural-relighting.md)
Neural Relighting uses neural networks to approximate light transport properties, such as visibility, albedo, and shadowing, to enable the relighting of 3D scenes or objects under new lighting conditions. It addresses the challenge of generating photorealistic images with novel illumination from limited input data, such as single images or multi-view captures, by learning implicit representations of scene appearance and lighting.

### Cloud Shadow Rendering
A pass that renders cloud shadows onto terrain and objects by rendering a sky plane from the light source's perspective [S2, unofficial]. Shadow intensity is determined by the coverage value in the Weather map [S2, unofficial].

### Halfway Vector Slicing for Shadows
A shadow computation method that modifies the slice axis to be the direction halfway between the view and light directions, allowing the same slice to be rendered from both eye and light points of view [S3].
1. Calculate the dot product of light and view directions [S3].
2. If dot product > 0: Slice along vector halfway between light and view directions. Render front-to-back relative to observer [S3].
3. If dot product < 0: Slice along vector halfway between light and inverted view directions. Render back-to-front relative to observer [S3].
4. In both cases, render front-to-back relative to the light [S3].
Care must be taken to maintain slice spacing along view and light directions when light or eye positions change [S3]. If the desired slice spacing along the view direction is $d_v$ and the angle between $\mathbf{v}$ and $\mathbf{l}$ is $\theta$, then the slice spacing along the slice direction is $d_s = \cos\left(\frac{\theta}{2}\right) d_v$ [S3]. Differs from previous hardware shadow work by using an off-screen render buffer instead of a volumetric shadow map, and by modifying the slice axis to allow shared slicing [S3].

### Dynamic Shadow Region Approximation
A technique by Fernandez et al. that subdivides the scene and keeps a list of light sources that will be fully occluded, fully visible, or partially visible to each region of space, using an approximation based on shadow rays to build the data structure at run time for dynamic scenes [S4, unofficial].

### Grid Illumination Method
A method to compute the illumination at an object’s location for outdoor scenes [S5]. Calculate contributions of sky light intensities at grid elements of a movable parallelepiped [S5]. Determine whether or not each grid element is obscured by obstacles using graphics hardware [S5].

### Sky Light Cloud Ambient Occlusion
Soft ambient shadowing provided by the Sky Light component that controls how much light clouds can block from sky and atmosphere lights, progressively reducing light multiple scattering [S6]. The Cloud Ambient Occlusion Strength property controls the strength of the ambient occlusion [S6].

### Light Transport Modeling with BVH Ray Tracing
A method to model incident lighting $L_i(\mathbf{x}, \boldsymbol{\omega}_i)$ by disentangling it into direct and indirect components, weighted by a binary self-occlusion term $O_{mesh}$ evaluated on the explicit mesh using BVH-accelerated ray tracing [S7]. Replace the continuous Gaussian opacity accumulation occlusion term $O_{3dgs}$ with a binary mesh occlusion term $O_{mesh} \in \{0, 1\}$ [S7]. Perform BVH-accelerated ray tracing on the extracted mesh $M$ to evaluate the binary occlusion term $O_{mesh}(\mathbf{x}, \boldsymbol{\omega}_i)$ for light transport [S7]. Light Decomposition: $L_i(\mathbf{x}, \boldsymbol{\omega}_i) = (1 - O(\mathbf{x}, \boldsymbol{\omega}_i)) L_{dir}(\boldsymbol{\omega}_i) + O(\mathbf{x}, \boldsymbol{\omega}_i) L_{ind}(\mathbf{x}, \boldsymbol{\omega}_i)$, where $L_{dir}$ is direct environmental illumination, $L_{ind}$ is indirect inter-reflection, and $O$ is the self-occlusion term [S7]. Using the mesh proxy for occlusion is efficient and accurate because MGadapter ensures shape alignment between 3DGS and the mesh, maintaining consistency between $O_{mesh}$ and ground truth $O_{3dgs}$ [S7].

### Puss in Boots Cloud Illumination
Illuminate clouds by dividing them into zones of first-order scattering (facing the light) and multiple-order scattering (facing away from the light) [S8]. Add an ambient occlusion pass to account for visibility with the help of spherical harmonics [S8].

### Shadow Volume on Segment Blocks
A variation of the shadow volume algorithm applied to segment blocks to calculate simplistic shadowing and sunlight scattering effects on clouds [S8].

### Light and Ambient Influence Multipliers
_LightInfluence/_AmbientInfluence multipliers to control how much scene lights affect the volume, independent of _Intensity (density) [S9, unofficial]. Fixes bug where lightColor was never applied to lightenergy accumulation [S9, unofficial]. Multiplies spotlight contributions by both lightInfluence and spotLightInfluence so the global Light Influence parameter also affects spot lights [S9, unofficial]. Parameters: Light influence multiplier: _LightInfluence; Ambient influence multiplier: _AmbientInfluence; Spotlight influence range: Float with default 0.1 (changed from Range(0,5)) [S9, unofficial].

### Tile Lights as Local Ambient
Tile model's own lights (main lights and night windows) are treated as the ambient class everywhere, removing direction, shadow, and highlight, and removing them from the lightmap bake [S10, unofficial]. In the fog, tile lights add their surface curve without a phase or shadow [S10, unofficial]. Because these lights are no longer static, they leave the lightmap bake [S10, unofficial]. Many areas now have nothing to bake, so the load-screen bake gets shorter or disappears, and those lights run live in the lit pass instead [S10, unofficial]. Vanilla's SetTileLights marks main lights shadow-casting, but this implementation removes shadows [S10, unofficial]. Torches, flame objects, and placed lamps stay real light sources [S10, unofficial].

### Final Composite Pass
Renders the final scene to the output target using an ambient lighting effect, combining camera and scene geometry [S11, unofficial]. Set Ambient effect parameters: World to identity translation, View and Projection to camera matrices, and AmbientIntensity to TEMP_Ambient [S11, unofficial]. Set render target to _outputTarget, clear to LightBlue, apply effect passes, render camera, and render all IRenderable objects [S11, unofficial]. Unset render targets to complete the pass [S11, unofficial].

### Ambient Lighting Pass
A simple pass that applies a uniform ambient color and intensity to geometry, ignoring lighting direction or normals [S11, unofficial]. Vertex Shader: Transform vertex position through World, View, and Projection matrices to clip space [S11, unofficial]. Pixel Shader: Multiply AmbientColor RGB by AmbientIntensity and set alpha from AmbientColor [S11, unofficial]. Uniforms: World (float4x4), View (float4x4), Projection (float4x4), AmbientColor (float4), AmbientIntensity (float) [S11, unofficial].

## Background
Local illumination techniques were classified based on algorithmic concepts exploited to achieve illumination effects, with local region-based techniques considering only the local neighborhood around a voxel [S1]. Gradient-based volumetric shading, exploiting voxel gradients as surface normals similar to the Blinn-Phong model, is widely used for interactive volume rendering [S1]. The reduction in complexity from $O(n^2)$ to $O(n)$ is achieved because other parts of the scene do not need to be considered when computing illumination for the current object [S1].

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
