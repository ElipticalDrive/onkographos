# Volumetric Shadow Sampling and Ray Casting

Also called: Volumetric Ray Casting with Shadows, Volumetric Shadow Ray Casting

## Overview
Volumetric Shadow Sampling and Ray Casting computes local illumination in participating media by estimating the attenuation of light as it travels from a light source through the volume to a shading point [S1, book]. It solves the problem of realistic shadowing in volumes where occlusion is distributed throughout the medium rather than at a single surface boundary. It differs from hard shadow methods by integrating density along the path from the light to the shading point [S1, book].

## Shared principles

## Subtopics

### [Volumetric Soft Shadowing](4507-volumetric-soft-shadowing.md)
Estimates soft shadows in participating media by sampling along random directions towards the light, weighting samples by local density and distance. It sets itself apart from deterministic siblings by using stochastic sampling to approximate penumbra. Choose it when soft, diffuse shadow transitions are required.

### [Half-Angle Slice Rendering](9979-half-angle-slice-rendering.md)
Computes volumetric shadows and local illumination in participating media, specifically optimized for particle systems and voxel-based atmospheric data. It sets itself apart from ray-marching siblings by using geometric slicing and blending along a bisecting vector instead of marching for shadow tests. Choose it for real-time applications with particle or voxel data.

### [Soft BiF Volumetric Shadows](18810-soft-bif-volumetric-shadows.md)
A real-time technique for generating high-quality volumetric shadows by combining downsampled ray marching with bilateral interpolation along view rays. It sets itself apart from brute-force siblings by excluding points blocked by obstacles using cube shadow maps, reducing computational cost while preserving crisp shadow boundaries. Choose it for interactive applications requiring soft shadows.

### [Light Space Raymarching with Shadow Mapping](21579-light-space-raymarching-with-shadow-mapping.md)
Evaluates light intensity by marching a ray from the camera toward the light source within the light's coordinate space. It sets itself apart from view-space siblings by transforming the ray into light clip space for direct depth comparison against a shadow map. Choose it when shadow map integration is preferred for visibility testing.

### Shadow Ray Marching
Calculates sunlight contribution by casting a shadow ray from the surface towards the sun. If the shadow ray hits an object, the point is in shadow [S2, unofficial]. If `SUN_ENABLED`, the sun direction is calculated, and if the dot product of the normal and sun direction is positive, a shadow ray is marched from `position + normal * 0.001` in the sun direction for 64 steps [S2, unofficial]. If the ray does not hit an object, the sun contribution is `SUN_COLOR * nDotL * sceneData.sunIntensity` [S2, unofficial].

### Half-Angle Shadow Opacity Sampling
In the render vertex shader, light-space texture coordinates for opacity lookup are computed as `lightTextureCoordinates = (uLightViewProjection * vec4(position, 1.0)) * 0.5 + 0.5` [S3, unofficial]. The opacity is sampled from `uOpacityTexture` using these coordinates [S3, unofficial]. In the floor fragment shader, light-space coordinates for the floor position are computed and sampled; if outside [0,1], opacity is 0 [S3, unofficial]. The final floor shadow color is `FragColor = vec4(0.0, 0.0, 0.0, opacity * 0.5)` [S3, unofficial].

### Volumetric Cloud Shadow Quality Adjustment
To increase the quality of volumetric cloud shadows on a directional light, the Volumetric Cloud property `Trace Sample Count Scale` and the Directional Light property `Cloud Shadow Ray Sample Count Scale` must be increased [S4]. The low default resolution of the cloud's shadow quality is compensated by adjusting console variables `r.SkyAtmosphere.FastSkyLUT.Width` and `r.SkyAtmosphere.FastSkyLUT.Height`, with a recommended starting value of 256 for both [S4].

### Low-pass Filtered Volumetric Shadows
A method to compute volumetric soft shadows for interactive direct volume visualization by convolving the classified data set with a low-pass filter, avoiding hard shadow edges and noise-like visual patterns [S5, unofficial]. A three-dimensional summed area table (3D SAT) is aligned with the light source to evaluate soft shadows for each point in constant time, avoiding expensive shadow ray marching [S5, unofficial]. The softness of the shadows can be controlled interactively [S5, unofficial]. Hard shadows and vortex features can visually interfere with each other due to similar scale, hampering perception of depth; this method reduces distracting streak patterns [S5, unofficial].

### Volumetric Shadow Bake Shader for Clouds
A compute shader that populates local ambient occlusion and computes voxel-specific shadow transmittance for a 3D cloud volume [S6, unofficial]. It populates the local ambient occlusion (G channel) based on neighbor evaluated densities from the A channel, and marches towards the sun direction (`u_primaryLightDir`) to compute voxel-specific shadow transmittance, storing it in the B channel [S6, unofficial]. The computation is processed in a performance-optimal, staggered 2x2 Bayer-aligned fashion [S6, unofficial]. The 3D texture channels are: A = baseDensity (input for AO), G = local ambient occlusion, B = shadow transmittance [S6, unofficial].

### Pre-filtered Deep Shadow Maps
A technique for generating high-quality shadows for mesh and volumetric data using pre-filtered deep shadow maps to exhibit faster lookups [S7, unofficial]. Hadwiger, Kratz, Sigg and Bühler (2006) adopted this algorithm for volumetric ray casting on GPUs, generating anti-aliased images using a pre-computed lookup table [S7, unofficial].

### NeDF Shadow Mapping
A shadow generation method using shadow mapping concepts combined with NeDF, avoiding volumetric evaluation for each sample point to reduce time consumption [S8]. Traditional NeRF shadows require volumetric evaluation for each sample along a ray, significantly increasing time; this method uses NeDF depth to quickly determine shadow status [S8].

### Geometrical-Based Volumetric Shadows
A method that sorts geometric-based shadow quads in back-to-front order relative to the viewer [S9, unofficial].

### Volumetric Shadow Depth Peeling
A method that uses depth peeling instead of shadow polygons to render volumetric shadows [S9, unofficial]. It guarantees geometric-based shadows do not overlap by creating them from image-based shadows [S9, unofficial].

## Background
The inclusion of the term $C_l(s) = C_L \exp\left(-\int_s^T \mu(t) dt\right)$ into the volume rendering integral produces volumetric shadows, which give greater realism to the image [S1, book]. In practice, applications that compute volumetric shadows are less common due to the added computational complexity, but an interactive hardware-based approach has been recently proposed [S1, book]. The technique of Low-pass Filtered Volumetric Shadows was published at IEEE SciVis 2014, and an image using it won 1st place in the Computer Graphics Forum Cover Image Contest 2014 [S5, unofficial]. Pre-filtered deep shadow maps were adopted for volumetric ray casting on GPUs by Hadwiger, Kratz, Sigg and Bühler (2006) [S7, unofficial].

## Sources
[S1] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S2] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S3] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
[S4] Volumetric Cloud Component in Unreal Engine | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
[S5] Volume Rendering, https://cg.ivd.kit.edu/publications/2015/marco/VolumeRendering.pdf, fetched 2026-10-28 (unofficial)
[S6] Enhance volumetric clouds system with precomputed density, 3D AO and shadow transmittance, https://github.com/ricecake/boidsish/pull/708, fetched 2026-10-27 (unofficial)
[S7] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S8] A General Implicit Framework for Fast NeRF Composition and Rendering, https://doi.org/10.1609/aaai.v38i3.27952, fetched 2026-10-29
[S9] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
