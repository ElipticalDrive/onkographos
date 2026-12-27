# Volumetric Shadow Sampling and Ray Casting
Also called: Volumetric Ray Casting with Shadows, Volumetric Shadow Ray Casting
## Overview
Volumetric Shadow Sampling and Ray Casting computes shadows within participating media by evaluating visibility from a light source to points in the volume, attenuating light based on the path integral of extinction [S1, book]. It solves the problem of realistic light attenuation caused by the volume itself, which standard surface shadowing ignores [S1, book]. Unlike sibling methods that rely on pre-computed buffers, lookup tables, or specific geometric approximations, this family encompasses general ray-casting approaches that directly integrate extinction along paths.

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. Usually, a simple absorption and emission model is used because it is relatively cheap to evaluate and gives good enough results [S1, book].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Volumetric Soft Shadowing](4507-volumetric-soft-shadowing.md)
Volumetric Soft Shadowing is a local illumination technique that estimates soft shadows within participating media by sampling along random directions towards the light, weighting samples by density and distance. It differs from hard shadow methods by approximating the penumbra through statistical sampling of the volume's extinction along stochastic paths, rather than binary occlusion tests. It builds on [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md) by replacing deterministic ray marching with randomized directional sampling to achieve smoother shadow transitions.

### [Half-Angle Slice Rendering](9979-half-angle-slice-rendering.md)
Half-Angle Slice Rendering is a technique for computing volumetric shadows and local illumination in participating media, specifically designed for particle systems and voxel-based atmospheric data. It solves the problem of efficiently accumulating shadowing information while rendering volume slices by projecting the volume onto a single 2D shadow buffer. Unlike methods that require complex 3D texture lookups or separate light-space rendering passes, this method calculates a "half-angle" vector between the view and light directions, allowing the same set of slices to be composited into an eye buffer (for final image accumulation) and a light buffer (for shadow attenuation). It is distinct from voxel-based volume rendering approaches that require 3D textures or octrees, as it relies only on particle sorting and a single 2D shadow buffer.

### [Soft BiF Volumetric Shadows](18810-soft-bif-volumetric-shadows.md)
Soft BiF Volumetric Shadows (SoftBiF-VS) is a real-time technique for generating high-quality volumetric shadows by combining sparse ray marching with bilateral interpolation. It solves the problem of excessive computational cost in brute-force volumetric shadowing while maintaining the crispness of shadow boundaries. Unlike conventional ray marching that evaluates all sample points along a view ray regardless of occlusion, SoftBiF-VS excludes points blocked by obstacles using cube shadow maps and applies bilateral filtering to smooth the transition of shadows along view rays.

### [Light Space Raymarching with Shadow Mapping](21579-light-space-raymarching-with-shadow-mapping.md)
Light Space Raymarching with Shadow Mapping is a local illumination technique that evaluates light intensity contribution along a ray by performing raymarching in light space, incorporating shadow visibility via shadow maps and anisotropic scattering. It differs from standard camera-space raymarching by transforming the ray trajectory into the light's coordinate system, allowing direct depth comparison against a pre-rendered shadow map to determine occlusion.

### Shadow Ray Marching
- **Definition:** Calculates sunlight contribution by casting a shadow ray from the surface towards the sun. If the shadow ray hits an object, the point is in shadow [S2, unofficial].
- **Steps:** If `SUN_ENABLED`, calculate `sunDir` from `sceneData` [S2, unofficial]. Calculate `nDotL = max(dot(normal, sunDir), 0.0)` [S2, unofficial]. If `nDotL > 0`, create `shadowOrigin = position + normal * 0.001` [S2, unofficial]. March shadow ray using `March(shadowOrigin, sunDir, 64)` [S2, unofficial]. If `shadowRay.status != 2` (no hit), `sunContribution = SUN_COLOR * nDotL * sceneData.sunIntensity` [S2, unofficial].

### Half-Angle Shadow Opacity Sampling
- **Steps:** In the render vertex shader, compute light-space texture coordinates for opacity lookup: `lightTextureCoordinates = (uLightViewProjection * vec4(position, 1.0)) * 0.5 + 0.5` [S3, unofficial]. Sample opacity from `uOpacityTexture` using the light-space coordinates: `vOpacity = texture(uOpacityTexture, lightTextureCoordinates).a` [S3, unofficial]. In the floor fragment shader, compute light-space coordinates for the floor position and sample opacity [S3, unofficial]. If coordinates are outside [0,1], set opacity to 0 [S3, unofficial].
- **Formula:** Final floor shadow color: `FragColor = vec4(0.0, 0.0, 0.0, opacity * 0.5)` [S3, unofficial].

### Volumetric Cloud Shadow Quality Adjustment
- **Steps:** To increase the quality of volumetric cloud shadows on a directional light, increase the Volumetric Cloud property `Trace Sample Count Scale` [S4]. Increase the Directional Light property `Cloud Shadow Ray Sample Count Scale` [S4]. Compensate for the low default resolution of the cloud's shadow quality by adjusting console variables `r.SkyAtmosphere.FastSkyLUT.Width` and `r.SkyAtmosphere.FastSkyLUT.Height` [S4]. A recommended starting point is a value of 256 for both width and height [S4].

### Low-pass Filtered Volumetric Shadows
- **Definition:** A method to compute volumetric soft shadows for interactive direct volume visualization by convolving the classified data set with a low-pass filter, avoiding hard shadow edges and noise-like visual patterns [S5, unofficial].
- **Steps:** Align a three-dimensional summed area table (3D SAT) with the light source [S5, unofficial]. Evaluate soft shadows for each point in constant time using the 3D SAT, avoiding expensive shadow ray marching [S5, unofficial].
- **Parameters:** Softness of the shadows, which can be controlled interactively [S5, unofficial].
- **Pitfalls:** Hard shadows and vortex features can visually interfere with each other due to similar scale, hampering perception of depth; this method reduces distracting streak patterns [S5, unofficial].

### Volumetric Shadow Bake Shader for Clouds
- **Definition:** A compute shader that populates local ambient occlusion and computes voxel-specific shadow transmittance for a 3D cloud volume [S6, unofficial].
- **Steps:** Populate the local ambient occlusion (G channel) based on neighbor evaluated densities from the A channel [S6, unofficial]. March towards the sun direction (`u_primaryLightDir`) to compute voxel-specific shadow transmittance [S6, unofficial]. Store the computed shadow transmittance in the B channel [S6, unofficial]. Process the computation in a performance-optimal, staggered 2x2 Bayer-aligned fashion [S6, unofficial].
- **Parameters:** `u_primaryLightDir`: The direction to the sun, used for marching to compute shadow transmittance [S6, unofficial].
- **Layout:** The 3D texture channels are: A = baseDensity (input for AO), G = local ambient occlusion, B = shadow transmittance [S6, unofficial].

### Pre-filtered Deep Shadow Maps
- **Definition:** A technique for generating high-quality shadows for mesh and volumetric data using pre-filtered deep shadow maps to exhibit faster lookups [S7, unofficial].
- **Usage:** Hadwiger, Kratz, Sigg and Bühler (2006) adopted this algorithm for volumetric ray casting on GPUs, generating anti-aliased images using a pre-computed lookup table [S7, unofficial].

### NeDF Shadow Mapping
- **Definition:** A shadow generation method using shadow mapping concepts combined with NeDF, avoiding volumetric evaluation for each sample point to reduce time consumption [S8].
- **Comparison:** Traditional NeRF shadows require volumetric evaluation for each sample along a ray, significantly increasing time [S8]. This method uses NeDF depth to quickly determine shadow status [S8].

### Geometrical-Based Volumetric Shadows
- **Definition:** A method that sorts geometric-based shadow quads in back-to-front order relative to the viewer [S9, unofficial].

### Volumetric Shadow Depth Peeling
- **Definition:** A method that uses depth peeling instead of shadow polygons to render volumetric shadows [S9, unofficial]. A method that guarantees geometric-based shadows do not overlap by creating them from image-based shadows [S9, unofficial].

## Background
The inclusion of volumetric shadows, where light received at a sample point $s$ is attenuated by volume densities on its path from the light source to $s$, produces greater realism in images [S1, book]. The term for the light color at sample $s$ is $C_l(s) = C_L \exp\left(-\int_s^T \mu(t) dt\right)$, where $C_L$ is the light source color and $T$ is the distance from $s$ to the light source [S1, book]. In practice, applications that compute volumetric shadows are less common due to the added computational complexity, but interactive hardware-based approaches have been proposed [S1, book].

Pre-filtered deep shadow maps were introduced by Lokovic and Veach (2000) for mesh and volumetric data, exhibiting faster lookups [S7, unofficial]. Hadwiger, Kratz, Sigg and Bühler (2006) adopted this algorithm for volumetric ray casting on GPUs [S7, unofficial]. Low-pass filtered volumetric shadows were published in a conference paper at IEEE SciVis 2014, using a 3D summed area table aligned with the light source to enable efficient evaluation in constant time [S5, unofficial].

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
