# Shadow Ray Casting

Also called: ShadowCaster Ray Casting

## Overview
Shadow Ray Casting evaluates visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume by casting rays toward light sources to determine occlusion [G]. It differs from its siblings [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) and [Direct Lighting and Shading](3953-direct-lighting-and-shading.md) by focusing specifically on the geometric or volumetric transmission test (shadow determination) as a distinct step or component, rather than integrating the full light transport equation or shading model in a single pass [G]. It differs from [Two-Pass Shadow Casting (Kajiya and Von Herzen)](2196-two-pass-shadow-casting-kajiya-and-von-herzen.md) by typically evaluating shadows per-shading-point or per-ray rather than using a global slice-based accumulation, and from [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md) by not relying on density thresholding for shadow boundaries but rather on explicit ray traversal or intersection tests [G].

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. Usually, a simple absorption and emission model is used because it is relatively cheap to evaluate and gives good enough results [G].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Ambient Occlusion via Shadow Rays](878-ambient-occlusion-via-shadow-rays.md)
Estimates local geometric occlusion by casting shadow rays into the hemisphere above a surface point to determine visibility. It differs from its parent [Shadow Ray Casting](2796-shadow-ray-casting.md) by specifically integrating these visibility checks over the hemisphere to approximate indirect lighting attenuation, and from [Lookup Table Shadow Rendering](3588-lookup-table-shadow-rendering.md) by computing visibility dynamically per pixel rather than relying on precomputed spatial lookups.

### [Lookup Table Shadow Rendering](3588-lookup-table-shadow-rendering.md)
A fast, one-pass shadowing technique implemented within the VolPack library for volume rendering. It solves the problem of computing shadows in participating media by precomputing shadow attenuation factors into lookup tables, avoiding the per-voxel ray casting overhead of standard shadow ray casting. Unlike [Shadow Ray Casting](2796-shadow-ray-casting.md), which casts rays for each sample, this method accelerates shadow computation by leveraging table lookups.

### [Recursive Ray Tracing](5600-recursive-ray-tracing.md)
Extends basic ray casting by handling diffuse reflection, specular reflection, and transmission (refraction) through the recursive tracing of rays upon intersection with objects. It solves the problem of limited visual realism in simple ray casting by adding global illumination effects such as shadows, reflections, and refractions, distinguishing itself from its sibling [Shadow Ray Casting](2796-shadow-ray-casting.md) by treating shadow determination as just one component of a broader recursive shading model that includes surface interactions.

### [Bounded Directional Shadow Ray Generation](12387-bounded-directional-shadow-ray-generation.md)
Generates bounded directional shadow rays for hard, soft-area, contact, and hybrid shadow modes in voxel-based volume rendering. It converts authored metric distances into the tracer's voxel-index units and dispatches shadow rays based on a primary ray hit, supporting up to 16 samples per ray. Unlike [Shadow Resolve](12388-shadow-resolve.md) which may use deferred accumulation, this method explicitly constructs ray origins and directions for immediate traversal, and differs from [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md) by using a fixed-capacity buffer with specific bias and contact-distance constraints.

### [Shadow Resolve](12388-shadow-resolve.md)
Reduces per-pixel shadow-ray casting results into a single continuous directional-light visibility value and the penumbra width in metres for spatial denoising. It differs from its sibling methods by operating as a post-processing reduction step that consumes pre-computed shadow trace results rather than generating rays itself, specifically handling the transition from discrete sample hits to continuous visibility and penumbra metrics required for soft shadow denoising.

### [Shadow Volume Atmospheric Scattering](13668-shadow-volume-atmospheric-scattering.md)
A real-time rendering method for atmospheric light scattering and volumetric shadows that computes the direct contribution of a participating medium on any surface using an analytical expression of the light transport equation, avoiding precomputation and texture memory. It differs from volume rendering methods (e.g., shadow maps) by not requiring texture memory and avoiding sampling artifacts for sharp edges like light shafts, and differs from other direct representation methods by integrating volumetric shadows. The method decomposes the light contribution along a view ray into a sum of differences between lit segments, using shadow planes and stencil buffers to handle occlusion and bounded media.

### [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md)
Computes local illumination in participating media by estimating the attenuation of light as it travels from a light source through the volume to a shading point. It solves the problem of realistic shadowing in volumes where occlusion is distributed throughout the medium rather than at a single surface boundary. It differs from hard shadow methods by integrating density along the path from the light, and from sibling techniques like [Half-Angle Slice Rendering](9979-half-angle-slice-rendering.md) or [Light Space Raymarching](21579-light-space-raymarching-with-shadow-mapping.md) by typically relying on direct ray integration or stochastic sampling along the light vector rather than pre-computed buffers or light-space transformations.

### [Object Insertion and Shadow Casting](16178-object-insertion-and-shadow-casting.md)
A hybrid rendering strategy for compositing virtual 3D objects into real-world images by casting rays from the camera to estimate intersections with the inserted object's mesh. It distinguishes itself from standard compositing and similar recent approaches by being visibility-aware: it simultaneously casts object shadows into the scene and scene shadows onto the object, ensuring physically plausible lighting interactions when the object enters existing shadows.

### [Extended Triangle Shadow Testing with Barycentric Coordinates](17431-extended-triangle-shadow-testing-with-barycentric-coordinate.md)
A technique to compute soft shadows (penumbra) by extending shadow-casting triangles and testing rays against the extended area using barycentric coordinates to determine attenuation. Unlike classic shadow testing which returns a binary hit/miss, this method returns a percentage (attenuation), allowing for smooth penumbra transitions without generating additional geometry. It is more expensive than binary testing but not significantly so, and hitting these extended triangles does not necessarily end shadow testing unless full occlusion is achieved.

### Thin-Walled Glass with Airy Film
A rendering mode for thin-walled glass (window panes, bulbs, soap bubbles) that skips refraction offset and interior medium, using an optional Airy film as the wall itself [S2, unofficial]. Shadow rays pass through with colored transmittance, and the straight-through BSDF event keeps the previous vertex's MIS state, preventing double counting with other strategies [S2, unofficial]. It is crucial to ensure MIS consistency between the straight-through BSDF and other sampling strategies to avoid double counting [S2, unofficial].

### Mean Intensity Projection
A variation of ray casting that projects the mean intensity along the ray [S3, unofficial]. The output $C(R)$ is determined by the mean scalar value $B$ along the ray: $C(R) = B$ [S3, unofficial].

### Heidelberg Ray-Tracing Model
Propagates shadow rays simultaneously slice-by-slice and in the same general direction as rendering [S4, unofficial].

### Shadow Camera Targeting
Algorithm to position the shadow camera target and light position based on camera view direction and ground intersection, ensuring shadows remain stable and within the shadow map bounds [S5, unofficial]. It gets the camera forward vector `fw`, initializes distance `t = H * 0.5` (where H is shadow half-width), and clamps `t` to intersection with ground plane y=1 if the camera is looking down (`fw.y < -0.02`): `t = Math.min(t, Math.max(0, (cam.position.y - 1) / -fw.y))` [S5, unofficial]. It calculates a focus point `f = cam.position + fw * t`, snaps it to the shadow map texel grid to reduce jitter, and sets the sun position to `f + sunDir * 130` [S5, unofficial].

### Light Buffer
A data structure that accelerates shadow ray tracing by storing a list of polygons lying in a specific direction relative to a light source, allowing the system to find any intersection with an opaque object without tracing individual rays [S6, unofficial]. It constructs a "direction cube" where each cell/direction contains a list of polygons, either during preprocessing by scan conversion onto the cube's sides or on demand by inserting an occluder whenever one is found [S6, unofficial].

### Shadow Ray Packet Generation
Generates a packet of shadow rays from visible points to a light source, mapping original ray indices to packet indices [S7, unofficial]. It initializes `curr = 0`, loops through rays, and if `mask[i] != 0`, gets the destination position, calculates the direction, sets the shadow ray direction, maps the original index to the packet index, and initializes the occluded status and t value [S7, unofficial]. If `mask[i] == 0`, it sets the mapping to -1 [S7, unofficial]. After the loop, it sets the shared origin, ray count, and flags [S7, unofficial].

### Parcel Shadow Casting
Casts a simplified shadow of clouds on the OpenGL terrain by shooting rays from the light source towards the ground to collect cloud opacities in a 2D texture in the first pass, and blending the collected cloud opacities with the scene at high resolution in the second pass [S8].

## Background
The term "ShadowCaster" is associated with a 1993 game by Raven Software, which incorporated ray casting with rotated sectors to allow non-orthogonal walls and variable heights [S1]. This technique built upon earlier ray casting foundations, such as those used in id Software's engines, to enhance level complexity while maintaining performance [S1].

## Sources
[S1] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S2] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S3] Direct Volume Rendering Direct Volume Rendering. What is volume rendering?. Accumulate information along 1 dimension line through volume. Volume rendering vs. isosurfaces. No intermediate geometry No, https://www.slideserve.com/lenci/direct-volume-rendering, fetched 2026-10-25 (unofficial)
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] sh1ftmaker/voxel-wars, https://github.com/sh1ftmaker/voxel-wars, fetched 2026-10-28 (unofficial)
[S6] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S7] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
[S8] Real-time Landscape-size Convective Clouds Simulation and Rendering, https://doi.org/10.2312/vriphys.20171078, fetched 2026-10-26
