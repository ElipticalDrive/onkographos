# Custom Shading Models

Also called: Custom Shading Routines, Per-voxel Shading Callbacks

## Overview
Custom Shading Models provide a framework for defining arbitrary lighting and color computation logic for volume rendering, typically executed per-voxel or per-surface-point during ray marching [G]. They solve the limitation of fixed-function shading pipelines by allowing developers to implement specific aesthetic styles, physically-based models, or gradient-free approximations directly within the rendering loop [G]. This family is distinguished from sibling methods like [Standard Lighting Models](2055-lighting-and-shading-models.md) by its extensibility; rather than selecting a pre-defined BRDF, the user defines the shading function itself, often via callbacks or custom shader code [S1].

## Shared principles
Builds on the shared principles of [Lighting and Shading Models](2055-lighting-and-shading-models.md) [G].

## Subtopics

### [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md)
The GGX Microfacet BRDF is a physically-based specular reflection model that approximates surface roughness using the Generalized Trowbridge-Reitz (GGX) Normal Distribution Function (NDF) combined with the Schlick Fresnel approximation and a geometry function. It solves the problem of realistically rendering metallic and plastic surfaces by decomposing reflectance into diffuse and specular components, where the specular lobe's shape is controlled by a roughness parameter. It sets itself apart from simpler models like [Blinn-Phong with Metallic Reflections](4252-blinn-phong-with-metallic-reflections.md) by providing a physically grounded energy distribution that handles grazing angles more accurately, and from [Microfacet BRDF with Simplified GGX and Schlick Fresnel](10259-microfacet-brdf-with-simplified-ggx-and-schlick-fresnel.md) by using the standard Cook-Torrance formulation without embedding specific engine simplifications.

### [Light Evaluation for SDF Faces](3751-light-evaluation-for-sdf-faces.md)
This method applies diffuse, specular, and ambient lighting to a face color based on a surface normal and light direction. It operates directly on discretized face geometry data rather than integrating light along a ray.

### [Blinn-Phong with Metallic Reflections](4252-blinn-phong-with-metallic-reflections.md)
A custom shading model for ray-marched signed distance fields (SDFs) that extends the standard Blinn-Phong model with environment reflections weighted by a Schlick-like Fresnel term and emissive contributions. It is designed for stylized "neon city" or "wet asphalt" aesthetics where material properties transition between diffuse and metallic based on a scalar metalness parameter.

### [Multidirectional Occlusion Shading](7667-multidirectional-occlusion-shading.md)
Multidirectional Occlusion Shading (MOS) is a shading model for direct volume rendering that simulates directional light scattering to provide realistic soft shadows and depth cues. It extends the original Directional Occlusion Shading (DOS) model by allowing arbitrary light source positioning within the hemisphere defined by the view vector, rather than constraining the light to the viewing direction. Unlike gradient-based shading models, MOS is gradient-free, making it suitable for noisy modalities like ultrasound where gradient estimation performs poorly. It achieves this by using elliptical convolution kernels derived from a tilted cone-shaped phase function, decoupling the light direction from the view direction without requiring precomputation.

### [Single-Atomic High-Quality Robust Variant (HQS1R)](10218-single-atomic-high-quality-robust-variant-hqs1r.md)
HQS1R is a high-quality point cloud rendering method that reduces aliasing by blending overlapping points together, similar to mipmapping. It is a simplified, compute-based implementation of the blending algorithm from [BHZK05], designed to be faster than aliased `GL_POINTS` results while providing anti-aliasing. It sets itself apart from its siblings by using a single 64-bit atomic instruction per point in the fast path, with overflow protection via fallback buffers to prevent artifacts when more than 255 points contribute to a pixel. Unlike surface splatting [ZPVG01], it blends overlapping points without considering oriented disks with variable radii.

### [YUV Color Space Shading with Glow](11187-yuv-color-space-shading-with-glow.md)
This method performs volume raycasting illumination in the YUV color space to decouple luminance from chrominance. It solves the problem of applying lighting effects while preserving color perception, and adds volumetric glow effects via auxiliary texture lookups. It differs from standard RGB shading by operating on luminance ($Y$) and chrominance ($U, V$) channels separately, enabling specific operations like luminance clamping and glow mapping that are less intuitive in RGB.

### [Tangent Space Shading](12616-tangent-space-shading.md)
Tangent Space Shading is a gradient-less lighting technique that approximates the diffuse lighting component of the Phong shading model without computing explicit gradients for every texel. It uses a double-pass rendering approach with offset texture coordinates to effectively compute the component of the gradient along the light vector.

### [Voxel-Specific Shading Pipelines](17027-voxel-specific-shading-pipelines.md)
Voxel-Specific Shading Pipelines are image-order rendering techniques that compute lighting and color directly from 3D voxel grid data, bypassing the need for explicit polygonal mesh extraction [G]. They solve the problem of shading volumetric or discrete grid-based assets by integrating material properties, geometry normals, and lighting models into the ray-marching or grid-iteration loop [G]. This family is distinguished from sibling methods by its reliance on discrete grid coordinates and voxel-specific data structures (such as palette indices, simulation channels, or material atlases) rather than continuous Signed Distance Functions (SDFs) or standard triangle meshes [G]. It encompasses [Voxel Shading Pipeline](3898-voxel-shading-pipeline.md), [Fast Shading for Voxel Engines](5606-fast-shading-for-voxel-engines.md), [Voxel Shader Volumetric Ray Marching](16930-voxel-shader-volumetric-ray-marching.md), and [Voxmat Path Tracer](21082-voxmat-path-tracer.md) [G].

### [Cube World Stylized Shading](19520-cube-world-stylized-shading.md)
Cube World Stylized Shading is a fragment shader technique that replicates the specific lighting and ambient occlusion (AO) aesthetic of the game *Cube World*. It solves the problem of creating distinct, stylized shadow bands rather than smooth gradients, using a multi-band AO interpolation model. Unlike basic multiplication shading which creates a single smooth gradient, this method creates distinct bands (exposed, mid-shadow, occluded) with specific tinting, matching the original game's aesthetic.

### [Brick Map Geometric Primitive Shading](20534-brick-map-geometric-primitive-shading.md)
Brick Map Geometric Primitive Shading applies surface shaders to the coarse voxel-based surface representation of a brick map primitive. It solves the problem of rendering complex, implicit-like surfaces defined by brick maps with standard surface materials (e.g., `paintedplastic`, `matte`) or procedural patterns. Unlike standard polygonal shading, this method operates on a discrete voxel grid approximation, which introduces specific artifacts like "surface acne" due to self-intersection and opacity accumulation issues due to data redundancy across voxels. It differs from [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md) and [Light Evaluation for SDF Faces](3751-light-evaluation-for-sdf-faces.md) by relying on a pre-baked or procedural voxel structure rather than continuous distance fields or explicit mesh topology, requiring specific bias adjustments for ray tracing.

### Procedural Road Surface
**Definition:** A procedural surface shader for roads that differentiates between asphalt, curb/shoulder, and terrain based on lateral distance to the road centerline, including emissive lane markings [S2, unofficial].
**Steps:**
1. Calculate $d = p.x - \text{roadX}(p.z)$ and $ad = |d|$ [S2, unofficial].
2. If $ad < \text{ROAD\_HALF\_WIDTH}$: set albedo to dark gray, metal to 0.35, emissive to 0.0 [S2, unofficial]. Calculate lane lines using `smoothstep` for edge lines, center line, and dashed separators [S2, unofficial]. Add emissive cyan color for lines [S2, unofficial].
3. Else if $ad < \text{ROAD\_HALF\_WIDTH} + \text{SHOULDER}$: set albedo to dark gray, metal to 0.1, emissive to magenta strip at road edge [S2, unofficial].
4. Else: set albedo to very dark, metal to 0.0, emissive to 0.0 [S2, unofficial].
**Parameters:** Asphalt metal: 0.35 (wet-look) [S2, unofficial]. Lane line color: `vec3(0.15, 1.0, 1.1) * 1.3` [S2, unofficial]. Edge line offset: `ROAD_HALF_WIDTH - 0.3` [S2, unofficial]. Center line offset: 0.18 [S2, unofficial]. Dashed line frequency: $p.z * 0.18$ [S2, unofficial].

### Triangle Subdivision Shading
**Steps:**
1. Divide each triangle into four subtriangles by splitting each edge in the middle [S3].
2. Apply either Gouraud or Phong shading algorithm to the sub-triangles [S3].
3. This process can be iterated several times [S3]. The `smooth` argument specifies one plus the number of times to divide the triangles [S3].
**Parameters:** `smooth`: integer specifying one plus the number of subdivision iterations. `smooth=1` means no subdivision [S3].
**Pitfall:** Using too high a level of `smooth` can cause rendering quality to deteriorate due to artifacts from polygon filling, exacerbated on devices using anti-aliasing [S3].

### Shader Replacements
**Definition:** A mechanism to customize the shader code VTK uses for rendering by specifying shader replacements with a JSON string [S4].
**Layout:** JSON structure: A single node or an array of nodes with properties: 'type' (string: 'vertex', 'fragment', or 'geometry'), 'original' (string: pattern defined by `vtkOpenGLPolyDataMapper` in GLSL source code), 'replacement' (string: replacement GLSL source code) [S4].
**Code:** Example JSON for fragment replacement: `{ "type": "fragment", "original": "//VTK::Light::Impl", "replacement": "gl_FragData[0]=vec4(1.0,0.0,0.0,1.0);" }` [S4].

### Tangent-Space Per-Pixel Lighting
**Definition:** A shading method for applying tangent-space per-pixel lighting to arbitrarily-shaped terrain features generated from voxel data [S5, unofficial].

## Background
The concept of custom shading in volume rendering originated with early libraries like VolPack, which provided mechanisms for users to define custom shading lookup tables or callback routines to compute colors per-voxel [S1]. VolPack allowed users to initialize shading lookup tables of any size or define a callback routine via `vpSetCallback()` to shade each voxel during rendering [S1]. This approach enabled the implementation of non-encoded normal vectors and custom color transfer functions, though it noted that using callback functions could lead to significant performance degradation during rendering [S1]. Modern implementations have evolved this concept into custom fragment shaders, compute shaders, and specialized ray-marching loops that integrate physically-based models (like GGX) or stylized aesthetics (like Cube World shading) directly into the rendering pipeline [S2, unofficial][S1].

## Sources
[S1] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S2] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S3] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S4] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S5] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
