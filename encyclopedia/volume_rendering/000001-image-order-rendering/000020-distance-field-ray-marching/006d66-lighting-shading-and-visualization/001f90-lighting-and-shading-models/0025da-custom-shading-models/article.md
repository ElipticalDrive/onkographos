# Custom Shading Models

Also called: Custom Shading Routines, Per-voxel Shading Callbacks

## Overview
Custom Shading Models provide a mechanism for users to define arbitrary lighting and color computation logic for volume rendering, bypassing standard predefined models [S1]. They solve the problem of visualizing volumetric data with specific artistic styles, non-physical lighting effects, or specialized material behaviors that cannot be expressed by standard BRDFs or simple transfer functions [S1]. Unlike sibling methods that implement specific lighting approximations (e.g., [Standard Lighting Models](18782-standard-lighting-models.md)) or post-process effects (e.g., [Ambient Occlusion via SDF](1631-ambient-occlusion-via-sdf.md)), this family focuses on the *interface* for user-defined computation, ranging from per-voxel callbacks to complex shader replacements [S1][S4].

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

### [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md)
A physically-based specular reflection model using the GGX Normal Distribution Function and Schlick Fresnel approximation. It sets itself apart by providing accurate energy distribution for rough surfaces, parameterized by roughness $\rho$ and albedos $K_d, K_s$.

### [Light Evaluation for SDF Faces](3751-light-evaluation-for-sdf-faces.md)
Applies simplified diffuse, specular, and ambient lighting to SDF faces. It differs by using a directional diffuse factor and specular scaled by face alpha, prioritizing performance and stylized control over physical accuracy.

### [Blinn-Phong with Metallic Reflections](4252-blinn-phong-with-metallic-reflections.md)
Extends Blinn-Phong with metallic environment reflections weighted by a Schlick-like Fresnel term. It distinguishes itself by using fixed, hand-tuned parameters for specific artistic aesthetics (e.g., "neon city") rather than physical accuracy.

### [Multidirectional Occlusion Shading](7667-multidirectional-occlusion-shading.md)
Simulates directional light scattering by allowing arbitrary light source positioning within the viewing hemisphere. It extends Directional Occlusion Shading by using elliptical kernels derived from a tilted cone, enabling interactive light modification without precomputation.

### [Single-Atomic High-Quality Robust Variant (HQS1R)](10218-single-atomic-high-quality-robust-variant-hqs1r.md)
A high-quality point cloud rendering method that reduces aliasing by blending overlapping points using a single 64-bit atomic instruction per point. It sets itself apart by its robust overflow protection mechanism using fallback buffers, preventing artifacts when more than 255 points contribute to a pixel.

### [YUV Color Space Shading with Glow](11187-yuv-color-space-shading-with-glow.md)
Performs volume raycasting illumination in the YUV color space to decouple luminance from chrominance. It differs from standard RGB shading by enabling "volumetric glow" effects via additional texture fetches and calculating luminance as the minimum of two values to enhance contrast.

### [Tangent Space Shading](12616-tangent-space-shading.md)
A gradient-less lighting technique that approximates the diffuse lighting component of the Phong shading model without computing gradients for every texel. It creates a visual effect via a system-dependent technique rather than generating physically correct volumetric lighting.

### [Voxel-Specific Shading Pipelines](17027-voxel-specific-shading-pipelines.md)
Methods for computing voxel color during ray marching or rasterization, distinct from continuous surface shading. They operate on discrete voxel coordinates and neighbor-dependent calculations, tailored to the grid structure of block-based data [G].

### [Cube World Stylized Shading](19520-cube-world-stylized-shading.md)
A fragment shader technique replicating the *Cube World* aesthetic. It solves flat shading by using a multi-band AO interpolation model that creates distinct bands (exposed, mid-shadow, occluded) with specific tinting, rather than simple linear multiplication.

### [Brick Map Geometric Primitive Shading](20534-brick-map-geometric-primitive-shading.md)
Applies surface shaders to geometric primitives defined by brick maps (coarse voxel-based approximations). It differs from standard polygonal shading by requiring specific handling of ray-tracing bias to mitigate self-intersection artifacts caused by the discrete nature of the voxels.

### Procedural Road Surface
- **Definition:** A procedural surface shader for roads that differentiates between asphalt, curb/shoulder, and terrain based on lateral distance to the road centerline, including emissive lane markings [S2, unofficial].
- **Steps:**
    1. Calculate $d = p.x - \text{roadX}(p.z)$ and $ad = |d|$ [S2, unofficial].
    2. If $ad < \text{ROAD\_HALF\_WIDTH}$: set albedo to dark gray, metal to 0.35, emissive to 0.0 [S2, unofficial]. Calculate lane lines using `smoothstep` for edge lines, center line, and dashed separators [S2, unofficial]. Add emissive cyan color for lines [S2, unofficial].
    3. Else if $ad < \text{ROAD\_HALF\_WIDTH} + \text{SHOULDER}$: set albedo to dark gray, metal to 0.1, emissive to magenta strip at road edge [S2, unofficial].
    4. Else: set albedo to very dark, metal to 0.0, emissive to 0.0 [S2, unofficial].
- **Parameters:** Asphalt metal: 0.35 (wet-look); Lane line color: $\text{vec3}(0.15, 1.0, 1.1) \times 1.3$; Edge line offset: $\text{ROAD\_HALF\_WIDTH} - 0.3$; Center line offset: 0.18; Dashed line frequency: $p.z \times 0.18$ [S2, unofficial].

### Triangle Subdivision Shading
- **Steps:**
    1. Divide each triangle into four subtriangles by splitting each edge in the middle [S3].
    2. Apply either Gouraud or Phong shading algorithm to the sub-triangles [S3].
    3. This process can be iterated several times [S3]. The `smooth` argument specifies one plus the number of times to divide the triangles [S3].
- **Parameters:** `smooth`: integer specifying one plus the number of subdivision iterations. `smooth=1` means no subdivision [S3].
- **Pitfalls:** Using too high a level of `smooth` can cause rendering quality to deteriorate due to artifacts from polygon filling, exacerbated on devices using anti-aliasing [S3].

### Shader Replacements
- **Definition:** A mechanism to customize the shader code VTK uses for rendering by specifying shader replacements with a JSON string [S4].
- **Layout:** JSON structure: A single node or an array of nodes with properties: `type` (string: 'vertex', 'fragment', or 'geometry'), `original` (string: pattern defined by `vtkOpenGLPolyDataMapper` in GLSL source code), `replacement` (string: replacement GLSL source code) [S4].
- **Code:** Example JSON for fragment replacement: `{ "type": "fragment", "original": "//VTK::Light::Impl", "replacement": "gl_FragData[0]=vec4(1.0,0.0,0.0,1.0);" }` [S4].

### Tangent-Space Per-Pixel Lighting
- **Definition:** A shading method for applying tangent-space per-pixel lighting to arbitrarily-shaped terrain features generated from voxel data [S5, unofficial].

## Background
The concept of custom shading in volume rendering originated with early volume visualization toolkits like VolPack, which provided a callback mechanism (`vpSetCallback`) allowing users to define per-voxel shading routines instead of using predefined lookup tables [S1]. This allowed for arbitrary color computation but noted significant performance degradation [S1]. Modern implementations have evolved to include physically-based models like GGX [S1][S4], stylized techniques for specific games like *Cube World* [S1], and advanced rendering pipelines for point clouds and brick maps [S1]. The family also encompasses shader replacement mechanisms in visualization software like ParaView to inject custom GLSL code [S4].

## Sources
[S1] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S2] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S3] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S4] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S5] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
