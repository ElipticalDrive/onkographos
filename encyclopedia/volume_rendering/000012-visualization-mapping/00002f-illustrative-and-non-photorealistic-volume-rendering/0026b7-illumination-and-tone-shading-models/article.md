# Illumination and Tone Shading Models


## Overview
Illumination and Tone Shading Models enhance the perception of 3D shape and features in volume data by decoupling lighting from physical light transport equations [G]. They set themselves apart from physical volume rendering by prioritizing artistic style and feature abstraction over radiometric accuracy, often employing techniques like tone mapping, color temperature shifts, and discrete shading bands to mimic traditional illustration or enhance depth cues in translucent media [G].

## Shared principles
The family shares the goal of enhancing volume visualization through stylized lighting and feature abstraction [G]. All methods operate on fragment-level data, typically utilizing the volume sample gradient as a proxy for surface normal orientation [G]. They decouple illumination from the physical light transport equation, instead using mathematical functions of the view direction, light direction, and scalar field properties to modulate color [G]. Common inputs include the normalized gradient $\nabla f_n$, light vectors $L$, and base colors derived from transfer functions [G]. The output is a final color $c$ that combines ambient/gaseous components with directed illumination effects [G].

The framework utilizes four types of properties for enhancement:
1. Volume sample location and value [G].
2. Local volumetric properties, such as gradient [G].
3. View direction [G].
4. Light information [G].

Volumetric illustration differs from surface-based NPR in several important ways [G]. In surface NPR, surfaces (features) are well-defined, whereas with volumes, feature areas within the volume must be determined through analysis of local volumetric properties because volumetric features vary continuously throughout three-dimensional space [G].

## Subtopics

### [Lit Sphere Shading](785-lit-sphere-shading.md)
Lit sphere shading is a non-photorealistic illumination technique that captures artistic lighting styles by using a pre-rendered image of a sphere as a lookup table. It represents the shading of an object as a function of eye-space normal orientation, allowing the sphere to act as a proxy object for illumination. The technique decouples lighting from physical light transport, relying instead on view-dependent orientation to modulate color [G]. It is chosen when a specific artistic "look" (e.g., cel-shaded, painterly) is required for the entire volume, and the lighting is intended to be view-dependent (headlight).

### [Orientation-Based Color Modification](798-orientation-based-color-modification.md)
Orientation-Based Color Modification is a non-photorealistic volume rendering technique that modulates the color, saturation, value, and transparency of volume samples based on the orientation of the local volumetric gradient relative to the viewer. It addresses the lack of depth cues in translucent volumes by simulating illustrative "oriented fading," where structures facing the viewer are desaturated and structures oriented away are darkened and saturated. It sets itself apart from general illumination models by operating directly in the HSV color space to decouple brightness from hue and saturation, enabling painterly effects that mimic traditional medical illustration techniques.

### [Volume Illustration Tone Shading](805-volume-illustration-tone-shading.md)
Volume Illustration Tone Shading is a non-photorealistic illumination model that enhances the perception of 3D shape in volume rendering by modulating color temperature based on the orientation of volume samples relative to a light source. It assigns warm colors (yellows/reds) to regions facing the light and cool colors (blues) to receding regions, creating an illustrative effect suggestive of warm directional illumination like sunlight. Unlike standard Gooch shading which uses the full signed dot product for illumination, this method modifies the illuminated object contribution to be zero at orientations orthogonal to the light vector, matching familiar diffuse illumination models more closely. It builds on [Illumination and Tone Shading Models](3857-illumination-and-tone-shading-models.md) by combining gaseous illumination with directed tone shading.

### [Vignette Shading](1830-vignette-shading.md)
Vignette Shading is an illumination model that darkens volume samples based on the alignment between the viewing ray direction and the camera's optical axis. It simulates the reduction in light intensity at the edges of an image due to projection onto a flat plane, caused by pixel orientation and distance from the focal point. It operates purely on ray-camera alignment, decoupling illumination from physical light transport or surface normals [G]. It is chosen to add cinematic framing or depth cues without affecting the internal structure shading.

### [Blinn-Phong Toon Shading](4708-blinn-phong-toon-shading.md)
Blinn-Phong Toon Shading is a non-photorealistic shading technique that applies stylized lighting by posterizing the diffuse component and applying a harsh cutoff to the specular component of the Blinn-Phong model. It reduces continuous lighting gradients into distinct bands, thereby enhancing feature abstraction and stylistic clarity. Unlike standard Blinn-Phong shading which produces smooth gradients, this method creates a "cartoon-like" appearance by discretizing intensity values, setting it apart from siblings like [Lit Sphere Shading](785-lit-sphere-shading.md) which preserves continuous curvature cues, and [Volume Illustration Tone Shading](805-volume-illustration-tone-shading.md) which may use more complex feature-based color mapping [G].

### [Volumetric Toon Shading](5276-volumetric-toon-shading.md)
Volumetric Toon Shading is a non-photorealistic rendering technique that simulates cel shading for volumetric datasets without requiring explicit surface vertices or mesh extraction. It differs from surface-based NPR methods by operating directly on fragment-level data using a 3D normal map, allowing for interactive rendering of stylized volumes where features are defined by local gradient properties rather than discrete geometry. It is chosen for binary or discrete tone rendering (e.g., two-tone cel shading) where simplicity and performance are prioritized over complex lighting interactions.

### [Lighting Transfer Function with Gradient Aligned Sampling](7966-lighting-transfer-function-with-gradient-aligned-sampling.md)
Lighting Transfer Function (LTF) with Gradient Aligned Sampling is a direct volume rendering technique that enhances material boundaries by decoupling illumination from opacity. Unlike methods that attenuate lighting based solely on gradient magnitude, this method indexes a 2D transfer function with two scalar samples taken along the normalized gradient direction (one forward, one opposite) to modulate specular and diffuse lighting coefficients. This enables independent control of surface lighting and opacity, allowing translucent material boundaries to be illustrated without being obscured by uniform absorption. It is chosen when precise control over the appearance of material interfaces is required, particularly for semi-transparent volumes.

### [Hybrid Shading](13968-hybrid-shading.md)
Hybrid Shading blends gradient-based shading, which captures local surface details, with volumetric shading, which provides global ambient occlusion, to balance an image's local and global features while reducing noise. It distinguishes itself from pure gradient-based methods by introducing a dynamic interpolation controlled by opacity and gradient magnitude, offering a softer appearance that is particularly effective for noisy data such as ultrasound. It is chosen for noisy volumetric data where pure gradient shading produces artifacts but pure volumetric shading lacks local detail.

### [Volumetric Unsharp Masking with Multi-scale Hierarchy](14269-volumetric-unsharp-masking-with-multi-scale-hierarchy.md)
Volumetric Unsharp Masking with Multi-scale Hierarchy is a feature enhancement technique for volume rendering that improves the perception of local details (edges, superficial features) by increasing local contrast through lightening salient features and darkening shadowed regions. Unlike classical unsharp masking which requires storing full-resolution smoothed radiance volumes, this method reduces memory consumption by using one or two levels of a multi-scale volume hierarchy of the original data to compute the smoothed signals required for the unsharp masking operation. It differs from [Lit Sphere Shading](785-lit-sphere-shading.md) and [Volume Illustration Tone Shading](805-volume-illustration-tone-shading.md) by explicitly decoupling feature enhancement from the base shading model, applying a post-shading contrast modification in the CIELab color space.

### [Shading and Context Visualization Modes](14784-shading-and-context-visualization-modes.md)
Shading and Context Visualization Modes separates volume data into focus (primary interest) and context (surrounding structure) clusters to reduce visual clutter in complex multiclassified volumes. It applies a single global shading model to both layers while converting context colors to grayscale and modulating context opacity based on cluster hierarchy depth, thereby enhancing the perceptual contrast of the colored focus. It differs from siblings like [Lit Sphere Shading](785-lit-sphere-shading.md) by structuring the rendering pipeline around semantic cluster layers rather than applying a uniform stylized lighting pass to the entire volume.

### [Anisotropic Line/Streamtube Shading](14797-anisotropic-line-streamtube-shading.md)
Anisotropic Line/Streamtube Shading illuminates one-dimensional fiber representations, such as lines or streamtubes, to provide depth cues and shape perception that unshaded lines lack, while avoiding the polygonal overhead of explicit tube geometry. It distinguishes itself from surface-based NPR methods by applying an anisotropic parameter (specifically sheen) to model specular highlights along the fiber tangent, thereby revealing coherent structure. It is chosen for flow visualization where the orientation and curvature of streamlines are critical.

### [Sline](21469-sline.md)
Sline is a surface-based illustrative rendering method that provides a smooth, interactive transition between abstract silhouettes and detailed Phong shading by integrating silhouettes, contours, suggestive contours, and hatching. It distinguishes itself from sibling methods by achieving these stylistic transitions without relying on pre-existing texture coordinates or assumptions about the underlying mesh topology, making it particularly suitable for medical surface data derived from volumes. Unlike pure volume rendering methods, Sline operates on explicit surface meshes, using local geometric properties to generate line-based features that enhance shape perception.

#### Banks Illumination Model for Curves
- **Step**: Use the illumination model for curves of Banks [12] in the rendering to provide a better sense of curvature [S1, unofficial].
- **Parameter**: Line bundles can be more opaque in this variant [S1, unofficial].

#### Tone Rendering
- **Definition**: A non-photorealistic rendering method used to visualize important information in an abstract but coherent way [S2, unofficial].

#### Cone Aperture Angle Shading
- **Parameter**: $\theta$ determines the effect of surrounding features. Higher values cause more distant features to increase shading variation. Tested values: 50° and 85° [S3].

#### Deferred Shading with Screen Space Ambient Occlusion
- **Definition**: A visualization method using generated image buffers for deferred shading to improve polyp visibility and realism, including screen space ambient occlusion (SSAO), texturing, and lighting [S4].
- **Step**:
    - Calculate diffuse light reflection using the Blinn-Phong shading model [S4].
    - Distort generated normals with Perlin noise to simulate complex specular reflections caused by the thin mucosa layer covering the colon surface [S4].
    - Generate organ-like procedural color contributions using a Perlin noise formula for smooth, continuous color throughout the colon [S4].
    - Project textures onto each axis and blend them based on tri-planar mappings dependent on the local normal to add surface details like blood vessels [S4].
    - Estimate ambient occlusion using screen space occlusion testing [Mit07] which requires a depth map as input, calculating global illumination estimation in 2D [S4].
    - Generate halo shadow areas around depth discontinuities by parameterizing the algorithm to enhance ambient occlusion caused by depth differences, imitating real shadows [S4].
    - Visualize fluid areas as translucent by using the depth difference between initial iso-surface extraction and final surface definition (equivalent to local fluid depth) for diffuse blending [S4].

#### Half-Toning Threshold Functions in Shading Hardware
- **Definition**: A method by Freudenberg using half-toning threshold functions implemented in texturing shading hardware to select stroke textures using lighting as a target value [S5]. A method by Lake et al. using $n \cdot l$ to select tonal stroke textures using a bin threshold, projected onto the model directly [S5].
- **Step**:
    - Implement half-toning threshold functions in texturing shading hardware [S5].
    - Demonstrate a range of half-toning effects [S5].
    - Select stroke textures using lighting as a target value [S5].
    - Use $n \cdot l$ to select tonal stroke textures using a bin threshold [S5].
    - Project the chosen texture onto the model directly [S5].
- **Pitfall**: Direct projection results in a 'shower door effect' [S5].

## Background
The concept of Tone Rendering was introduced as an alternative to photorealistic methods like Phong Illumination to visualize important information in an abstract but coherent way [S2, unofficial]. Early implementations focused on direct volume rendering algorithms, integrating tone rendering alongside Maximum Intensity Projection (MIP) and standard direct volume rendering [S2, unofficial]. The field has since expanded to include various stylized lighting models, including lit sphere shading for artistic styles [G], orientation-based color modification for depth cues in medical imaging [G], and tone shading that mimics warm directional light [G]. More recent developments include deferred shading techniques for virtual colonoscopy that combine SSAO with procedural texturing [S4] and hardware-accelerated half-toning for stroke-based rendering [S5].

## Sources
[S1] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S2] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
[S3] PDF A Directional Occlusion Shading Model for Interactive Direct Volume ..., https://cgl.ethz.ch/teaching/scivis_common/Literature/Schott2009.pdf, fetched 2026-10-29
[S4] Real-time Surface Analysis and Tagged Material Cleansing for Virtual Colonoscopy, https://doi.org/10.2312/vg/vg10/029-036, fetched 2026-10-30
[S5] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
