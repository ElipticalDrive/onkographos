# Illustrative and non-photorealistic volume rendering

Also called: Volume illustration, illustrative volume rendering

## Overview
Illustrative and non-photorealistic volume rendering (NPR) augments physics-based volume rendering with artistic techniques to enhance the expressiveness, structural perception, and communicative clarity of volumetric data [S1, S3, S5, unofficial]. Unlike standard direct volume rendering which aims for photorealism or accurate density representation, this family prioritizes the abstraction of features, the emphasis of depth cues, and the reduction of visual clutter through stylized lighting, edge enhancement, and texture mapping [S1, S4, unofficial]. It sets itself apart from its siblings by explicitly decoupling illumination from physical light transport equations and by treating volumetric features as continuous properties rather than discrete surfaces [S1, S3, G, unofficial].

## Shared principles
All methods in this family operate on fragment-level data, typically utilizing the volume sample gradient as a proxy for surface normal orientation [G]. They decouple illumination from the physical light transport equation, instead using mathematical functions of the view direction, light direction, and scalar field properties to modulate color and opacity [G].

The framework utilizes four types of properties for enhancement [S3, S5, unofficial]:
1.  **Volume sample location and value**: The raw data intensity $f(\mathbf{x})$ and spatial coordinates [G].
2.  **Local volumetric properties**: Derived features such as the gradient magnitude $|\nabla f|$ or minimal change direction, which indicate boundary strength or feature orientation [S3, S5, unofficial].
3.  **View direction**: The vector from the camera to the sample point, used for silhouette detection and depth cueing [S3, S5, unofficial].
4.  **Light information**: Artificial light vectors $L$ used to compute stylized shading models (e.g., Gooch shading, cool-to-warm lighting) [S3, S5, unofficial].

Volumetric illustration differs from surface-based NPR in a fundamental way: in surface NPR, features are well-defined discrete boundaries, whereas in volumes, feature areas vary continuously throughout three-dimensional space and must be determined through the analysis of local volumetric properties [S1, S3, unofficial]. Consequently, "surfaceness" is treated as a continuous quality (e.g., scaled by gradient magnitude) rather than a boolean one [S1, S5, unofficial].

## Subtopics

### [Geometric Buffers (G-buffers)](781-geometric-buffers-g-buffers.md)
Geometric Buffers (G-buffers) are a mechanism for Non-Photorealistic Rendering (NPR) that utilizes two-dimensional intermediate images to encapsulate single geometric properties (e.g., depth, normal) of visible objects, enabling efficient 2D image processing for line generation and edge enhancement. Unlike surface-based NPR where features are well-defined, this method determines volumetric feature areas through the analysis of local volumetric properties, as volumetric features vary continuously throughout three-dimensional space [G]. It sets itself apart by decoupling geometric analysis from illumination, allowing the reuse of pre-computed buffers for rapid parameter exploration, whereas methods like [Silhouette, Outline and Edge Enhancement](22869-silhouette-outline-and-edge-enhancement.md) often rely on analytic or object-space calculations [G].

### [Illumination and Tone Shading Models](3857-illumination-and-tone-shading-models.md)
Illumination and Tone Shading Models enhance the perception of 3D shape and features in volume data by decoupling lighting from physical light transport equations [G]. They set themselves apart from physical volume rendering by prioritizing artistic style and feature abstraction over radiometric accuracy, often employing techniques like tone mapping, color temperature shifts, and discrete shading bands to mimic traditional illustration or enhance depth cues in translucent media [G].

### [Residual-based Difference Visualization](5482-residual-based-difference-visualization.md)
Residual-based Difference Visualization is a comparative volume rendering technique designed to reveal structural discrepancies between a reference volume field and an optimized volume field. It solves the problem of identifying regions where an optimized transfer function fails to compensate for differences in the underlying data, thereby guiding further analysis or optimization. It is distinct from standard difference visualization by explicitly rendering the residual field derived from the difference of two transfer-function-applied volumes, rather than comparing raw scalar values.

### [Pilot Network](6640-pilot-network.md)
The Pilot Network is an auxiliary training mechanism used in Volume Feature Rendering (VFR) to stabilize the convergence of neural radiance fields during the early stages of training. It solves the problem of convergence failure in scenes with complex geometry (e.g., the 'ship' scene from the NeRF synthetic dataset) when using large neural networks. Unlike the main VFR framework, which integrates features from all samples along a ray before passing them to a large network, the Pilot Network performs standard volume rendering by evaluating a small network for each sample individually. This approach helps the model find coarse geometry before switching to the main VFR framework.

### [Importance-Driven Visualization Model](8438-importance-driven-visualization-model.md)
The Importance-Driven Visualization Model is a framework that dynamically adjusts the visual representation of volume data based on computed feature importance to resolve occlusion and maximize perceptible information. It replaces traditional viewpoint-independent classification with a pipeline of importance specification, compositing, and sparseness representation. Unlike standard direct volume rendering which treats all voxels according to fixed transfer functions, this model assigns an importance value to features and modulates their sparseness (opacity, density, or color saturation) based on occlusion and priority. It sets itself apart from siblings like [Saliency-based Opacity Modulation](7041-saliency-based-opacity-modulation.md) by providing a general pipeline for multi-object priority handling, and from [Semantic Shader Augmentation](7401-semantic-shader-augmentation.md) by focusing on geometric/occlusion-based sparseness rather than rule-based semantic mapping [G].

### [Ghosting and Cutaway Techniques](8497-ghosting-and-cutaway-techniques.md)
Ghosting and Cutaway Techniques are illustrative volume rendering methods that resolve spatial ambiguity in complex, overlapping structures by selectively suppressing or reducing the opacity of occluding background elements to reveal a primary object of interest (Selection) [G]. They set themselves apart from siblings like [Feature Halos](799-feature-halos.md) by explicitly managing occlusion through opacity reduction or removal rather than edge enhancement, and from [Context-Preserving Volume Rendering](801-context-preserving-volume-rendering.md) by allowing full suppression (cutaway) rather than just context preservation [G].

### [Boundary Enhancement Volume Style](10863-boundary-enhancement-volume-style.md)
Boundary Enhancement Volume Style is a non-photorealistic rendering technique that enhances the visibility of internal structures and boundaries within a volume by modulating opacity based on the local gradient magnitude. It solves the problem of low contrast in regions of constant density by darkening voxels where density changes rapidly, making areas of different density more visible relative to homogeneous parts. It is distinct from sibling styles by focusing exclusively on boundary strength for opacity modulation rather than lighting models or color quantization.

### [Polarity Rendering](12654-polarity-rendering.md)
Polarity rendering visualizes volumetric data by coloring voxels based on the sign (positive or negative) of a selected field component basis ($B_x, B_y,$ or $B_z$). It distinguishes regions of positive and negative orientation along a chosen axis, unlike methods that rely on magnitude or surface normals.

### [Bi-variate Volume Rendering](12670-bi-variate-volume-rendering.md)
Bi-variate volume rendering is a non-photorealistic technique that visualizes vector flow fields by blending a primary scalar data set (defining opacity and geometric regions) with a secondary Line Integral Convolution (LIC) texture data set (defining color and flow direction). It solves the problem of visualizing vector fields within volumetric regions where standard LIC outputs are noise-like and lack physical meaning, allowing users to interactively track scalar features while simultaneously viewing vector flow patterns. It differs from standard volume rendering by decoupling the geometric definition (opacity) from the textural definition (color), and from surface-based LIC by rendering the texture volumetrically within scalar-defined regions.

### [Visual Complexity (VC) Algorithm](14351-visual-complexity-vc-algorithm.md)
The Visual Complexity (VC) algorithm is a non-photorealistic volume rendering technique that simulates the local visual variations found in hand-painted artworks to enhance aesthetic judgment and detail perception. Unlike Interpretational Complexity (IC), which establishes global trends across the volume, VC focuses on local variations in stroke properties such as color, thickness, and contour to create a dense, textured appearance. It differs from [Interactive Volume Illustration (Hatching)](5272-interactive-volume-illustration-hatching.md) by employing a single-region, full-coverage painting strategy with varied stroke geometries rather than structured hatching lines, and from [Fast Paint Texture](14343-fast-paint-texture.md) by integrating embossing as a post-processing lighting effect on 2D stroke textures rather than a primary geometric modeling step.

### [Interaction and Metaphor](15147-interaction-and-metaphor.md)

### [Flow and Trajectory Visualization](20165-flow-and-trajectory-visualization.md)
Flow and Trajectory Visualization is a family of illustrative volume rendering techniques that visualize vector fields and time-varying particle systems by mapping flow data into explicit geometric or volumetric primitives. It addresses the difficulty of perceiving flow direction, convergence, and recirculation in standard scalar volume renderings or sequential image sets. The family is distinguished from sibling methods by its explicit construction of flow-dependent geometry (arrows or tetrahedra) rather than relying solely on scalar shading or post-processing effects.

### [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md)
This family encompasses techniques that apply non-photorealistic rendering (NPR) to volumetric data to enhance the perception of internal structure, shape, orientation, and depth [G]. Unlike standard direct volume rendering (DVR), it decouples illumination from physical light transport, using mathematical functions of view direction, light direction, and local volumetric properties to modulate color and opacity [G]. It distinguishes itself from surface-based NPR by determining features through the analysis of continuous local volumetric properties rather than explicit mesh extraction [G]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) and [Volume Painting](19398-volume-painting.md) by providing a general framework for stylized lighting and feature abstraction [G].

### [Steamlet Emission](21953-steamlet-emission.md)
Steamlet Emission is a technique for visualizing 3D data by emitting and propagating particles, referred to as "steamlets," through the volume without surface extraction. It replaces continuous volume integration with a discrete particle system approach, simulating phenomena like advection and diffusion. The method differs from traditional ray casting by accumulating discrete particle contributions along viewing rays.

### [Dynamic Luminance Information (DLI) Smoke Animation](22278-dynamic-luminance-information-dli-smoke-animation.md)
Dynamic Luminance Information (DLI) Smoke Animation is a technique for creating the illusion of volumetric smoke animation by compositing a time-varying 2D luminance layer onto a static Computer Graphics (CG) base image. It solves the problem of high computational cost associated with frame-by-frame volume rendering of participating media. Unlike standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md], which requires full integration for every frame due to medium movement, DLI renders a single static base image and overlays a procedurally generated noise texture, significantly shortening creation time while preserving perceptual quality.

### [Silhouette, Outline and Edge Enhancement](22869-silhouette-outline-and-edge-enhancement.md)
This family enhances volume visualization by stylizing boundaries and local features to improve perceptual clarity. Methods operate by modulating opacity or color based on local volumetric properties, such as the normalized gradient $\nabla f_n$, to emphasize object contours or specific regions of interest. Unlike standard volume rendering that preserves continuous density, techniques like Local Edge Rendering set interior opacity to zero to display discrete edges. Regional enhancement further restricts stylization to a specified volume region using a position-dependent scalar.

#### Technical Illustration Effects
*   **Definition**: Efficient non-photorealistic rendering of 3D polygonal meshes in OpenGL for non-living subjects, using specific conventions different from scientific illustration [S2, unofficial].
*   **Steps**: Implement line weighted depth cueing, fast silhouettes, shading using cool-to-warm lighting methods, light and highlight motion, and a non-parametric method of representing metal [S2, unofficial].

#### Residual-based Visualization
*   **Definition**: A visualization technique to emphasize differences in information content between two rendered fields by storing voxel-wise color differences [S8, unofficial].
*   **Steps**: Calculate the $l_2$-norm of opacity-weighted color values for each voxel to store in the residual map, then render the residual map interactively from arbitrary perspectives [S8, unofficial].

#### Swept Volume Rendering
*   **Definition**: A focus+context technique where a dataset is traversed along a specified skeleton path. A transfer function is moved along the path to highlight different parts of the volume at different times, simulating flow or sweeping out the structure [S9, book].
*   **Steps**: Select a traversal path along the skeleton decomposition, render each cuboid of the decomposition as textured slices, find the proper transfer function if that slice is part of the segment currently being highlighted, and composite all slices together to solve combinations of highlights on-the-fly [S9, book].
*   **Usage**: Used in medical illustration to produce animations, highlight features, show blood flow, and traverse datasets (e.g., colon highlighting, changing rendering parameters from bone to skin) [S9, book].

#### VolFliesGPU Framework
*   **Definition**: An interactive illustrative visualization framework for real-time pen-and-ink style rendering of volume data, based on a particle system [S10].
*   **Layout**: Input: Volume data stored in a 3D texture; Proxy geometry comprising a 3D grid of equally spaced vertices [S10].
*   **Usage**: Uses the VolumeFlies hidden surface removal filter: iso-surface is splatted with uniquely colored cones generated by the geometry shader; particle visibility is determined by an off-screen framebuffer [S10].

#### Flat Rendering Mode
*   **Definition**: A rendering mode that generalizes the semantic layers concept to influence arbitrary rendering parameters, allowing important features to be drawn on top of contextual regions, resembling traditional illustration techniques where spatial relations are ignored [S11].
*   **Comparison**: Conceptually similar to Viola et al. [VKG04] importance-driven volume rendering, but focuses on semantic specification of importance rather than statistical measures [S11].

#### Illustrative Rendering for PCPs
*   **Definition**: A method to address the over-plotting issue using illustrative rendering which applies opacity and shading effects, silhouettes emphasizing, shadows and halos to edge bundled PCPs [S12, unofficial].
*   **Steps**: McDonnell and Mueller [68] address the over-plotting issue using illustrative rendering which applies opacity and shading effects, silhouettes emphasizing, shadows and halos to edge bundled PCPs [S12, unofficial].

#### Non-photorealistic Volume Rendering via Point Sampling
*   **Definition**: A methodology for sampling and rendering 3D volume data to simulate classical ink-and-paint non-photorealistic styles, addressing the lack of artist-friendly NPR volume rendering tools [S13, unofficial].
*   **Steps**: Scatter point data within the 3D volume data based on density values, or create a custom point cloud [S13, unofficial]. Ray cast from the camera to the hit position of the volume [S13, unofficial]. From the ray's hit position, cast a secondary ray towards a direction, either towards a light source for shading or continuing in the same direction for a headlamp effect [S13, unofficial]. Tally and normalize the number of scattered points found within a radius of the direction of the secondary ray [S13, unofficial]. Interpolate between the lit color of the volume and the background color using the normalized value from the previous step [S13, unofficial].

#### Parameterized Scene Editing (PSE)
*   **Definition**: TexGS-VolVis supports real-time PSE (Parameterized Scene Editing) during inference, allowing for color, opacity, and lighting adjustments to the represented scene [S14].
*   **Steps**: Different PSE effects can be applied to various basic scenes, similar to NPSE [S14].

#### Feature-Driven Rendering with Morse Theory
*   **Definition**: A method using critical points from Morse theory for feature-driven rendering of implicits [S15, unofficial].

#### MPR Volume Rendering Style
*   **Definition**: An X3D node definition for Multi-Planar Reconstruction (MPR) volume rendering that allows users to declare arbitrary planes for visualization or filtering of regions in reconstructed planes [S16].
*   **Layout**: MPRVolumeStyle node structure: inherits X3DVolumeRenderStyleNode. Fields: SFBool enabled (default TRUE), SFNode metadata (default NULL, type X3DMetadataObject), SFNode transferFunction (default NULL, types X3DTexture2DNode or X3DTexture3DNode), MFNode planes (default NULL, type MPRPlane) [S16]. MPRPlane node structure: inherits X3DNode [S16]. Fields: SFBool enabled (default TRUE), SFNode metadata (default NULL, type X3DMetadataObject), SFVec3 normal (default 0 0 1), SFFloat pos (default 0.0, range [0,1]) [S16]. The normal attribute defines the plane's normal vector; the pos attribute establishes the plane's position from the volume origin in the normal direction [S16].

#### Quality Measures for Semi-transparent Layers
*   **Definition**: A method applying different quality measures to enhance the perception of semi-transparent layers in direct volume rendered images [S17, unofficial].

#### 3D Smoke Rendering
*   **Definition**: A volume rendering technique for visualizing fire and smoke using node-based heat release rate thresholds, optical thickness control, and ray-path adjustment to handle non-axis-aligned viewing directions and boundary artifacts [S18].
*   **Parameters**:
    *   `gray_level` (n): Integer in range [0, 7]. Maps directly to smoke RGB color as $(2n, 2n, 2n)$, where components represent red, green, and blue contributions [S18].
    *   `hrrpuv_cutoff`: Float threshold for heat release rate per unit volume. Nodes with HRRPUV >= cutoff are colored as fire; nodes below are colored as smoke [S18].
    *   `flame_depth_50`: Float controlling optical thickness/transparency of fire. Small values produce opaque fire; large values produce transparent fire [S18].
    *   `absorption_parameter`: Float controlling the drawing/compositing behavior of smoke slices during volume integration [S18].
    *   `adjust_off_center`: Boolean flag. When enabled, corrects ray integration for non-axis-aligned viewing paths [S18].
    *   `adjust_off_center_zero_boundary`: Boolean flag. When enabled, corrects off-center path lengths and explicitly zeros smoke density at domain boundaries to eliminate graphical artifacts [S18].

#### Multitexturing-based VOI selection
*   **Definition**: Uses GPU multitexturing to select a volume of interest (VOI) by combining the input volumetric dataset with a binary mask that defines the VOI geometry, applied per fragment during composition [S19].
*   **Steps**: 1. Store the input volumetric dataset in a first 3D texture [S19]. 2. Store a binary mask defining the VOI geometry in a second 3D texture [S19]. 3. For each fragment, multiply the sampled value from the first texture by the corresponding value from the second texture to generate the final VOI image [S19].
*   **Parameter**: Mask values: white (visible), black (not visible) [S19].

#### Volume Painting with LIC
*   **Definition**: An expressive non-photorealistic rendering approach that combines volumetric rendering techniques with Line Integral Convolution (LIC) in 3D space to create artistic representations, specifically brush-stroke effects on implicit surfaces [S20, unofficial]. Perlin noise is used to provide randomness and generate scratches, creating the illusion of 3D brush-strokes [S20, unofficial].
*   **Steps**: Implicit surfaces are described as volume datasets created by the voxelization of triangular meshes [S20, unofficial]. Smearing effects on the surface are acquired by convolving along vector fields with the densities of the voxels of the datasets [S20, unofficial]. Final images are rendered with volume ray casting, integrating colors and densities of voxels with Perlin noise along vector fields [S20, unofficial].
*   **Parameter**: Vector fields are defined by users as texture maps [S20, unofficial].

#### Volume Illustration Pipeline
*   **Definition**: An adapted volume rendering pipeline where volume illustration techniques are fully incorporated into the rendering process, unlike traditional pipelines where classification is independent of shading [S21, unofficial].
*   **Comparison**: In the traditional pipeline, volume enhancement relies on functions of volume sample values and classification is independent of shading [S21, unofficial]. In the Volume Illustration pipeline, techniques including volume sample location, value, local volumetric properties (gradient, minimal change direction), view direction, and light information are integrated [S21, unofficial].

## Background
The term "illustration" in the context of volume rendering was introduced by David Ebert in 2000 [S4, unofficial]. The field was motivated by the attempt to create renditions that consider the perceptual capabilities of humans, aiming to direct attention, convey shape, emphasize depth, and capture translucence more effectively than photorealistic methods [S1, S4, unofficial]. Early work by Penny Rheingans built upon prior surface NPR research, citing [Ebe00, Rhe01, Lu03] for recent volume-specific work [S1, unofficial]. The approach differs from traditional transfer function approaches that rely on hand-tuning for each new data set and depend solely on voxel value; instead, it defines features on the basis of local volume characteristics (such as gradient) rather than volume sample value, requiring less manual tuning [S5, unofficial].

Interactive implementations exploit commodity programmable graphics hardware, with early systems like SIV (Scientific Illustrator for Volumes) using NVIDIA GeForce3 features such as 3D textures, multi-texturing, and paletted textures to implement Ebert and Rheingans techniques for interactivity [S2, unofficial]. The field has evolved to include GPU-based particle systems [S10], neural radiance field stabilization [S1, S2, unofficial], and dynamic luminance compositing for smoke animation [S1, unofficial].

## Sources
[S1] Expressive Volume Rendering, http://wscg.zcu.cz/wscg2004/Papers_2004_Full/Rheingans.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S3] Non-Photorealistic Rendering of Volume Models, https://www.cs.umbc.edu/~rheingan/pubs/volillus00.pdf, fetched 2026-10-27 (unofficial)
[S4] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S5] Non-Photorealistic Rendering of Volume Models, https://userpages.cs.umbc.edu/ebert/npr/volillus.pdf, fetched 2026-10-27 (unofficial)
[S6] volume-rendering.patch, https://github.com/user-attachments/files/28030354/volume-rendering.patch, fetched 2026-10-28 (unofficial)
[S7] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S8] Transfer Function Optimization for Comparative Volume Rendering, https://doi.org/10.48550/arxiv.2306.05885, fetched 2026-10-26 (unofficial)
[S9] Illustrative Focus+Context Approaches in Interactive Volume Visualization, https://doi.org/10.4230/dfu.sciviz.2010.136, fetched 2026-10-26 (book)
[S10] GPU-based Particle Systems for Illustrative Volume Rendering, https://doi.org/10.2312/vg/vg-pbg08/089-096, fetched 2026-10-26
[S11] Interaction‐Dependent Semantics for Illustrative Volume Rendering, https://doi.org/10.1111/j.1467-8659.2008.01216.x, fetched 2026-11-03
[S12] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S13] Developing Generalized Volume Sampling and Volume Shading for Non-Photorealistic Rendering, https://hdl.handle.net/1969.1/173845, fetched 2026-10-26 (unofficial)
[S14] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30
[S15] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S16] Community-driven extensions to the X3D volume rendering component, https://doi.org/10.1145/3055624.3075945, fetched 2026-11-02
[S17] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S18] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S19] Real-time interactive visualization and manipulation of the volumetric data using GPU-based methods, https://doi.org/10.1117/12.536578, fetched 2026-10-26
[S20] Volume painting: incorporating volumetric rendering with line integral convolution (LIC), https://openalex.org/W2288270142, fetched 2026-10-26 (unofficial)
[S21] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
