# Specific Applications and Integrators

Also called: X-Ray Rendering

## Overview
This family encompasses direct volume ray casting methods that deviate from standard full volume rendering by modifying the integration or compositing steps to address specific application requirements [G]. Unlike standard direct volume ray casting [19-direct-volume-ray-casting.md], which simulates light transport via front-to-back accumulation, these methods replace or augment the compositing step with domain-specific logic, such as summing scalar values for X-ray-like projections [S1, unofficial], blending with pre-rendered backgrounds, or handling non-Euclidean coordinate systems [G].

## Shared principles
The methods in this family share the foundational mechanism of Direct Volume Ray Casting [19-direct-volume-ray-casting.md], specifically the ray definition, sampling, and interpolation steps [G]. They diverge primarily in the **Compositing (Integration)** step (Step 4 of the parent's Shared principles) [G]. While standard DVR uses the front-to-back accumulation equation to simulate light transport, specific applications modify this accumulation to incorporate shading and occlusion, sum interpolated scalar values (as in X-ray rendering) [S1, unofficial], or handle specific material definitions and coordinate transformations [G].

## Subtopics

### [TVAM Integrator](6814-tvam-integrator.md)
A base class for volumetric additive manufacturing (TVAM) that manages projector ray sampling, time sampling, and regular versus stochastic sampling modes. It diverges from standard direct volume ray casting by accumulating polymerization dose rather than color, and supports complex emitter motions and time-varying patterns for inverse rendering optimization. It builds on [Direct Volume Ray Casting](19-direct-volume-ray-casting.md) but replaces the standard front-to-back compositing step with dose accumulation and loss evaluation.

### [Compositional Rendering](11182-compositional-rendering.md)
A method for integrating newly generated 3D objects into an existing Neural Radiance Field (NeRF) scene by decoupling the rendering of the object from the background scene. It solves the problem of occlusion-aware compositing in image-order rendering by generating a 3D-aware opacity map for the new object and blending it with pre-rendered background RGB-D images. It differs from standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md] by performing the final alpha-blending in image space using a pre-computed scene cache, rather than accumulating the entire scene in a single ray-casting pass.

### [Shading and Occlusion Models](15337-shading-and-occlusion-models.md)
Extends direct volume ray casting by simulating light interaction with volumetric media to enhance depth perception through shadowing and ambient occlusion [G]. Unlike standard direct volume rendering which relies on simple local lighting, these methods incorporate techniques ranging from image-space approximations to full Monte Carlo path tracing [G]. They address visual clutter and flat appearance by modulating opacity or computing occlusion factors, distinguishing themselves from siblings like [Directional Occlusion Shading](10970-directional-occlusion-shading.md) through varying degrees of physical accuracy and computational cost [G].

### [Two-Stage Blending](18771-two-stage-blending.md)
Synthesizes a final image by compositing a volume-rendered raw image with an auxiliary anchor image using a per-pixel blending map. It addresses visual artifacts, specifically stretching artifacts that occur during side-view rendering, by integrating 2D priors into the 3D volume representation. Unlike standard Direct Volume Ray Casting, which uses a single front-to-back accumulation equation, this method decouples volumetric integration from the final pixel composition to allow external correction.

### [Spherical Coordinate Ray-Casting Volume Rendering](19598-spherical-coordinate-ray-casting-volume-rendering.md)
A method for visualizing 3D volumetric data defined on a non-regular spherical grid, specifically designed for Electromagnetic Environment (EME) data on virtual globes. It solves the problem of rendering irregular spherical data by projecting rays through a bounding box defined in spherical coordinates, converting ray positions to spherical coordinates in the fragment shader to sample the texture, and compositing the results using front-to-back blending. It differs from standard direct volume ray casting by handling the non-homogeneous nature of spherical coordinates through explicit Cartesian-to-spherical transformation and back-face depth buffering to determine ray termination points.

### [True Volume Aurora](20150-true-volume-aurora.md)
A GPU-accelerated method for rendering aurorae as volumetric phenomena using height-based models and signed distance fields (SDFs). It solves the problem of efficiently generating interactive, physically plausible auroral displays by decoupling footprint generation from vertical electron deposition. It differs from standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md] by replacing generic scalar field sampling with a specialized SDF-based ray marching acceleration and a physically-based vertical stretching function, achieving 20–80 FPS.

### [Transfer Function and Material Definition](20169-transfer-function-and-material-definition.md)
This family defines how volumetric data attributes (density, scalar values) are mapped to optical properties (color, opacity, transparency depth) and how these properties interact during the compositing step of direct volume ray casting [G]. It distinguishes itself from siblings by focusing on the definition of the material response and the handling of transparency/opacity accumulation rather than the ray traversal or shading geometry itself [G].

### [Interactive Picking and Highlighting](21350-interactive-picking-and-highlighting.md)

### [Orthographic Volume Rendering](22423-orthographic-volume-rendering.md)
Generates a parallel-beam projection of a volumetric dataset, effectively generalizing the discrete Radon transform to handle single scattering volume rendering. It provides an undistorted 'external' view of anatomic relationships without proximity or angle distortion, distinguishing it from perspective rendering. Unlike standard direct volume ray casting which typically uses perspective cameras and front-to-back accumulation, this method configures a parallel projection camera to render to a full-resolution buffer before resampling, or computes the image via a weighted summation formula that mirrors the mathematical structure of the Radon transform.

### [Perspective Volume Rendering](22424-perspective-volume-rendering.md)
Generalizes the X-ray transform to three-dimensional perspective projection, explicitly accounting for perspective weighting due to off-center ray traversal and the $1/r^2$ volumetric differential term. Unlike standard direct volume ray casting which typically assumes orthographic or simplified projection models, this method models the geometry of a cone-beam or perspective camera, enabling axial, coronal, and sagittal views as well as immersive applications like virtual bronchoscopy. It diverges from its siblings by modifying the integration step to include a projective weighting factor that varies with the distance from the eye point, rather than using uniform accumulation or standard front-to-back compositing.

### [Neural and Implicit Field Rendering](23684-neural-and-implicit-field-rendering.md)
This family covers methods that represent volumetric data using continuous implicit functions, typically neural networks, to synthesize novel views or estimate depth [19657-all-in-focus-neural-radiance-fields.md, 21237-multi-frame-depth-estimation-via-volume-rendering.md]. It diverges from standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md] by modifying the Compositing (Integration) step to handle specific challenges such as defocus blur in dual-camera setups [19657-all-in-focus-neural-radiance-fields.md] or sampling imbalance in large-scale scenes [21237-multi-frame-depth-estimation-via-volume-rendering.md].

### [Single Scatter Volume Rendering (Point/Spot Lights)](24377-single-scatter-volume-rendering-point-spot-lights.md)
Single scatter volume rendering for point and spot lights is a restricted version of the general single scatter algorithm [19-direct-volume-ray-casting.md] that simplifies the Direct Source Model (DSM) for point sources. It computes the light scattered once from a point or spot light into the volume and then to the camera.

### Two Level Volume Rendering with Layers
A technique that achieves results similar to traditional two-level volume rendering by rendering different styles (e.g., different transfer functions or rendering modes like MIP vs DVR) into separate layers and compositing them, rather than selecting rendering types per ray segment during integration [S2]. It renders each distinct material style or transfer function into a separate layer (e.g., DVR for soft tissue, DVR for bones) and composites the separate layers into a final image using a compositing function that maps the resulting layers to the view volume [S2]. Layers can be assigned specific opacity values during rendering or compositing (e.g., layer 1 opacity 0.4, layer 3 opacity 0.1, layer 2 opacity 0.5) [S2]. Unlike original two-level volume rendering which composites segments in the order the ray encounters materials (e.g., $I = A_1 \cdot B_1 \cdot A_2 \cdot B_2$), this method composites all segments of the same material separately first, then composites the intermediate results (e.g., $I = A_1 \cdot A_2 \cdot A_3 \cdot B_1 \cdot B_2$) [S2]. Because compositing is not commutative, results generally differ [S2].

### Stereoscopic Rendering
Rendering from multiple viewpoints (offset by a fixed rotation) to enhance user perception of depth features, used for live stereoscopic display [S3]. Stereoscopic rendering required an additional 2.5ms computational cost on the NVIDIA GTX Titan Black GPU [S3].

### Volume Shadow Caster Pass
Integrates a ShadowCaster pass for volumes with configurable density threshold and extra bias [S4, unofficial]. It adds a bool `found` flag to prevent bounding box shadow when march steps exceed `MAX_SHADOW_MARCH_STEPS` before reaching `stepCount` [S4, unofficial]. It discards fragment with `clip(-1)` when no density is hit [S4, unofficial]. It replaces hardcoded 0.01 threshold with `_ShadowDensityThreshold` uniform in Classic Standard RP shadow caster [S4, unofficial]. The implementation is located in `VolumeRealtimeShadowCaster.hlsl` (HDRP shadow pass implementation) [S4, unofficial]. Parameters include `_ShadowDensityThreshold` (replaces hardcoded 0.01) and `MAX_SHADOW_MARCH_STEPS` [S4, unofficial].

## Background
X-ray rendering was defined as a mode where interpolated samples along a ray are simply summed, giving rise to images typical of projective diagnostic imaging [S1, unofficial]. This contrasts with full volume rendering, which simulates light transport within a volumetric medium [S1, unofficial]. The field has since expanded to include various specialized integrators and compositing techniques [G].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Layers for Effective Volume Rendering, https://doi.org/10.2312/vg/vg-pbg08/081-088, fetched 2026-10-26
[S3] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S4] Unify volume rendering architecture with cross-pipeline spotlight support, https://github.com/llcheesell/OpenVDBForUnity/pull/3, fetched 2026-10-26 (unofficial)
