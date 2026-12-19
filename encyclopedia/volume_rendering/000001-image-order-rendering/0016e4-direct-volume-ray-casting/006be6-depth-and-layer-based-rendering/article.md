# Depth and Layer-Based Rendering
## Overview
Depth and Layer-Based Rendering techniques solve the problem of correctly handling visibility, occlusion, and complex material boundaries in volumetric data by decoupling the determination of *where* to render from *how* to render [G]. This family differs from [Standard Ray Casting](12643-standard-ray-casting.md) by avoiding per-ray geometric intersection tests in favor of depth-buffered rasterization or pre-computed layer buffers, and from [Multi-Pass and Compositing Techniques](14748-multi-pass-and-compositing-techniques.md) by often integrating the visibility determination and rendering into unified hardware-assisted or compute-shader pipelines [G].
## Shared principles

## Subtopics

### [Two-Pass Depth Ray Casting](3377-two-pass-depth-ray-casting.md)
Two-Pass Depth Ray Casting is a direct volume rendering technique that determines the integration interval for each pixel by rendering the volume's bounding box twice to capture entry and exit points, then marching along the resulting ray segment. It differs from standard ray casting by avoiding per-ray geometric intersection tests, instead relying on depth-buffered rasterization of the bounding box to define the start ($t_{start}$) and end ($t_{end}$) of the ray. It differs from [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md) by using a single continuous interval per pixel rather than a pre-computed list of non-overlapping segments.

### [Layered Volume Rendering with Light Propagation](4083-layered-volume-rendering-with-light-propagation.md)
Layered Volume Rendering with Light Propagation is a compute-shader-based technique that renders volumetric data by processing a stack of parallel planes (layers) rather than sampling along continuous view rays through a 3D volume. It decouples the propagation of light transport (irradiance and direction) from the accumulation of view-dependent color. Unlike standard ray casting which integrates the rendering equation per pixel per step, this method propagates light buffers across layers, applying transfer functions and refraction gradients at each plane intersection, then accumulates the result into the final image buffer. It is distinct from [Two-Pass Depth Ray Casting](3377-two-pass-depth-ray-casting.md) by using explicit parallel planes and from [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md) by explicitly tracking and updating light direction vectors for refraction effects.

### [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md)
Multi-layer Volume Ray Casting is a unified framework for GPU-based volume rendering that treats volume datasets, clipping geometry, embedded objects, and editing masks as Volume-of-Interests (VOIs). It solves the problem of correctly rendering nested, overlapping, and self-intersecting VOIs with distinct material properties by encoding their visibility into a pre-computed ray-layer buffer. Unlike single-layer ray casting which cannot skip empty spaces between visible samples or handle embedded objects producing multiple layers, this method explicitly stores non-overlapping ray segments, allowing segment-by-segment rendering with material-specific transfer functions and shading. It sets itself apart from polygon-assisted ray casting by storing only the Z-coordinate of segment starts (reducing memory and ensuring bricking compatibility) and from multi-pass depth peeling ray casters by performing all ray casting in a single pass using the buffer.

### [Iterative Depth Volume Rendering (IDVR)](19244-iterative-depth-volume-rendering-idvr.md)
Iterative Depth Volume Rendering (IDVR) is an interactive volume rendering technique designed to expose deeper internal structures of a volume by removing the data in front of a clipping surface. Unlike surface-based visualization which is limited to field data on or near the surface, IDVR allows observation of data inside the volume, including subcortical regions and white matter. It sets itself apart from its siblings by using an iterative search for the closest valid voxel along view rays to determine depth and opacity, rather than relying on pre-computed depth buffers or layered images.

### [Depth Alpha Blending Projection](19551-depth-alpha-blending-projection.md)
Depth Alpha Blending Projection renders a 2D projection of a 3D volume by alpha blending voxel values along rays, assuming pre-multiplied alpha. It offers two variants: a grayscale "Depth-8" mode that outputs a single channel, and an RGB mode that splits the ray into two halves for accumulation to approximate depth-aware color blending. It is distinguished from its siblings by its explicit two-half accumulation structure in the RGB variant.

### [Layered Depth Image (LDI) extraction](21336-layered-depth-image-ldi-extraction.md)
Layered Depth Image (LDI) extraction is a view-dependent method that reduces the traversal number to the scene depth complexity. It achieves this by storing a sequence of RGB-D images along the line of sight originating from each spatial coordinate. It records the first front-facing surface intersecting the line of sight, the second intersection, and so forth until a maximum hit count is met. Unlike standard depth buffers, it decouples depth resolution from the number of layers and records occluded points, making it data-efficient and CNN-friendly.

### [Volumetric Depth Image (VDI) Rendering](22899-volumetric-depth-image-vdi-rendering.md)
Volumetric Depth Image (VDI) rendering is a method for interactive visualization of large volumetric datasets by decoupling viewpoint changes from expensive volume rendering calculations. It achieves this by compositing pre-computed, view-dependent segments (supersegments) stored in a VDI structure, rather than integrating the volume rendering equation directly from raw data. Unlike standard ray casting which samples the volume grid, VDI rendering operates on a compressed representation where each ray is decomposed into opaque or semi-opaque intervals, enabling frame rates an order of magnitude higher than previous object-order VDI methods near the generation viewpoint.

### [Hardware-Assisted Visibility Ordering (MPVO-based)](23688-hardware-assisted-visibility-ordering-mpvo-based.md)
This method extracts a front-to-back visibility order of volumetric boundary primitives (triangles) by iteratively identifying "layers" of mutually non-obstructing polygons using graphics hardware depth and stencil buffers. Unlike traditional methods that build pairwise visibility relations and perform a topological sort, this approach assigns a layer number to each primitive directly, determining the rendering order without explicit sorting. It is designed to be significantly faster than software-based visibility sorting (e.g., VSbuffer) and handles dynamic meshes more efficiently than BSP-tree-based approaches.

#### Depth Image Based Rendering (DIBR)
- **Definition**: A method that leverages information from associated depth maps of input images for accurate translation of input pixels to a novel view [S1].
- **Pitfall**: Often results in errors at object edges and occluded areas, and lacks light effect rendering capacity [S1].

#### Depth-Only Shading Architecture
- **Definition**: A scalable volume rendering architecture implementing the depth-only-shading scheme [S2, unofficial].

## Background
The Voxel Display Processor (VDP) and SCOPE architecture implemented depth-only shading for hardware acceleration [S2, unofficial]. The VOGUE architecture (VERVE/VIZARD) at the University of Tübingen further developed hardware-assisted volume rendering pipelines [S2, unofficial].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
