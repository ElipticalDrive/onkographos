# Direct volume ray casting
## Overview
Direct volume ray casting (DVR) is an image-order rendering technique that synthesizes a 2D image from 3D volumetric data by casting a ray through each pixel into the volume, sampling the scalar field, mapping values to optical properties, and integrating the result using the volume rendering equation [S3][S7, S8, unofficial]. It solves the problem of visualizing semi-transparent, complex internal structures without converting the data into explicit surface geometry, distinguishing itself from surface-based methods like [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) by accumulating contributions from all samples along the ray rather than stopping at the first opaque hit [S7, S8, unofficial].

## Shared principles
Builds on [Image-order rendering](16-image-order-rendering.md) [G]. The core computational mechanism involves sequential stages applied to each sample point along the ray [G]:
1. **Sampling/Reconstruction**: The continuous scalar field $V(\mathbf{p})$ is approximated at the ray sample position $\mathbf{p}$ using interpolation of discrete voxel values [G]. Common methods include trilinear interpolation [G] or higher-order splines [G].
2. **Classification (Transfer Function)**: The sampled scalar value $s$ is mapped to optical properties: color $\mathbf{c}$ and opacity $\alpha$ (or absorption coefficient $\sigma$) [G]. This is typically done via a transfer function $T(s) \rightarrow (\mathbf{c}, \alpha)$ [G].
3. **Shading**: Lighting models (e.g., Blinn-Phong, gradient-based shading) may be applied to the sample to enhance depth perception and material distinction [G]. This often requires computing the gradient $\nabla V$ at the sample point [G].
4. **Compositing (Integration)**: The optical properties are integrated along the ray using the volume rendering equation [G]. The standard approach is front-to-back alpha compositing [G].

The discrete volume rendering equation for front-to-back compositing is given by:

$$
C_o = \sum_{i=1}^{N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
$$

where $c_i$ and $\alpha_i$ are the color and opacity of the $i$-th sample, and $C_o$ is the accumulated color [G]. The accumulated opacity $A_o$ is:

$$
A_o = 1 - \prod_{i=1}^{N} (1 - \alpha_i)
$$

Alternatively, using density $\sigma$ and step size $\delta_i$, the opacity of a sample is computed as $\alpha_i = 1 - e^{-\sigma_i \delta_i}$ [G]. The compositing update rules for color $C_d$ and alpha $\alpha_d$ given a source sample $(C_s, \alpha_s)$ are:

$$
C_d = C_d + (1 - \alpha_d) C_s
$$
$$
\alpha_d = \alpha_d + (1 - \alpha_d) \alpha_s
$$

Note that opacity must be corrected for the sampling step size $\Delta t$ if the raw voxel opacity $\alpha_{\text{voxel}}$ is not density-based, typically using $a' = 1 - (1 - a)^{\Delta t \cdot k}$ where $k$ is a scaling factor related to the voxel size [G].

```python
def cast_ray(ray_origin, ray_direction, t_near, t_far, step_size, volume, transfer_function, k=1.0):
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    t = t_near
    # Ray intersection and volume sampling are handled by the parent framework [G]
    while t < t_far and accumulated_alpha < 1.0:
        sample_value = volume.sample(ray_origin + ray_direction * t)
        color, alpha = transfer_function(sample_value)
        # Correct alpha for step size if not density-based [G]
        alpha = 1.0 - (1.0 - alpha) ** (step_size * k)
        # Front-to-back compositing update
        accumulated_color += (1.0 - accumulated_alpha) * color * alpha
        accumulated_alpha += (1.0 - accumulated_alpha) * alpha
        t += step_size
    return accumulated_color, accumulated_alpha
```

## Subtopics

### [2D Visualization from 3D Grid (Slow)](1507-2d-visualization-from-3d-grid-slow.md)
Generates a 2D projection of a 3D scalar volume by compositing slices or marching rays through the data. It solves the problem of visualizing medical data slowly but accurately. Choose it when interactive speed is not required and slice-based projection is sufficient.

### [Anti-Aliasing and Filtering](1574-anti-aliasing-and-filtering.md)
Addresses visual artifacts like jagged edges and moiré patterns caused by discrete sampling [G]. It distinguishes itself from sibling methods by operating on the signal transformation from volume to image. Choose it when high-frequency aliasing degrades visual quality.

### [Neural volume rendering](1576-neural-volume-rendering.md)
Uses neural networks to represent the scene and synthesize images by querying along rays, replacing explicit grids. It distinguishes itself by learning continuous appearance fields. Choose it for differentiable rendering and novel view synthesis.

### [Direct Volume Rendering with Interactive Piecewise Transfer Function](2068-direct-volume-rendering-with-interactive-piecewise-transfer-.md)
CPU-based technique using piecewise linear transfer functions for interactive exploration. It distinguishes itself by allowing real-time parameter adjustment. Choose it for desktop medical visualization where GPU acceleration is unavailable.

### [DeepBrick](2191-deepbrick.md)
Ray-marching kernel for deep volume raytracing combining empty space skipping with front-to-back blending. It distinguishes itself by supporting deep rendering outputs (depth, normals, flow). Choose it for sparse voxel datasets requiring multi-pass compositing.

### [Interpolation and Sampling Techniques](2787-interpolation-and-sampling-techniques.md)
Mechanisms to retrieve continuous values from discrete grids, solving discretization artifacts [G]. It distinguishes itself from sibling techniques like depth-based sampling by focusing on reconstruction filters. Choose it when staircasing or aliasing is prominent.

### [Customization Volume Integration](5291-customization-volume-integration.md)
Integrates a pre-computed customization volume to apply position-dependent modifications like gamma correction. It distinguishes itself by decoupling spatial adjustments from the main transfer function. Choose it for localized visual tuning without retraining.

### [Adaptive Undersampling](5397-adaptive-undersampling.md)
Two-pass technique accelerating rendering by partitioning the domain and storing partial integrals in a G-buffer. Unlike standard adaptive undersampling which interpolates final pixel colors, this method stores intermediate accumulations. Choose it for large static volumes where performance is critical.

### [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md)
Decomposes the volume into 2D planar slices treated as geometric primitives for efficient hardware rendering [G]. It distinguishes itself from standard ray casting by leveraging rasterization pipelines. Choose it for real-time rendering on older or constrained GPU hardware.

### [Volume Raycasting Pipeline](8376-volume-raycasting-pipeline.md)
The fundamental procedural framework defining the sequence of reconstruction, classification, shading, and compositing. It distinguishes itself by explicitly ordering stages for optimization. Choose it as a baseline architecture for custom renderers.

### [Temporal and Procedural Techniques](9442-temporal-and-procedural-techniques.md)
Extends DVR to handle dynamic data and procedural generation without pre-computed static volumes [G]. It distinguishes itself by generating density on-the-fly. Choose it for simulations, clouds, or time-varying datasets.

### [Specific Applications and Integrators](9443-specific-applications-and-integrators.md)
Specialized modes modifying accumulation or sampling for specific physical phenomena or constraints [G]. It distinguishes itself by altering the compositing step. Choose it when standard alpha blending fails to model specific optical effects.

### [Light-space opacity precomputation](9461-light-space-opacity-precomputation.md)
Accelerates non-collocated view/light rendering by precomputing accumulated opacity along light rays. It distinguishes itself from naive non-collocated rendering by caching light-transport opacity. Choose it for global illumination in participating media.

### [Hardware-Accelerated and GPU Implementations](9525-hardware-accelerated-and-gpu-implementations.md)
Executes the pipeline on GPUs using fragment or compute shaders to exploit parallelism. It distinguishes itself by mapping rays to shader invocations. Choose it for real-time or high-throughput rendering.

### [Splatch](9863-splatch.md)
CPU-based tool for fast visualization of point-like data (e.g., SPH) from cosmological simulations. It distinguishes itself by treating particles as splats rather than voxels. Choose it for particle-based fluid or gas datasets.

### [NeRV Rendering](10264-nerv-rendering.md)
Neural method using separate networks for geometry, reflectance, and visibility for high-quality relighting. It distinguishes itself from standard neural radiance fields by explicit visibility modeling. Choose it for view-dependent relighting and material analysis.

### [Ray Functions](10623-ray-functions.md)
Alternative methods to alpha compositing for determining pixel color, avoiding simple scalar representation. It distinguishes itself by using ray-space functions. Choose it when compositing order independence or non-standard accumulation is needed.

### [Maximum Intensity Projection (MIP)](10702-maximum-intensity-projection-mip.md)
Projects the maximum scalar intensity along each ray, providing a fast overview of high-intensity regions. It distinguishes itself by discarding all but the peak value. Choose it for angiography or bone visualization.

### [AMR and Hierarchical Data Rendering](11062-amr-and-hierarchical-data-rendering.md)
Techniques for Adaptive Mesh Refinement datasets with nested grids of varying resolution. It distinguishes itself by traversing hierarchical structures. Choose it for scientific simulations with localized high-resolution regions.

### [Spherical Harmonic Volume Ray Casting](11248-spherical-harmonic-volume-ray-casting.md)
Approximates complex light-material interactions using pre-computed SH coefficients for interactive rendering. It distinguishes itself by encoding angular light transport in frequency space. Choose it for real-time subsurface scattering or color bleeding.

### [Sliced Ray Casting with On-Demand Volume Reconstruction](11645-sliced-ray-casting-with-on-demand-volume-reconstruction.md)
Reconstructs particle density in screen space to avoid aliasing and large memory footprints. It distinguishes itself by combining splatting with ray casting. Choose it for massive particle datasets with limited VRAM.

### [Standard Ray Casting](12643-standard-ray-casting.md)
Foundational method projecting rays through a 3D scalar field to compute pixel colors via integration. It distinguishes itself by using uniform step sizes and basic interpolation. Choose it as a baseline for educational or simple visualization tasks.

### [Block-based Volume Rendering](13116-block-based-volume-rendering.md)
Divides the scene into independent blocks for resource isolation in distributed environments. It distinguishes itself by decoupling rendering into intra-block and inter-block phases. Choose it for web-based or distributed rendering clusters.

### [Pre-filtered Cubic B-spline Interpolation](13450-pre-filtered-cubic-b-spline-interpolation.md)
Improves reconstruction accuracy over trilinear interpolation using pre-filtered cubic B-splines. It distinguishes itself by applying a pre-filtering step to voxel data. Choose it when high-frequency detail preservation is critical.

### [Partial Segment Handling](13455-partial-segment-handling.md)
Addresses "jerky edges" by correctly handling optical contributions of incomplete final ray segments. It distinguishes itself by scaling the last sample's opacity. Choose it when rays exit the volume bounding box irregularly.

### [Improved Ray Casting Volume Rendering](13625-improved-ray-casting-volume-rendering.md)
Optimized for large-scale regular data (e.g., seismic) prioritizing speed and high-frequency preservation. It distinguishes itself from standard DVR by relaxing physical lighting accuracy. Choose it for geophysical or large-scale engineering data.

### [Multi-Pass and Compositing Techniques](14748-multi-pass-and-compositing-techniques.md)
Decomposes the pipeline into sequential stages to optimize performance and enable complex effects [G]. It distinguishes itself by persisting state between passes. Choose it when single-pass shaders cannot handle advanced blending or lighting.

### [Multi-Mode Volume Ray Casting](14762-multi-mode-volume-ray-casting.md)
Slow but accurate method using mode-switching logic within the ray casting function. It distinguishes itself by dynamically altering sampling strategies. Choose it for datasets requiring mixed rendering modes (e.g., surface + volume).

### [Implicit Volumetric Rendering for RNR-Map](16600-implicit-volumetric-rendering-for-rnr-map.md)
Computes pixel colors by integrating occupancy and appearance along rays, modified for efficient pixel rendering. It distinguishes itself by adapting the GSN pipeline for individual pixels. Choose it for neural map decoders requiring per-pixel evaluation.

### [Specific Data Formats and Integrators](16745-specific-data-formats-and-integrators.md)
Categorizes methods by data representation (3D textures, sparse grids) and optimized integrators [G]. It distinguishes itself by tailoring the sampler to the storage layout. Choose it when data format dictates performance bottlenecks.

### [Data Value Zoom](16918-data-value-zoom.md)
Explores narrow scalar value regions by dynamically adjusting data-to-index mapping. It distinguishes itself by rescaling integer indices for floating-point data. Choose it for high-precision scientific data with small dynamic ranges.

### [Vectorial Volume Rendering](17086-vectorial-volume-rendering.md)
Handles multi-material volumes by computing gradients from material probability distributions. It distinguishes itself from scalar DVR by outputting classified material probabilities. Choose it for medical or geological datasets with overlapping tissue types.

### [Attention Compositing](18476-attention-compositing.md)
Automates view-dependent emphasis by integrating semantic attention maps with transfer functions. It distinguishes itself by using deep learning to guide compositing. Choose it for isolating regions of interest in cluttered volumes.

### [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md)
Defines optical properties and lighting calculations to enhance depth perception [G]. It distinguishes itself by decoupling classification from shading. Choose it when material appearance requires complex lighting models.

### [Optimization and Coherence Techniques](20767-optimization-and-coherence-techniques.md)
Reduces computational cost by exploiting redundancies in data access, lighting, or temporal stability [G]. It distinguishes itself from standard DVR by caching or skipping samples. Choose it for interactive applications requiring high frame rates.

### [Constant Density Volume Raycasting](20784-constant-density-volume-raycasting.md)
Simplified method assuming uniform density, rendering as a solid object with additive color. It distinguishes itself by skipping per-sample classification. Choose it for binary masks or simple containment visualization.

### [Depth and Layer-Based Rendering](20975-depth-and-layer-based-rendering.md)
Decouples visibility determination from rendering to handle occlusion and complex boundaries [G]. It distinguishes itself from standard ray casting by using depth buffers. Choose it when precise occlusion culling is required.

### [Adaptive Direct Volume Rendering for PVE Removal](21288-adaptive-direct-volume-rendering-for-pve-removal.md)
Removes partial volume artifacts at air-to-fluid transitions using adaptive sample counts. It distinguishes itself from standard DVR by adjusting step size based on gradient magnitude. Choose it for medical imaging with sharp tissue boundaries.

### [Direct Volume Ray Casting with Texture Atlas Voxel Access](21576-direct-volume-ray-casting-with-texture-atlas-voxel-access.md)
Hardware-accelerated technique packing slices into a 2D texture atlas for bilinear access. It distinguishes itself from standard DVR by avoiding 3D texture fetches. Choose it for GPUs with limited 3D texture support.

### [Intensity-isolated Front-to-back Ray Marching](21728-intensity-isolated-front-to-back-ray-marching.md)
Restricts visual contribution to a specific scalar intensity range to reduce clutter. It distinguishes itself by masking out-of-range samples. Choose it for dense volumes where specific features need emphasis.

### [Image-order volume rendering](21835-image-order-volume-rendering.md)
Precomputes optical properties for every voxel before rendering, shifting classification/shading to preprocessing. It distinguishes itself from on-the-fly DVR by caching RGBA arrays. Choose it when transfer functions are static and memory allows precomputation.

### [Projection and Ray Geometry](22009-projection-and-ray-geometry.md)
Defines the mathematical framework for mapping 3D data to 2D image plane via ray trajectories [G]. It distinguishes itself by formalizing camera-to-volume transforms. Choose it when custom projection matrices or non-perspective views are needed.

### [Function-based Volume Ray Casting](22021-function-based-volume-ray-casting.md)
Defines density via continuous mathematical functions rather than voxel grids. It distinguishes itself by evaluating analytical functions during marching. Choose it for procedural clouds, smoke, or noise-based volumes.

### [Polyhedron Compositing](22565-polyhedron-compositing.md)
Combines contour surface rendering with ray integration by subdividing cells into polyhedra. It distinguishes itself from standard DVR by handling partial cells explicitly. Choose it when accurate boundary representation is critical.

### [VRVRVive Raycasting](23607-vrvrvive-raycasting.md)
Two-pass fragment shader algorithm for VR on HTC Vive, integrating Level of Detail management. It distinguishes itself by optimizing for stereoscopic VR constraints. Choose it for immersive medical or architectural walkthroughs.

### [Multimodal Ray Casting with Accumulation-Level Data Intermixing](23924-multimodal-ray-casting-with-accumulation-level-data-intermix.md)
Integrates multiple registered volumes by fusing contributions at the accumulation stage. It distinguishes itself by maintaining separate data sources per ray. Choose it for multi-modality medical imaging (e.g., CT + MRI fusion).

### ROVER Volume Rendering Pipeline
A distributed ray casting method that initializes rays with a fixed direction, computes a uniform sample distance from domain bounds, and delegates the marching loop to a VTK-m proxy tracer [S122, unofficial]. The ray channel buffer stores 4 contiguous floats per ray: indices 0-2 for direction components (default 1.0) and index 3 for initial weight/alpha (default 0.0) [S122, unofficial]. The sample distance is calculated as $sample\_distance = magnitude(domain\_extent) / num\_samples$, where $domain\_extent = (X_{max} - X_{min}, Y_{max} - Y_{min}, Z_{max} - Z_{min})$ [S122, unofficial]. The color map (transfer function) is applied to the tracer, and the partial volume integration loop is executed [S122, unofficial]. A pitfall is that calling `partial_trace` without a valid dataset or primary field causes a runtime error [S122, unofficial]. Choose it for large-scale distributed simulations requiring VTK-m integration [S122, unofficial].

### Volumetric Ray Tracing Framework (Sobierajski/Kaufman)
A complete framework for volumetric ray tracing developed by Sobierajski and Kaufman that includes global illumination effects (shadows, reflections, light interaction between volumetric/geometric objects) and volumetric rendering effects (fog, transparency) [S36, unofficial]. It was incorporated into VolVis, a comprehensive volume visualization system developed at Stony Brook University [S36, unofficial]. Choose it when advanced lighting and hybrid volumetric/geometric scenes are required [S36, unofficial].

### Direct Volume Rendering from Mixture Graph
Rendering directly from the binary Mixture Graph representation at interactive rates on the GPU, supporting real-time transfer function editing across all scales of the mipmap [S123]. The rendering uses a direct volume raymarcher sampling at 0.5 voxels and rendering to a 1600 × 1200 viewport [S123]. It is used for real-time visual analysis applications in neuroscience and material science, including multidimensional color mapping of different segment attributes [S123]. A pitfall is that pre-computed normals derived from the method cause artifacts in the form of caps around the medial axis where segments leave the domain [S123]. Lighting contributions are computed without knowledge of position, restricting the method to light and camera at infinity [S123]. Choose it for interactive analysis of segmented histogram data [S123].

### Multi-channel Volume Rendering with GL_MAX
For multiple visible channels, blend factors are switched to (GL_ONE, GL_ONE) and optionally GL_MAX blend equation is enabled to compute per-component max [S124, unofficial]. After drawing all visible channels, blend factors are restored to (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA) and blend equation to GL_FUNC_ADD [S124, unofficial]. The parameter `self._use_gl_max` (bool) is True by default; False on drivers that reject GL_MAX (e.g., ANGLE) [S124, unofficial]. A pitfall is that ANGLE on Windows may not honour GL_MAX even when `glGetError()` returns GL_NO_ERROR, handled by probing at init: `glBlendEquation(GL_MAX); self._use_gl_max = (glGetError() == GL_NO_ERROR); glBlendEquation(GL_FUNC_ADD)` [S124, unofficial]. Choose it when rendering multiple overlapping volumetric channels with maximum intensity blending [S124, unofficial].

### TSDF Volume Rendering
Computes unique frustum block coordinates for the camera viewpoint to determine which volume blocks need to be rendered [S125, unofficial]. Performs ray casting on the volume blocks using intrinsic, extrinsic, width, height, and render attributes (depth, color, index, interp_ratio) [S125, unofficial]. Extracts voxel indices and interpolation ratios from the ray cast results to reconstruct color via weighted interpolation of volume attributes [S125, unofficial]. Reconstructs color by multiplying the volume color attribute at the hit indices by the interpolation ratios, summing over the 8 corner voxels of the hit cell, and normalizing by 255 [S125, unofficial]. Reconstructs weights by multiplying the volume weight attribute at the hit indices by the interpolation ratios and summing over the 8 corner voxels [S125, unofficial]. The parameter `weight_threshold` is the minimum weight required for a voxel to contribute [S125, unofficial]. The parameter `range_map_down_factor` is a factor used to downsample the range map during ray casting (set to 16 in this implementation) [S125, unofficial]. The ray cast returns a dictionary containing keys: 'depth', 'color', 'index', and 'interp_ratio' [S125, unofficial]. Choose it for TSDF-based surface reconstruction and rendering pipelines [S125, unofficial].

### Priority-based DVR Integration
Conducts standard volume ray casting [S126]. Adjusts the opacity of each voxel by multiplying it with the associated priority value Pr [S126]. Choose it when certain structures must visually dominate others during compositing [S126].

### Polygon Ray Casting for Volume Compositing
A rendering technique for polygons (cut planes, reference geometry) that uses ray casting GPs to ensure proper compositing with volume data, minimizing cost via bounding-box tests [S127, unofficial]. Tests a bounding-box to ascertain which rays might hit which polygons [S127, unofficial]. Computes the intersection distance to the polygons [S127, unofficial]. Eliminates intersection tests for every ray step based on the computed distance [S127, unofficial]. Choose it when integrating geometric cut-planes or reference meshes with volumetric data [S127, unofficial].

### Interactive Volume Rendering
Direct volume rendering via raycasting to visualize tissues surrounding a region of interest, providing context for navigation during virtual surgery [S128, unofficial]. Uses the extracted isosurface to accelerate ray casting operations [S128, unofficial]. At each step, computes the full lighting model using the gradient field for each volume dataset [S128, unofficial]. The parameter `Ray casting steps` is up to 600 steps for computing resulting lighting for each pixel [S128, unofficial]. Choose it for surgical planning and virtual navigation where tissue context is critical [S128, unofficial].

### Volumetric Contour Visualization
A technique to visualize contours of multiple features (e.g., skin, bones, tissue) simultaneously by determining if a voxel is part of a contour based on gradient magnitude and the angle between the view vector and the gradient [S129, unofficial]. Calculates the final intensity at each voxel location by multiplying the gradient magnitude by the angle component (between view vector and gradient) [S129, unofficial]. Uses Maximum Intensity Projection (MIP) for compositing the final image to ensure all contours are visualized regardless of opacity settings [S129, unofficial]. Unlike traditional direct volume rendering which would require a long time to find an appropriate transfer function to detect specific features like screws, this method visualizes many features at once without confusing additional lines [S129, unofficial]. Choose it for non-photorealistic visualization of multiple anatomical or structural boundaries [S129, unofficial].

### Tagged Volume Rendering
A rendering technique where a priori segmented binary masks ('tags') are assigned separate transfer functions, allowing online refinement of structures within these tags using traditional value-gradient transfer functions while relaxing offline segmentation criteria [S130]. Uploads 3-D textures to the GPU [S130]. Slices the uploaded 3-D textures using view-aligned polygons at the application level [S130]. Tri-linearly interpolates the textures at any given viewing angle using 'proxy-geometry' [S130]. Applies a shader to each potential pixel ('fragment') acting as a post-interpolative transfer function [S130]. Uploads a tag image to the GPU where the value switches on or off per-object transfer functions [S130]. The parameter `Tag interpolation method` uses a nearest-neighbour scheme instead of linear filtering to avoid pixel-resolution boundary filtering complexity [S130]. A pitfall is that previous methods required linear filtering of tag boundaries for resolution; this method assumes tags are masks guaranteeing inclusion of structures but not exact delineation, allowing nearest-neighbour interpolation [S130]. Choose it for medical visualization where pre-segmented anatomical regions require distinct coloring [S130].

### VolumePro Rendering Pipeline
Reads sample values along rays using tri-linear interpolation [S131, unofficial]. Computes a 3D gradient using central differences between tri-linear samples [S131, unofficial]. Computes sample intensity in the shader stage according to the Phong illumination model using the gradient [S131, unofficial]. Assigns color and opacity to each sample point in the classification stage using lookup tables [S131, unofficial]. Accumulates illuminated samples into base plane pixels using front-to-back compositing [S131, unofficial]. The parameter `Memory access pattern` ensures each voxel is read from volume memory exactly once per frame, with voxels and intermediate results cached in slice buffers [S131, unofficial]. Choose it for high-performance, hardware-accelerated medical visualization [S131, unofficial].

### VR-Optimized Direct Volume Ray Casting
Direct volume rendering of volumetric medical data in VR using a transfer function to map voxel intensities to color and opacity, optimized for high refresh rates [S132]. Loads volumetric data in standard DICOM format [S132]. Defines a transfer function to map voxel intensities to color and opacity values [S132]. Applies optimization techniques to achieve VR refresh rates: precomputed distance map for empty space skipping, early ray termination, gradient map for specular shading, and partially precomputed lightmaps for ambient occlusion [S132]. Choose it for immersive VR medical exploration requiring stable frame rates [S132].

## Background
Direct volume ray casting originated in the early 1990s as a method to visualize 3D scalar data without intermediate geometry [S7, S8, unofficial]. It was developed as an alternative to surface-based rendering techniques like Marching Cubes, allowing for the visualization of semi-transparent structures and internal details [S9, S34, unofficial]. The technique is based on the volume rendering equation, which integrates light transport through a participating medium [S19, S56, unofficial]. Early implementations were computationally expensive, leading to the development of various acceleration techniques and hardware implementations [S2, S21, unofficial]. It is widely used in medical imaging (CT, MRI), scientific visualization (fluid dynamics, climate data), and industrial inspection [S4][S8, S13, unofficial].

## Sources
[S1] PPT - Volume Rendering, Part 1 PowerPoint Presentation, free download - ID:2157390, https://slideserve.com/remy/volume-rendering-part-1, fetched 2026-10-24 (unofficial)
[S2] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S3] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S4] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
[S7] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S8] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S9] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S13] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S19] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S21] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S34] Visualization Lecture 09: VolVis Part 3-Direct Volume Rendering, Ray and Transfer Functions, https://www.youtube.com/watch?v=FYAJQgYdeqQ, fetched 2026-10-27 (unofficial)
[S36] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S56] PDF VOLUME RENDERING BY RAY CASTING - Warse, https://www.warse.org/IJATCSE/static/pdf/file/icetetssp47.pdf, fetched 2026-10-30 (unofficial)
[S122] llnl/rover, https://github.com/llnl/rover, fetched 2026-10-26 (unofficial)
[S123] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S124] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S125] ToniRV/NeRF-SLAM, https://github.com/ToniRV/NeRF-SLAM, fetched 2026-10-26 (unofficial)
[S126] Attention-driven visual emphasis for medical volumetric image visualization, https://doi.org/10.1007/s00371-024-03596-9, fetched 2026-10-26
[S127] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
[S128] FireGL™ V8600 PCI-Express Real-Time Demos - AMD GPUOpen, https://gpuopen.com/archived/firegl-v8600-pci-express-real-time-demos/, fetched 2026-10-27 (unofficial)
[S129] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S130] Tagged Volume Rendering of the Heart, https://doi.org/10.1007/978-3-540-75757-3_24, fetched 2026-10-26
[S131] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S132] Direct Visual and Haptic Volume Rendering of Medical Data Sets for an Immersive Exploration in Virtual Reality, https://doi.org/10.1007/978-3-030-32254-0_4, fetched 2026-10-26
