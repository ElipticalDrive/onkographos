# Direct volume ray casting


## Overview
Direct volume ray casting (DVR) is an image-order rendering technique that synthesizes a 2D image from 3D volumetric data by casting a ray through each pixel and integrating optical properties along the ray path [S7, unofficial][S8, unofficial][S22, unofficial]. It solves the problem of visualizing semi-transparent, complex internal structures without converting the data into explicit surface geometry, allowing all voxels to potentially contribute to the final image [S9, unofficial][S20, unofficial]. Unlike [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md), which stops at the first opaque surface, DVR accumulates contributions from the entire ray segment within the volume using front-to-back compositing [S22, unofficial][S25, unofficial].

## Shared principles
The method operates on the fundamental loop structure defined in [Image-order rendering](16-image-order-rendering.md): for each pixel, a viewing ray $r(t) = \mathbf{o} + t\mathbf{d}$ is defined, intersected with the volume domain, and sampled/composited along its path [G]. The core computational mechanism involves sequential stages applied to each sample point along the ray [G]:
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

Pseudocode for the core ray marching loop:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cast(ray_origin, ray_direction, volume, transfer_function, step_size, k=1.0):
    # Intersect ray with volume bounding box
    t_near, t_far = intersect_volume(ray_origin, ray_direction)
    if t_near is None: return (0.0, 0.0, 0.0, 0.0)
    
    accumulated_color = (0.0, 0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    t = t_near
    
    while t < t_far and accumulated_alpha < 1.0:
        sample_pos = ray_origin + ray_direction * t
        scalar = interpolate_volume(volume, sample_pos)
        color, alpha = transfer_function(scalar)
        
        # Correct opacity for step size
        alpha = 1.0 - (1.0 - alpha) ** (step_size * k)
        
        # Front-to-back compositing
        accumulated_color = accumulated_color + (1.0 - accumulated_alpha) * color * alpha
        accumulated_alpha = accumulated_alpha + (1.0 - accumulated_alpha) * alpha
        t += step_size
        
    return accumulated_color, accumulated_alpha
```

## Subtopics

### [2D Visualization from 3D Grid (Slow)](1507-2d-visualization-from-3d-grid-slow.md)
Generates a 2D projection by marching rays through the data, applying a transfer function, and compositing. Solves the problem of visualizing medical, scientific, or natural volumetric data.

### [Anti-Aliasing and Filtering](1574-anti-aliasing-and-filtering.md)
Addresses visual artifacts like jagged edges and moiré patterns caused by discrete sampling. Operates on the signal transformation from volume to image.

### [Neural volume rendering](1576-neural-volume-rendering.md)
Synthesizes images by querying a neural network or hybrid data structure along camera rays. Replaces explicit voxel grids with learned representations.

### [Direct Volume Rendering with Interactive Piecewise Transfer Function](2068-direct-volume-rendering-with-interactive-piecewise-transfer-.md)
A CPU-based technique mapping scalar voxel values to RGBA using a user-defined, piecewise linear transfer function, then compositing using front-to-back alpha blending.

### [DeepBrick](2191-deepbrick.md)
A ray-marching kernel for deep volume raytracing that combines empty space skipping with front-to-back alpha blending. Distinguished by explicit support for deep rendering outputs (depth, normals, etc.).

### [Interpolation and Sampling Techniques](2787-interpolation-and-sampling-techniques.md)
Provides mechanisms to retrieve continuous scalar values from discrete voxel grids, solving discretization artifacts. Sets itself apart by focusing on the reconstruction filter.

### [Customization Volume Integration](5291-customization-volume-integration.md)
Integrates a pre-computed customization volume to apply position-dependent modifications (e.g., gamma correction) to visualization parameters.

### [Adaptive Undersampling](5397-adaptive-undersampling.md)
Accelerates rendering by partitioning the integration domain into intervals and storing partial integrals in a G-buffer. Interpolates final pixel colors.

### [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md)
Decomposes the 3D volume into 2D planar slices treated as geometric primitives. Sets itself apart by leveraging standard rasterization hardware.

### [Volume Raycasting Pipeline](8376-volume-raycasting-pipeline.md)
The fundamental procedural framework defining the sequence of Reconstruction, Classification, Shading, and Compositing.

### [Temporal and Procedural Techniques](9442-temporal-and-procedural-techniques.md)
Extends DVR to handle dynamic data (time-dependent animation) and procedural data generation (clouds, smoke) without pre-computed static volumes.

### [Specific Applications and Integrators](9443-specific-applications-and-integrators.md)
Modifies integration or compositing steps to address specific application requirements, deviating from standard full volume rendering.

### [Light-space opacity precomputation](9461-light-space-opacity-precomputation.md)
Accelerates non-collocated view and light rendering by precomputing accumulated opacity along light rays, avoiding expensive per-shading-point light-ray marching.

### [Hardware-Accelerated and GPU Implementations](9525-hardware-accelerated-and-gpu-implementations.md)
Executes the DVR pipeline on the GPU, leveraging fragment processors or compute shaders to iterate along rays, sample volume textures, and accumulate color and opacity.

### [Splatch](9863-splatch.md)
A lightweight, CPU-based ray-tracing tool for fast visualization of point-like data (e.g., SPH) from cosmological simulations.

### [NeRV Rendering](10264-nerv-rendering.md)
Represents a 3D scene using separate neural networks for geometry, reflectance, and visibility to enable high-quality relighting and view synthesis.

### [Ray Functions](10623-ray-functions.md)
Alternative methods to standard alpha compositing for determining final pixel color, such as Maximum Intensity Projection.

### [Maximum Intensity Projection (MIP)](10702-maximum-intensity-projection-mip.md)
Projects the maximum scalar intensity encountered along each viewing ray. Provides a fast overview of high-intensity regions.

### [AMR and Hierarchical Data Rendering](11062-amr-and-hierarchical-data-rendering.md)
Designed for Adaptive Mesh Refinement (AMR) datasets with nested grids of varying resolution.

### [Spherical Harmonic Volume Ray Casting](11248-spherical-harmonic-volume-ray-casting.md)
Approximates complex light-material interactions (subsurface scattering) by pre-computing Spherical Harmonic coefficients.

### [Sliced Ray Casting with On-Demand Volume Reconstruction](11645-sliced-ray-casting-with-on-demand-volume-reconstruction.md)
Reconstructs particle density in screen space at viewport resolution, combining splatting, texture slicing, and ray casting.

### [Standard Ray Casting](12643-standard-ray-casting.md)
The foundational method projecting rays from the camera through each pixel into a 3D scalar field to compute final pixel colors.

### [Block-based Volume Rendering](13116-block-based-volume-rendering.md)
Divides a scene into independent blocks, renders each separately, and blends results. Solves resource isolation in distributed environments.

### [Pre-filtered Cubic B-spline Interpolation](13450-pre-filtered-cubic-b-spline-interpolation.md)
Improves reconstruction accuracy by applying a discrete deconvolution pre-filtering step to voxel data, followed by on-the-fly cubic B-spline evaluation.

### [Partial Segment Handling](13455-partial-segment-handling.md)
Addresses "jerky edges" at the end of a ray traversal where the final segment does not align with the volume boundary.

### [Improved Ray Casting Volume Rendering](13625-improved-ray-casting-volume-rendering.md)
Optimized for large-scale, regular 3D spatial data (e.g., seismic) by prioritizing speed and high-frequency preservation.

### [Multi-Pass and Compositing Techniques](14748-multi-pass-and-compositing-techniques.md)
Decomposes the pipeline into sequential stages to optimize performance and enable complex optical effects.

### [Multi-Mode Volume Ray Casting](14762-multi-mode-volume-ray-casting.md)
Generates images by compositing samples using front-to-back alpha blending, characterized as a slow but accurate method.

### [Implicit Volumetric Rendering for RNR-Map](16600-implicit-volumetric-rendering-for-rnr-map.md)
Computes pixel colors by integrating occupancy and appearance along rays, modified from GSN to render individual pixels efficiently.

### [Specific Data Formats and Integrators](16745-specific-data-formats-and-integrators.md)
Categorizes methods by underlying data representation (3D textures, sparse neural grids) and optimized integrators.

### [Data Value Zoom](16918-data-value-zoom.md)
Explores narrow regions of scalar data by dynamically adjusting the mapping of floating-point values to integer indices.

### [Vectorial Volume Rendering](17086-vectorial-volume-rendering.md)
Extends scalar DVR to handle input data where each voxel contains a distribution of material probabilities.

### [Attention Compositing](18476-attention-compositing.md)
Automates view-dependent visual emphasis by integrating semantic attention maps with transfer function specifications.

### [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md)
Defines optical properties and applies lighting calculations to enhance depth perception.

### [Optimization and Coherence Techniques](20767-optimization-and-coherence-techniques.md)
Reduces computational cost by exploiting redundancies in data access, lighting, or temporal stability.

### [Constant Density Volume Raycasting](20784-constant-density-volume-raycasting.md)
Assumes a uniform density field, rendering it as a solid object with additive color accumulation.

### [Depth and Layer-Based Rendering](20975-depth-and-layer-based-rendering.md)
Solves visibility and occlusion by decoupling the determination of *where* to render from *how* to render.

### [Adaptive Direct Volume Rendering for PVE Removal](21288-adaptive-direct-volume-rendering-for-pve-removal.md)
Removes partial volume artifacts at air-to-fluid transitions by combining iso-surface rendering with an intermediate DVR step.

### [Direct Volume Ray Casting with Texture Atlas Voxel Access](21576-direct-volume-ray-casting-with-texture-atlas-voxel-access.md)
Renders 3D data by packing discrete slices into a 2D texture atlas and accessing them via bilinear interpolation.

### [Intensity-isolated Front-to-back Ray Marching](21728-intensity-isolated-front-to-back-ray-marching.md)
Restricts visual contribution to a specific scalar intensity range, solving visual clutter in dense volumes.

### [Image-order volume rendering](21835-image-order-volume-rendering.md)
Precomputes optical properties for every voxel before rendering, shifting shading and classification to a preprocessing phase.

### [Projection and Ray Geometry](22009-projection-and-ray-geometry.md)
Defines the mathematical framework for mapping 3D data to a 2D image plane, establishing ray trajectory and sampling parameters.

### [Function-based Volume Ray Casting](22021-function-based-volume-ray-casting.md)
Defines the density field by a continuous mathematical function rather than a voxel grid.

### [Polyhedron Compositing](22565-polyhedron-compositing.md)
Combines contour surface rendering with ray integration by subdividing volume cells at contour surfaces into polyhedral pieces.

### [VRVRVive Raycasting](23607-vrvrvive-raycasting.md)
A two-pass, image-order DVR algorithm for VR rendering on HTC Vive, integrating Level of Detail management.

### [Multimodal Ray Casting with Accumulation-Level Data Intermixing](23924-multimodal-ray-casting-with-accumulation-level-data-intermix.md)
Integrates two or more spatially registered, complementary data volumes by fusing their contributions at the accumulation stage.

### ROVER Volume Rendering Pipeline
A distributed ray casting volume rendering method that initializes rays with a fixed direction, computes a uniform sample distance from domain bounds, and delegates the marching loop to a VTK-m proxy tracer [S122, unofficial]. The ray channel buffer stores 4 contiguous floats per ray: indices 0-2 for direction components (default 1.0) and index 3 for initial weight/alpha (default 0.0) [S122, unofficial]. The sample distance is calculated as $sample\_distance = magnitude(domain\_extent) / num\_samples$, where $domain\_extent = (X_{max} - X_{min}, Y_{max} - Y_{min}, Z_{max} - Z_{min})$ [S122, unofficial]. A pitfall is that calling `partial_trace` without a valid dataset or primary field causes a runtime error, and surface rendering mode is explicitly unimplemented [S122, unofficial].

### Volumetric Ray Tracing Framework (Sobierajski/Kaufman)
A complete framework for volumetric ray tracing developed by Sobierajski and Kaufman that includes global illumination effects (shadows, reflections, light interaction between volumetric/geometric objects) and volumetric rendering effects (fog, transparency) [S36, unofficial]. It was incorporated into VolVis, a comprehensive volume visualization system developed at Stony Brook University [S36, unofficial].

### Direct Volume Rendering from Mixture Graph
Rendering directly from the binary Mixture Graph representation at interactive rates on the GPU, supporting real-time transfer function editing across all scales of the mipmap [S123]. The rendering uses a direct volume raymarcher sampling at 0.5 voxels and rendering to a 1600 × 1200 viewport [S123]. Pitfalls include artifacts from pre-computed normals (caps around the medial axis) and lighting contributions computed without position knowledge, restricting the method to light and camera at infinity [S123]. It is used for real-time visual analysis in neuroscience and material science [S123].

### Multi-channel Volume Rendering with GL_MAX
For multiple visible channels, this method switches blend factors to `(GL_ONE, GL_ONE)` and optionally enables `GL_MAX` blend equation to compute per-component max [S124, unofficial]. After drawing all visible channels, it restores blend factors to `(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)` and blend equation to `GL_FUNC_ADD` [S124, unofficial]. A pitfall is that ANGLE on Windows may not honour `GL_MAX` even when `glGetError()` returns `GL_NO_ERROR`, requiring a probe at initialization [S124, unofficial].

### TSDF Volume Rendering
This method computes unique frustum block coordinates for the camera viewpoint to determine which volume blocks need to be rendered [S125, unofficial]. It performs ray casting on the volume blocks using intrinsic, extrinsic, width, height, and render attributes (depth, color, index, interp_ratio) [S125, unofficial]. Voxel indices and interpolation ratios are extracted from the ray cast results to reconstruct color via weighted interpolation of volume attributes [S125, unofficial]. The ray cast returns a dictionary containing 'depth', 'color', 'index', and 'interp_ratio' [S125, unofficial]. Parameters include `weight_threshold` and `range_map_down_factor` (set to 16) [S125, unofficial].

### Priority-based DVR Integration
Conducts standard volume ray casting and adjusts the opacity of each voxel by multiplying it with the associated priority value $Pr$ [S126].

### Polygon Ray Casting for Volume Compositing
A rendering technique for polygons (cut planes, reference geometry) that uses ray casting GPs to ensure proper compositing with volume data, minimizing cost via bounding-box tests [S127, unofficial]. It tests a bounding-box to ascertain which rays might hit which polygons, computes the intersection distance, and eliminates intersection tests for every ray step based on the computed distance [S127, unofficial].

### Interactive Volume Rendering
Direct volume rendering via raycasting to visualize tissues surrounding a region of interest, providing context for navigation during virtual surgery [S128, unofficial]. It uses the extracted isosurface to accelerate ray casting operations and computes the full lighting model using the gradient field for each volume dataset at each step [S128, unofficial]. Up to 600 steps are used for computing resulting lighting for each pixel [S128, unofficial].

### Volumetric Contour Visualization
A technique to visualize contours of multiple features (e.g., skin, bones, tissue) simultaneously by determining if a voxel is part of a contour based on gradient magnitude and the angle between the view vector and the gradient [S129, unofficial]. It calculates the final intensity at each voxel location by multiplying the gradient magnitude by the angle component and uses Maximum Intensity Projection (MIP) for compositing [S129, unofficial]. Unlike traditional DVR, it visualizes many features at once without confusing additional lines [S129, unofficial].

### Tagged Volume Rendering
A rendering technique where a priori segmented binary masks ('tags') are assigned separate transfer functions, allowing online refinement of structures within these tags using traditional value-gradient transfer functions while relaxing offline segmentation criteria [S130]. It uploads 3-D textures to the GPU, slices them using view-aligned polygons, and applies a shader as a post-interpolative transfer function [S130]. It uses a nearest-neighbour scheme for tag interpolation to avoid pixel-resolution boundary filtering complexity [S130].

### VolumePro Rendering Pipeline
Reads sample values along rays using tri-linear interpolation, computes a 3D gradient using central differences, computes sample intensity in the shader stage according to the Phong illumination model, assigns color and opacity using lookup tables, and accumulates illuminated samples into base plane pixels using front-to-back compositing [S131, unofficial]. Each voxel is read from volume memory exactly once per frame, with voxels and intermediate results cached in slice buffers [S131, unofficial].

### VR-Optimized Direct Volume Ray Casting
Direct volume rendering of volumetric medical data in VR using a transfer function to map voxel intensities to color and opacity, optimized for high refresh rates [S132]. It loads volumetric data in standard DICOM format and applies optimization techniques including precomputed distance map for empty space skipping, early ray termination, gradient map for specular shading, and partially precomputed lightmaps for ambient occlusion [S132].

## Background
Direct volume ray casting was introduced as a method to render volumetric data without intermediate geometry, treating the entire volume as a semi-transparent material [S9, unofficial][S20, unofficial]. The technique involves casting rays from the viewpoint into the volume and sampling/compositing values along the ray [S8, unofficial]. It is an image-space method where the main loop iterates over pixels of the output image, tracing a view ray per pixel backward through the volume [S7, unofficial]. The algorithm integrates incoming light along a ray by breaking the volume into small volume elements (samples) and combining their contributions, similar to stacking images with alpha channels in 2D editing software [S5, unofficial]. The method is embarrassingly parallel, allowing exploitation via software SIMD, multiple CPUs, or compute clusters [S3]. It has gained application in medical diagnosis, surgery planning, non-destructive evaluation, weather forecast, and mineral resource exploration [S4].

## Sources
[S3] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S4] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
[S5] The Ray-Marching Algorithm, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/ray-marching-algorithm.html, fetched 2026-10-25 (unofficial)
[S7] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S8] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S9] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S20] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S22] palasjir/ct-volumetric-rendering, https://github.com/palasjir/ct-volumetric-rendering, fetched 2026-10-26 (unofficial)
[S25] rhnfzl/raycasting-volume-rendering, https://github.com/rhnfzl/raycasting-volume-rendering, fetched 2026-10-26 (unofficial)
[S36] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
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
