# Upsampling and Super-Resolution

Also called: Super-Resolution, Upsampling

## Overview
Upsampling and Super-Resolution methods increase the spatial resolution of volumetric data or rendered images, addressing the loss of detail inherent in low-resolution sampling or the computational cost of high-resolution rendering. Unlike sibling methods that manage data hierarchy via spatial partitioning or frequency decomposition [7-multiresolution-and-level-of-detail.md], this family focuses on the reconstruction of high-frequency content, either by expanding grid dimensions, refining similarity maps, or enhancing image-space buffers.

## Shared principles

## Subtopics

### [Upsampling Layer](5739-upsampling-layer.md)
The Upsampling Layer expands the spatial dimensions of an input volume to reconstruct the original resolution within decoder networks. It operates without trainable parameters, serving as the structural inverse to encoder pooling layers.

### [3D Fast Bilateral Solver](6478-3d-fast-bilateral-solver.md)
The 3D Fast Bilateral Solver (3D FBS) is a post-processing refinement technique that upsamples low-resolution similarity maps to high resolution while adapting them to the edges of an underlying raw intensity volume. It restores fine details lost due to the lack of resolution in the initial similarity map $S_L$. Unlike 2D propagation methods that require complex topology solving and multi-second inference times, the 3D FBS merges features in 3D directly, offering a fast interactive refinement step that aligns coarse segmentations to exact borders in the raw input.

### [Deep Learning-Based Super-Resolution](12769-deep-learning-based-super-resolution.md)
This family applies deep neural networks to reconstruct high-resolution volumetric data or renderings from low-resolution inputs, leveraging learned spatial priors to recover details that interpolation cannot. It distinguishes itself from traditional upsampling methods by replacing fixed mathematical kernels with trainable non-linear mappings, enabling significant performance uplifts (2–4×) and superior fidelity in preserving fine structures in sparse or noisy data.

### [Contextual Close-up Volume Rendering Pipeline](14817-contextual-close-up-volume-rendering-pipeline.md)
The Contextual Close-up Volume Rendering Pipeline is a visualization technique for real-time, high-quality rendering of clinical volumetric data that provides detailed views of Regions of Interest (ROI) while preserving the global context of the full volume. It distinguishes itself from hierarchical brick-based LOD methods and single-table gradient quantization by decimating the entire dataset for interactive navigation, using B-spline subdivision to super-sample a specific ROI, and employing a dual-access gradient quantization scheme to maintain feature fidelity in the enlarged view.

### [Visualization-Driven Volume Data Construction](16080-visualization-driven-volume-data-construction.md)
This method constructs 3D volume blocks on-demand only when requested by a ray-caster for visible blocks at a specific resolution level, making the construction process independent of the total data size. Unlike octree-based systems that require lower or higher resolutions to be available, this approach allows direct resampling to the requested grid resolution without intermediate up-sampling or down-sampling steps. It solves the problem of efficiently visualizing large microscopy data streams by decoupling data construction from the visualization stage, ensuring that only visible and necessary data are processed.

### [Hybrid Image-space Refinement](18613-hybrid-image-space-refinement.md)
Hybrid Image-space Refinement enhances the visual fidelity of volume-rendered images by applying high-resolution processing in the 2D image domain rather than solely in the 3D data domain. It addresses resolution constraints inherent in 3D representations, such as point cloud density limits, by recovering high-frequency details lost during projection. Unlike pure 3D upsampling methods, this approach leverages the structural coherence of the rendered image, often using neural networks or adaptive sampling, to refine edges and textures without the computational cost of increasing the 3D sampling rate. It builds on [Upsampling and Super-Resolution](5339-upsampling-and-super-resolution.md) and contrasts with [Upsampling Layer](5739-upsampling-layer.md) and [3D Fast Bilateral Solver](6478-3d-fast-bilateral-solver.md) by operating directly on accumulated buffers [G].

### [Temporal Depth Upsampling](20373-temporal-depth-upsampling.md)
Temporal Depth Upsampling extends temporal reprojection techniques from color to depth in volumetric rendering, generating a high-resolution depth buffer from lower-resolution samples. It enables depth-aware interactions (e.g., clouds occluding terrain) by blending reprojected previous-frame depth with current jittered samples.

### [VolRec Interlacing](20802-volrec-interlacing.md)
VolRec Interlacing is a volumetric reconstruction technique that generates full-resolution 3D volumes from lower-resolution acquired volumes by combining spatial interlacing with temporal interpolation using data from previous epochs. It differs from classic OCT processing by reducing acquisition resolution to increase speed, then reconstructing full resolution via 4D spatiotemporal interpolation, rather than processing full-resolution volumes directly.

### [Spatial Resampling and Interpolation](21073-spatial-resampling-and-interpolation.md)
Spatial Resampling and Interpolation generates a higher-resolution volumetric representation from a lower-resolution source by estimating values at new grid points [G]. It solves the problem of insufficient spatial detail or misaligned coordinate systems in volume data [G]. The family encompasses methods that compute interpolated values at arbitrary coordinates, apply strict integer replication, or perform specific geometric alignments [G].

### Cloud Upscaling
**Definition**
Rendering clouds at a lower resolution and upscaling to screen resolution, leveraging their naturally blurry and fluffy appearance [S1, unofficial].

### Epipolar Overlap Visualization
**Step**
1. Extract `valid` mask from sampling data [S2, unofficial].
2. Upsample `valid` mask to match context image resolution using `repeat` with `rh=ds`, `rw=ds` [S2, unofficial].
3. Blend valid mask with context images: `valid = valid * (green + context_images[index]) / 2` [S2, unofficial].
4. Concatenate context images and valid masks [S2, unofficial].

**Parameter**
* `ds`: Downscale factor for epipolar transformer, typically integer > 1 [S2, unofficial].

### Intermediate Difference Gradient Calculation
**Definition**
A preferred method for super resolution rendering that calculates intermediate difference gradients of data values between voxels for higher resolution gradient fields [S3, unofficial].

**Comparison**
* More expensive than central difference because gradient component fields are shifted differently, requiring different re-sampling coefficients, whereas central difference uses same coefficients for all three components [S3, unofficial].
* Central difference uses four additional data points compared to intermediate difference for each gradient component [S3, unofficial].

### Phong Normal Interpolation for Volume Gradients
**Definition**
A technique to compute volume gradient vector $G(x,y,z)$ at arbitrary locations by re-sampling voxel location central difference volume gradients, requiring three tri-linear interpolations [S3, unofficial].

**Comparison**
* This is a 3D extension to Phong normal interpolation [PHO75] where normals are calculated at triangle vertices and interpolated [S3, unofficial].

### FSR Upscaling
**Step**
1. Upscale the framebuffer to the target resolution using FSR 1.0 [S4].
2. Reuse depth values from the original, non-upscaled depth buffer [S4].

**Pitfall**
* If FSR is disabled, the original framebuffer is simply copied to a new framebuffer at the target resolution instead of being upscaled [S4].

### Anti-aliasing via Opacity Transfer Function
**Definition**
A technique to reduce re-sampling artifacts (such as the stack-of-slices appearance) by using an opacity transfer function that makes slices semi-transparent depending on the grey-value [S3, unofficial].

**Step**
* Apply an opacity transfer function that varies opacity based on the grey-value of the volume data at the sampling location [S3, unofficial].

**Pitfall**
* This approach blurs the edges of objects, making the visualization of a sharp surface impossible [S3, unofficial].
* Because more gradient calculations per ray are necessary, gradient calculations significantly influence rendering time or become the main contribution to rendering time [S3, unofficial].

**Comparison**
* This approach has the same visual effect as blending the edges of adjacent slices but is implemented via opacity modulation rather than explicit edge blending [S3, unofficial].

### High-Resolution Blend In
**Step**
1. Sample the high-resolution texture: `float4 tapHighRez = tex2D(_MainTex, ...);` [S5, unofficial].
2. Return RGB channels unchanged, and set Alpha to $1.0 - \text{saturate}(tapHighRez.a \times 5.0)$ [S5, unofficial].

## Background
Cloud rendering leverages inherent blurriness to render at lower resolutions and upscale to screen resolution [S1, unofficial]. Medical volume rendering applies opacity transfer functions to mitigate stack-of-slices artifacts and reduce re-sampling errors [S3, unofficial]. Epipolar transformer pipelines upsample validity masks to align with context images for visualization [S2, unofficial]. Raycasting frameworks integrate FSR 1.0 to upscale framebuffers and reuse depth buffers for performance [S4]. Metaball rendering pipelines sample high-resolution textures and modulate alpha channels for blending [S5, unofficial].

## Sources
[S1] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S2] dcharatan/pixelsplat, https://github.com/dcharatan/pixelsplat, fetched 2026-10-27 (unofficial)
[S3] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S4] Rendering, https://met3d.readthedocs.io/en/latest/05_developer_manual/04_rendering/index.html, fetched 2026-10-27
[S5] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
