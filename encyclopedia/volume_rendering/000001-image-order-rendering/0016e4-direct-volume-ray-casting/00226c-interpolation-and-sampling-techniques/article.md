# Interpolation and Sampling Techniques

Also called: Trilinear Interpolation (DRR), Trilinear rendering

## Overview
Interpolation and Sampling Techniques provide the mechanism to retrieve continuous scalar values from discrete voxel grids along viewing rays, solving the discretization artifacts (aliasing, staircasing) inherent in raw voxel data [G]. This family sets itself apart from sibling techniques like [Depth to Distance Conversion](2428-depth-to-distance-conversion.md) and [Sampling and Jittering](2516-sampling-and-jittering.md) by focusing specifically on the spatial weighting and blending of neighbor values rather than ray parameterization or noise reduction [G].

## Shared principles
All methods in this family approximate a continuous scalar field $V(\mathbf{p})$ from discrete samples $V_i$ at grid positions $\mathbf{p}_i$ [G]. The core mechanism involves:
1. **Query Positioning**: Determining the 3D coordinate $\mathbf{p}$ along the ray $r(t) = \mathbf{o} + t\mathbf{d}$ where a value is needed [G].
2. **Kernel/Weight Application**: Computing weights $w_i(\mathbf{p})$ based on the distance between $\mathbf{p}$ and sample centers $\mathbf{p}_i$ to calculate $V(\mathbf{p}) = \sum_i w_i(\mathbf{p}) V_i$ [G].
3. **Coordinate Transformation**: Mapping world-space or camera-space coordinates to the volume's local coordinate system before interpolation [G].

## Subtopics

### [Depth to Distance Conversion](2428-depth-to-distance-conversion.md)
Transforms sampled depth values into segment distances along a ray, accounting for the cosine of the angle between the ray and the viewing direction. It builds on this family by converting depth coordinates into physical integration step sizes for volume rendering.

### [Sampling and Jittering](2516-sampling-and-jittering.md)
Casts rays and samples voxel data with jittered step offsets to reduce banding artifacts. It solves the "wood-grain" effect that arises when equidistant sampling aligns regularly with volume structures.

### [Space Warping (Log+Warp)](5815-space-warping-log-warp.md)
A coordinate transformation for neural radiance fields that combines logarithmic depth sampling with radial distortion. It solves positional encoding inefficiency by warping input coordinates, ensuring samples from different viewpoints landing at the same 3D location are evaluated equally.

### [MLS Volume Reconstruction](9796-mls-volume-reconstruction.md)
Approximates a continuous scalar field and its gradients from discrete samples using Moving Least Squares (MLS). It sets itself apart from standard interpolation by allowing tunable smoothing and integrating adaptive subdivision based on preintegration tables.

### [Interpolation Methods](10526-interpolation-methods.md)
Reconstructs a continuous scalar field from discrete voxel samples to estimate values at arbitrary query points. It focuses on spatial weighting and blending of neighbor values.

### [Plane-Based Sampling](13531-plane-based-sampling.md)
Replaces per-voxel trilinear interpolation with a two-stage process of calculating ray-plane intersections and interpolating between them. It solves the high computational cost of traditional Ray Casting Algorithms by reducing arithmetic operations.

### [Post-Interpolative Importance Function](15021-post-interpolative-importance-function.md)
Maps volume data to discrete importance values *after* interpolation to create a step function along the ray. It solves the loss of fine details (e.g., bone periosteum) caused by smoothing in pre-interpolative methods.

### [Sampling and Integration Schemes](15420-sampling-and-integration-schemes.md)
Defines mathematical methods for approximating the continuous volume rendering integral. It distinguishes itself by focusing on the quadrature of optical depth and radiance accumulation rather than spatial reconstruction.

### Svox1 Rendering Formula (Nearest-Neighbor)
Implements the Svox1 rendering formula using nearest-neighbor interpolation with infinitely many steps. Includes forward, backward, and fused variants [S2, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
Tensor volume_render_svox1(SparseGridSpec &, RaysSpec &, RenderOptions &);
void volume_render_svox1_backward(SparseGridSpec &, RaysSpec &, RenderOptions &, Tensor, Tensor, GridOutputGrads &);
void volume_render_svox1_fused(SparseGridSpec &, RaysSpec &, RenderOptions &, Tensor, float, float, Tensor, GridOutputGrads &);
```
[S2, unofficial]

### Space-covering volume sampling
A technique to extend pre-integrated volume rendering to multidimensional transfer functions [S3].
[S3]

### Irradiance Volume Sampling
A grid of irradiance samples is taken throughout the scene; at render time, the volume is queried and near-by irradiance samples are interpolated to estimate the global illumination at a point [S4, unofficial].
[S4, unofficial]

### Composite Volume Rendering
A volume rendering technique used to visualize DBT data, creating realistic computer-generated images yielding true depth perception [S5].
**Step**: Camera positioning for analysis is performed perpendicular to the detector plate (camera at 90º, projection on xz planes along y) to specifically analyze the effect on the z-direction [S5].
**Parameter**: Sampling distance must be carefully selected according to data set grid resolution; too large causes aliasing, too small increases rendering time [S5]. Voxel dimension in z-direction: DBT data is typically anisotropic (0.085 × 0.085 × 1.0 mm³); interpolation is used to make the grid isotropic (e.g., 0.085 × 0.085 × 0.085 mm³) to improve quality [S5].
**Code**: Implementation uses the Visualization Toolkit (VTK) library version 7.1.0 [S5].
[S5]

### Sampling Rate
A property that defines how often the volume dataset is sampled along the ray's track. Higher sampling rate produces better quality but requires more powerful hardware [S6].
**Parameter**: Recommended Sampling Rate usually equals the number of voxels on the side placed along the ray tracks [S6]. `SamplingRateOptions` contains `Enabled` (default true), `ManualSamplingRate`, `SamplingRateRange`, `Inertness`, and `TargetFPS` [S6].
**Comparison**: Artefacts from low sampling rate are less noticeable when using Maximal Intensity Projection. Isosurface can be too sharp at a very high sampling rate [S6].
[S6]

## Background
Trilinear interpolation is used in Digital Radiographic Reconstruction (DRR) to sample voxel densities along rays, offering a speed advantage over exact intersection methods like Siddon's method [S1, unofficial]. With $n_{points}=25$, rendering time is 737 μs ± 2.87 μs, while Siddon's method takes ~25 ms [S1, unofficial]. Rendering cost matches Siddon's method when $n_{points} \approx 2,000$ [S1, unofficial].

## Sources
[S1] Trilinear rendering - diffdrr, https://vivekg.dev/DiffDRR/tutorials/trilinear.html, fetched 2026-10-28 (unofficial)
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S3] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S4] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)
[S5] Optimization of Breast Tomosynthesis Visualization through 3D Volume Rendering, https://doi.org/10.3390/jimaging6070064, fetched 2026-10-26
[S6] VolumeModel | LightningChart .NET Docs, https://lightningchart.com/net-charts/docs/inDetail/volumetric-rendering/, fetched 2026-10-29
