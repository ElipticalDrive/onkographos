# Projection and Ray Geometry
## Overview
Projection and Ray Geometry defines the mathematical framework for mapping 3D volumetric data to a 2D image plane by establishing the trajectory and sampling parameters of rays [G]. The family encompasses forward mapping, forward projection, and hybrid approaches, differing primarily in whether they iterate over pixels (backward/ray casting) or voxels (forward mapping) and whether they use linear accumulation or alpha compositing [G].
## Shared principles
All methods in this family share the fundamental concept of defining a geometric relationship between the camera, the volume domain, and the image plane [G].

1. **Ray Definition**: A ray is defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. In perspective projection, rays diverge from a focal point (eye); in parallel projection, rays are parallel [S1].
2. **Intersection**: The ray is intersected with the volume bounding box to determine the entry ($t_{near}$) and exit ($t_{far}$) parameters [G]. This defines the segment of the ray that samples the volume [G].
3. **Sampling**: The ray segment is discretized into samples [G]. The position of the $i$-th sample is $\mathbf{p}_i = \mathbf{o} + t_i \mathbf{d}$ [G]. The scalar value $V(\mathbf{p}_i)$ is retrieved from the volume data [G].
4. **Projection Model**: The method specifies how sample values are aggregated into the final pixel, such as linear summation or opacity-weighted compositing [G].
## Subtopics

### [Forward Projection (aTx)](1492-forward-projection-atx.md)
Forward Projection (aTx) is a composition scheme where interpolated voxel samples along a viewing ray are simply summed to produce a 2D projection image. It solves the need for rapid, high-contrast visualization of dense anatomical structures like bones or contrast-filled vessels by mimicking traditional X-ray diagnostic imaging, explicitly sacrificing depth information for computational simplicity. It is distinguished from alpha blending by its linear accumulation model, which avoids opacity compositing and branching logic. See [Forward Projection (aTx)](1492-forward-projection-atx.md).

### [Forward Mapping](2913-forward-mapping.md)
Forward mapping is a volume rendering technique that projects each voxel directly onto the image plane, contrasting with backward mapping (ray casting) which samples along rays for each pixel. It relies on the intrinsic spatial presorting of volumetric data or explicit sorting to ensure proper hidden surface removal and correct compositing order. Unlike ray casting, which may suffer from aliasing due to sparse sampling, forward mapping accounts for all data nodes, generally resulting in less aliasing. See [Forward Mapping](2913-forward-mapping.md).

### [Hybrid Volume Rendering with Space Leaping](23625-hybrid-volume-rendering-with-space-leaping.md)
Hybrid Volume Rendering with Space Leaping is a direct volume ray casting method that combines hardware-accelerated 2D texture mapping for material culling with software-based ray casting for high-quality illumination and compositing. It solves the memory overhead and image quality limitations of pure texture-based rendering (such as quantization artifacts and the need for gradient maps) while avoiding the performance costs of ray casting through empty space. Unlike pure texture mapping, which suffers from limited internal texture resolution and color bleeding when interpolating pre-shaded values separately, this method performs ray casting on the original high-resolution data set, allowing for accurate gradient computation and opacity-weighted compositing. See [Hybrid Volume Rendering with Space Leaping](23625-hybrid-volume-rendering-with-space-leaping.md).

### Parallel Projection
#### definition
- [S1] A ray-tracing projection where every ray follows a trajectory parallel to all other rays, maintaining constant direction and spacing throughout the volume.
#### step
- [S1] Shoot rays through the spectral cube and calculate pixel values based on the voxel values encountered along each ray's path.
- [S1] Apply a transfer function to combine the sampled voxel values into the final pixel's colour and transparency values.

### Shear-Warp Ray Casting
#### step
- [S2, unofficial] 1. Identify the base plane co-planar to the volume face most parallel and nearest to the image plane.
- [S2, unofficial] 2. Send rays from each pixel on the base plane into the dataset.
- [S2, unofficial] 3. Read and process voxels in planes (slices) parallel to the base plane.
- [S2, unofficial] 4. Within a slice, read voxels from memory a scanline at a time, in top to bottom order.
- [S2, unofficial] 5. Warp the resulting base-plane image onto the final image plane.
#### comparison
- [S2, unofficial] Unlike the shear-warp implementation by Lacroute and Levoy, VolumePro performs tri-linear interpolation and allows rays to start at sub-pixel locations. This prevents view-dependent artifacts when switching base planes and accommodates supersampling.

## Background
The distinction between parallel and perspective projection in ray-tracing volume rendering is foundational, with parallel projection maintaining constant ray trajectories and perspective projection diverging from a focal point [S1]. The shear-warp algorithm was developed to optimize ray casting by exploiting the coherence of voxels in planes parallel to the image plane, allowing for efficient memory access patterns [S2, unofficial].

## Sources
[S1] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
