# Ambient Occlusion via Geometry/Neighbors


## Overview
This family of methods estimates local ambient occlusion by querying explicit geometric representations (such as Signed Distance Fields or voxel grids) or by analyzing the spatial distribution of neighboring voxels, rather than relying on screen-space depth buffers or global ray tracing [G]. It differs from screen-space techniques like [SSAO](3980-screen-space-ambient-occlusion-ssao.md) by leveraging global geometric data to ensure accurate occlusion for self-occluding structures invisible to the camera, and from global methods like [Path Tracing and Sampling](2526-path-tracing-and-sampling.md) by restricting queries to a local vicinity to reduce computational cost [G].

## Shared principles
Builds on [Local illumination, shadows and ambient occlusion](34-local-illumination-shadows-and-ambient-occlusion.md) [G].

## Subtopics

### [Ambient Light Approximation](2244-ambient-light-approximation.md)
Ambient Light Approximation simulates indirect sky illumination in participating media by integrating the sky hemisphere into a single upward-pointing light value, weighted by local cloud density to approximate shadowing. It assumes the brightest ambient contribution comes from directly above, allowing a single precalculated or runtime ray to determine occlusion instead of expensive hemisphere integration. The method requires a saturation adjustment parameter to mitigate the blue tint caused by ignoring multiple scattering.

### [Ambient Occlusion via SDF/Geometry](2527-ambient-occlusion-via-sdf-geometry.md)
Ambient Occlusion via SDF/Geometry estimates local occlusion by querying an explicit geometric representation—such as a Signed Distance Field (SDF), a voxel grid, or a set of mesh primitives—to determine how much incoming ambient light is blocked by nearby surfaces [G]. It differs from screen-space methods like [SSAO](3980-screen-space-ambient-occlusion-ssao.md) by leveraging global geometric data, ensuring accurate occlusion for self-occluding or complex structures that are not visible to the camera, while avoiding the depth-buffer artifacts inherent to post-processing techniques [G].

### [Local Ambient Occlusion](4977-local-ambient-occlusion.md)
Local Ambient Occlusion (LAO) is a family of local illumination techniques that estimate light contributions from neighboring voxels or geometric structures rather than performing global illumination calculations. By restricting occlusion queries to a local vicinity, these methods provide spatial and depth cues that prevent regions from being fully shadowed by distant dense objects while avoiding the computational cost of global methods, standing apart from [Ambient Light Approximation](2244-ambient-light-approximation.md) and [Ambient Occlusion via SDF/Geometry](2527-ambient-occlusion-via-sdf-geometry.md) by integrating opacity over the neighborhood's distribution or sampling directions.

### [Gradient-based Occlusion Information Computation](9554-gradient-based-occlusion-information-computation.md)
This method computes a view-independent occlusion metric for volume data that preserves structural boundaries, addressing the isotropic blurring inherent in simple spherical mean ambient occlusion. It modulates a spherical neighborhood mean with a gradient-based weight derived from Perona-Malik diffusion principles to prevent boundary loss during filtering.

### [Translucency Tinting](16317-translucency-tinting.md)
Translucency Tinting tints volumetric light beams with the color of light passing through transparent objects (such as glass or curtains) by capturing a color map during the shadow capture pass. It extends standard shadow occlusion by capturing color information from occluders into the light transport calculation, rather than merely attenuating intensity. It builds on [Ambient Occlusion via Geometry/Neighbors](5936-ambient-occlusion-via-geometry-neighbors.md).

### [Filterable Occlusion Maps for Isosurface Ambient Occlusion](17902-filterable-occlusion-maps-for-isosurface-ambient-occlusion.md)
Filterable Occlusion Maps (FO Maps) is a method for rendering isosurfaces with dynamic ambient occlusion and soft shadows at interactive rates by approximating occlusion as the percentage of occluding voxels in a region. It replaces the geometric definition of ambient occlusion (casting hundreds or thousands of rays) with a statistical approximation computed via image-processing operations on volume data. Unlike pre-computed lighting effects which suffer from aliasing unless high-resolution memory is used, or summed area tables which require recomputation when transfer functions change, FO Maps uses filterable representations (such as variance or convolution shadow maps) to allow dynamic approximation without significant memory overhead or recomputation costs.

### [Voxel-based Neighbor Counting](17927-voxel-based-neighbor-counting.md)
Voxel-based Neighbor Counting is a family of ambient occlusion techniques that estimate local light blockage by sampling the occupancy status of voxels surrounding a target point in a 3D grid [G]. It solves the problem of computing shading in voxel-based or voxelized scenes without performing expensive ray marching or complex geometric intersection tests [G]. It sets itself apart from ray-based siblings like [Local Ambient Occlusion](4977-local-ambient-occlusion.md) by relying on direct grid lookups, and from SDF-based siblings like [Ambient Occlusion via SDF/Geometry](2527-ambient-occlusion-via-sdf-geometry.md) by operating on discrete binary or density data rather than continuous signed distances [G].

### [Screen-space voxel techniques](21354-screen-space-voxel-techniques.md)
Screen-space voxel techniques are a family of real-time methods that compute ambient occlusion and shape-enhancing halos by analyzing depth discontinuities and neighbor relationships in screen space. They set themselves apart from traditional volume rendering by operating on opaque structures within the volume (internal halos) rather than just background edges, and from standard G-buffer AO by using screen-space depth analysis to avoid haloing artifacts and allow interactive parameter tuning.

#### Ambient Aperture Lighting
- **Definition**: A technique that approximates the shape of unoccluded regions above the shading point via a cone to estimate occlusion of an area-light [S1, unofficial].
- **Step**: The set of 3D unoccluded directions is modeled as a circular aperture [S1, unofficial].
- **Pitfall**: If the set of unoccluded directions does not resemble an ellipse or a circle, it can produce incorrect shadowing results [S1, unofficial].
- **Comparison**: This method presents a lower storage requirement than horizon maps [S1, unofficial].

#### Standard Deviation of Ambient Occlusion
- **Definition**: A metric that quantifies the variation of ambient occlusion values along all directions for a voxel, allowing distinction between objects with identical scalar field values but different local structures [S2].
- **Formula**: $O_{std}(p, \vec{d}) = \sqrt{\frac{1}{H} \sum_{i=1}^{H} (A(p, \hat{\omega}_i, \vec{d}))^2 - (\frac{1}{H} \sum_{i=1}^{H} A(p, \hat{\omega}_i, \vec{d}))^2}$ where $H$ is the number of different directions, $A$ is the directional occlusion function, $p$ is the voxel, and $\vec{d}$ is the direction vector [S2].
- **Parameter**: $H$: The number of different directions sampled for the ambient occlusion calculation [S2].
- **Pitfall**: In simple cases with few objects (e.g., two objects with same intensity/size), using the second derivative field $f''(x)$ as input to $O_{std}$ fails because boundaries are highlighted while interiors become near-zero, causing identical $O_{std}$ values for distinct objects. In these cases, use the original scalar field $f(x)$ as input instead [S2].

#### Near-field Illumination with Learnable Probes
- **Step**: Select k closest probes to shading point P(u,v) using Euclidean nearest-neighbor search: N(u,v) = kNN(P(u,v)) [S3, unofficial].
- **Formula**: Distance-based weight wi(u,v) is inversely proportional to distance with epsilon ϵ: wi(u,v) = 1 / (||P(u,v) − pi|| + ϵ) [S3, unofficial].
- **Layout**: Each probe i stores: Position pi ∈ R3, Spherical Voronoi function fi(ω), Blend parameter αi ∈ [0,1] [S3, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] Boundary-structure-aware transfer functions for volume classification, https://doi.org/10.1145/3139295.3139306, fetched 2026-10-31
[S3] Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere, https://doi.org/10.48550/arXiv.2512.14180, fetched 2026-10-30 (unofficial)
