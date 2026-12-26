# Splat Kernels and Footprints


## Overview
Splat Kernels and Footprints define the spatial shape, support, and weighting function used to project 3D volumetric primitives onto the 2D image plane during splatting [S2, book]. They solve the problem of accurately representing the contribution of a discrete data element (voxel, particle, or surface point) to the continuous image, balancing visual quality, aliasing, and computational cost [G]. This family is distinguished from [EWA Splatting](1069-ewa-splatting.md) by its focus on the fundamental kernel function definition (e.g., compact support, polynomial forms) rather than the specific elliptical projection and anti-aliasing derivation, and from [Primitive Geometry](6264-primitive-geometry.md) by its focus on the radial falloff function rather than the geometric primitive shape [G].

## Shared principles
The family shares the mechanism of defining a weight function $W(\mathbf{x})$ or intensity $I(r)$ that determines the contribution of a splat at a screen-space position $\mathbf{x}$ or normalized radius $r$ [G]. All methods in this family must handle the transformation from object or view space to clip space and subsequently to screen space to determine the splat's position and extent [G]. A key shared challenge is handling perspective distortion, where the shape of the footprint changes from circular (in orthographic view) to elliptical or irregular (in perspective view) depending on the viewing angle and depth [G].

## Subtopics

### [EWA Splatting](1069-ewa-splatting.md)
EWA Splatting is a high-quality, aliasing-free volume rendering technique that projects 3D volumetric data onto the 2D image plane using elliptical Gaussian kernels. It solves the aliasing artifacts and visual holes inherent in basic splatting by replacing the standard footprint function with a band-limited resampling filter that combines a reconstruction kernel with a low-pass filter. Unlike basic splatting, which assumes non-overlapping kernels and produces gaps, EWA splatting assigns elliptical Gaussian reconstruction kernels to splats, guaranteeing watertight rendering without holes. It sets itself apart from its siblings by providing the highest visual quality among splatting methods through rigorous anti-aliasing.

### [Splat Radius Adjustment Based on Normal Angle](1264-splat-radius-adjustment-based-on-normal-angle.md)
This method adjusts the radius of individual splats to prevent visual holes that occur when surface samples are elevated in the normal direction of their base plane. It scales the splat radius based on the angle between the splat's local normal and the base plane's normal, ensuring coverage increases where surface variance is high.

### [Splat Extent and Projection](1792-splat-extent-and-projection.md)
Splat Extent and Projection determines the screen-space position and spatial extent of a splat to define the region of pixels that must be updated during rasterization [G]. It solves the problem of accurately mapping 3D primitives to 2D image space under perspective projection, ensuring that no contributing pixels are missed while avoiding excessive overdraw [G]. It sets itself apart from exact geometric clipping methods by using a bounding polygon approximation that provides a correct upper bound on the splat's footprint, which is particularly robust for large splats near the near clipping plane.

### [Primitive Geometry](6264-primitive-geometry.md)
Primitive Geometry defines the specific 2D or 3D shapes used as the fundamental building blocks in splatting-based volume rendering [G]. It solves the problem of representing volumetric data elements (voxels, tetrahedra, or abstract features) as rasterizable primitives that approximate the underlying density or color field [G]. It differs from its siblings, such as [Circle Splat Rendering](2981-circle-splat-rendering.md) and [Line Capsule Primitive](3131-line-capsule-primitive.md), by focusing on the geometric definition of the primitive itself rather than the kernel function or projection method used to evaluate it [G].

### [Edge-Preserving Splatting with Compression/Stretching](6574-edge-preserving-splatting-with-compression-stretching.md)
Edge-Preserving Splatting with Compression/Stretching is a volume rendering technique that sharpens discontinuities in low-resolution or undersampled data by applying non-linear transformations to the standard splatting kernel footprint. Unlike conventional splatting which produces smooth, blurred curves, this method ensures C1 continuity (continuous first derivative) across splat boundaries while producing much sharper decreasing regions and distinct edges. It sets itself apart from siblings like [EWA Splatting](1069-ewa-splatting.md) by explicitly modeling edge direction and strength to drive view-dependent footprint selection, rather than relying solely on spatial covariance or fixed kernel shapes.

### [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md)
Polynomial and Spline Kernels define the splat footprint using compact-support analytic functions, such as piecewise polynomials, Beta functions, or raised cosines, instead of infinite-support Gaussians. They are distinguished from [EWA Splatting](1069-ewa-splatting.md) by their specific functional forms and from [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md) by their compact support and specific covariance correction factors [G].

### [Simplified Splatting for Interactive Viewing](14482-simplified-splatting-for-interactive-viewing.md)
Simplified Splatting is an approximation of volume splatting designed for interactive viewing speeds by restricting rendering to the object's surface. Unlike full splatting which processes all voxels, this method maintains only surface voxels, representing each with a 3D footprint of multiple points fed to a geometry engine. It distinguishes itself through adaptive refinement, rendering low-quality single points during interaction and high-quality footprints when stationary.

### [Ray-driven splatting with summed area footprint tables](23920-ray-driven-splatting-with-summed-area-footprint-tables.md)
This method handles perspective projection in ray-driven splatting by maintaining a constant sampling rate in voxel space, preventing small distant features from being missed due to diverging rays. Unlike standard raycasting, which point-samples voxel space with small interpolation kernels, this technique uses wider interpolation kernels and continuous ray-sampling to ensure all objects contribute to the image. It sets itself apart from sibling splatting methods by explicitly modeling the perspective pyramid of each pixel and using Summed Area Tables (SAT) to compute the exact footprint of the voxel basis functions within that pyramid, effectively implementing a 0th-degree lowpass filter.

### Falloff Penalty Prior
#### definition
- [S1, unofficial] A regularization term that flattens the kernel falloff to bound each primitive's blending footprint, reducing overdraw and primitive count.
#### formula
- [S1, unofficial] Prior term added to loss: $\lambda L_\beta$.
#### parameter
- [S1, unofficial] $\lambda$: falloff penalty strength. Values tested: 0 (off), 0.005 (optimal), 0.01, 0.05.
#### pitfall
- [S1, unofficial] High $\lambda$ (e.g., 0.05) creates fully hard-edged discs, forcing densification to add primitives to cover holes, increasing count and dropping PSNR.
#### number
- [S1, unofficial] At $\lambda=0.005$, hardware frame rate rises 1.46–1.69× for 0.001–0.021 LPIPS penalty. At $\lambda=0.05$, discs become fully hard-edged, densification adds surfels to cover holes, and PSNR drops 2.1 dB.
#### comparison
- [S1, unofficial] Without texture, the prior flattens color interpolation between primitives, costing 0.53 dB quality loss versus 0.33 dB with texture for similar overdraw reduction.
#### usage
- [S1, unofficial] Applied during teacher training phase of the baking pipeline.

### Point Splatting
#### definition
- [S2, book] A technique for displaying smooth volumetric information on a point set, appropriate for particle sets, unstructured grids, and structured grids. It draws billboards with a point spread function at each coordinate location [S2, book].
#### formula
- [S2, book] The intensity I(r) at normalized radius r (0 ≤ r ≤ 1) per billboard is defined by the spline kernel: I(r) = 1 - 6r^2 + 6r^3 for 0 ≤ r ≤ 1/2; I(r) = 2(1 - r)^3 for 1/2 < r < 1; I(r) = 0 for r ≥ 1. Here r is the normalized radius per billboard ranging from zero to one [S2, book].
#### parameter
- [S2, book] Splat size: The size of the splat may be constant or scaled with a numerical value given at each point, such as the mass of a galaxy's stellar disc.
#### pitfall
- [S2, book] Rendering billboards transparently is challenging. The chosen spline kernel vanishes at the boundaries of the finite billboard geometry, unlike a Gaussian function which extends to infinity, avoiding infinite support issues [S2, book].
#### usage
- [S2, book] Used in SPH simulations performed by GADGET-2 (Springel, 2005).

## Background
Splatting was introduced by Westover (1990) as a technique for displaying smooth volumetric information on a point set, appropriate for particle sets, unstructured grids, and structured grids [S2, book]. The method draws billboards with a point spread function at each coordinate location, a technique well-supported by graphics hardware [S2, book]. While Gaussian intensity functions are a frequent choice for the point spread function, other functions have their merits [S2, book]. The spline kernel used in [Point Splatting](#point-splatting) is the same as that used in SPH simulations by GADGET-2 (Springel, 2005), chosen for its advantage of vanishing at the boundaries of the finite billboard geometry [S2, book].

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
