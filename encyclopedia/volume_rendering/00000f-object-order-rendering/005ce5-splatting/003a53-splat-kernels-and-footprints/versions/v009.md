# Splat Kernels and Footprints


## Overview
Splat Kernels and Footprints define the spatial weighting function and the geometric support (footprint) used to project volumetric primitives onto the 2D image plane during splatting [G]. This family solves the problem of accurately mapping 3D data elements to screen space while managing aliasing, visual continuity, and computational efficiency [G]. It sets itself apart from other splatting techniques by focusing specifically on the mathematical form of the kernel (e.g., Gaussian, polynomial, edge-preserving) and the geometric calculation of its screen-space extent, rather than the broader rendering pipeline or sorting strategies [G].

## Shared principles
The family shares the fundamental mechanism of defining a spatial weight function $W(\mathbf{x})$ that determines the contribution of a primitive $k$ at a screen-space position $\mathbf{x}$ [G]. All methods in this family must:
1. **Define Kernel Support:** Specify the region in space where the kernel is non-zero [G]. For infinite-support kernels (like Gaussians), a cutoff radius $R$ is defined such that $W(\mathbf{x}) = 0$ for $\|\mathbf{x} - \mathbf{p}_k\| > R$ [G].
2. **Project to Screen Space:** Transform the 3D primitive's footprint into 2D screen coordinates, accounting for perspective distortion which typically turns circular footprints into elliptical or irregular shapes [G].
3. **Evaluate Weight:** Compute the weight $W(\mathbf{x})$ for each pixel within the footprint's bounding box [G].
4. **Accumulate:** Combine the weighted color and opacity of the primitive with the existing image buffer, typically using front-to-back alpha blending [G].

## Subtopics

### [EWA Splatting](1069-ewa-splatting.md)
EWA Splatting is a high-quality, aliasing-free volume rendering technique that projects 3D volumetric data onto the 2D image plane using elliptical Gaussian kernels. It solves the aliasing artifacts and visual holes inherent in basic splatting by replacing the standard footprint function with a band-limited resampling filter that combines a reconstruction kernel with a low-pass filter. Unlike basic splatting, which assumes non-overlapping kernels and produces gaps, EWA splatting assigns elliptical Gaussian reconstruction kernels to splats, guaranteeing watertight rendering without holes. It sets itself apart from its siblings by providing the highest visual quality among splatting methods through rigorous anti-aliasing, at the cost of higher computational complexity compared to simpler isotropic splatting.

### [Splat Radius Adjustment Based on Normal Angle](1264-splat-radius-adjustment-based-on-normal-angle.md)
This method adjusts the radius of individual splats to prevent visual holes that occur when surface samples are elevated in the normal direction of their base plane. It scales the splat radius based on the angle between the splat's local normal and the base plane's normal, ensuring coverage increases where surface variance is high.

### [Splat Extent and Projection](1792-splat-extent-and-projection.md)
Splat Extent and Projection determines the screen-space position and spatial extent of a splat to define the region of pixels that must be updated during rasterization [G]. It solves the problem of accurately mapping 3D primitives to 2D image space under perspective projection, ensuring that no contributing pixels are missed while avoiding excessive overdraw [G]. It sets itself apart from exact geometric clipping methods by using a bounding polygon approximation that provides a correct upper bound on the splat's footprint, which is particularly robust for large splats near the near clipping plane.

### [Primitive Geometry](6264-primitive-geometry.md)
Primitive Geometry defines the class of object-order volume rendering techniques that represent volumetric data elements as explicit 2D screen-space geometric primitives (footprints) rather than ray-casting through a volume or using discrete polygonal approximations [G]. It solves the problem of efficient, anti-aliased rendering of large datasets by projecting individual data elements (voxels, points, or tetrahedra) into screen space and rasterizing their influence areas [G]. It differs from [EWA Splatting](1069-ewa-splatting.md) by focusing on the specific geometric shape of the primitive (e.g., circle, capsule, tetrahedron) rather than just the elliptical weighting function, and from [Ray-driven splatting with summed area footprint tables](23920-ray-driven-splatting-with-summed-area-footprint-tables.md) by using object-order rasterization of explicit primitives rather than screen-order accumulation [G].

### [Edge-Preserving Splatting with Compression/Stretching](6574-edge-preserving-splatting-with-compression-stretching.md)
Edge-Preserving Splatting with Compression/Stretching is a volume rendering technique that sharpens discontinuities in low-resolution or undersampled data by applying non-linear transformations to the standard splatting kernel footprint. Unlike conventional splatting which produces smooth, blurred curves, this method ensures C1 continuity (continuous first derivative) across splat boundaries while producing much sharper decreasing regions and distinct edges. It sets itself apart from siblings like [EWA Splatting](1069-ewa-splatting.md) by explicitly modeling edge direction and strength to drive view-dependent footprint selection, rather than relying solely on spatial covariance or fixed kernel shapes.

### [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md)
Polynomial and Spline Kernels replace the infinite-support Gaussian radial basis function with compact-support functions (polynomials, splines, or trigonometric variants) to define the splat footprint. This solves the problem of artifacts caused by Gaussian tails (such as blurred edges or missing small geometric features) and rigid shape control, offering smaller footprints, exact culling, and improved accuracy under perspective projection. They are distinguished from [EWA Splatting](1069-ewa-splatting.md) by their specific functional forms and from [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md) by their compact support and specific covariance correction factors [G].

### [Simplified Splatting for Interactive Viewing](14482-simplified-splatting-for-interactive-viewing.md)
Simplified Splatting is an approximation of volume splatting designed for interactive viewing speeds by restricting rendering to the object's surface. Unlike full splatting which processes all voxels, this method maintains only surface voxels, representing each with a 3D footprint of multiple points fed to a geometry engine. It distinguishes itself through adaptive refinement, rendering low-quality single points during interaction and high-quality footprints when stationary.

### [Ray-driven splatting with summed area footprint tables](23920-ray-driven-splatting-with-summed-area-footprint-tables.md)
This method handles perspective projection in ray-driven splatting by maintaining a constant sampling rate in voxel space, preventing small distant features from being missed due to diverging rays. Unlike standard raycasting, which point-samples voxel space with small interpolation kernels, this technique uses wider interpolation kernels and continuous ray-sampling to ensure all objects contribute to the image. It sets itself apart from sibling splatting methods by explicitly modeling the perspective pyramid of each pixel and using Summed Area Tables (SAT) to compute the exact footprint of the voxel basis functions within that pyramid, effectively implementing a 0th-degree lowpass filter.

#### Falloff Penalty Prior
- **Definition:** A regularization term that flattens the kernel falloff to bound each primitive's blending footprint, reducing overdraw and primitive count [S1, unofficial].
- **Formula:** Prior term added to loss: $\lambda L_\beta$ [S1, unofficial].
- **Parameter:** $\lambda$: falloff penalty strength. Values tested: 0 (off), 0.005 (optimal), 0.01, 0.05 [S1, unofficial].
- **Pitfall:** High $\lambda$ (e.g., 0.05) creates fully hard-edged discs, forcing densification to add primitives to cover holes, increasing count and dropping PSNR [S1, unofficial].
- **Number:** At $\lambda=0.005$, hardware frame rate rises 1.46–1.69× for 0.001–0.021 LPIPS penalty. At $\lambda=0.05$, discs become fully hard-edged, densification adds surfels to cover holes, and PSNR drops 2.1 dB [S1, unofficial].
- **Comparison:** Without texture, the prior flattens color interpolation between primitives, costing 0.53 dB quality loss versus 0.33 dB with texture for similar overdraw reduction [S1, unofficial].
- **Usage:** Applied during teacher training phase of the baking pipeline [S1, unofficial].

#### Point Splatting
- **Definition:** A technique for displaying smooth volumetric information on a point set, appropriate for particle sets, unstructured grids, and structured grids [S2, book]. It draws billboards with a point spread function at each coordinate location [S2, book].
- **Formula:** The intensity $I(r)$ at normalized radius $r$ ($0 \leq r \leq 1$) per billboard is defined by the spline kernel:
  $$
  I(r) = \begin{cases} 
  1 - 6r^2 + 6r^3 & 0 \leq r \leq 1/2 \\
  2(1 - r)^3 & 1/2 < r < 1 \\
  0 & r \geq 1
  \end{cases}
  $$
  Here $r$ is the normalized radius per billboard ranging from zero to one [S2, book].
- **Parameter:** Splat size: The size of the splat may be constant or scaled with a numerical value given at each point, such as the mass of a galaxy's stellar disc [S2, book].
- **Pitfall:** Rendering billboards transparently is challenging. The chosen spline kernel vanishes at the boundaries of the finite billboard geometry, unlike a Gaussian function which extends to infinity, avoiding infinite support issues [S2, book].
- **Usage:** Used in SPH simulations performed by GADGET-2 (Springel, 2005) [S2, book].

## Background
Splatting was introduced by Westover in 1990 as a technique for displaying smooth volumetric information on a point set, appropriate for particle sets, unstructured grids, and structured grids [S2, book]. The basic implementation draws billboards with a point spread function at each coordinate location, a technique well-supported by graphics hardware [S2, book]. While Gaussian intensity functions are a frequent choice for the point spread function, other functions like splines have their merits [S2, book]. Polynomial and spline kernels were later explored to provide compact support and exact culling [G].

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
