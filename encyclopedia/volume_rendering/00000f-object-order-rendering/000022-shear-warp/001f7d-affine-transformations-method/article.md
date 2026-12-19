# Affine-Transformations Method

Also called: Hybrid method, Image warping method

## Overview
The Affine-Transformations Method is a hybrid volume rendering technique that uses feed-forward image warping to transform volumetric data so that samples become pixel-aligned, after which the transformed data is composited to calculate visibility [S1, unofficial]. It solves the problem of efficient volume rendering by avoiding the per-pixel ray casting of feed-backward methods and the aliasing artifacts of pure element-tossing feed-forward methods [S1, unofficial]. It sets itself apart from its siblings by using affine transformations to warp slices or volumes into the image plane so data samples become pixel-aligned, then compositing the transformed data [S1, unofficial].

## Shared principles

## Subtopics

### [Warp-Space Affine Mixture](4115-warp-space-affine-mixture.md)
What it is: A warping method where affine mixture weights are computed in warped space.
What sets it apart: It explicitly defines the weighting function in the warped coordinate system rather than world space, which better represents different parts of the scene and outperforms models with no warping, convolutional warps, or world-space mixture.
When to choose: When modeling non-linear bending in dynamic volumes to avoid overfitting and poor generalization associated with freely-varying template sample points.
Link: [Warp-Space Affine Mixture](4115-warp-space-affine-mixture.md)

### [Hybrid Shear-Warp and Polygon Rendering](5876-hybrid-shear-warp-and-polygon-rendering.md)
What it is: Extends the Shear-warp algorithm to simultaneously render polygonal geometry and volumetric data in a single image.
What sets it apart: It integrates object-based polygon scan-conversion with the volume compositing pipeline using a specialized multilayered depth structure, solving the problem of correct visual intermixing between opaque polygons and volume slices.
When to choose: When correct visual intermixing between opaque polygons and volume slices is required.
Link: [Hybrid Shear-Warp and Polygon Rendering](5876-hybrid-shear-warp-and-polygon-rendering.md)

### [Image Transformation Methods](10425-image-transformation-methods.md)
What it is: Feed-forward (projective) volume rendering techniques where volume data is transformed into an intermediate space aligned with the image plane, allowing standard 2D compositing or projection.
What sets it apart: It is distinguished by its specific decomposition of the transformation into incremental beam and slice updates to exploit spatial coherency and parallelism.
When to choose: When exploiting spatial coherency and parallelism through incremental updates is beneficial.
Link: [Image Transformation Methods](10425-image-transformation-methods.md)

### [Volume Rotation via Affine Transform](11626-volume-rotation-via-affine-transform.md)
What it is: Rotates a 3D volume or 2D slice by applying an affine transformation to the sampling grid, aligning the data for subsequent compositing.
What sets it apart: It operates directly on the voxel grid coordinates rather than warping the projection space, and treats the volume as a 3D object to be rotated in world space rather than transforming the final 2D image plane [G].
When to choose: When rotating volumetric data or slices in world space is required [G].
Link: [Volume Rotation via Affine Transform](11626-volume-rotation-via-affine-transform.md)

### [Hybrid Ray-Casting and Shear-Warp with RLE Compression](22362-hybrid-ray-casting-and-shear-warp-with-rle-compression.md)
What it is: Renders large Run-Length Encoded (RLE) compressed volumes interactively by combining image-order shear-warp techniques with object-order ray-casting.
What sets it apart: It introduces new data structures for bijective mapping between voxel space and image space, enabling efficient Early Ray Termination (ERT) and space leaping without parallel volume and Intermediate Image (IIM) scanlines, while reducing memory usage to approximately $O(N/3)$.
When to choose: When rendering large RLE-compressed volumes interactively with a reduced memory footprint is required.
Link: [Hybrid Ray-Casting and Shear-Warp with RLE Compression](22362-hybrid-ray-casting-and-shear-warp-with-rle-compression.md)

### Drebin-Carpenter-Hanrahan Warping
This variant uses conventional two-pass image warping to resample the volume elements in each slice so the resulting slices are pixel-aligned [S1, unofficial]. It converts the warped data set into multiple data sets: substance, opacity, gradient, and possibly mask [S1, unofficial]. It uses these multiple data sets to generate shaded slices and composites them together to form the final image [S1, unofficial]. It is chosen when generating shaded slices from multiple data sets is desired [S1, unofficial].

### World-Space Affine Mixture
A baseline warping variant where the affine mixture is performed in world space rather than warped space, meaning mixture weights are not warped before evaluation [S2]. The formula is $A_i(\mathbf{x}) = \mathbf{R}_i(\mathbf{s}_i \circ (\mathbf{x} - \mathbf{t}_i))$ and $a_i(\mathbf{x}) = \frac{w_i(\mathbf{x})}{\sum_j w_j(\mathbf{x})}$ where $A_i$ is the affine transform, $\mathbf{R}_i$ is rotation, $\mathbf{s}_i$ is scale, $\mathbf{t}_i$ is translation, $w_i$ is the weight volume, and $a_i$ is the normalized mixture weight [S2]. Since mixture weights are not warped, the decoder must match any motion of the template by moving the mixture weights, which is less efficient [S2]. It is used as a baseline for comparison against warp-space mixture models [S2].

## Background
The method was introduced in 1988 by Drebin, Carpenter, and Hanrahan as earlier Pixar work [S1, unofficial]. It is described as a hybrid method, distinct from pure feed-backward (ray-casting) and pure feed-forward (element-tossing) methods [S1, unofficial]. Hanrahan extended the method in 1990 to a three-pass algorithm, developing affine-mapping equations and discussing how to avoid resampling artifacts by ordering magnification passes before minification passes [S1, unofficial].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S2] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
