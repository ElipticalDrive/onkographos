# Splat Extent and Projection
## Overview
Splat Extent and Projection determines the screen-space position and spatial extent of a splat to define the region of pixels that must be updated during rasterization [G]. It solves the problem of accurately mapping 3D primitives to 2D image space under perspective projection, ensuring that no contributing pixels are missed while avoiding excessive overdraw [G]. It sets itself apart from exact geometric clipping methods by using a bounding polygon approximation that provides a correct upper bound on the splat's footprint, which is particularly robust for large splats near the near clipping plane [S1, unofficial].

## Shared principles
The family shares the goal of computing the 2D screen-space bounding box or footprint of a 3D primitive (point, voxel, or surface element) to optimize rasterization [G]. All methods in this family must handle the transformation from object or view space to clip space and subsequently to screen space [G]. A key shared challenge is handling perspective distortion, where the shape of the footprint changes from circular (in orthographic view) to elliptical or irregular (in perspective view) depending on the viewing angle and depth [G].

## Subtopics

### [Perspective-Correct Point Splatting Vertex Shader](1082-perspective-correct-point-splatting-vertex-shader.md)
This method renders 3D point clouds as 2D splats in a vertex shader, ensuring that the visual size of the points attenuates correctly according to perspective projection [G]. It solves the problem of points appearing unnaturally large or small at different depths by scaling the point size inversely with the depth coordinate [G]. It differs from siblings like [Centralized Conics Approach](1243-centralized-conics-approach.md) by relying on standard vertex shader outputs rather than computing complex screen-space conics in the fragment shader [G], and from [Exact Half-Space Clipping](3395-exact-half-space-clipping.md) by using hardware-accelerated point primitives rather than explicit geometry clipping.

### [Footprint Evaluation](1180-footprint-evaluation.md)
Footprint Evaluation is an object-order direct volume rendering algorithm that projects each voxel from the volume grid onto the 2D image plane as a "splat" (footprint) and accumulates these contributions to form the final image [G]. It solves the problem of efficiently rendering volumetric data by distributing each sample's energy across a region on the screen using a pre-integrated reconstruction kernel, rather than casting rays per pixel [G]. It sets itself apart from its siblings and nearest alternatives by using a forward-mapping scheme where the footprint is the integral of the 3D kernel along the view ray, allowing for pre-computation and fast rasterization, whereas [Perspective-Correct Point Splatting Vertex Shader](1082-perspective-correct-point-splatting-vertex-shader.md) and [Centralized Conics Approach](1243-centralized-conics-approach.md) focus on geometric projection accuracy, and [Exact Half-Space Clipping](3395-exact-half-space-clipping.md) focuses on boundary handling.

### [Centralized Conics Approach](1243-centralized-conics-approach.md)
The Centralized Conics Approach is an efficient approximation method for computing the screen-space position and extents of a splat in point-based rendering [G]. It computes the 2D footprint of a 3D primitive by applying the inverse of a 2D-to-2D projective mapping from the splat's local parameter space to screen space [G]. It sets itself apart from exact methods by prioritizing computational performance, though it is an approximation that can underestimate extents under certain conditions.

### [Exact Half-Space Clipping](3395-exact-half-space-clipping.md)
Exact Half-Space Clipping (XClipGS) is a differentiable, closed-form operator for rendering 3D Gaussians intersected by arbitrary clipping planes [G]. It solves the problem of binary keep/drop artifacts and approximation errors in volume rendering by computing the exact retained ray integral of a half-space-restricted Gaussian under the local affine EWA model [G]. Unlike siblings that use binary decisions or moment-matching approximations, XClipGS multiplies the standard splat footprint by a conditional Gaussian CDF that varies linearly with pixel coordinates, enabling both high-fidelity rendering and gradient-based supervision of the hidden interior without auxiliary networks.

### [Mueller's Splatting Approach](5752-mueller-s-splatting-approach.md)
Mueller's Splatting Approach is an object-order direct volume rendering technique that treats a gray-scale volume as a 3D discrete density function, where a convolution kernel defines how each sample contributes to points in space [G]. It solves the computational cost of 3D convolution by pre-integrating the kernel along the viewing ray to create a 2D footprint table, which is then rasterized onto the screen [G]. Unlike basic splatting which sums kernels within volume slices parallel to the viewing direction, Mueller's method aligns the processing slabs parallel to the image plane (image-aligned splatting), eliminating brightness variations and allowing variable interval distances. It builds on [Splat Extent and Projection](1792-splat-extent-and-projection.md) by using pre-computed 2D footprint lookups and leveraging texture mapping hardware for rasterization.

### [Footprint Splattin](21884-footprint-splattin.md)
Footprint splattin is a volume rendering technique that refines standard splatting by using precomputed footprint tables that adapt to view orientation and projection type [G]. It solves the problem of kernel spread control, allowing precise balancing of hole filling and sharpness without excessive computation [G]. It builds on [Splat Extent and Projection](1792-splat-extent-and-projection.md).

### [Perspective Voxel-Driven Splatting](23921-perspective-voxel-driven-splatting.md)
Perspective Voxel-Driven Splatting is an object-order volume rendering technique that computes the 2D screen-space footprint of 3D voxels under perspective projection [G]. It solves the problem of efficiently mapping 3D voxel kernels to the image plane when the projection is non-linear, which prevents the direct use of incremental arithmetic for the polygon-to-screen mapping step [G]. Unlike orthographic splatting, which allows simple linear scaling, this method explicitly constructs a footprint polygon in object space, projects its vertices to screen space to determine the bounding box, and then uses an incremental scheme to map affected pixels back to the footprint table. It is distinct from ray-driven approaches by accumulating contributions per-voxel rather than per-pixel.

### Splat Extent Calculation (Polygon Bounding)
#### definition
- [S1, unofficial] A method to compute screen-space position and extents of a splat by bounding it with a polygon in parameter space, transforming to clip space, clipping against the view-frustum, and performing perspective division.
#### step
- [S1, unofficial] 1. Bound the splat by a polygon in its parameter space.
- [S1, unofficial] 2. Transform the polygon to clip space.
- [S1, unofficial] 3. Clip the polygon by the view-frustum using the Sutherland-Hodgman algorithm.
- [S1, unofficial] 4. Perform perspective division on each vertex to yield the clipped polygon in screen-space.
- [S1, unofficial] 5. Compute desired quantities (position/extents) from the screen-space polygon.
#### pitfall
- [S1, unofficial] The method is not exact but produces a correct upper bound.

## Background
The concept of bounding splats with polygons for extent calculation was devised by Sebastian Lippner as part of his work on surface splatting [S1, unofficial]. The method was developed to address artifacts produced by previous approaches, such as the one proposed by Weyrich et al., particularly when rendering large splats close to the near clipping plane [S1, unofficial]. It is used in surface splatting applications to facilitate the rendering of sharp features like edges and corners of a cube [S1, unofficial].

## Sources
[S1] sebastianlipponer/surface_splatting, https://github.com/sebastianlipponer/surface_splatting, fetched 2026-10-28 (unofficial)
