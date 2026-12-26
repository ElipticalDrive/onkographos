# Ray-Splat/Gaussian Intersection

## Overview
Ray-Splat/Gaussian Intersection computes the precise geometric intersection between a viewing ray and 3D Gaussian primitives (splats) to determine depth, opacity, and shading for volume rendering [G]. It solves the problem of accurately evaluating the contribution of ellipsoidal or quadric primitives to a pixel, which is required for high-fidelity rendering of Gaussian Splatting variants [G]. It sets itself apart from rasterization-based methods by explicitly solving for the ray-primitive intersection in 3D space, allowing for correct handling of transparency, occlusion, and complex camera models (e.g., spherical panoramas) that affine approximations fail to capture [G].

## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].
**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].
**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].

## Subtopics

### [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md)
Exact Rational Ray-Surfel Evaluation computes the precise intersection of a viewing ray with a flat surfel (a planar primitive) in its local $(u, v)$ coordinates to determine opacity and shading. It solves the problem of accurate perspective-correct projection of point splats to image space, which is required for high-fidelity rendering of Gaussian Splatting variants. It sets itself apart from parametrized intersection methods by computing the projection and distance to the splat center individually for each pixel, rather than interpolating parameters from quad corners. It differs from the standard 2DGS formulation by using a homography approximation around the screen-space bounding box center to avoid per-pixel cross products and divisions, reducing computational cost while maintaining visual fidelity.

### [Spherical Panoramic Gaussian Splatting (SPaGS)](3042-spherical-panoramic-gaussian-splatting-spags.md)
SPaGS is a method for real-time rendering of 3D Gaussian splats on spherical panoramas, specifically equirectangular images, that replaces the local affine approximation-based rasterization of standard 3DGS with a numerically stable ray-splat intersection approach. It solves the problem of rendering artifacts and numerical instability in wide-field-of-view (FoV) views by supporting arbitrary spherical camera models and hybrid transparency blending. It sets itself apart from standard 3DGS by avoiding first-order affine projection errors, from ODGS by providing better rendering quality and speed through exact intersection rather than local tangent plane approximations, and from 3DGUT by using direct ray-splat intersection instead of the Unscented Transform.

### [Ray-Splat Intersection](6816-ray-splat-intersection.md)
Ray-Splat Intersection is a hierarchical ray-primitive intersection method that tests a camera ray against a mesh of 3D Gaussians (splats) using a Bounding Volume Hierarchy (BVH) of splat bounds to cull non-intersecting candidates. It supports two intersection modes: an approximate sphere test for performance and a true ellipsoid test for geometric accuracy. It is distinguished from sibling methods like [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by its use of BVH acceleration and explicit world-to-sphere-space transformation matrices rather than algebraic root-finding or rational arithmetic.

### [Splat Raycasting Dispatch](6924-splat-raycasting-dispatch.md)
Splat Raycasting Dispatch determines which 3D Gaussian splats intersect a given ray and at what depth. It solves the ray-primitive intersection problem for ellipsoidal splats, returning sorted distances and indices for subsequent shading. It differs from [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by using floating-point arithmetic for speed, and from [Ray-splat Intersection with Numerical Stabilization](9972-ray-splat-intersection-with-numerical-stabilization.md) by relying on standard quadratic formula solutions without explicit stabilization guards [G].

### [Ray-splat Intersection with Numerical Stabilization](9972-ray-splat-intersection-with-numerical-stabilization.md)
This method computes the intersection depths between camera rays and quadric splats while providing a numerically stable fallback when the quadratic coefficient of the intersection equation approaches zero. It solves the problem of floating-point overflow (NaN/Inf) that occurs during backpropagation or rendering when the quadric surface is nearly flat or the ray is nearly perpendicular to the $s_1 \times s_2$ plane. It differs from [Ray-Splat Intersection](6816-ray-splat-intersection.md) by explicitly handling the degenerate case where the standard quadratic formula becomes unstable.

### [Quadratic Gaussian Splatting](9978-quadratic-gaussian-splatting.md)
Quadratic Gaussian Splatting (QGS) is a surface reconstruction method that replaces static, rigid primitives with deformable quadric surfaces (specifically paraboloids) to capture intricate geometry. Unlike standard Gaussian Splatting which uses Euclidean distance for density modeling, QGS employs geodesic distance-based density distributions, ensuring that density weights adapt to the primitive's curvature and maintain spatial coherence during deformation. It generalizes 3D Gaussian primitives and includes 2D Gaussian Splatting as a degenerate case, enabling higher-order surface adaptation while retaining efficient ray-splat intersection for rendering.

### [SH Glyph Ray Intersection via Root Finding](23800-sh-glyph-ray-intersection-via-root-finding.md)
This method provides an efficient and accurate way to render Spherical Harmonics (SH) glyphs by computing all intersections between an arbitrary ray and an SH glyph. It constructs a polynomial whose roots correspond to ray-glyph intersections, avoiding the inaccuracies and high computational cost of ray marching. Unlike prior work [vPP*11] which requires precomputation per camera position and only supports primary rays natively, this method computes all intersections for arbitrary rays (including secondary rays for shadows) without precomputation. Compared to ray marching methods [vPP*11, PPv*09] whose accuracy depends on the number of steps, this method is more accurate and flexible because it finds all intersections exactly via root finding.

#### Ray Marching with RBF Intersection
- **Step**: Intersect the RBFs of the density representation with slices of thickness $\Delta x$ that are perpendicular to the view direction [S1]. Render the slices from far to near using alpha blending with GL_ONE and GL_SRC_ALPHA [S1]. Render the bounding quad of all intersections with the RBFs in each slice [S1]. For each pixel, retrieve $D(x)$ and $L_x$ from 3D textures [S1]. Set the RGB channels of the output to $D(x)L_x$ [S1]. Set the alpha channel to the differential transmittance of the slice, computed as $\exp(-\sigma_t D(x) \Delta x)$ [S1].

#### Intersection Preserving
- **Definition**: A technique to discard Gaussians that do not directly intersect with the ray, based on the intersection points identified during depth reinitialization [S2].
- **Step**: Identify $\mathcal{I}_{max}$, the collection of all indexes $i_{max}(x)$ for all pixels $x$ [S2]. Retain only Gaussians whose index $i$ is in $\mathcal{I}_{max}$ [S2].
- **Formula**: $\mathcal{G}^{int} = \{\mathcal{G}_i | i \in \mathcal{I}_{max} \wedge i \in [1, N]\}$, where $\mathcal{G}^{int}$ is the set of intersected Gaussians and $\mathcal{I}_{max}$ is the collection of all indexes $i_{max}(x)$ in the rendered indexes [S2].

#### Fixed-Radius Search for Intersection Queries
- **Definition**: Accelerates all-pairs splat intersection queries by replacing quadratic complexity with approximately linear complexity using a fixed-radius spatial search [S3].
- **Parameter**: $\epsilon = 0.005s$: intersection tolerance for splat graph construction, where $s$ is the bounding box scale of the scene [S3]. $k = 30$: number of neighbors for Laplacian construction [S3]. $k = 3$: number of neighbors for binding triangle vertex in Gaussian kernel adaptation [S3].
- **Complexity**: Reduces intersection query complexity from $O(N^2)$ to approximately $O(N)$, enabling efficient multi-core CPU execution [S3].
- **Number**: For a typical scene of $10^5$ primitives, one-time preprocessing (Laplacian construction) completes in minutes; each subsequent deformation takes less than a minute [S3].

#### Polygonal Bounding Box Culling
- **Definition**: Removes Gaussians located inside a polygonal bounding box (e.g., triangular prism or polyhedron) by testing intersection between the Gaussian and the bounding box geometry [S4, unofficial].
- **Step**: For each Gaussian, determine if it intersects with the polygonal bounding box. For a triangular prism, test intersection with each of the three planes forming the prism sides [S4, unofficial]. For a 3D triangle intersection, apply the line segment intersection test three times (once for each edge of the triangle) [S4, unofficial]. For complex polyhedral bounding boxes, use a combination of the above plane/edge tests or a ray casting algorithm to retain or remove Gaussians [S4, unofficial].
- **Formula**: Intersection test for a line segment $\{A, B\}$ and a Gaussian with position $\mu_0$: $I = ((\mathbf{A} - \boldsymbol{\mu}_0) \cdot (\mathbf{A} - \mathbf{B}))((\mathbf{B} - \boldsymbol{\mu}_0) \cdot (\mathbf{A} - \mathbf{B}))$ [S4, unofficial]. If $I \ge 0$ and the intersection threshold is guaranteed, the line segment and the Gaussian intersect [S4, unofficial].
- **Parameter**: Intersection threshold: A parameter ensuring the intersection test is valid, though its specific numerical value is not defined in this text [S4, unofficial].

## Background
The concept of ray-splat intersection has evolved from early point-based rendering techniques to modern 3D Gaussian Splatting [G]. Not given in the sources.

## Sources
[S1] Gradient‐based Interpolation and Sampling for Real‐time Rendering of Inhomogeneous, Single‐scattering Media, https://doi.org/10.1111/j.1467-8659.2008.01343.x, fetched 2026-10-27
[S2] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S3] Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation, https://doi.org/10.1109/3DV69130.2026.00155, fetched 2026-10-30
[S4] A New Split Algorithm for 3D Gaussian Splatting, https://arxiv.org/abs/2403.09143v1, fetched 2026-10-26 (unofficial)
