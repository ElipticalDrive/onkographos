# Implicit Surface and SDF Intersection


## Overview
This family computes the intersection between a parametric ray and a surface defined implicitly by a scalar field or Signed Distance Field (SDF), solving for the smallest $t > 0$ such that $f(\mathbf{o} + t\mathbf{d}) = v$ (where $v$ is an isovalue, typically 0) [G]. It handles complex, non-polyhedral shapes defined by functions, neural networks, or voxel grids, distinguishing it from analytic geometric intersection methods like [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md) and rasterization-based approaches like [Marching Cubes](2795-implicit-surface-and-sdf-intersection.md) by avoiding mesh extraction overhead and aliasing artifacts below the Nyquist limit [G].

## Shared principles

## Subtopics

### [Kalra & Barr Implicit Surface Intersection](1278-kalra-barr-implicit-surface-intersection.md)
A robust algorithm for finding the nearest intersection between a ray and an implicit surface using Lipschitz constants $L$ and $G$ to define an "LG-implicit surface". It guarantees numerical convergence without fine-tuning, distinguishing itself from ad-hoc schemes by using upper bounds on the function's rate of change and gradient to prune search intervals safely. Choose this when robustness is critical for general implicit functions where derivatives may be unstable.

### [SDF Raycast Collision Detection](2417-sdf-raycast-collision-detection.md)
A lightweight, broad-phase collision detection primitive that checks for a sign change in the SDF between the ray's origin and endpoint. Unlike [Kalra & Barr Implicit Surface Intersection](1278-kalra-barr-implicit-surface-intersection.md) which computes the exact intersection, this method returns a binary true/false for existence within the segment. It is distinct from [Terrain SDF Collision Detection and Resolution](3049-terrain-sdf-collision-detection-and-resolution.md) as it performs detection only, without resolving penetration. Choose this for fast broad-phase culling in physics simulations.

### [Ray Tracing Implicit Surfaces](2814-ray-tracing-implicit-surfaces.md)
The general framework for rendering implicit surfaces by solving $f_t(t) = 0$ for the smallest $t > 0$ without proxy meshes. It supports secondary rays (shadows, reflections) and uses acceleration structures for traversal. It is distinguished from simple ray casting by its native support for these secondary effects and from rasterization by avoiding mesh extraction costs. Choose this as the default method for high-quality rendering of complex implicit geometry.

### [LevelSetHDDA](2875-levelsethdda.md)
A specialized Hierarchical Digital Differential Analyzer (HDDA) for static intersection testing against level set trees (e.g., VDB). It recursively traverses the tree hierarchy from a node level down to the leaf level, handling the transition from node existence checks to voxel-level surface evaluation. Choose this when working with sparse voxel grids (VDB) where hierarchical traversal offers significant performance gains over linear marching.

### [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md)
Computes the intersection of a ray with an oriented, scaled ellipsoid by solving a quadratic equation, often via transformation to a unit sphere. It provides an analytical closed-form solution, distinguishing it from iterative methods like [SDF Raycast Collision Detection](2417-sdf-raycast-collision-detection.md). Choose this for efficient intersection testing of ellipsoidal primitives, which are common in metaballs and particle systems.

### [RayImplicitIntersection](3591-rayimplicitintersection.md)
Detects ray intersections with zero-crossings at the voxel level of a grid accessor using HDDA. It performs empty-space ray-marching at all tree levels and is SDF-sign-agnostic, reporting the EXIT crossing for rays starting inside the surface. Choose this for high-performance intersection testing in dense or sparse voxel grids where cache efficiency and correctness are paramount.

### [Edge Point Re-parametrization](10270-edge-point-re-parametrization.md)
Adjusts an initial edge point $x$ along its normal $n$ to satisfy the zero-level set constraint of a parameterized implicit surface $S_{\Theta_s}$. It solves the non-differentiability of standard root-finding with respect to surface parameters $\Theta_s$, enabling gradient backpropagation in inverse rendering. Choose this when optimizing implicit surface parameters (e.g., in neural rendering) where differentiable intersection points are required.

### [Logit-based Root Finding (L-Tracing)](18793-logit-based-root-finding-l-tracing.md)
A wrapper for finding surface intersections in neural rendering pipelines by combining coarse sampling with a secant method refinement. It handles neural network logits (positive outside, negative inside) and uses a cost-matrix-based sign-change detection to identify the first entry point. Choose this when rendering implicit surfaces defined by neural networks (e.g., NeRF, SDF networks) where differentiable root finding is needed.

### [Ray-Density Cloud Intersection](23211-ray-density-cloud-intersection.md)
Computes intersections with surfaces defined by the summed density of atomic centers (e.g., Gaussian bumps). It incorporates culling into the enumeration phase to minimize overhead for large atom counts. Choose this for rendering volumetric structures like electron clouds or metaballs where the surface is a threshold of a summed density field.

### DeVella's Necklace Test
A test to detect the existence of a tunnel in a cell based on coefficients of the isosurface equation [S1].
- **Step**: Compute $G[F_i]$ and $Disc[F_i]$ from the coefficients of the isosurface equation [S1]. If $G[F_i] < 0$ and $Disc[F_i] > 0$, a tunnel exists in the cell [S1].
- **Formula**: $G[F_i] = (AE - BD)(AF - BC)(AG - CD)$, where A, B, C, D, E, F, G, H are coefficients of the isosurface equation [S1]. $Disc[F_i] = (AH)^2 + (BG)^2 + (CE)^2 + (DF)^2 - 2ABGH - 2ACEH - 2ADFH - 2BCEG - 2BDFG - 2CDEF + 4AEFG + 4BCDH$ [S1].

### Implicit Shape Obstacle Approximation
A basic method to influence the velocity field by approximating obstacles as simple shapes (box, ball) defined by implicit equations, adding the obstacle's average velocity to the fluid velocity in that region [S2, unofficial].
- **Formula**: Obstacle shape defined by implicit equation $f(x, y, z) \le 0$ [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://doi.org/10.20385/1860-2037/4.2007.4, fetched 2026-10-26
[S2] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
