# Primitive Geometry
## Overview
Primitive Geometry defines the specific 2D or 3D shapes used as the fundamental building blocks in splatting-based volume rendering [G]. It solves the problem of representing volumetric data elements (voxels, tetrahedra, or abstract features) as rasterizable primitives that approximate the underlying density or color field [G]. It differs from its siblings, such as [Circle Splat Rendering](2981-circle-splat-rendering.md) and [Line Capsule Primitive](3131-line-capsule-primitive.md), by focusing on the geometric definition of the primitive itself rather than the kernel function or projection method used to evaluate it [G].
## Shared principles
This family shares the mechanisms, terms, and mathematical foundations detailed in [Splatting](23-splatting.md) [G].
## Subtopics

### [Circle Splat Rendering](2981-circle-splat-rendering.md)
Projects voxels as 2D quads in view space, scaled by a global parameter rather than adapting to local geometry. Chosen for its simplicity and fixed-size footprint, it uses a rigid quad geometry instead of complex analytic footprints.

### [Line Capsule Primitive](3131-line-capsule-primitive.md)
Renders line segments as rotationally symmetric splats in screen space, defined by the 2D point-to-segment distance. Preferred over exact volumetric primitives because it matches or exceeds visual quality (including near-axial cases) while costing 2.7–5× less per frame.

### [Tetrahedral Splatting](3181-tetrahedral-splatting.md)
Maps each tetrahedron to a single spherical or ellipsoid splat, utilizing hierarchical data structures for efficient back-face and occlusion culling. Chosen for real-time rendering of large, unstructured tetrahedral meshes; requires one-time preprocessing for static meshes, making it unsuitable for dynamic topology changes.

### [Voxel Splat Rendering](3730-voxel-splat-rendering.md)
Projects each voxel onto the 2D image plane as a multipixel footprint, replacing per-pixel ray traversal with per-voxel rasterization. Differs from Circle Splat Rendering by using square/rectangular footprints, and supports perspective projection with explicit depth sorting.

### [Decomposition](7254-decomposition.md)
Converts a volumetric dataset into explicit geometric primitives (e.g., spheres or slices) placed in space, scaled, and colored based on a data-to-attribute mapping. Chosen when explicit intermediate geometric representations are preferred over fixed footprint functions or voxel grids.

### [Triangle Mesh Splatting](8109-triangle-mesh-splatting.md)
Approximates individual splat primitives with triangle meshes to leverage graphics hardware for rapid scan conversion. Chosen to replace per-pixel kernel evaluation with hardware-accelerated rasterization, requiring depth sorting for correct compositing.

### [Resonant Brane Splatting](9845-resonant-brane-splatting.md)
Replaces standard flat, single-color 2D Gaussian primitives with 'Branes' that emit spatially varying colors by augmenting a Gaussian envelope with internal Gaussian-Hermite modes. Chosen to model local contrast, sharp edges, and complex textures without dense overlapping splats, distinguishing itself by assigning RGB-valued coefficients to each Hermite mode.

### [Brick Map Geometric Primitive](20510-brick-map-geometric-primitive.md)
A hierarchical 3D data structure for representing textures on surfaces and in volumes, extended in PRMan 13.0 as a first-class geometric primitive. Chosen for efficiently rendering large, complex datasets by storing data in multi-resolution bricks loaded on demand; explicitly renders each brick voxel as a disk to handle silhouettes and transparency.

## Background
The concept of splatting primitives originated with Westover's work on volume rendering [G]. The specific geometric variants (circles, capsules, tets) have been developed to address performance and visual fidelity trade-offs in interactive and offline rendering contexts [G].
## Sources
