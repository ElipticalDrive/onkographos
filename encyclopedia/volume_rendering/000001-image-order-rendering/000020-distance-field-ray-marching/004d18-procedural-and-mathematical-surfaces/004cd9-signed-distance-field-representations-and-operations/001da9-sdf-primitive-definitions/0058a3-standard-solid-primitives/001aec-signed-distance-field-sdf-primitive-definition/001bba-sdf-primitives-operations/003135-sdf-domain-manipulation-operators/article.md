# SDF Domain Manipulation Operators

Also called: Domain Manipulation Operators, SDF Modifiers, SDF domain transformations, Shape Transformations, Space Partitioning, pSomething operators

## Overview
SDF Domain Manipulation Operators modify the input position vector $\mathbf{p}$ before evaluation to create periodic, mirrored, reflected, or stretched spatial structures [S1, S3, unofficial]. They partition space into cells and optionally return a cell index for use as a random seed [S1, S3, unofficial]. They differ from [SDF Rounding](1829-sdf-rounding.md) and [CSG Operations on Implicit Functions](1329-csg-operations-on-implicit-functions.md) by transforming the query position $\mathbf{p}$ rather than operating directly on the scalar distance output [S1, S3, unofficial].

## Shared principles
All domain manipulation operators follow a common evaluation pattern:
1.  **Input:** A query point $\mathbf{p} \in \mathbb{R}^3$ and a base SDF function [S1, S3, unofficial].
2.  **Transformation:** The operator modifies $\mathbf{p}$ using arithmetic, trigonometric, or logical operations to map the query point into a transformed coordinate system [S1, S3, unofficial].
3.  **Evaluation:** The base SDF is evaluated at the transformed point: $d_{result} = d_{base}(\mathbf{p}')$ [S1, S3, unofficial].
4.  **Output:** The resulting signed distance is returned, and some operators return a cell index or identifier for optional use [S1, S3, unofficial].

**Convention:**
*   The input position $\mathbf{p}$ is passed as an `inout` argument and modified in place [S1, S3, unofficial].
*   For operators acting on subsets of dimensions, specific components are supplied (e.g., `<p.x>` or `<p.zx>`) [S1, unofficial].
*   Cell index 0 implies $\mathbf{p}$ is unchanged and cells are centered on the origin, so objects do not need to be manually translated to fit [S1, unofficial].

## Subtopics

### [CSG Operations on Implicit Functions](1329-csg-operations-on-implicit-functions.md)
Combines multiple SDFs into a single implicit function using Boolean logic (Union, Intersection, Difference). Solves defining complex composite shapes from simple primitives. Differs from siblings like [SDF Rounding](1829-sdf-rounding.md) and [Elongation](2440-elongation.md) by operating on scalar field values directly rather than modifying $\mathbf{p}$. Differs from [Constructive Solid Geometry (CSG) on Level Sets](1627-constructive-solid-geometry-csg-on-level-sets.md) by focusing on continuous arithmetic composition rather than discrete voxel buffers. Choose when combining multiple primitives into a single shape via Boolean logic [G].

### [SDF Rounding](1829-sdf-rounding.md)
Modifies an SDF by subtracting a constant scalar radius from its distance result, rounding hard edges and corners. Solves creating smooth, organic, or chamfered geometry without altering topology. Differs from CSG and Elongation by uniformly expanding/contracting the implicit surface by a fixed distance rather than modifying $\mathbf{p}$ or combining shapes. A specific instance of domain manipulation where the distance value is offset. Choose when smoothing hard edges or creating chamfered geometry from sharp primitives [G].

### [Elongation](2440-elongation.md)
Modifies the query position vector to stretch or taper a primitive along a specific axis. Solves creating elongated or tapered shapes without altering the primitive definition. Differs from [SDF Rounding](1829-sdf-rounding.md) and [Finite Repetition](2869-finite-repetition.md) by operating directly on spatial coordinates to scale or shear the shape's extent. Choose when stretching or tapering a primitive along a specific axis [G].

### [Finite Repetition](2869-finite-repetition.md)
Creates a bounded, tiled instance of a base SDF within a specified limit $l$ along each axis, preventing infinite periodicity. Differs from [Infinite Repetition via Dual Offset](14771-infinite-repetition-via-dual-offset.md) or standard infinite tiling by clamping replication count to a finite range, suitable for localized clusters without infinity artifacts. Choose when tiling a shape in a bounded cluster without infinite periodicity artifacts [G].

### Boolean Subtraction with Domain Repetition
Creates complex geometry by subtracting domain-repeated smaller objects from a non-repeated larger object (e.g., repeated cubes from a sphere) [S4, unofficial]. Combines domain repetition with subtracting distance fields to create complex objects [S4, unofficial]. Choose when subtracting repeated small objects from a larger base shape [G].

### Symmetry Y
Reflects an SDF across the XZ plane by taking the absolute value of the Y component of $\mathbf{p}$ [S5, unofficial]. Choose when reflecting a shape across the XZ plane [G].

### Symmetry X
Reflects an SDF across the YZ plane by taking the absolute value of the X component of $\mathbf{p}$ [S5, unofficial]. Choose when reflecting a shape across the YZ plane [G].

### Symmetry Z
Reflects an SDF across the XY plane by taking the absolute value of the Z component of $\mathbf{p}$ [S5, unofficial]. Choose when reflecting a shape across the XY plane [G].

## Background
The concept of manipulating the domain of a function to generate geometric patterns is fundamental to procedural modeling and ray marching [G]. The specific `pMod` and `pMirror` style operators are used in GLSL shaders for real-time rendering to create periodic, mirrored, or reflected spatial structures [S1, S3, unofficial]. The term "Domain Manipulation Operators" encompasses a family of functions that partition space into cells and return a cell index for optional use as a random seed [S1, S3, unofficial]. These operators allow for the creation of complex spatial structures without explicit mesh data [S1, S3, unofficial].

## Sources

[S1] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S2] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S3] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S4] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S5] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
