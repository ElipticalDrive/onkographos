# SDF Domain Manipulation Operators

Also called: Domain Manipulation Operators, SDF Modifiers, SDF domain transformations, Shape Transformations, Space Partitioning, pSomething operators

## Overview
SDF Domain Manipulation Operators modify the input position vector $\mathbf{p}$ in place to create periodic, mirrored, or reflected spatial structures for Signed Distance Functions (SDFs) [S1, S3, unofficial]. They partition space into cells and return a cell index for optional use as a random seed [S1, S3, unofficial]. They build on [SDF Primitives & Operations](1075-sdf-primitives-operations.md) by transforming the query space before primitive evaluation.

## Shared principles
All domain manipulation operators follow a common evaluation pattern and convention:
1.  **Input Convention:** The input position $\mathbf{p}$ is passed as an `inout` argument and modified in place [S1, S3, unofficial]. For operators acting on subsets of dimensions, specific components are supplied (e.g., `<p.x>` or `<p.zx>`) [S1, unofficial].
2.  **Cell Partitioning:** The operator maps the query point into a transformed coordinate system that partitions space into cells [S1, S3, unofficial].
3.  **Cell Index Return:** The operator returns a cell index or identifier for optional use, such as a random seed [S1, S3, unofficial]. Cell index 0 implies $\mathbf{p}$ is unchanged and cells are centered on the origin, so objects do not need to be manually translated to fit [S1, unofficial].
4.  **Base Evaluation:** The base SDF is evaluated at the transformed point to produce the final signed distance [G].

The core transformation logic for periodic and mirrored repetition is implemented as follows:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def p_mod_1d(p, size):
    """Periodic repetition mapping p into [-size/2, size/2) and returning cell index."""
    halfsize = size * 0.5
    c = int((p + halfsize) // size)
    p = (p + halfsize) % size - halfsize
    return c

def p_mod_mirror_1d(p, size):
    """Mirrored repetition mapping p into [-size/2, size/2) with alternating flips."""
    halfsize = size * 0.5
    c = int((p + halfsize) // size)
    p = (p + halfsize) % size - halfsize
    p *= (c % 2) * 2 - 1
    return c
```
Additional variants handle rotation (`pR`), plane reflection (`pReflect`), and polar repetition (`pModPolar`) using trigonometric mappings and coordinate swaps [S1, S3, unofficial].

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
The concept of manipulating the domain of a function to generate geometric patterns is fundamental to procedural modeling and ray marching [G]. The term "Domain Manipulation Operators" encompasses a family of functions that partition space into cells and return a cell index for optional use as a random seed [S1, S3, unofficial]. These operators allow for the creation of complex spatial structures without explicit mesh data [S1, S3, unofficial].

## Sources

[S1] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S2] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S3] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S4] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S5] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
