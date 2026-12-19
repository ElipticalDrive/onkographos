# Object Combination Operators

Also called: Mask Combine, SDF Combination, SDF boolean operators, smooth minimum alternatives

## Overview
Object Combination Operators are constructive SDF modeling primitives that combine two scalar distance fields $a$ and $b$ to produce rounded edges, chamfers, stairs, or other geometric features, rather than the sharp boolean edges produced by standard min/max operators [S1, S2, unofficial]. They solve the problem of creating smooth transitions between shapes while aiming to preserve Lipschitz continuity better than popular 'smooth minimum' approximations [S1, S2, unofficial]. Unlike [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md) which uses the nearest surface for safe stepping, these operators modify the distance value itself to alter the geometry's topology and smoothness.

## Shared principles
All operators in this family take two scalar inputs $a$ and $b$ (the signed distances from a query point to two primitive surfaces) and a scalar parameter $r$ (the blending radius or feature size) [S1, S2, unofficial][S3]. The parameter $r$ should be much smaller than the object size [S1, S2, unofficial]. The output is a single scalar distance value representing the combined shape [S1, S2, unofficial].

The operators are point-wise scalar arithmetic operations [G]. They are applied during the evaluation of the scene's distance field function, typically within a ray marching loop or a voxel generation pass [S3].

A critical constraint for all operators is Lipschitz continuity. If the gradients of the two input SDFs are off by more than 30 degrees, or if the surfaces are parallel and close to each other, the Lipschitz condition may no longer hold, causing ray marching artifacts such as overshooting or jittering [S1, S2, unofficial]. While some 'smooth minimum' operators lose Lipschitz continuity in these cases, many of these specific operators (particularly those designed for right-angle gradients) preserve it better [S1, S2, unofficial].

## Subtopics

### [SDF Smooth Union](1817-sdf-smooth-union.md)
A $C^1$ continuous operator using a cubic polynomial spline to approximate the boolean union. It preserves the 1-Lipschitz property and avoids the numerical instability of exponential functions found in LogSumExp alternatives.

### [Smooth Intersection](1839-smooth-intersection.md)
A constructive operator that blends the overlap of two shapes to produce rounded edges, serving as a smooth approximation of the boolean intersection. It creates a continuous transition zone between input surfaces.

### [Multi-Material Distance Fields](1943-multi-material-distance-fields.md)
Extends standard SDFs to return both a geometric distance and a material identifier. It modifies combination logic to propagate material IDs alongside distance values, enabling per-object material assignment within CSG scenes.

### [Linear SDF Blend](3004-linear-sdf-blend.md)
Performs a weighted linear interpolation between two SDF values. It creates a morphing transition or blended shape by interpolating distance field values directly, rather than preserving the geometric continuity of the intersection boundary.

### [Pasko et al. smooth transition operator](24150-pasko-et-al-smooth-transition-operator.md)
A binary CSG union operator for real functions (unbounded primitives) that provides smooth transitions using a two-dimensional potential function. It ensures $C^1$ continuity and maintains smoothness where standard Ricci min/max operators introduce discontinuities.

## Background
The concept of combining SDFs to create complex geometry from simple primitives is a foundational technique in procedural modeling and ray marching [S3]. Early implementations relied on the `min` operator for union and `max` for intersection, which resulted in sharp, non-smooth edges [S1, unofficial]. To address this, various "smooth minimum" operators were developed, often using exponential functions (LogSumExp) or polynomial approximations [S1, unofficial].

The specific operators documented here, such as the Dekkers Smooth Union and the Pasko et al. operator, were developed to provide better geometric fidelity and numerical stability. The Dekkers operator, for instance, was designed to avoid the numerical instability of exponentials at large distances [S1, unofficial]. The Pasko operator was designed to handle unbounded primitives while maintaining smoothness [S1, unofficial].

These operators are used in real-time ray marching shaders, procedural geometry generation, and voxel-based rendering systems [S1, S2, unofficial][S3]. They are often implemented as GLSL/HLSL functions or Python scripts for pre-processing [S1, S2, unofficial]. The "Mask Combine" terminology appears in visual programming environments like Drambo Visual, where they are used to combine 3D masks before sending them to a raymarcher [S3].

## Sources
[S1] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S2] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-07 (unofficial)
[S3] 3D Shaders - Drambo Visual, https://www.beepstreet.com/drambo-visual/3d-shaders.html, fetched 2026-10-30
