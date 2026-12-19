# Object Combination Operators

Also called: Mask Combine, SDF Combination, SDF boolean operators, smooth minimum alternatives

## Overview
Object Combination Operators are constructive SDF modeling primitives that combine two scalar distance fields $a$ and $b$ to produce rounded edges, chamfers, stairs, or other geometric features, rather than the sharp boolean edges produced by standard min/max operators [S1, S2, unofficial]. They solve the problem of creating smooth transitions between shapes while aiming to preserve Lipschitz continuity better than popular 'smooth minimum' approximations [S1, S2, unofficial]. Unlike [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md) which uses the nearest surface for safe stepping, these operators modify the distance value itself to alter the geometry's topology and smoothness [S1, unofficial].

## Shared principles
Most operators in this family take two scalar inputs $a$ and $b$ (the signed distances from a query point to two primitive surfaces) and a scalar parameter $r$ (the blending radius or feature size) [S1, S2, unofficial][S3]. The parameter $r$ should be much smaller than the object size [S1, S2, unofficial]. The output is typically a single scalar distance value [S1, S2, unofficial], though multi-material variants return a vector or tuple containing both distance and material data [S1, S2, unofficial]. Some variants use different parameters, such as the Pasko operator's $a_0, a_1, a_2$ [S1, unofficial]. The operators are point-wise scalar arithmetic operations [G]. The combined distance field can be transformed, combined again, modulated, or sent to a raymarcher [S3]. A critical constraint for all operators is Lipschitz continuity [S1, S2, unofficial]. If the gradients of the two input SDFs are off by more than 30 degrees, or if the surfaces are parallel and close to each other, the Lipschitz condition may no longer hold, causing ray marching artifacts [S1, S2, unofficial]. While some 'smooth minimum' operators lose Lipschitz continuity in these cases, many of these specific operators preserve it better, particularly when gradients are at right angles [S1, S2, unofficial].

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
The concept of combining SDFs to create complex geometry from simple primitives is a foundational technique in procedural modeling and ray marching [S3]. Standard boolean operations use `min` for union and `max` for intersection, producing sharp edges [G]. Operators like the Pasko et al. smooth transition operator were developed to ensure $C^1$ continuity for real functions [S1, unofficial]. These operators are used in real-time ray marching shaders and procedural geometry generation [S1, S2, unofficial][S3]. The "Mask Combine" terminology appears in visual programming environments like Drambo Visual, where they are used to combine 3D masks before sending them to a raymarcher [S3].

## Sources
[S1] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S2] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S3] 3D Shaders - Drambo Visual, https://www.beepstreet.com/drambo-visual/3d-shaders.html, fetched 2026-10-30
