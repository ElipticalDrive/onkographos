# Ray-Plane/Rectangle Intersection


## Overview
This family computes the intersection of a ray with planar geometric primitives, ranging from infinite planes to bounded rectangles and squares [G]. It solves the problem of determining entry and exit points for rays traversing flat boundaries, which is essential for volume rendering (e.g., bounding volumes, light sources) and ray tracing [G]. Unlike [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) or [Ray-Cylinder Intersection](5014-ray-cylinder-intersection.md), which involve quadratic root finding for curved surfaces, this family primarily relies on linear algebraic solutions (dot products and divisions) to find the intersection parameter $t$, followed by boundary checks for bounded primitives [G].

## Shared principles
See [Ray-Primitive Intersection (Analytic/Geometric)](12732-ray-primitive-intersection-analytic-geometric.md).

## Subtopics

### [Infinite Plane Ray Intersection](5021-infinite-plane-ray-intersection.md)
Computes the intersection of a ray with an infinite plane defined by a base point and a normal vector. It is primarily used to implement ground planes or infinite boundaries that are kept separate from the scene's bounding volume hierarchy for efficient ray intersection testing. Unlike bounded primitives such as [Ray-Square Intersection](5108-ray-square-intersection.md) or [Axis-Aligned Rectangle Hit Test](5279-axis-aligned-rectangle-hit-test.md), this method operates on infinite extent and does not check edge containment. It is distinguished from [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) and [Ray-Cylinder Intersection](5014-ray-cylinder-intersection.md) by its linear algebraic solution rather than quadratic root finding [G].

### [Axis-Aligned Rectangle Hit Test](5279-axis-aligned-rectangle-hit-test.md)
Determines whether a ray intersects a finite rectangle lying on an axis-aligned plane. It solves the problem of bounding infinite plane intersections to a specific 2D extent, which is essential for modeling flat surfaces in ray tracing [G]. It differs from [Infinite Plane Ray Intersection](5021-infinite-plane-ray-intersection.md) by adding boundary checks for the rectangle's edges, and from [Plane-Cube Intersection](11468-plane-cube-intersection.md) by handling a single planar face rather than a volumetric solid [G].

### [Ray-Square Intersection](5108-ray-square-intersection.md)
Computes whether a ray intersects a finite square primitive defined by a corner point, two edge vectors, and a normal, or by transforming the ray to a canonical unit square centered at the origin in local space. It solves the problem of determining precise hit locations on planar square surfaces for rendering flat geometry and light sources. It differs from [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) by enforcing strict square boundary checks and optimizing for batched or canonical representations.

### [Plane-Cube Intersection](11468-plane-cube-intersection.md)
Computes the volume of the irregular polygon formed by the intersection of a plane and a cube. It is designed for scenarios where a planar boundary slices through a volumetric cell, such as determining the fraction of a cell that is partially ionized or covered by a burning front in computational astrophysics. It differs from standard ray-cube intersection by outputting the resulting volume rather than just intersection points, and extends the approach of Salama & Kolb (2005) by explicitly constructing an ordered list of face vertices to facilitate this volume calculation.

### Plane-Line Segment Intersection
#### definition
- [S1] A geometric primitive to calculate the intersection point of a plane with a line segment, used as a foundational step for volume slicing algorithms.
#### step
- [S1] Check if the segment straddles the plane by verifying if $d_0$ and $d_1$ have opposite signs: ($d_0>0$ and $d_1<0$) or ($d_0<0$ and $d_1>0$).
- [S1] Verify the intersection lies within the segment bounds by checking if $w \in [0,1]$. If true, the intersection point is on the segment; otherwise, it is outside [S1].
#### formula
- [S1] $d_0 = n\cdot(P_0-O)$, where $d_0$ is the signed distance from the plane pivot $O$ to point $P_0$ along the normal $n$.
- [S1] $d_1 = n\cdot(P_1-O)$, where $d_1$ is the signed distance from the plane pivot $O$ to point $P_1$ along the normal $n$.
- [S1] $w = \frac{d_0}{d_0-d_1}$, where $w$ is the interpolation parameter for the intersection point.
- [S1] $P_{01} = (1-w)P_0 + wP_1$, where $P_{01}$ is the calculated intersection point on the line segment.
#### parameter
- [S1] P0: The first endpoint of the line segment.
- [S1] P1: The second endpoint of the line segment.
- [S1] O: The pivot point defining the plane's position.
- [S1] n: The normal vector of the plane, constrained to unit length.

## Background
The mathematical foundation for ray-plane intersection is rooted in analytic geometry, specifically the solution of linear equations derived from the parametric ray equation $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ and the plane equation $\mathbf{n} \cdot (\mathbf{x} - \mathbf{p}) = 0$ [G]. This technique is a core component of ray tracing algorithms, enabling the rendering of flat surfaces, light sources, and bounding volumes [G]. In volume rendering, it is used to determine the entry and exit points of rays into or out of voxel grids or specific volumetric primitives [G]. The specific application of plane-line segment intersection for volume slicing is documented in the context of medical visualization [S1].

## Sources
[S1] Volume Slicing, http://www.th-nuremberg.de/roettger/index.php/VolumeRendering/VolumeSlicing, fetched 2026-10-28
