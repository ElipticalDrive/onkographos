# Ray-Volume and Bounding Box Intersection
## Overview
This family provides the geometric primitives for determining whether a ray intersects a volumetric bounding volume, returning the entry and exit parameters ($t_{near}, t_{far}$) or a boolean hit status [G]. It solves the problem of efficiently culling rays that miss the scene or volume data before expensive sampling or traversal begins [G]. It differs from [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) by using analytic linear slab tests rather than root-finding, and from [Ray-Image Frame Intersection](7630-ray-image-frame-intersection.md) by operating in 3D world space rather than 2D image coordinates [G].

## Shared principles
The core mechanism relies on the parametric representation of a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the direction [G]. Intersection with an Axis-Aligned Bounding Box (AABB) is computed by intersecting the ray with the six planes defining the box boundaries [G]. For each axis $i \in \{x, y, z\}$, the ray intersects the slab defined by $b_{min,i}$ and $b_{max,i}$ at parameters:
$$ t_{i1} = \frac{b_{min,i} - o_i}{d_i}, \quad t_{i2} = \frac{b_{max,i} - o_i}{d_i} $$
The intersection interval for the axis is $[ \min(t_{i1}, t_{i2}), \max(t_{i1}, t_{i2}) ]$ [G]. The global intersection interval $[t_{near}, t_{far}]$ is the intersection of the intervals from all three axes:
$$ t_{near} = \max_i (\min(t_{i1}, t_{i2})), \quad t_{far} = \min_i (\max(t_{i1}, t_{i2})) $$
A ray intersects the box if $t_{near} \le t_{far}$ and $t_{far} \ge 0$ [G]. To optimize, the inverse direction $\mathbf{r}_d = (1/d_x, 1/d_y, 1/d_z)$ is precomputed, replacing division with multiplication [G]. If $d_i = 0$, the ray is parallel to the slab planes; the origin must be checked for containment within $[b_{min,i}, b_{max,i}]$ to determine intersection [G].

## Subtopics

### [Ray-Volume Intersection (Face Distance Method)](2381-ray-volume-intersection-face-distance-method.md)
Computes distances to the six faces of a rectangular prism to find the entry point [G]. Chosen when explicit planar impact coordinates are needed rather than just parametric intervals [G].

### [Ray Filtering](2681-ray-filtering.md)
Batch culling of rays using AABB intersection and optional alpha-mask density checks [G]. Chosen as a pre-processing stage to reduce the number of rays processed by the renderer [G].

### [Ray-Image Frame Intersection](7630-ray-image-frame-intersection.md)
Intersects rays with 2D image frame boundaries ($x=0,1, y=0,1$) [G]. Chosen for coordinate mapping and boundary checks in normalized image space [G].

### [Ray-box intersection](8356-ray-box-intersection.md)
The standard Slab Test for AABBs [G]. Chosen for general volumetric culling and traversal interval calculation [G].

### [Point-in-OBB Inclusion Test](18956-point-in-obb-inclusion-test.md)
Tests if a point lies within an Oriented Bounding Box [G]. Chosen for spatial containment queries where the primitive is a point, not a ray [G].

### Clipping Cell-Level Slice to Active Rays
- **Definition**: An optimization to reduce cell primitives in a slice by intersecting individual rays with the world-space bounding box of the current u,v slice [S1, unofficial].
- **Step**: Ignore rays that have already successfully hit a cell (inactive rays), even if they intersect the slice bounding box [S1, unofficial].

### Unbounded Volume Intersection
- **Definition**: A volume definition for unbounded scenes (like NeRF) where visibility is limited by a maximum distance $max\_dist$ [S2, unofficial].
- **Step**: Initialize entry point $t_0$ to 0. If a lower bound $t_{0,lower}$ is provided, update $t_0 = \max(t_0, t_{0,lower})$ [S2, unofficial]. Set exit point $t_1 = t_0 + max\_dist$. Clamp $t_0$ to be at least $min\_dist$. Determine intersection validity: $t_0 + t_{min\_range} < t_1$ [S2, unofficial].
- **Parameter**: $max\_dist$: Maximum distance from ray origin to consider [S2, unofficial]. $min\_dist$: Minimum distance from ray origin [S2, unofficial]. Default 0.0 [S2, unofficial]. $min\_t\_range$: Minimum step size [S2, unofficial]. Default $10^{-3}$ [S2, unofficial].

### VolumeRange Union
- **Definition**: Merges two VolumeRanges by taking the union of their intersection intervals. If a ray intersects either volume, the resulting range covers the combined span [S2, unofficial].
- **Step**: Compute new $t_0$: if self.intersected is true, use self.t0, else use another.t0 [S2, unofficial]. Compute new $t_1$: if another.intersected is true, use another.t1, else use self.t1 [S2, unofficial]. Compute new intersected flag: logical OR of self.intersected and another.intersected [S2, unofficial].
- **Layout**: Returns a new VolumeRange object with fields computed from the steps above [S2, unofficial].

## Background
The Slab Test for AABB intersection is a fundamental algorithm in ray tracing [G]. It is used extensively in volume rendering for initial culling [S1, unofficial].

## Sources
[S1] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S2] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
