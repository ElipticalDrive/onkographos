# Point-in-OBB Inclusion Test

Also called: SdfBoundingBox::contains

## Overview
The Point-in-OBB Inclusion Test determines whether a 3D point lies within the volume of an Oriented Bounding Box (OBB) [S1, unofficial]. It solves spatial containment queries for arbitrarily rotated rectangular prisms [S1, unofficial]. It operates on a single static point rather than a ray, distinguishing it from general ray-primitive intersection methods, and returns a boolean containment result rather than intersection distances, distinguishing it from [Ray-box intersection](8356-ray-box-intersection.md) [S1, unofficial]. It builds on [Ray-Volume and Bounding Box Intersection](10057-ray-volume-and-bounding-box-intersection.md) [G].

## How it works
**Inputs and Outputs**
- Input: a point $\mathbf{p}$ (typically `Vec4` with $w=1$) and an OBB defined by a transformation matrix $\mathbf{M}$ and scale vector $\mathbf{s}$ [S1, unofficial].
- Output: a boolean indicating containment [S1, unofficial].

**Data Structures**
The OBB uses a local space where the box spans $[-1, 1]$ in each dimension [S1, unofficial]. The inverse transformation $\mathbf{M}^{-1}$ (accessed as `full_inverse`) maps world-space points to this local space [S1, unofficial].

**Steps**
1. Transform $\mathbf{p}$ to local space: $\mathbf{p}_{local} = \mathbf{M}^{-1} \mathbf{p}$ [S1, unofficial].
2. Check if all coordinates lie within $[-1, 1]$ by verifying $\max(|p_{local,x}|, |p_{local,y}|, |p_{local,z}|) \le 1.0$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_in_obb(point: Vec4, bbox: SdfBoundingBoxBlock) -> bool:
    trans = bbox.full_inverse * point
    max_abs = max(abs(trans.x), max(abs(trans.y), abs(trans.z)))
    return max_abs <= 1.0
```

**Parameters**
- Local space bounds are fixed at $[-1, 1]$ [S1, unofficial].
- The scale vector $\mathbf{s}$ is stored in the OBB but is not directly used in the inclusion test, as the inverse transformation already incorporates scale and rotation [S1, unofficial].

**Edge Cases and Pitfalls**
- The source uses an exact comparison $\le 1.0$ without an epsilon [S1, unofficial].
- Floating-point precision errors may affect boundary points [G].
- If the OBB has zero volume or a singular matrix, the inverse transformation may be undefined or produce NaNs [G].
- The point must be provided in homogeneous coordinates with $w=1$ for correct transformation [S1, unofficial].

## Subtopics

### OBB Point Distance
Computes the signed distance from a point to an OBB surface and the maximum distance to any OBB vertex for conservative culling [S1, unofficial]. It uses the same local space transformation logic as the inclusion test [S1, unofficial]. Definition: Computes the distance from a point to an OBB in the shader context, using the same logic as `SdfBoundingBox::distance_to` [S1, unofficial]. Computes the maximum distance from a point to any vertex of the OBB for conservative culling or bounds checking [S1, unofficial]. Steps: 1. Transform point to local space: `trans = bbox.full_inverse * point` [S1, unofficial]. 2. Compute scaled distance vector: `q_local = (trans.abs() - Vec4::splat(1.0)) * bbox.scale` [S1, unofficial]. 3. Return distance: `q_local.max(Vec4::ZERO).length() + q_local.x.max(q_local.y.max(q_local.z)).min(0.0)` [S1, unofficial]. 4. For maximum distance to vertices: Define the 8 vertices of the unit box as $(1,1,1,1), (-1,1,1,1), (1,-1,1,1), (-1,-1,1,1), (1,1,-1,1), (-1,1,-1,1), (1,-1,-1,1), (-1,-1,-1,1)$ [S1, unofficial]. 5. For each vertex $\mathbf{x}$, compute the distance to the point: `((bbox.matrix * x) - point).length()` [S1, unofficial]. 6. Return the maximum of these distances [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$, involving a matrix-vector multiplication and a few comparisons [S1, unofficial].
- **Memory Complexity**: $O(1)$, requiring storage for the point and the OBB transformation matrix [S1, unofficial].
- **Measured Performance**: Not given in the sources [S1, unofficial].
- **Scaling**: Performance is independent of scene complexity as it operates on a single point and one OBB [G].
- **Strengths**: Fast, simple, and robust for point containment queries [G].
- **Limitations**: Only works for points, not rays. Requires the inverse transformation matrix [S1, unofficial].
- **When to use**: When checking if a specific point (e.g., a sample position) is inside a bounding volume [G].
- **When not to use**: When ray-primitive intersection is needed (use [Ray-box intersection](8356-ray-box-intersection.md)) [G].

## Background
The method is derived from Signed Distance Field (SDF) operations on bounding boxes, specifically as implemented in the `holger-kibur/sdf` library [S1, unofficial]. It is used in shader contexts for distance field rendering and culling [S1, unofficial].

## Sources
[S1] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
