# Fast Convex Polygon Wrapper (FCPW) Accelerator

Also called: Mesh Handler Implementation, MeshQueryHandler

## Overview
The Fast Convex Polygon Wrapper (FCPW) Accelerator is a geometric query structure used within the `MeshQueryHandler` to process polygonal meshes [S1, unofficial]. It provides accelerated queries for finding ray-tetrahedron edge intersections and computing closest-point projections on mesh surfaces [S1, unofficial]. It sets itself apart from sibling methods by being the underlying accelerator utilized by the [Convex Polygon Falloff Function](10023-convex-polygon-falloff-function.md) for efficient rasterization of ambient occlusion volumes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Construction Input:** `polygons` (list of vertex indices defining faces), `positions` (3D coordinates of vertices) [S1, unofficial].
- **Intersection Query Input:** `tet_positions` (vertices of the tetrahedron), `accel` (the FCPW structure), `useRobust` (boolean flag), `recordNormals` (boolean flag) [S1, unofficial].
- **Intersection Query Output:** Arrays for intersection times and normals [S1, unofficial].
- **Closest Point Query Input:** `q` (query point in 3D space), `accel` (the FCPW structure) [S1, unofficial].
- **Closest Point Query Output:** `closest_point` (3D coordinate), `normal` (surface normal at closest point) [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1. **Acceleration Structure Construction:** Build the accelerator from the polygon soup and vertex positions [S1, unofficial].
   $$ \text{accel} = \text{get\_fcpw\_accel}(\text{polygons}, \text{positions}) $$
2. **Ray-Tetrahedron Edge Intersection:** Query the accelerator for intersections between a ray and the edges of a tetrahedron defined by `tet_positions` [S1, unofficial].
   $$ \text{find\_single\_tet\_edge\_intersections\_fcpw}(\text{tet\_positions}, \text{accel}, \text{t\_out}, \text{n\_out}, \text{useRobust}, \text{recordNormals}) $$
   The function writes intersection parameters to `t_out` and normals to `n_out` [S1, unofficial].
3. **Closest Point Projection:** Find the closest point on the mesh to a query point $q$ and compute the associated surface normal [S1, unofficial].
   $$ \text{closest\_point\_fcpw}(q, \text{accel}, \text{closest\_point}, \text{normal}) $$

**Parameters:**
- `useRobust`: Boolean flag passed to the intersection query [S1, unofficial].
- `recordNormals`: Boolean flag passed to the intersection query [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data types
Vector3 = tuple[float, float, float]
Polygon = list[int]

def get_fcpw_accel(polygons: list[Polygon], positions: list[Vector3]) -> object:
    # The sources do not give the internal construction algorithm for the FCPW accelerator.
    pass

def find_single_tet_edge_intersections_fcpw(
    tet_positions: list[Vector3],
    accel: object,
    t_out: list[float],
    n_out: list[Vector3],
    useRobust: bool,
    recordNormals: bool
) -> None:
    # The sources do not give the internal intersection algorithm.
    pass

def closest_point_fcpw(
    q: Vector3,
    accel: object,
    closest_point: Vector3,
    normal: Vector3
) -> None:
    # The sources do not give the internal closest-point projection algorithm.
    pass
```

## Subtopics

### [Convex Polygon Falloff Function](10023-convex-polygon-falloff-function.md)
Computes a scalar occlusion weight based on distance from a convex polygon. It uses the FCPW accelerator to efficiently rasterize ambient occlusion volumes by leveraging the closest-point and intersection capabilities of the wrapper. Choose this when smooth, monotonic falloff for arbitrary convex polygons is required.

## Operating characteristics
Not given in the sources.

## Background
The FCPW Accelerator is part of the `subgrid-marching` project, developed by H. Baktash [S1, unofficial]. It is implemented within the `MeshQueryHandler` class, which serves as an alternative to CGAL-based query handlers for geometric operations on polygonal meshes [S1, unofficial]. The method is used in the context of generating subgrid meshes and computing geometric properties for visualization and further processing [S1, unofficial].

## Sources
[S1] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
