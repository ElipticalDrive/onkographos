# Voxel Plane Intersection via Vertex Weights

Also called: Plane Weight Sum Voxelization, Vertex Weight Voxelization

## Overview
This method rasterizes a triangle into a voxel grid by testing candidate voxels within the triangle's axis-aligned bounding box (AABB) against the triangle's plane and its three edge tangent planes [S1, unofficial]. It uses a discrete vertex-weight summation algorithm to determine plane intersections, providing a brute-force but highly parallelizable approach [S1, unofficial].

## How it works
The method operates on a voxel grid and a single triangle [S1, unofficial]. It optimizes computation when the voxel grid uses a data structure with shared vertex indexing [S1, unofficial].

### Inputs and Outputs
- **Inputs**: A triangle defined by three vertices and a voxel grid data structure [S1, unofficial].
- **Outputs**: A set of voxel indices marked as intersected by the triangle [S1, unofficial].

### Data Structures
- **Shared Vertices**: The grid stores vertex positions indexed by integer coordinates $(i, j, k)$, allowing each voxel to reference its 8 corners via shared indices $(i+\delta_x, j+\delta_y, k+\delta_z)$ where $\delta \in \{0, 1\}$ [S1, unofficial]. This enables computing vertex positions and dot products once per unique vertex within the candidate sub-grid [S1, unofficial].

### Steps

1. **Calculate Triangle AABB and Tangent Planes**: Compute the minimum and maximum coordinates of the triangle vertices to define the voxel sub-grid (AABB) to process [S1, unofficial]. Calculate the plane equation for the triangle itself and the three edge tangent planes [S1, unofficial]. The tangent plane normals are computed as the cross product of each triangle edge and the triangle normal [G].

2. **Filter by Triangle Plane**: For each voxel in the AABB sub-grid, determine if the voxel intersects the triangle plane using the vertex weight sum method [S1, unofficial]. If the voxel does not intersect the triangle plane, skip further checks for this voxel [S1, unofficial].

3. **Check Edge Tangent Planes**: For voxels intersecting the triangle plane, check intersection with each of the three edge tangent planes [S1, unofficial]. A voxel is considered intersected by the triangle only if it intersects the triangle plane AND is not entirely on one side of any edge tangent plane [S1, unofficial].

4. **Vertex Weight Summation**: To determine if a voxel intersects a specific plane:
    - Compute the 8 voxel vertices from grid coordinates [G]. If using shared vertices, compute the position for each unique vertex index once per plane [S1, unofficial].
    - For each vertex $V_v$, calculate the signed distance to the plane: $d_v = (V_v - P_{pos}) \cdot N_{plane}$, where $P_{pos}$ is a point on the plane and $N_{plane}$ is the plane normal [S1, unofficial].
    - Assign a weight $w_v$ to each vertex:
      $$
      w_v = \begin{cases} 
      1 & \text{if } d_v > 0 \quad (\text{in front}) \\
      0 & \text{if } d_v = 0 \quad (\text{on plane}) \\
      -1 & \text{if } d_v < 0 \quad (\text{behind})
      \end{cases}
      $$
    - Sum the weights: $W = \sum_{v=0}^{7} w_v$ [S1, unofficial].

5. **Determine Intersection**:
    - **Standard Case**: If $W \neq 8$ and $W \neq -8$, the voxel intersects the plane [S1, unofficial]. If $W = 8$ or $W = -8$, the voxel is entirely on one side and does not intersect [S1, unofficial].
    - **Strict Case (Vertex on Plane)**: If a vertex lies exactly on the plane ($d_v=0$), it is treated as intersecting by default in the standard case [S1, unofficial]. To exclude voxels where the triangle merely touches a vertex, ignore vertices with $d_v=0$ in the sum and consider the weighting of the voxel with respect to the total number of valid points for that voxel [S1, unofficial]. Let $N_{valid}$ be the count of vertices with $d_v \neq 0$ [S1, unofficial]. If $W = N_{valid}$ or $W = -N_{valid}$, the voxel does not intersect [S1, unofficial]. Otherwise, it does [S1, unofficial].

6. **Optimization**: Compute vertex positions and dot products only for unique vertices within the sub-grid [S1, unofficial]. Only perform edge tangent plane checks for voxels that already intersect the triangle plane [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def weight_sum(vertices, plane_normal, plane_point, strict=False):
    total = 0
    valid_count = 0
    for v in vertices:
        dist = dot([v[i]-plane_point[i] for i in range(3)], plane_normal)
        if dist > 0:
            total += 1
            valid_count += 1
        elif dist < 0:
            total -= 1
            valid_count += 1
        # dist == 0 gets weight 0 and is not counted in valid_count
    if strict:
        return total, valid_count
    return total, 8

def voxel_plane_intersection(triangle, grid_origin, voxel_size, strict=False):
    v0, v1, v2 = triangle
    # 1. Calculate AABB bounds
    min_x = min(v0[0], v1[0], v2[0])
    max_x = max(v0[0], v1[0], v2[0])
    min_y = min(v0[1], v1[1], v2[1])
    max_y = max(v0[1], v1[1], v2[1])
    min_z = min(v0[2], v1[2], v2[2])
    max_z = max(v0[2], v1[2], v2[2])

    i_min = math.floor((min_x - grid_origin[0]) / voxel_size)
    i_max = math.floor((max_x - grid_origin[0]) / voxel_size)
    j_min = math.floor((min_y - grid_origin[1]) / voxel_size)
    j_max = math.floor((max_y - grid_origin[1]) / voxel_size)
    k_min = math.floor((min_z - grid_origin[2]) / voxel_size)
    k_max = math.floor((max_z - grid_origin[2]) / voxel_size)

    tri_normal = cross([v1[i]-v0[i] for i in range(3)], [v2[i]-v0[i] for i in range(3)])
    e0 = [v1[i]-v0[i] for i in range(3)]
    e1 = [v2[i]-v1[i] for i in range(3)]
    e2 = [v0[i]-v2[i] for i in range(3)]
    # Edge tangent planes: normal is cross(edge, tri_normal) [G]
    edge_planes = [
        (cross(e0, tri_normal), v0),
        (cross(e1, tri_normal), v1),
        (cross(e2, tri_normal), v2)
    ]

    intersected = []
    # 2 & 3 & 4 & 5 & 6: Iterate over sub-grid
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            for k in range(k_min, k_max + 1):
                # Compute 8 vertices using shared indices
                verts = []
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            verts.append([grid_origin[0]+(i+dx)*voxel_size,
                                          grid_origin[1]+(j+dy)*voxel_size,
                                          grid_origin[2]+(k+dz)*voxel_size])

                # Check triangle plane
                w_tri, valid_tri = weight_sum(verts, tri_normal, v0, strict)
                if strict:
                    if w_tri == valid_tri or w_tri == -valid_tri:
                        continue
                else:
                    if w_tri in (8, -8):
                        continue

                # Check edge tangent planes
                intersects = True
                for ep_n, ep_p in edge_planes:
                    w_ep, _ = weight_sum(verts, ep_n, ep_p, strict)
                    if strict:
                        if w_ep == valid_tri or w_ep == -valid_tri:
                            intersects = False
                            break
                    else:
                        if w_ep in (8, -8):
                            intersects = False
                            break

                if intersects:
                    intersected.append((i, j, k))
    return intersected
```

### Parameters and Edge Cases
- **Vertex on Plane**: The standard sum treats vertices on the plane as neutral (weight 0) [S1, unofficial]. This means a voxel touching only a vertex will have a sum less than 8 in magnitude and be marked as intersecting by default [S1, unofficial]. To exclude voxels where the triangle merely touches a vertex, ignore vertices with $d_v=0$ in the sum and compare the result against $\pm N_{valid}$, where $N_{valid}$ is the count of vertices not on the plane [S1, unofficial].
- **Degenerate Input**: The method assumes a valid triangle with non-zero area [G].

## Operating characteristics
- **Performance**: Described as "lighting fast on modern day CPU's anyway, even with large voxel grids" due to the simplicity of operations and lack of complex branching [S1, unofficial]. It is highly parallelizable as voxel checks are mutually exclusive [S1, unofficial].
- **Strengths**: Simple to implement, robust against precision issues compared to continuous intersection tests, easily parallelizable [S1, unofficial].
- **Limitations**: Brute-force nature means it processes all voxels in the AABB, even those far from the triangle surface [S1, unofficial].

## Background
This method is a practical, production-oriented approach to 3D triangle rasterization into voxels [S1, unofficial]. It relies on the geometric property that a convex polyhedron (the voxel) intersects a plane if and only if its vertices are not all strictly on one side of the plane [S1, unofficial].

## Sources
[S1] 3D triangle rasterization to voxels, https://computergraphics.stackexchange.com/questions/13420/3d-triangle-rasterization-to-voxels, fetched 2026-10-27 (unofficial)
