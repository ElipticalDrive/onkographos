# Voxel Plane Intersection via Vertex Weights

Also called: Plane Weight Sum Voxelization, Vertex Weight Voxelization

## Overview
This method rasterizes a triangle into a voxel grid by testing candidate voxels within the triangle's axis-aligned bounding box (AABB) against the triangle's plane and its three edge tangent planes [S1, unofficial]. It is distinguished from sibling methods by using a discrete vertex-weight summation algorithm instead of continuous geometric intersection tests or tessellation, providing a brute-force but highly parallelizable approach suitable for CPU implementation [S1, unofficial].

## How it works
The method operates on a voxel grid and a single triangle [S1, unofficial]. It assumes the voxel grid uses a data structure with shared vertex indexing to optimize computation [S1, unofficial].

### Inputs and Outputs
- **Inputs**: A triangle defined by three vertices, a voxel grid with shared vertex indexing, and grid resolution/origin [S1, unofficial].
- **Outputs**: A set of voxel indices marked as intersected by the triangle [S1, unofficial].

### Data Structures
- **Voxel Grid**: A 3D array or hash map where each voxel is identified by integer coordinates $(i, j, k)$ [S1, unofficial].
- **Shared Vertices**: The grid stores vertex positions indexed by $(i, j, k)$, allowing each voxel to reference its 8 corners via shared indices $(i+\delta_x, j+\delta_y, k+\delta_z)$ where $\delta \in \{0, 1\}$ [S1, unofficial].

### Steps

1. **Calculate Triangle AABB and Tangent Planes**: Compute the minimum and maximum coordinates of the triangle vertices to define the voxel sub-grid (AABB) to process [S1, unofficial]. Calculate the plane equation for the triangle itself ($P_{tri}$) and the three edge tangent planes ($P_{e0}, P_{e1}, P_{e2}$) [S1, unofficial]. The edge tangent planes are defined by an edge vector and the triangle normal [S1, unofficial].

2. **Filter by Triangle Plane**: For each voxel in the AABB sub-grid, determine if the voxel intersects the triangle plane $P_{tri}$ using the vertex weight sum method [S1, unofficial]. If the voxel does not intersect $P_{tri}$, skip further checks for this voxel [S1, unofficial].

3. **Check Edge Tangent Planes**: For voxels intersecting $P_{tri}$, check intersection with each of the three edge tangent planes [S1, unofficial]. A voxel is considered intersected by the triangle only if it intersects $P_{tri}$ AND is not entirely on one side of any edge tangent plane [S1, unofficial].

4. **Vertex Weight Summation**: To determine if a voxel intersects a specific plane:
    - Retrieve the 8 vertices of the voxel [S1, unofficial]. If using shared vertices, compute the position for each unique vertex index once per plane [S1, unofficial].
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
    - **Strict Case (Vertex on Plane)**: If a vertex lies exactly on the plane ($d_v=0$), it is treated as intersecting by default in the standard case [S1, unofficial]. To exclude voxels where the triangle merely touches a vertex, ignore vertices with $d_v=0$ in the sum [S1, unofficial]. Let $N_{valid}$ be the count of vertices with $d_v \neq 0$ [S1, unofficial]. If $W = N_{valid}$ or $W = -N_{valid}$, the voxel does not intersect [S1, unofficial]. Otherwise, it does [S1, unofficial].

6. **Optimization**: Compute vertex positions and dot products only for unique vertices within the sub-grid [S1, unofficial]. Only perform edge tangent plane checks for voxels that already intersect the triangle plane [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot_product(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross_product(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def plane_from_triangle(v0, v1, v2):
    normal = cross_product([v1[i]-v0[i] for i in range(3)], [v2[i]-v0[i] for i in range(3)])
    return normal, v0

def edge_tangent_plane(edge_vertex, edge_vec, tri_normal):
    normal = cross_product(edge_vec, tri_normal)
    return normal, edge_vertex

def weight_sum(vertices, plane_normal, plane_point):
    total = 0
    for v in vertices:
        dist = dot_product([v[i]-plane_point[i] for i in range(3)], plane_normal)
        if dist > 0:
            total += 1
        elif dist < 0:
            total -= 1
    return total

def voxel_plane_intersection(triangle, grid_origin, voxel_size):
    v0, v1, v2 = triangle
    # 1. Calculate AABB bounds
    min_x = min(v0[0], v1[0], v2[0])
    max_x = max(v0[0], v1[0], v2[0])
    min_y = min(v0[1], v1[1], v2[1])
    max_y = max(v0[1], v1[1], v2[1])
    min_z = min(v0[2], v1[2], v2[2])
    max_z = max(v0[2], v1[2], v2[2])

    i_min = int((min_x - grid_origin[0]) / voxel_size)
    i_max = int((max_x - grid_origin[0]) / voxel_size)
    j_min = int((min_y - grid_origin[1]) / voxel_size)
    j_max = int((max_y - grid_origin[1]) / voxel_size)
    k_min = int((min_z - grid_origin[2]) / voxel_size)
    k_max = int((max_z - grid_origin[2]) / voxel_size)

    tri_normal, tri_point = plane_from_triangle(v0, v1, v2)
    e0 = [v1[i]-v0[i] for i in range(3)]
    e1 = [v2[i]-v1[i] for i in range(3)]
    e2 = [v0[i]-v2[i] for i in range(3)]
    edge_planes = [
        edge_tangent_plane(v0, e0, tri_normal),
        edge_tangent_plane(v1, e1, tri_normal),
        edge_tangent_plane(v2, e2, tri_normal)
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
                if weight_sum(verts, tri_normal, tri_point) in (8, -8):
                    continue

                # Check edge tangent planes
                intersects = True
                for ep_n, ep_p in edge_planes:
                    if weight_sum(verts, ep_n, ep_p) in (8, -8):
                        intersects = False
                        break

                if intersects:
                    intersected.append((i, j, k))
    return intersected
```

### Parameters and Edge Cases
- **Precision**: Floating-point comparisons for $d_v = 0$ are sensitive [S1, unofficial]. Use a small epsilon if exact equality is not desired [G].
- **Degenerate Input**: If the triangle is degenerate (area zero), the tangent planes may be undefined [G]. The method assumes a valid triangle [S1, unofficial].
- **Vertex on Plane**: As noted, the standard sum treats vertices on the plane as neutral (weight 0) [S1, unofficial]. This means a voxel touching only a vertex will have a sum less than 8 in magnitude and be marked as intersecting [S1, unofficial]. Use the strict case logic if this is undesirable [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of voxels in the triangle's AABB [S1, unofficial]. Each voxel requires a constant number of dot products (up to 4 planes $\times$ 8 vertices) [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space per voxel, assuming shared vertex access [S1, unofficial].
- **Performance**: Described as "lighting fast on modern day CPU's anyway, even with large voxel grids" due to the simplicity of operations and lack of complex branching [S1, unofficial]. It is highly parallelizable as voxel checks are mutually exclusive [S1, unofficial].
- **Strengths**: Simple to implement, robust against precision issues compared to continuous intersection tests, easily parallelizable [S1, unofficial].
- **Limitations**: Brute-force nature means it processes all voxels in the AABB, even those far from the triangle surface [S1, unofficial]. Less efficient than hierarchical methods for sparse grids [G].

## Background
This method is a practical, production-oriented approach to 3D triangle rasterization into voxels [S1, unofficial]. It was popularized in community discussions on computer graphics forums as a robust alternative to more complex geometric algorithms [S1, unofficial]. It relies on the geometric property that a convex polyhedron (the voxel) intersects a plane if and only if its vertices are not all strictly on one side of the plane [S1, unofficial].

## Sources
[S1] 3D triangle rasterization to voxels, https://computergraphics.stackexchange.com/questions/13420/3d-triangle-rasterization-to-voxels, fetched 2026-10-27 (unofficial)
