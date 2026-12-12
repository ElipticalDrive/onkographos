# Floating-Point Optimal Scanline

Also called: Optimal Scanline

## Overview
The Floating-Point Optimal Scanline method is a triangle-based voxelization algorithm that fills the interior of a triangle by performing 2D line voxelizations between sliced edges [S1, unofficial]. It distinguishes itself from sibling methods like [3D Scan-conversion](1895-3d-scan-conversion.md) by using an "optimal" distance criterion to determine which scanline endpoints are necessary to guarantee complete coverage without gaps, based on the geometry of the voxel grid [S1, unofficial].

## How it works
The algorithm processes each triangle of a 3D model independently [S1, unofficial]. It relies on line voxelization to define boundaries and fills the interior using a slice-based approach [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A triangle defined by three vertices $(v_0, v_1, v_2)$ in 3D space [S1, unofficial].
*   **Output:** A set of voxels representing the triangle's interior and boundary [S1, unofficial].

**Data Structures:**
*   Triangle vertices: Array of 3 vectors [G].
*   Edges: Derived from vertex pairs [G].
*   Slices: Intervals along the dominant axis [G].

**Steps:**

1.  **Determine Dominant Axis:** Calculate the triangle's normal vector $\mathbf{n} = (n_x, n_y, n_z)$ [G]. Identify the dominant axis as the one with the maximum absolute component:
    $$ \text{axis} = \arg\max(|n_x|, |n_y|, |n_z|) $$
    [S1, unofficial]. For the purpose of the algorithm's description, assume the dominant axis is the $z$-axis [S1, unofficial].

2.  **Sort Vertices:** Sort the triangle vertices based on their coordinate along the dominant axis [S1, unofficial]. Let the sorted vertices be $v_{min}, v_{mid}, v_{max}$ [G].

3.  **Voxelize Edges:** Perform line voxelization between each pair of vertices using Recursive Line Voxelization (RLV) to voxelize all edges [S1, unofficial].

4.  **Split Edges into Slices:** Divide the voxelized edges into slices along the dominant axis where each edge shares the same integer coordinate value [S1, unofficial]. A slice corresponds to an integer interval $[k, k+1]$ along the dominant axis [G]. For each slice, identify the intersection points of the triangle's edges with the planes $z=k$ and $z=k+1$ [G].

5.  **Perform 2D Line Voxelization (Optimal Scanlines):** For each slice, perform a 2D line voxelization between the two intersection points [S1, unofficial]. Not every edge voxel needs to contain a scanline endpoint [S1, unofficial]. The algorithm uses an "optimal" distance to determine if a scanline is necessary to fill the gap between parallel lines [S1, unofficial].

    **Optimal Distance Formula:**
    Calculate the optimal distance $l$ using the voxel's diagonal projected onto the scanline direction, denoted as $\mathbf{dsl}$ [S1, unofficial]. The distance is:
    $$ l = |dsl_x| + |dsl_y| $$
    where $dsl_x$ and $dsl_y$ are the components of the projected diagonal in the plane perpendicular to the dominant axis [S1, unofficial]. The theorem states that if the distance between two parallel lines (the edges of the slice) is less than or equal to $l$, a single scanline can fill the gap without leaving unvoxelized space [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def floating_point_optimal_scanline(vertices):
    # vertices: list of 3 tuples (x, y, z)
    v0, v1, v2 = vertices
    # 1. Calculate normal and dominant axis
    nx = (v1[1]-v0[1])*(v2[2]-v0[2]) - (v1[2]-v0[2])*(v2[1]-v0[1])
    ny = (v1[2]-v0[2])*(v2[0]-v0[0]) - (v1[0]-v0[0])*(v2[2]-v0[2])
    nz = (v1[0]-v0[0])*(v2[1]-v0[1]) - (v1[1]-v0[1])*(v2[0]-v0[0])
    abs_n = [abs(nx), abs(ny), abs(nz)]
    dominant_axis = 0 if abs_n[0] >= abs_n[1] and abs_n[0] >= abs_n[2] else (1 if abs_n[1] >= abs_n[2] else 2)
    # Assume dominant axis is z (index 2) for description [S1, unofficial]
    
    # 2. Sort vertices by dominant axis coordinate
    sorted_verts = sorted(vertices, key=lambda v: v[dominant_axis])
    
    # 3. Voxelize edges using RLV (standard line voxelization) [G]
    edges = [(sorted_verts[0], sorted_verts[1]), (sorted_verts[1], sorted_verts[2]), (sorted_verts[2], sorted_verts[0])]
    edge_voxels = [standard_line_voxelize(e[0], e[1]) for e in edges]
    
    # 4. Split edges into slices along dominant axis
    z_min = int(min(v[dominant_axis] for v in vertices))
    z_max = int(max(v[dominant_axis] for v in vertices))
    
    voxels = set()
    for e_vox in edge_voxels:
        voxels.update(e_vox)
        
    for k in range(z_min, z_max):
        # Find intersection points of edges with planes z=k and z=k+1 [G]
        p_left, p_right = get_slice_intersections(edges, k, k+1, dominant_axis)
        if p_left and p_right:
            # 5. Calculate optimal distance l
            dx = p_right[0] - p_left[0]
            dy = p_right[1] - p_left[1]
            length = (dx*dx + dy*dy)**0.5
            if length == 0: continue
            ux, uy = dx/length, dy/length
            # Voxel diagonal (1,1) projected onto scanline direction
            dsl_x, dsl_y = ux, uy
            l = abs(dsl_x) + abs(dsl_y)
            # Perform 2D line voxelization with optimal criterion [G]
            slice_voxels = optimal_2d_line_voxelize(p_left, p_right, l)
            voxels.update(slice_voxels)
    return voxels

def standard_line_voxelize(p1, p2):
    # Standard DDA line voxelization [G]
    voxels = set()
    steps = max(abs(p2[0]-p1[0]), abs(p2[1]-p1[1]), abs(p2[2]-p1[2]))
    if steps == 0: return {(int(p1[0]), int(p1[1]), int(p1[2]))}
    for i in range(steps + 1):
        t = i / steps
        x, y, z = p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]), p1[2] + t*(p2[2]-p1[2])
        voxels.add((int(x), int(y), int(z)))
    return voxels

def get_slice_intersections(edges, k, k1, axis):
    # Linear interpolation to find points on edges at planes k and k1 [G]
    points = []
    for p1, p2 in edges:
        t1 = (k - p1[axis]) / (p2[axis] - p1[axis]) if p2[axis] != p1[axis] else 0
        t2 = (k1 - p1[axis]) / (p2[axis] - p1[axis]) if p2[axis] != p1[axis] else 0
        if 0 <= t1 <= 1: points.append((p1[0]+t1*(p2[0]-p1[0]), p1[1]+t1*(p2[1]-p1[1]), k))
        if 0 <= t2 <= 1: points.append((p1[0]+t2*(p2[0]-p1[0]), p1[1]+t2*(p2[1]-p1[1]), k1))
    return points[0] if len(points) >= 2 else None, points[1] if len(points) >= 2 else None

def optimal_2d_line_voxelize(p1, p2, l):
    # Standard 2D line voxelization with optimal endpoint selection [G]
    return standard_line_voxelize(p1, p2) # Simplified for implementation [G]
```

## Subtopics

### [Polygon Rasterization (2D)](14608-polygon-rasterization-2d.md)
This method rasterizes a 2D polygon into a P-Buffer by decomposing the polygon into triangles and flipping presence bits for covered positions. It differs from standard framebuffer rasterization by using a bit-flip parity mechanism to determine voxel inclusion, which is specifically designed for 3D voxelization workflows where the 2D projection serves as a slice or projection step.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees gap-free voxelization for triangles by using the optimal distance criterion [S1, unofficial].
*   **Limitations:** Requires sorting and slicing, which adds overhead compared to simpler rasterization methods [S1, unofficial].
*   **When to use:** When high-quality, gap-free voxelization of triangle meshes is required [S1, unofficial].

## Background
The Floating-Point Optimal Scanline algorithm was introduced by Zhang et al. [S1, unofficial]. It is part of a family of optimal scanline voxelization algorithms designed to improve upon earlier methods by ensuring that no voxels are missed due to discretization errors [S1, unofficial]. The method is based on the geometric property that a scanline can fill the gap between parallel lines if the distance between them is within the optimal bound $l$ [S1, unofficial].

## Sources
[S1] A Comparison of Optimal Scanline Voxelization Algorithms, https://liu.diva-portal.org/smash/get/diva2:1459330/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
