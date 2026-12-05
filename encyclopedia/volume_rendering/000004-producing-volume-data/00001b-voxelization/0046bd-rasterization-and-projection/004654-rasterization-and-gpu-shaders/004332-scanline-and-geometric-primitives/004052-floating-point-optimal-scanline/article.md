# Floating-Point Optimal Scanline

Also called: Optimal Scanline

## Overview
The Floating-Point Optimal Scanline method is a triangle-based voxelization algorithm that fills the interior of a triangle by slicing it along a dominant axis and performing 2D line voxelizations between the sliced edges [S1, unofficial]. It distinguishes itself from sibling methods like [3D Scan-conversion](1895-3d-scan-conversion.md) by using an "optimal" distance criterion to determine which voxels are intersected by the scanlines, ensuring a tighter fit to the geometric surface than standard grid-aligned line algorithms [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single triangle defined by three vertices $V_0, V_1, V_2$ in 3D space and the triangle's normal vector $\mathbf{n} = (n_x, n_y, n_z)$ [S1, unofficial].
*   **Output:** A set of voxel coordinates $(x, y, z)$ that intersect the triangle [S1, unofficial].

**Data Structures:**
*   **Vertices:** Array of 3 vectors, each containing 3 floating-point coordinates [S1, unofficial].
*   **Normal:** Vector of 3 floating-point components [S1, unofficial].
*   **Edge Slices:** List of pairs of 2D points representing the intersection of the triangle edges with integer planes of the dominant axis [S1, unofficial].

**Steps:**

1.  **Determine Dominant Axis:** Calculate the absolute values of the normal's components: $|n_x|, |n_y|, |n_z|$ [S1, unofficial]. Identify the axis corresponding to the maximum value: if $|n_x|$ is max, dominant axis is X; if $|n_y|$ is max, dominant axis is Y; if $|n_z|$ is max, dominant axis is Z [S1, unofficial]. The algorithm description assumes the dominant axis is Z for the subsequent steps [S1, unofficial].
2.  **Sort Vertices:** Sort the triangle vertices $V_0, V_1, V_2$ based on their coordinates along the dominant axis [S1, unofficial]. Let the sorted vertices be $V_{min}, V_{mid}, V_{max}$ such that their dominant-axis coordinates satisfy $z_{min} \le z_{mid} \le z_{max}$ (assuming Z is dominant) [S1, unofficial].
3.  **Voxelize Edges:** Perform line voxelization between each pair of sorted vertices $(V_{min}, V_{mid})$ and $(V_{mid}, V_{max})$ using a Ray Casting Line Voxelization (RLV) algorithm to voxelize all edges [S1, unofficial].
4.  **Slice Edges:** Split the voxelized edges into slices along the dominant axis [S1, unofficial]. A slice is defined by an integer value $k$ of the dominant axis [S1, unofficial]. For each integer $k$ between the minimum and maximum dominant-axis coordinates of the triangle, identify the two points on the triangle edges that lie on the plane $z=k$ (or $x=k$ or $y=k$) [S1, unofficial].
5.  **Calculate Optimal Distance:** For each slice $k$, calculate the optimal distance $l$ using the formula $l = |dsl_x| + |dsl_y|$ [S1, unofficial]. Here, $dsl$ is the voxel's diagonal projected onto the scanline direction [S1, unofficial]. Specifically, if the scanline connects $P_{left}$ and $P_{right}$, the direction vector is $\mathbf{d} = P_{right} - P_{left}$ [G]. The term $dsl$ represents the projection of the unit voxel diagonal onto this direction [G].
6.  **Perform 2D Optimal Scanline Voxelization:** For each slice $k$, determine the voxels intersected by the line segment between $P_{left}(k)$ and $P_{right}(k)$ [S1, unofficial]. Use the optimal distance $l$ to decide voxel inclusion [S1, unofficial]. The theorem states that if the distance between two parallel lines is less than $l$, no voxel can exist between them without being intersected [S1, unofficial]. The algorithm classifies the scanline into four cases based on the signs of the components of $dsl$ to determine the exact set of voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def floating_point_optimal_scanline(V0, V1, V2, n):
    # 1. Determine dominant axis
    nx, ny, nz = abs(n.x), abs(n.y), abs(n.z)
    if nx >= ny and nx >= nz: dominant = 'x'
    elif ny >= nx and ny >= nz: dominant = 'y'
    else: dominant = 'z'

    # 2. Sort vertices along dominant axis
    vertices = sorted([V0, V1, V2], key=lambda v: getattr(v, dominant))
    V_min, V_mid, V_max = vertices

    # 3. Voxelize edges using RLV
    # [G] The source does not provide the explicit RLV implementation.
    edge1 = ray_casting_line_voxelization(V_min, V_mid)
    edge2 = ray_casting_line_voxelization(V_mid, V_max)
    edge3 = ray_casting_line_voxelization(V_max, V_min)

    # 4. Split edges into slices along dominant axis
    slices = {}
    for edge in [edge1, edge2, edge3]:
        for voxel in edge:
            k = int(getattr(voxel, dominant))
            slices.setdefault(k, []).append(voxel)

    output = set()
    for k, edge_voxels in slices.items():
        # Identify two points on triangle edges on plane dominant=k
        # [G] Linear interpolation between edge voxels to find exact intersection points.
        P_left, P_right = interpolate_edge_intersections(edge_voxels, k, dominant)

        # 5. Calculate optimal distance l = |dsl_x| + |dsl_y|
        d = P_right - P_left
        length = math.sqrt(d.x**2 + d.y**2)
        if length == 0: continue
        u = Vector(d.x / length, d.y / length, 0)
        dsl_x, dsl_y = u.x, u.y
        l = abs(dsl_x) + abs(dsl_y)

        # 6. Perform 2D optimal scanline voxelization
        # [G] The source states the scanline is classified into four cases based on the signs of dsl,
        # but does not provide the explicit branching logic.
        voxels_in_slice = voxelize_2d_line_optimal(P_left, P_right, l)
        output.update(voxels_in_slice)

    return output
```

**Parameters:**
*   **Voxel Size:** Implicitly 1.0 in the normalized coordinate system where the diagonal projection is calculated [G].
*   **Dominant Axis:** Determined dynamically per triangle [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Triangles:** If the triangle is degenerate (area zero), the normal is undefined. The source does not specify handling for this case [S1, unofficial].

## Subtopics

### Polygon Rasterization (2D)
A 2D scan-line algorithm that rasterizes a polygon into a P-buffer by decomposing it into triangles and flipping presence bits for covered positions [S2, unofficial]. It sorts vertices by y-coordinate, sets $x_l=x_r=C.x$ and $y=C.y$ (where C is the vertex with the least y), initializes slopes $i_l, i_r$ for segments CA and CB, and swaps them if $i_r < i_l$ [S2, unofficial]. It updates the slope at vertex B, adds or subtracts the triangle's sign to the P-buffer from $(x_l,y)$ to $(x_r,y)$, increments y, updates $x_l+=i_l$ and $x_r+=i_r$, and loops until $y < A.y$ [S2, unofficial]. It constructs triangles between the centroid and polygon edges, rasterizes them in the P-buffer by flipping bits, and transfers positions with presence value 1 to the framebuffer with corresponding color [S2, unofficial]. This method is distinct from the 3D Floating-Point Optimal Scanline as it operates in 2D and uses a bit-flipping P-buffer approach rather than optimal distance-based voxel inclusion [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels intersected by the triangle, plus the cost of sorting vertices and slicing edges [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of voxels in the triangle's bounding box [S1, unofficial].
*   **Strengths:** Provides a tighter voxelization than standard grid-aligned line algorithms by using the optimal distance criterion [S1, unofficial].
*   **Limitations:** Requires calculation of the triangle normal and sorting of vertices [S1, unofficial].
*   **When to use:** When high-quality triangle voxelization is required and the computational cost of determining the optimal voxel set is justified [S1, unofficial].

## Background
The Floating-Point Optimal Scanline algorithm was proposed by Zhang et al. [S1, unofficial]. It is part of a family of optimal scanline voxelization techniques [S1, unofficial]. The method builds on the concept of line voxelization and extends it to 2D slices within a 3D triangle [S1, unofficial]. The theoretical basis involves a theorem regarding the maximum distance between parallel lines such that no voxel can exist between them without intersection [S1, unofficial].

## Sources
[S1] A Comparison of Optimal Scanline Voxelization Algorithms, https://liu.diva-portal.org/smash/get/diva2:1459330/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S2] Voxelization of solids using simplicial coverings, http://wscg.zcu.cz/wscg2004/Papers_2004_Short/J53.pdf, fetched 2026-10-26 (unofficial)
