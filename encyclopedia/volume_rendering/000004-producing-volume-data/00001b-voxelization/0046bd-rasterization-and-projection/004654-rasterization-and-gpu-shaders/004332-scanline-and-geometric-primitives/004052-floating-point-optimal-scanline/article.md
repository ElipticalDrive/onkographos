# Floating-Point Optimal Scanline

Also called: Optimal Scanline

## Overview
The Floating-Point Optimal Scanline method is a triangle voxelization algorithm that fills the interior of a triangle by slicing it along its dominant axis and performing 2D line voxelization between the sliced edges [S1, unofficial]. It distinguishes itself from standard rasterization by using an "optimal" distance metric to determine which scanlines are necessary, based on a theorem regarding the maximum gap between parallel lines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single triangle defined by three 3D vertices and its surface normal $\mathbf{n} = (n_x, n_y, n_z)$ [S1, unofficial].
*   **Output:** A set of voxel coordinates $(i, j, k)$ representing the triangle's interior and boundary [S1, unofficial].

**Data Structures:**
*   **Vertices:** Array of 3D points.
*   **Edges:** List of voxelized line segments connecting vertices.
*   **Slices:** List of 2D line segments within integer layers along the dominant axis.

**Steps:**
1.  **Determine Dominant Axis:** Calculate the triangle normal $\mathbf{n}$. Identify the dominant axis as the one with the greatest absolute normal component: $\text{axis} = \arg\max(|n_x|, |n_y|, |n_z|)$ [S1, unofficial]. The algorithm assumes the dominant axis is $z$ for the subsequent steps [S1, unofficial].
2.  **Sort Vertices:** Sort the triangle vertices based on their coordinate along the dominant axis in ascending order [S1, unofficial].
3.  **Voxelize Edges:** Perform line voxelization between each pair of sorted vertices using RLV to generate the boundary voxels of the triangle [S1, unofficial].
4.  **Split Edges into Slices:** Split each edge into segments along the dominant axis such that each segment lies entirely within a single integer voxel layer (i.e., each edge has the same integer value along the dominant axis) [S1, unofficial].
5.  **Process Slices:** For each integer slice $k$ along the dominant axis, perform 2D line voxelization between the edges of the triangle [S1, unofficial].
6.  **Optimal Distance:** Calculate the optimal distance $l = |dsl_x| + |dsl_y|$, where $dsl$ is the voxel diagonal projected onto the scanline direction [S1, unofficial]. The theorem states that if the distance between two parallel scanlines is less than $l$, no voxel can exist between them without being intersected by at least one line [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def floating_point_optimal_scanline(v0, v1, v2, normal):
    # Step 1: Determine dominant axis
    nx, ny, nz = normal
    if abs(nx) >= abs(ny) and abs(nx) >= abs(nz):
        perm = (0, 1, 2) # x dominant -> map to z
    elif abs(ny) >= abs(nx) and abs(ny) >= abs(nz):
        perm = (1, 0, 2) # y dominant -> map to z
    else:
        perm = (2, 0, 1) # z dominant -> map to z

    def apply_perm(v):
        return (v[perm[0]], v[perm[1]], v[perm[2]])

    def unperm(v):
        res = [0, 0, 0]
        res[perm[0]] = v[0]
        res[perm[1]] = v[1]
        res[perm[2]] = v[2]
        return tuple(res)

    # Step 2: Sort vertices by dominant axis (z)
    vertices = sorted([apply_perm(v0), apply_perm(v1), apply_perm(v2)], key=lambda v: v[2])

    # Step 3: Voxelize edges (standard DDA line voxelization)
    def dda_line(p1, p2):
        voxels = []
        dx, dy, dz = p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]
        steps = max(abs(dx), abs(dy), abs(dz))
        if steps == 0: return [p1]
        sx, sy, sz = dx/steps, dy/steps, dz/steps
        x, y, z = p1[0], p1[1], p1[2]
        for _ in range(int(steps) + 1):
            voxels.append((int(round(x)), int(round(y)), int(round(z))))
            x += sx; y += sy; z += sz
        return voxels

    edges = []
    edges.append(dda_line(vertices[0], vertices[1]))
    edges.append(dda_line(vertices[1], vertices[2]))
    edges.append(dda_line(vertices[2], vertices[0]))

    # Step 4 & 5: Split and process slices
    voxels = set()
    z_slices = set()
    for edge in edges:
        for v in edge:
            z_slices.add(v[2])

    for k in sorted(z_slices):
        intersections = []
        for edge in edges:
            for i in range(len(edge) - 1):
                v1, v2 = edge[i], edge[i+1]
                if (v1[2] <= k <= v2[2]) or (v2[2] <= k <= v1[2]):
                    t = (k - v1[2]) / (v2[2] - v1[2] + 1e-9)
                    t = max(0.0, min(1.0, t))
                    ix = v1[0] + t * (v2[0] - v1[0])
                    iy = v1[1] + t * (v2[1] - v1[1])
                    intersections.append((ix, iy))
                    break

        if len(intersections) == 2:
            # Step 6: Optimal distance calculation
            dx = intersections[1][0] - intersections[0][0]
            dy = intersections[1][1] - intersections[0][1]
            # dsl is voxel diagonal (1,1) projected onto scanline direction
            # l = |dsl_x| + |dsl_y|
            import math
            length = math.hypot(dx, dy)
            l = (abs(dx) + abs(dy)) / length if length > 0 else 0.0
            # Note: The exact scanline selection/culling logic using l is not detailed in the sources [G].

            # Perform 2D line voxelization
            slice_voxels = dda_line((intersections[0][0], intersections[0][1], 0),
                                    (intersections[1][0], intersections[1][1], 0))
            for vx, vy, _ in slice_voxels:
                voxels.add((vx, vy, k))

    return [unperm(v) for v in voxels]
```

**Parameters:**
*   **Line Voxelization Algorithm:** The method relies on an underlying line voxelization algorithm (e.g., RLV) for edge generation [S1, unofficial].
*   **Optimal Distance $l$:** Calculated per slice based on the scanline direction [S1, unofficial].

**Edge Cases:**
*   Not given in the sources.

## Subtopics

### [Polygon Rasterization (2D)](14608-polygon-rasterization-2d.md)
This method rasterizes a 2D polygon into a P-Buffer (presence buffer) by decomposing the polygon into triangles and flipping presence bits for covered positions. It differs from standard framebuffer rasterization by using a bit-flip parity mechanism to determine voxel inclusion, which is specifically designed for 3D voxelization workflows where the 2D projection serves as a slice or projection step.

## Operating characteristics
*   Not given in the sources.

## Background
The Floating-Point Optimal Scanline algorithm was introduced by Zhang et al. [9] in the context of optimal scanline voxelization [S1, unofficial]. It is part of a family of algorithms that use line voxelization as a core concept to fill triangle interiors [S1, unofficial]. The method is described in "A Comparison of Optimal Scanline Voxelization Algorithms" [S1, unofficial].

## Sources
[S1] PDF A Comparison of Optimal Scanline Voxelization Algorithms, https://liu.diva-portal.org/smash/get/diva2:1459330/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
