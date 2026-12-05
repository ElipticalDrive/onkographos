# Topological Surface Voxelization
Also called: Topological voxelization of 2D surfaces, voxelizeSurface

## Overview
Topological Surface Voxelization maps 2D manifold inputs (triangular polygon meshes or TINs) into 3D voxel grids with guaranteed topological connectivity (6- or 26-connected) [S1, S2]. It differs from rasterization-based methods by using Poincaré duality to define specific geometric "intersection targets" within each voxel; a voxel is included if the surface intersects this target, ensuring the resulting voxel set preserves the connectivity properties of the input surface [S2].

## How it works
**Inputs:**
*   `surfaces`: A list of 2D manifold inputs, typically represented as triangular polygon meshes (TINs) [S1, S2].
*   `connectivity`: An integer specifying the desired connectivity level: `6` or `26` [S1, S2].
*   `sx`, `sy`, `sz`: Double values defining the voxel dimensions (voxel size) along the X, Y, and Z axes [S1, S2].

**Outputs:**
*   `voxels`: A list of 3D points representing the centers of the voxels that intersect the surface [S1, S2].

**Data Structures:**
*   `RBBox`: Real-valued Bounding Box of the surface in $\mathbb{R}^3$ [S1, S2].
*   `ZBBox`: Zero-based integer Bounding Box defining the range of voxel indices [S1, S2].
*   `vSize`: Vector `[sx, sy, sz]` [S1, S2].
*   `VoxelPoints`: List of 3D points representing voxel centers within the `ZBBox` [S1, S2].
*   `near_voxel_points`: Subset of `VoxelPoints` filtered by proximity to the surface [S1, S2].
*   `intersectionTarget`: Geometric structure (lines/faces) dual to the input surface, used for intersection testing [S2].

**Algorithm Steps:**
1.  **Bounding Box Conversion**: For each surface, form the real-valued bounding box (`RBBox`) in $\mathbb{R}^3$ [S1, S2]. Convert this to a zero-based integer bounding box (`ZBBox`) using `RBBox_to_ZBBox(RBBox, vSize)` [S1, S2].
2.  **Voxel Grid Generation**: Generate the list of all voxel center points within the `ZBBox` using `BBoxToVoxels(ZBBox, vSize)` [S1, S2].
3.  **Proximity Filtering**: Filter `VoxelPoints` to keep only those where the distance to the surface is less than half the voxel size magnitude: $|vSize|/2$ [S2]. Store these in `near_voxel_points` [S2].
4.  **Intersection Target Construction**: For each `voxel_point` in `near_voxel_points`:
    *   If `connectivity == 26`: Construct the 2D-26 intersection target using `2D_26_intersectionTarget(voxel_point, vSize)` [S1, S2].
    *   If `connectivity == 6`: Construct the 2D-6 intersection target using `2D_6_intersectionTarget(voxel_point, vSize)` [S1, S2].
    *   Otherwise: Throw an exception ("other connectivity levels undefined") [S1, S2].
5.  **Intersection Test**: Check if the surface intersects the `intersectionTarget` [S1, S2]. The intersection is determined by checking if any triangle in the surface mesh intersects with the lines comprising the `intersectionTarget` [S1, S2]. If `TriangleIntersectsLine(intersectionTarget, surface)` is true, add `voxel_point` to `voxels` [S1, S2].
6.  **Return**: Return the list `voxels` [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelizeSurface(surfaces, connectivity, sx, sy, sz):
    voxels = []
    vSize = [sx, sy, sz]
    for surface in surfaces:
        RBBox = surface.get_bounding_box()
        ZBBox = RBBox_to_ZBBox(RBBox, vSize)
        VoxelPoints = BBoxToVoxels(ZBBox, vSize)
        threshold = sum(s**2 for s in vSize)**0.5 / 2.0
        near_voxel_points = [vp for vp in VoxelPoints if vp.distance_to(surface) < threshold]
        for voxel_point in near_voxel_points:
            if connectivity == 26:
                intersectionTarget = 2D_26_intersectionTarget(voxel_point, vSize)
            elif connectivity == 6:
                intersectionTarget = 2D_6_intersectionTarget(voxel_point, vSize)
            else:
                raise Exception("other connectivity levels undefined")
            if TriangleIntersectsLine(intersectionTarget, surface):
                voxels.append(voxel_point)
    return voxels

def RBBox_to_ZBBox(RBBox, vSize):
    # [G] Converts real-valued bounding box to zero-based integer voxel indices
    min_x, min_y, min_z = RBBox.min
    max_x, max_y, max_z = RBBox.max
    return {
        'min': [int(min_x // vSize[0]), int(min_y // vSize[1]), int(min_z // vSize[2])],
        'max': [int(max_x // vSize[0]), int(max_y // vSize[1]), int(max_z // vSize[2])]
    }

def BBoxToVoxels(ZBBox, vSize):
    # [G] Generates list of voxel center points within integer bounding box
    points = []
    for i in range(ZBBox['min'][0], ZBBox['max'][0] + 1):
        for j in range(ZBBox['min'][1], ZBBox['max'][1] + 1):
            for k in range(ZBBox['min'][2], ZBBox['max'][2] + 1):
                points.append([i * vSize[0] + vSize[0] / 2,
                               j * vSize[1] + vSize[1] / 2,
                               k * vSize[2] + vSize[2] / 2])
    return points

def 2D_26_intersectionTarget(voxel_point, vSize):
    sx, sy, sz = vSize
    line_x = (voxel_point[0] - sx/2, voxel_point[1], voxel_point[2],
              voxel_point[0] + sx/2, voxel_point[1], voxel_point[2])
    line_y = (voxel_point[0], voxel_point[1] - sy/2, voxel_point[2],
              voxel_point[0], voxel_point[1] + sy/2, voxel_point[2])
    line_z = (voxel_point[0], voxel_point[1], voxel_point[2] - sz/2,
              voxel_point[0], voxel_point[1], voxel_point[2] + sz/2)
    return [line_x, line_y, line_z]

def 2D_6_intersectionTarget(voxel_point, vSize):
    sx, sy, sz = vSize
    edges = []
    # 12 edges of the voxel cube centered at voxel_point
    # Edges parallel to X
    edges.append((voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2, voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2))
    edges.append((voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2, voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2))
    edges.append((voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2, voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2))
    edges.append((voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2, voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2))
    # Edges parallel to Y
    edges.append((voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2, voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2))
    edges.append((voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2, voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2))
    edges.append((voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2, voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2))
    edges.append((voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2, voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2))
    # Edges parallel to Z
    edges.append((voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2, voxel_point[0]-sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2))
    edges.append((voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2, voxel_point[0]-sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2))
    edges.append((voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]-sz/2, voxel_point[0]+sx/2, voxel_point[1]-sy/2, voxel_point[2]+sz/2))
    edges.append((voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]-sz/2, voxel_point[0]+sx/2, voxel_point[1]+sy/2, voxel_point[2]+sz/2))
    return edges

def TriangleIntersectsLine(target_lines, surface):
    for line in target_lines:
        for triangle in surface.triangles:
            if line_intersects_triangle(line, triangle):
                return True
    return False

def line_intersects_triangle(line, triangle):
    # [G] Standard Möller–Trumbore ray-triangle intersection algorithm
    # Returns True if the line segment intersects the triangle, False otherwise.
    pass
```

**Parameters:**
*   `connectivity`: Integer. Must be `6` or `26`. Other values throw an exception [S1, S2].
*   `sx`, `sy`, `sz`: Double. Voxel dimensions. Typical values depend on the application's required resolution [S1, S2].

**Edge Cases and Pitfalls:**
*   **Undefined Connectivity**: Connectivity levels other than 6 or 26 are undefined and will cause an exception [S1, S2].
*   **Network Connectivity**: While individual lines in a voxelized curve network may be 6-connected, the entire network may not be globally 6-connected without extra measures [S1].
*   **Efficiency**: Iterating over all triangles for every voxel can lead to inefficiency when it comes to a large mesh object such as a TIN [S2].
*   **Distance Calculation**: The proximity filter relies on `DistanceTo(Surface)` [S2].

## Subtopics

### Topological Voxelization
Voxelization of 0D manifold inputs (points) [S2]. The algorithm extends the topological approach by defining a 3D intersection target (the voxel volume itself) dual to the 0D point [S2]. A voxel is included if the point lies within the voxel volume [S2]. For a 0D input ($k=0$) in 3D space ($n=3$), the intersection target dimension is $n-k = 3$ [S2].

## Operating characteristics
*   **Strengths**: Guarantees topological connectivity (6 or 26) of the resulting voxel set [S2]. Mathematically rigorous based on Poincaré duality [S2].
*   **Limitations**: Can lead to inefficiency when it comes to a large mesh object such as a TIN [S2]. The resulting voxel set may not be globally connected (e.g., 6-connected) even if local connectivity is enforced [S1].
*   **When to Use**: When topological connectivity of the voxelized surface is critical [S1, S2].
*   **When Not to Use**: When the input is not a manifold surface (e.g., points, curves require different targets) [S2].

## Background
Topological voxelization is based on the mathematical framework established by Laine [1], who proved that desired connectivity levels (6 or 26) can be achieved using "intersection targets" derived from Poincaré duality [S2]. The algorithm for surfaces (2D inputs) was implemented and described in "Voxelization Algorithms for Geospatial Applications" [S1, S2]. The method is particularly relevant for geospatial applications involving TINs and terrain models [S1, S2].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
