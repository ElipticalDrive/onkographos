# Curve Voxelization

Also called: 1D Input Voxelization, 1D inputs, 2D targets, Line Segment Voxelization, voxelizeCurve

## Overview
Curve Voxelization maps 1D geometric inputs (curves, polylines, or line segments) into a 3D voxel grid while guaranteeing specific topological connectivity (6-connected or 26-connected) in the output [S2]. It solves the problem of preserving the continuity of thin features in discrete volumetric representations, ensuring that adjacent voxels in the result are connected via faces (6-connectivity) or faces and edges/corners (26-connectivity) without gaps [S1, S2]. It sets itself apart from standard rasterization methods like [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md) by using **Intersection Targets**—geometric primitives dual to the input dimension—to determine voxel occupancy, rather than simple distance thresholds or ray-casting against voxel boundaries [S1, S2].

## How it works
The method relies on the principle of **Topological Voxelization**, which uses Poincaré Duality to define "Intersection Targets" inside each candidate voxel [S1, S3]. For a 1D input ($k=1$) embedded in 3D space ($n=3$), the intersection target dimension is $n-k = 2$, meaning the target is a 2D feature (faces or planes) within the 3D voxel space [S3].

### Inputs and Outputs
*   **Input**:
    *   `curves`: A list of 1D geometric objects (curves, polylines, or line segments) [S1, S2].
    *   `connectivity`: An integer specifying the desired adjacency level: `6` or `26` [S1, S2].
    *   `vSize`: A 3D vector `[sx, sy, sz]` defining the dimensions of a single voxel [S2].
*   **Output**:
    *   `voxels`: A list of 3D points representing the centers of occupied voxels [S1, S2].

### Data Structures
*   **Voxel Point**: A 3D coordinate $(x, y, z)$ representing the center of a voxel [G].
*   **Bounding Box (BBox)**: Defined by minimum and maximum coordinates $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ [G].
*   **Intersection Target**: A geometric mesh (list of triangles) defined relative to a voxel center and size [S1].

### Algorithm Steps

1.  **Initialization**:
    For each curve in `curves`:
    a. Compute the axis-aligned bounding box ($RBBox$) of the curve in $\mathbb{R}^3$ [S1, S2].
    b. Define the voxel size vector $vSize = [sx, sy, sz]$ [S2].
    c. Convert the real-world bounding box to a zero-based integer grid bounding box ($ZBBox$) aligned with the voxel grid using `RBBox_to_ZBBox(RBBox, vSize)` [S1, S2].
    d. Generate a list of all voxel center points (`VoxelPoints`) within $ZBBox$ using `BBoxToVoxels(ZBBox, vSize)` [S2].

2.  **Filtering (Candidate Selection)**:
    Filter `VoxelPoints` to keep only those "near" the curve [S2]. A voxel point $P$ is considered near if its Euclidean distance to the curve is less than half the length of the voxel diagonal:
    $$ |P - \text{Curve}| < \frac{|vSize|}{2} $$
    where $|vSize| = \sqrt{sx^2 + sy^2 + sz^2}$ [S1, S2]. Let the resulting list be `near_voxel_points` [S2].

3.  **Intersection Testing**:
    Define `voxels` as a list of 3D points [S1, S2].
    For each `voxel_point` in `near_voxel_points`:
    a. **Construct Intersection Target**:
       Based on the `connectivity` parameter, construct a specific geometric target inside the voxel centered at `voxel_point` [S1, S2]:
       *   If `connectivity == 6`: Create the **1D_6_intersectionTarget**. This consists of the **6 faces** of the voxel cube [S1, S2].
       *   If `connectivity == 26`: Create the **1D_26_intersectionTarget**. This consists of **3 plane faces** cutting the voxel in half along the X, Y, and Z axes, meeting at the voxel center (forming a 3D crosshair structure) [S1, S2].
       *   If `connectivity` is neither 6 nor 26, throw an exception [S1, S2].
    b. **Check Intersection**:
       Test if the input `curve` intersects the constructed `intersectionTarget` [S2]. The curve is approximated as a polyline of line segments for this test [S2]. The intersection test `TriangleIntersectLine` checks if the line segment intersects any triangle in the target mesh using barycentric coordinates [S2].
    c. **Add to Output**:
       If an intersection is detected, add `voxel_point` to `voxels` [S1, S2].

4.  **Return**:
    Return the `voxels` list [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelizeCurve(curves, connectivity, sx, sy, sz):
    """
    Voxelize 1D curves into a 3D grid with guaranteed connectivity.
    
    Args:
        curves: List of curve objects (each must support .get_bounding_box() and .get_segments()).
        connectivity: Integer, 6 or 26.
        sx, sy, sz: Floats, voxel dimensions.
        
    Returns:
        List of 3D points (centers of occupied voxels).
    """
    voxels = []
    vSize = [sx, sy, sz]
    vSize_norm = math.sqrt(sx**2 + sy**2 + sz**2)
    half_diag = vSize_norm / 2.0

    for curve in curves:
        # 1. Bounding Box Setup
        rbbox = curve.get_bounding_box() # Returns (min_x, min_y, min_z, max_x, max_y, max_z)
        
        # Convert Real BBox to Zero-based Grid BBox
        zbbox_min = [math.floor(rbbox[i] / vSize[i]) for i in range(3)]
        zbbox_max = [math.ceil(rbbox[i+3] / vSize[i]) for i in range(3)]
        
        # 2. Generate Candidate Voxels
        voxel_points = BBoxToVoxels(zbbox_min, zbbox_max, vSize)
        
        # 3. Filter by Distance
        near_voxel_points = []
        curve_segments = curve.get_segments()
        for p in voxel_points:
            dist = point_to_curve_distance(p, curve_segments)
            if dist < half_diag:
                near_voxel_points.append(p)
        
        # 4. Intersection Testing
        for p in near_voxel_points:
            # Construct Intersection Target
            if connectivity == 6:
                target = create_1d_6_intersection_target(p, vSize)
            elif connectivity == 26:
                target = create_1d_26_intersection_target(p, vSize)
            else:
                raise ValueError("Connectivity must be 6 or 26")
            
            # Check Intersection
            if TriangleIntersectLine(target, curve_segments):
                voxels.append(p)
                
    return voxels

def BBoxToVoxels(min_idx, max_idx, vSize):
    """Generates voxel center points within a zero-based grid bounding box."""
    points = []
    for ix in range(min_idx[0], max_idx[0] + 1):
        for iy in range(min_idx[1], max_idx[1] + 1):
            for iz in range(min_idx[2], max_idx[2] + 1):
                points.append([ix * vSize[0], iy * vSize[1], iz * vSize[2]])
    return points

def point_to_curve_distance(p, segments):
    """Computes minimum distance from point p to a list of line segments."""
    min_dist = float('inf')
    for p0, p1 in segments:
        dx, dy, dz = p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]
        px, py, pz = p[0]-p0[0], p[1]-p0[1], p[2]-p0[2]
        len_sq = dx*dx + dy*dy + dz*dz
        if len_sq == 0:
            dist_sq = px*px + py*py + pz*pz
        else:
            t = max(0.0, min(1.0, (px*dx + py*dy + pz*dz) / len_sq))
            closest = [p0[0] + t*dx, p0[1] + t*dy, p0[2] + t*dz]
            dist_sq = (p[0]-closest[0])**2 + (p[1]-closest[1])**2 + (p[2]-closest[2])**2
        if dist_sq < min_dist:
            min_dist = dist_sq
    return math.sqrt(min_dist)

def create_1d_6_intersection_target(center, vSize):
    """Returns a mesh of 12 triangles representing the 6 faces of the voxel cube."""
    sx, sy, sz = vSize
    cx, cy, cz = center
    corners = [
        [cx - sx/2, cy - sy/2, cz - sz/2], [cx + sx/2, cy - sy/2, cz - sz/2],
        [cx + sx/2, cy + sy/2, cz - sz/2], [cx - sx/2, cy + sy/2, cz - sz/2],
        [cx - sx/2, cy - sy/2, cz + sz/2], [cx + sx/2, cy - sy/2, cz + sz/2],
        [cx + sx/2, cy + sy/2, cz + sz/2], [cx - sx/2, cy + sy/2, cz + sz/2]
    ]
    triangles = [
        [corners[0], corners[3], corners[4]], [corners[3], corners[7], corners[4]],
        [corners[1], corners[2], corners[5]], [corners[2], corners[6], corners[5]],
        [corners[0], corners[1], corners[4]], [corners[1], corners[5], corners[4]],
        [corners[3], corners[2], corners[7]], [corners[2], corners[6], corners[7]],
        [corners[0], corners[1], corners[3]], [corners[1], corners[2], corners[3]],
        [corners[4], corners[5], corners[7]], [corners[5], corners[6], corners[7]]
    ]
    return triangles

def create_1d_26_intersection_target(center, vSize):
    """Returns a mesh representing 3 plane faces cutting the voxel in halves along X, Y, Z axes."""
    sx, sy, sz = vSize
    cx, cy, cz = center
    tri_x1 = [[cx, cy - sy/2, cz - sz/2], [cx, cy + sy/2, cz - sz/2], [cx, cy + sy/2, cz + sz/2]]
    tri_x2 = [[cx, cy - sy/2, cz - sz/2], [cx, cy + sy/2, cz + sz/2], [cx, cy - sy/2, cz + sz/2]]
    tri_y1 = [[cx - sx/2, cy, cz - sz/2], [cx + sx/2, cy, cz - sz/2], [cx + sx/2, cy, cz + sz/2]]
    tri_y2 = [[cx - sx/2, cy, cz - sz/2], [cx + sx/2, cy, cz + sz/2], [cx - sx/2, cy, cz + sz/2]]
    tri_z1 = [[cx - sx/2, cy - sy/2, cz], [cx + sx/2, cy - sy/2, cz], [cx + sx/2, cy + sy/2, cz]]
    tri_z2 = [[cx - sx/2, cy - sy/2, cz], [cx + sx/2, cy + sy/2, cz], [cx - sx/2, cy + sy/2, cz]]
    return tri_x1 + tri_x2 + tri_y1 + tri_y2 + tri_z1 + tri_z2

def TriangleIntersectLine(triangles, segments):
    """Checks if any line segment intersects any triangle in the list."""
    for seg in segments:
        p0, p1 = seg
        d = [p1[i]-p0[i] for i in range(3)]
        for tri in triangles:
            if line_intersects_triangle(p0, d, tri):
                return True
    return False

def line_intersects_triangle(p0, d, tri):
    """Standard line-triangle intersection using barycentric coordinates (Möller–Trumbore)."""
    v0, v1, v2 = tri
    e1 = [v1[i]-v0[i] for i in range(3)]
    e2 = [v2[i]-v0[i] for i in range(3)]
    h = [d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]]
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if -1e-8 < a < 1e-8:
        return False
    f = 1.0 / a
    s = [p0[i]-v0[i] for i in range(3)]
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0:
        return False
    q = [s[1]*e1[2]-s[2]*e1[1], s[2]*e1[0]-s[0]*e1[2], s[0]*e1[1]-s[1]*e1[0]]
    v = f * (d[0]*q[0] + d[1]*q[1] + d[2]*q[2])
    if v < 0.0 or u + v > 1.0:
        return False
    return True
```

### Parameters and Typical Values
*   **connectivity**: `6` (face-adjacent) or `26` (face/edge/corner-adjacent). No other values are supported [S1, S2].
*   **vSize**: Determines resolution. Smaller values increase accuracy but also computational cost [G].
*   **Distance Threshold**: Half the voxel diagonal ($|vSize|/2$) is used as the initial filter [S1, S2].

### Edge Cases and Pitfalls
*   **Invalid Connectivity**: If `connectivity` is not 6 or 26, the algorithm throws an exception [S1, S2].
*   **Curve Approximation**: The intersection test `TriangleIntersectLine` requires the curve to be decomposed into line segments (polylines) [S2].
*   **Precision**: Floating-point precision in distance calculations and intersection tests can lead to gaps or spurious voxels [G].

## Subtopics

### [1D_6_intersectionTarget](23476-1d-6-intersectiontarget.md)
Generates a 3D mesh geometry used as an intersection target within each candidate voxel during the voxelization of 1D inputs. Its primary purpose is to guarantee 6-connectivity (face-adjacency) in the resulting voxel set by ensuring that any curve passing through a voxel intersects this internal mesh. Unlike the cube outline target, which traces the voxel edges, this method uses a diagonal mesh structure composed of triangles to determine intersection. Choose it when strict face-connectedness is required for curve voxelization.

### [2D_26_intersectionTarget](23483-2d-26-intersectiontarget.md)
Generates a geometric intersection test primitive for voxelizing 2D surfaces into a 3D voxel grid with 26-connectivity. It constructs a line array consisting of three axis-aligned lines passing through the voxel center and connecting opposite face centers. This differs from the [2D 6-Connected Intersection Target](23484-2d-6-connected-intersection-target.md), which uses the voxel's face outlines, by providing a simpler cross-shaped target that still enforces 26-connectivity for surface voxelization. Choose it when voxelizing 2D surfaces and 26-connectivity is desired.

### [2D 6-Connected Intersection Target](23484-2d-6-connected-intersection-target.md)
Creates a 2D intersection target (line array) for a single voxel to ensure 6-connectivity using diagonal lines. It consists of the four space diagonals of the voxel cube, connecting opposite corners. Unlike the outline target method which uses the 12 edges of the cube, this method uses only 4 internal diagonals. Choose it when a minimal set of intersection lines is required to guarantee that a 2D input intersects the voxel in a manner consistent with 6-connectivity, while reducing the number of intersection tests compared to the outline target.

## Operating characteristics
*   **Time Complexity**: $O(N \cdot M)$, where $N$ is the number of voxels in the bounding box and $M$ is the number of line segments in the curve approximation [G]. The distance filter reduces $N$ to "near" voxels [G].
*   **Memory Complexity**: $O(N)$ to store the voxel points and intersection targets [G].
*   **Performance**: Iterating over objects is more efficient than filling the whole space, though large meshes like TINs require decomposition into primitives [S1, S2].
*   **Strengths**: Guarantees topological connectivity (6 or 26) and produces results that are mathematically proven to be "minimally thin" [S1, S2].
*   **Limitations**: Requires curve tessellation into line segments for the intersection test [S2].
*   **When to use**: Use when preserving the topological continuity of thin 1D features in a discrete volume is critical.
*   **When not to use**: Avoid when performance is prioritized over strict topological guarantees, or when inputs are not easily decomposable into line segments.

## Background
The method is based on **Topological Voxelization**, introduced by Laine [1], which uses Poincaré Duality to define intersection targets [S1, S3]. The specific implementation for 1D inputs (curves) was detailed in [S1, S2]. The approach ensures that the raster output preserves the topological properties of the vector input [S2]. The method is applied in geospatial applications and terrain modeling, where continuous line features must be accurately represented in discrete voxel grids [S1, S2].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S3] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
