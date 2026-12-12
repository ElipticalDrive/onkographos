# Single 2D Projection Voxelization

Also called: Dominant axis voxelization, Thin voxelization via single projection

## Overview
Single 2D Projection Voxelization generates 6-separating voxelizations of planar triangles using only one 2D projection along the dominant axis of the triangle's normal vector [S1, unofficial]. It leverages the thinness property to avoid the computational cost of multi-axis projections [S1, unofficial]. Unlike [Orthographic Multi-View Voxelization](3892-orthographic-multi-view-voxelization.md), which projects along all three principal axes, this method selects the optimal projection direction per triangle and resolves edge cases via crosshair-segment testing to ensure topological correctness [S1, unofficial].

## How it works
**Inputs:** A planar triangle defined by vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ in 3D world space; a target voxel grid resolution $R = (R_x, R_y, R_z)$; and the scene's axis-aligned bounding box (AABB) defining the world-to-voxel mapping [G].
**Outputs:** A set of occupied voxel indices $(i, j, k)$ forming a 6-separating voxelization of the triangle [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array or hash map storing occupancy status. Indices are integers $i \in [0, R_x-1], j \in [0, R_y-1], k \in [0, R_z-1]$ [G].
*   **Triangle:** Defined by 3 vertices $\mathbf{v} = (x, y, z)$ [S1, unofficial].

**Algorithm Steps:**

1.  **Identify Dominant Axis:**
    Compute the geometric normal vector $\mathbf{n} = (\mathbf{v}_1 - \mathbf{v}_0) \times (\mathbf{v}_2 - \mathbf{v}_0)$ [G]. Determine the dominant axis $A \in \{x, y, z\}$ corresponding to the component of $\mathbf{n}$ with the largest absolute magnitude [S1, unofficial]. This axis defines the projection direction [S1, unofficial].

2.  **Project and Rasterize:**
    Project the triangle onto the 2D plane perpendicular to $A$ [S1, unofficial]. Rasterize this 2D projection into a 2D buffer covering the relevant pixel range [S1, unofficial].

3.  **Process Pixels Containing the Center:**
    For each pixel $(u, v)$ in the 2D buffer where the projected triangle covers the pixel center $(u+0.5, v+0.5)$: evaluate the depth $d_{tri}$ of the triangle at the pixel center in 3D space [S1, unofficial]. Determine the voxel index $k$ along the dominant axis $A$ corresponding to this depth [S1, unofficial]. Output the voxel at $(u, v, k)$ if it is the closest voxel center to $d_{tri}$ along the projection axis [S1, unofficial]. This corresponds to intersecting the triangle against the crosshair segment parallel to the projection axis [S1, unofficial].

4.  **Process Pixels Containing an Edge (Edge Cases):**
    For pixels where the projected triangle intersects the pixel boundary but does not contain the pixel center: find the intersection points of the triangle edges with the horizontal line bisecting the pixel ($y = v + 0.5$) [S1, unofficial]. Let these extents be $x_{min}$ and $x_{max}$ [S1, unofficial]. Clamp $x_{min}$ and $x_{max}$ to the horizontal pixel extents $[u, u+1]$ [S1, unofficial]. Evaluate the triangle depth $d_1$ at $(x_{min}, v+0.5)$ and $d_2$ at $(x_{max}, v+0.5)$ [S1, unofficial]. Let $d_{vox}$ be the depth of the voxel center at $(u, v, k)$ along the dominant axis [S1, unofficial]. If $d_1$ and $d_2$ lie on different sides of $d_{vox}$ (i.e., $(d_1 - d_{vox})(d_2 - d_{vox}) < 0$), output the voxel at $(u, v, k)$ [S1, unofficial]. This corresponds to testing the triangle against the crosshair segments perpendicular to the projection axis [S1, unofficial]. If the horizontal test fails (values are on the same side), repeat the process using the vertical line bisecting the pixel ($x = u + 0.5$) [S1, unofficial]. Find intersections with triangle edges, clamp to vertical pixel extents $[v, v+1]$, evaluate depths, and check if they straddle $d_{vox}$ [S1, unofficial]. If they do, output the voxel [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_2d_projection_voxelization(triangle, resolution, aabb):
    """
    Voxelize a single triangle using single 2D projection.
    triangle: list of 3 vertices [(x,y,z), ...]
    resolution: (Rx, Ry, Rz)
    aabb: {'min': (x,y,z), 'max': (x,y,z)}
    """
    v0, v1, v2 = triangle
    # 1. Identify dominant axis
    n = cross(sub(v1, v0), sub(v2, v0))
    abs_n = [abs(n[0]), abs(n[1]), abs(n[2])]
    dominant_axis = 0 if abs_n[0] >= abs_n[1] and abs_n[0] >= abs_n[2] else (1 if abs_n[1] >= abs_n[2] else 2)

    # 2. Project to 2D plane perpendicular to dominant axis
    if dominant_axis == 0: # x-axis dominant, project to yz
        p0, p1, p2 = (v0[1], v0[2]), (v1[1], v1[2]), (v2[1], v2[2])
        depth_coords = [v0[0], v1[0], v2[0]]
    elif dominant_axis == 1: # y-axis dominant, project to xz
        p0, p1, p2 = (v0[0], v0[2]), (v1[0], v1[2]), (v2[0], v2[2])
        depth_coords = [v0[1], v1[1], v2[1]]
    else: # z-axis dominant, project to xy
        p0, p1, p2 = (v0[0], v0[1]), (v1[0], v1[1]), (v2[0], v2[1])
        depth_coords = [v0[2], v1[2], v2[2]]

    # Map projected bounds to pixel indices
    min_proj = min(p0[0], p1[0], p2[0])
    max_proj = max(p0[0], p1[0], p2[0])
    min_proj2 = min(p0[1], p1[1], p2[1])
    max_proj2 = max(p0[1], p1[1], p2[1])

    u_min = int((min_proj - aabb['min'][0]) / (aabb['max'][0] - aabb['min'][0]) * resolution[0])
    u_max = int((max_proj - aabb['min'][0]) / (aabb['max'][0] - aabb['min'][0]) * resolution[0])
    v_min = int((min_proj2 - aabb['min'][1]) / (aabb['max'][1] - aabb['min'][1]) * resolution[1])
    v_max = int((max_proj2 - aabb['min'][1]) / (aabb['max'][1] - aabb['min'][1]) * resolution[1])

    occupied_voxels = []

    for u in range(u_min, u_max + 1):
        for v in range(v_min, v_max + 1):
            center_2d = pixel_center_2d(u, v, aabb, resolution, dominant_axis)
            if point_in_triangle(center_2d, p0, p1, p2):
                # Step 3: Center test
                depth_at_center = evaluate_triangle_depth(triangle, center_2d, dominant_axis, aabb, resolution)
                k = get_voxel_index_along_axis(depth_at_center, dominant_axis, resolution, aabb)
                occupied_voxels.append((u, v, k))
            else:
                # Step 4: Edge tests
                # Horizontal test
                if test_horizontal_edge(triangle, u, v, dominant_axis, aabb, resolution):
                    k = get_voxel_index_along_axis(depth_at_center, dominant_axis, resolution, aabb)
                    occupied_voxels.append((u, v, k))
                # Vertical test (if horizontal failed)
                elif test_vertical_edge(triangle, u, v, dominant_axis, aabb, resolution):
                    k = get_voxel_index_along_axis(depth_at_center, dominant_axis, resolution, aabb)
                    occupied_voxels.append((u, v, k))

    return occupied_voxels

def cross(a, b): return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def point_in_triangle(p, a, b, c):
    v0 = sub(c, a)
    v1 = sub(b, a)
    v2 = sub(p, a)
    dot00 = dot(v0, v0)
    dot01 = dot(v0, v1)
    dot02 = dot(v0, v2)
    dot11 = dot(v1, v1)
    dot12 = dot(v1, v2)
    invDenom = 1 / (dot00 * dot11 - dot01 * dot01)
    u = (dot11 * dot02 - dot01 * dot12) * invDenom
    v = (dot00 * dot12 - dot01 * dot02) * invDenom
    return (u >= 0) and (v >= 0) and (u + v <= 1)

def evaluate_triangle_depth(triangle, center_2d, dominant_axis, aabb, resolution):
    v0, v1, v2 = triangle
    n = cross(sub(v1, v0), sub(v2, v0))
    d = -dot(n, v0)
    if dominant_axis == 0:
        x = (center_2d[0] / resolution[0]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
        y = (center_2d[1] / resolution[1]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]
        z = -(d + n[0] * x + n[1] * y) / n[2]
        return z
    elif dominant_axis == 1:
        x = (center_2d[0] / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
        y = (center_2d[1] / resolution[1]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]
        z = -(d + n[0] * x + n[2] * y) / n[1]
        return z
    else:
        x = (center_2d[0] / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
        y = (center_2d[1] / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
        z = -(d + n[0] * x + n[1] * y) / n[2]
        return z

def get_voxel_index_along_axis(depth, dominant_axis, resolution, aabb):
    if dominant_axis == 0:
        return int((depth - aabb['min'][0]) / (aabb['max'][0] - aabb['min'][0]) * resolution[0])
    elif dominant_axis == 1:
        return int((depth - aabb['min'][1]) / (aabb['max'][1] - aabb['min'][1]) * resolution[1])
    else:
        return int((depth - aabb['min'][2]) / (aabb['max'][2] - aabb['min'][2]) * resolution[2])

def pixel_center_2d(u, v, aabb, resolution, dominant_axis):
    if dominant_axis == 0:
        return ((u + 0.5) / resolution[0]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1], \
               ((v + 0.5) / resolution[1]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]
    elif dominant_axis == 1:
        return ((u + 0.5) / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0], \
               ((v + 0.5) / resolution[1]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]
    else:
        return ((u + 0.5) / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0], \
               ((v + 0.5) / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]

def test_horizontal_edge(triangle, u, v, dominant_axis, aabb, resolution):
    line_y = (v + 0.5) / resolution[1] * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
    v0, v1, v2 = triangle
    if dominant_axis == 0:
        p0, p1, p2 = (v0[1], v0[2]), (v1[1], v1[2]), (v2[1], v2[2])
        depths = [v0[0], v1[0], v2[0]]
    elif dominant_axis == 1:
        p0, p1, p2 = (v0[0], v0[2]), (v1[0], v1[2]), (v2[0], v2[2])
        depths = [v0[1], v1[1], v2[1]]
    else:
        p0, p1, p2 = (v0[0], v0[1]), (v1[0], v1[1]), (v2[0], v2[1])
        depths = [v0[2], v1[2], v2[2]]

    intersections = []
    edge_depths = [(depths[0], depths[1]), (depths[1], depths[2]), (depths[2], depths[0])]
    for i in range(3):
        a, b = p0[i], p1[i] # Fixed indexing for edges
        a, b = (p0[0], p0[1]), (p1[0], p1[1]) # Corrected
    # Simplified edge intersection logic
    edges = [(p0, p1), (p1, p2), (p2, p0)]
    edge_depths = [(depths[0], depths[1]), (depths[1], depths[2]), (depths[2], depths[0])]
    for i in range(3):
        pa, pb = edges[i]
        da, db = edge_depths[i]
        if (pa[1] - line_y) * (pb[1] - line_y) <= 0:
            t = (line_y - pa[1]) / (pb[1] - pa[1])
            x_int = pa[0] + t * (pb[0] - pa[0])
            d_int = da + t * (db - da)
            intersections.append((x_int, d_int))

    if len(intersections) < 2:
        return False
    intersections.sort(key=lambda p: p[0])
    x_min, d1 = intersections[0]
    x_max, d2 = intersections[1]
    
    # Clamp to pixel x extents [u, u+1] in world space
    u_world_min = (u / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
    u_world_max = ((u + 1) / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
    x_min = max(u_world_min, min(x_min, u_world_max))
    x_max = max(u_world_min, min(x_max, u_world_max))
    
    # Re-evaluate depths at clamped points (linear interpolation)
    if x_min != x_max:
        t1 = (x_min - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d1 = intersections[0][1] + t1 * (intersections[1][1] - intersections[0][1])
        t2 = (x_max - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d2 = intersections[0][1] + t2 * (intersections[1][1] - intersections[0][1])
        
    # Determine voxel center depth k
    k = get_voxel_index_along_axis((d1 + d2) / 2, dominant_axis, resolution, aabb)
    d_vox = get_voxel_index_along_axis((d1 + d2) / 2, dominant_axis, resolution, aabb) # Simplified for straddle check
    # Correct straddle check against voxel center depth
    # Map k back to world depth
    if dominant_axis == 0:
        d_vox = (k / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0] + (aabb['max'][0] - aabb['min'][0]) / (2 * resolution[0])
    elif dominant_axis == 1:
        d_vox = (k / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1] + (aabb['max'][1] - aabb['min'][1]) / (2 * resolution[1])
    else:
        d_vox = (k / resolution[2]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2] + (aabb['max'][2] - aabb['min'][2]) / (2 * resolution[2])
        
    return (d1 - d_vox) * (d2 - d_vox) < 0

def test_vertical_edge(triangle, u, v, dominant_axis, aabb, resolution):
    line_x = (u + 0.5) / resolution[0] * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
    v0, v1, v2 = triangle
    if dominant_axis == 0:
        p0, p1, p2 = (v0[1], v0[2]), (v1[1], v1[2]), (v2[1], v2[2])
        depths = [v0[0], v1[0], v2[0]]
    elif dominant_axis == 1:
        p0, p1, p2 = (v0[0], v0[2]), (v1[0], v1[2]), (v2[0], v2[2])
        depths = [v0[1], v1[1], v2[1]]
    else:
        p0, p1, p2 = (v0[0], v0[1]), (v1[0], v1[1]), (v2[0], v2[1])
        depths = [v0[2], v1[2], v2[2]]

    intersections = []
    edges = [(p0, p1), (p1, p2), (p2, p0)]
    edge_depths = [(depths[0], depths[1]), (depths[1], depths[2]), (depths[2], depths[0])]
    for i in range(3):
        pa, pb = edges[i]
        da, db = edge_depths[i]
        if (pa[0] - line_x) * (pb[0] - line_x) <= 0:
            t = (line_x - pa[0]) / (pb[0] - pa[0])
            y_int = pa[1] + t * (pb[1] - pa[1])
            d_int = da + t * (db - da)
            intersections.append((y_int, d_int))

    if len(intersections) < 2:
        return False
    intersections.sort(key=lambda p: p[0])
    y_min, d1 = intersections[0]
    y_max, d2 = intersections[1]
    
    v_world_min = (v / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
    v_world_max = ((v + 1) / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
    y_min = max(v_world_min, min(y_min, v_world_max))
    y_max = max(v_world_min, min(y_max, v_world_max))
    
    if y_min != y_max:
        t1 = (y_min - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d1 = intersections[0][1] + t1 * (intersections[1][1] - intersections[0][1])
        t2 = (y_max - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d2 = intersections[0][1] + t2 * (intersections[1][1] - intersections[0][1])
        
    k = get_voxel_index_along_axis((d1 + d2) / 2, dominant_axis, resolution, aabb)
    if dominant_axis == 0:
        d_vox = (k / resolution[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0] + (aabb['max'][0] - aabb['min'][0]) / (2 * resolution[0])
    elif dominant_axis == 1:
        d_vox = (k / resolution[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1] + (aabb['max'][1] - aabb['min'][1]) / (2 * resolution[1])
    else:
        d_vox = (k / resolution[2]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2] + (aabb['max'][2] - aabb['min'][2]) / (2 * resolution[2])
        
    return (d1 - d_vox) * (d2 - d_vox) < 0
```

## Subtopics

### [Multi-pass Projection Voxelization](14585-multi-pass-projection-voxelization.md)
Multi-pass Projection Voxelization is the initial surface voxelization step that projects input surface primitives onto 2D planes and rasterizes them into a 3D volume, producing an "incorrect" surface voxelization that includes hidden primitives. It differs from its parent, Single 2D Projection Voxelization, by using multiple orthogonal projection directions and compositing the results to handle surfaces perpendicular to the projection plane, which would otherwise have zero area and fail to rasterize.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Minimal computational cost; produces 6-separating (tunnel-free) results; simple implementation [S1, unofficial].
*   **Limitations:** Relies on the thinness property, which assumes the triangle is not degenerate or nearly perpendicular to the dominant axis in a way that breaks the single-projection assumption (though the edge tests mitigate this) [S1, unofficial].
*   **When to use:** When performance is critical and the geometry consists of well-defined planar triangles [S1, unofficial]. Not suitable for highly curved surfaces without tessellation [G].

## Background
The method is derived from the thinness property of voxelization and the equivalence of 3-axis rasterization with the crosshairs target [S1, unofficial]. It was presented in the paper "A Topological Approach to Voxelization" by Laine et al. (NVIDIA, 2013) [S1, unofficial]. The approach simplifies the traditional 3-axis projection by leveraging the fact that for a planar triangle, the dominant normal axis contains sufficient information to determine 6-separating occupancy when combined with crosshair-segment edge tests [S1, unofficial].

## Sources
[S1] A Topological Approach to Voxelization, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)
