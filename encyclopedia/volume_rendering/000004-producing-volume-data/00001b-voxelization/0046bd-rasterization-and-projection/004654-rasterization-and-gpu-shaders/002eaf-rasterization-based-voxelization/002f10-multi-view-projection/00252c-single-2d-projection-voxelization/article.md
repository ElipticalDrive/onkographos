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
    For pixels where the projected triangle intersects the pixel boundary but does not contain the pixel center: find the intersection points of the triangle edges with the horizontal line bisecting the pixel ($y = v + 0.5$) [S1, unofficial]. Clamp these intersection points to the horizontal pixel extents $[u, u+1]$ [S1, unofficial]. Evaluate the triangle depth at these two clamped points [S1, unofficial]. Let $d_{vox}$ be the depth of the voxel center at $(u, v, k)$ along the dominant axis [S1, unofficial]. If the evaluated depths lie on different sides of $d_{vox}$ (i.e., $(d_1 - d_{vox})(d_2 - d_{vox}) < 0$), output the voxel at $(u, v, k)$ [S1, unofficial]. This corresponds to testing the triangle against the crosshair segments perpendicular to the projection axis [S1, unofficial]. If the horizontal test fails (values not on different sides), repeat the test for the vertical direction (vertical line bisecting the pixel, $x = u + 0.5$) [S1, unofficial].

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
    n = cross(sub(v1, v0), sub(v2, v0))
    d_plane = -dot(n, v0)
    
    abs_n = [abs(n[0]), abs(n[1]), abs(n[2])]
    dom = 0 if abs_n[0] >= abs_n[1] and abs_n[0] >= abs_n[2] else (1 if abs_n[1] >= abs_n[2] else 2)
    
    # Project to 2D plane perpendicular to dominant axis
    if dom == 0: p0, p1, p2 = (v0[1], v0[2]), (v1[1], v1[2]), (v2[1], v2[2]); depths = [v0[0], v1[0], v2[0]]
    elif dom == 1: p0, p1, p2 = (v0[0], v0[2]), (v1[0], v1[2]), (v2[0], v2[2]); depths = [v0[1], v1[1], v2[1]]
    else: p0, p1, p2 = (v0[0], v0[1]), (v1[0], v1[1]), (v2[0], v2[1]); depths = [v0[2], v1[2], v2[2]]
    
    # Bounding box in pixel coordinates
    min_p = [min(p0[0], p1[0], p2[0]), min(p0[1], p1[1], p2[1])]
    max_p = [max(p0[0], p1[0], p2[0]), max(p0[1], p1[1], p2[1])]
    u_min, u_max = int(min_p[0]), int(max_p[0])
    v_min, v_max = int(min_p[1]), int(max_p[1])
    
    occupied = []
    for u in range(u_min, u_max + 1):
        for v in range(v_min, v_max + 1):
            center_2d = (u + 0.5, v + 0.5)
            if point_in_triangle(center_2d, p0, p1, p2):
                # Step 3: Center test
                pt_world = pixel_to_world_2d(center_2d, dom, aabb, resolution)
                depth_c = solve_depth(pt_world, dom, n, d_plane)
                k = voxel_index(depth_c, dom, resolution, aabb)
                occupied.append((u, v, k))
            else:
                # Step 4: Edge tests
                if test_edge(triangle, dom, n, d_plane, aabb, resolution, u, v, p0, p1, p2, depths, horizontal=True):
                    pt_world = pixel_to_world_2d(center_2d, dom, aabb, resolution)
                    depth_c = solve_depth(pt_world, dom, n, d_plane)
                    k = voxel_index(depth_c, dom, resolution, aabb)
                    occupied.append((u, v, k))
                elif test_edge(triangle, dom, n, d_plane, aabb, resolution, u, v, p0, p1, p2, depths, horizontal=False):
                    pt_world = pixel_to_world_2d(center_2d, dom, aabb, resolution)
                    depth_c = solve_depth(pt_world, dom, n, d_plane)
                    k = voxel_index(depth_c, dom, resolution, aabb)
                    occupied.append((u, v, k))
    return occupied

def cross(a, b): return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def point_in_triangle(p, a, b, c):
    v0 = sub(c, a); v1 = sub(b, a); v2 = sub(p, a)
    dot00 = dot(v0, v0); dot01 = dot(v0, v1); dot02 = dot(v0, v2)
    dot11 = dot(v1, v1); dot12 = dot(v1, v2)
    invDenom = 1 / (dot00 * dot11 - dot01 * dot01)
    u = (dot11 * dot02 - dot01 * dot12) * invDenom
    v = (dot00 * dot12 - dot01 * dot02) * invDenom
    return (u >= 0) and (v >= 0) and (u + v <= 1)

def pixel_to_world_2d(uv, dom, aabb, res):
    x = (uv[0] / res[0]) * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
    y = (uv[1] / res[1]) * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
    z = (uv[2] / res[2]) * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]
    if dom == 0: return (0, y, z)
    elif dom == 1: return (x, 0, z)
    else: return (x, y, 0)

def solve_depth(pt, dom, n, d):
    if dom == 0: return -(n[1]*pt[1] + n[2]*pt[2] + d) / n[0]
    elif dom == 1: return -(n[0]*pt[0] + n[2]*pt[2] + d) / n[1]
    else: return -(n[0]*pt[0] + n[1]*pt[1] + d) / n[2]

def voxel_index(depth, dom, res, aabb):
    if dom == 0: return int((depth - aabb['min'][0]) / (aabb['max'][0] - aabb['min'][0]) * res[0])
    elif dom == 1: return int((depth - aabb['min'][1]) / (aabb['max'][1] - aabb['min'][1]) * res[1])
    else: return int((depth - aabb['min'][2]) / (aabb['max'][2] - aabb['min'][2]) * res[2])

def voxel_center_depth(k, dom, res, aabb):
    if dom == 0: return (k + 0.5) / res[0] * (aabb['max'][0] - aabb['min'][0]) + aabb['min'][0]
    elif dom == 1: return (k + 0.5) / res[1] * (aabb['max'][1] - aabb['min'][1]) + aabb['min'][1]
    else: return (k + 0.5) / res[2] * (aabb['max'][2] - aabb['min'][2]) + aabb['min'][2]

def test_edge(triangle, dom, n, d_plane, aabb, res, u, v, p0, p1, p2, depths, horizontal):
    if horizontal:
        line_coord = v + 0.5; clamp_min, clamp_max = u, u + 1; coord_idx, other_idx = 1, 0
    else:
        line_coord = u + 0.5; clamp_min, clamp_max = v, v + 1; coord_idx, other_idx = 0, 1
        
    intersections = []
    edges = [(p0, p1, depths[0], depths[1]), (p1, p2, depths[1], depths[2]), (p2, p0, depths[2], depths[0])]
    for pa, pb, da, db in edges:
        if abs(pb[coord_idx] - pa[coord_idx]) < 1e-9: continue
        if (pa[coord_idx] - line_coord) * (pb[coord_idx] - line_coord) <= 0:
            t = (line_coord - pa[coord_idx]) / (pb[coord_idx] - pa[coord_idx])
            x_int = pa[other_idx] + t * (pb[other_idx] - pa[other_idx])
            d_int = da + t * (db - da)
            intersections.append((x_int, d_int))
            
    if len(intersections) < 2: return False
    intersections.sort(key=lambda p: p[0])
    x1, d1 = intersections[0]; x2, d2 = intersections[1]
    
    x1 = max(clamp_min, min(x1, clamp_max))
    x2 = max(clamp_min, min(x2, clamp_max))
    
    if x1 != x2:
        t1 = (x1 - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d1 = intersections[0][1] + t1 * (intersections[1][1] - intersections[0][1])
        t2 = (x2 - intersections[0][0]) / (intersections[1][0] - intersections[0][0])
        d2 = intersections[0][1] + t2 * (intersections[1][1] - intersections[0][1])
        
    k = voxel_index((d1 + d2) / 2, dom, res, aabb)
    d_vox = voxel_center_depth(k, dom, res, aabb)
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
