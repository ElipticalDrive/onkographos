# AABB-based Emission Direction Sampling

Also called: Non-Homogeneous Radiance Distribution Approximation

## Overview
AABB-based Emission Direction Sampling approximates the radiance distribution of a triangle mesh when emission directions vary across its surface, using per-vertex emission directions and interpolation within an Axis-Aligned Bounding Box (AABB) of the projected intersection area [S1, unofficial]. It sets itself apart from sibling methods by avoiding complex spherical harmonic fitting for non-homogeneous lights or texture-based flux maps, instead distributing a set of clamped cosine lobes between interpolated corner directions of the projected AABB [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A triangle mesh with vertices storing positions and emission directions [S1, unofficial]. An LPV grid [S1, unofficial]. The intersection area between the triangle's projection and an LPV cell face [S1, unofficial].
- **Output:** A set of clamped cosine lobes injected into the LPV cells intersected along the z-axis, approximating the radiance distribution [S1, unofficial].

**Data Structures:**
- **Triangle:** Defined by vertices $V_0, V_1, V_2$. Each vertex stores a 3D position $\mathbf{p}_i$ and an emission direction $\mathbf{d}_i$ [S1, unofficial].
- **LPV Cell Face:** A 2D plane segment within the LPV grid where the triangle is projected [S1, unofficial].
- **AABB:** Defined by minimum and maximum coordinates $(x_{min}, y_{min})$ and $(x_{max}, y_{max})$ in the 2D space of the LPV cell face [S1, unofficial].
- **Cosine Lobe:** Defined by a center direction $\mathbf{c}$, a power $p$ (related to the cosine lobe degree), and a weight $w$ [G].

**Steps:**
1. **Compute Projection:** Project the triangle onto the LPV cell face where the intersection occurs [S1, unofficial].
2. **Compute Initial AABB:** Compute the AABB of the intersection area between the LPV cell face and the projection of the initial triangle, before any expansion [S1, unofficial]. This involves finding the polygon formed by: projected vertices of the triangle inside the LPV cell face, corners of the LPV cell face inside the triangle projection, and intersection points between the edges of the LPV cell face and the edges of the triangle [S1, unofficial]. Let this polygon be $P$. Compute the AABB of $P$ [S1, unofficial].
3. **Compute Corner Emission Directions:** For each of the four corners of the AABB, compute the emission direction [S1, unofficial]:
   - Determine the 2D coordinates of the corner in the LPV face space [S1, unofficial].
   - Map these coordinates back to barycentric coordinates $(\lambda_0, \lambda_1, \lambda_2)$ within the original triangle [S1, unofficial].
   - Interpolate the vertex emission directions: $\mathbf{d}_{corner} = \lambda_0 \mathbf{d}_0 + \lambda_1 \mathbf{d}_1 + \lambda_2 \mathbf{d}_2$ [S1, unofficial]. Normalize $\mathbf{d}_{corner}$ [G].
4. **Distribute Cosine Lobes:** Distribute clamped cosine lobes between the emission directions from the four corners of the AABB [S1, unofficial].
   - The lobes are distributed vertically and horizontally at angular distances equal to the cosine lobe degree [S1, unofficial].
   - The power $p$ of the cosine lobe is determined by the "cosine lobe degree" [S1, unofficial].
   - For each lobe, calculate its center direction $\mathbf{c}$ based on the corner directions and the angular distribution [G].
   - A clamped cosine lobe is defined as $L(\omega) = (\mathbf{c} \cdot \omega)^p$ for $\mathbf{c} \cdot \omega > 0$, else 0 [G].
5. **Inject into LPV:**
   - Each generated cosine lobe is injected into the LPV cell with a weight of 1 [S1, unofficial].
   - The distribution is created locally [S1, unofficial].
   - Only the final approximation, with a weight equal to the number of lobes required for the approximation, is injected into all LPV cells intersected along the z-axis [S1, unofficial].
   - Use atomic operations to update spherical harmonic coefficients and counters in LPV cells to avoid concurrency problems [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Point2D:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class Triangle2D:
    def __init__(self, v0, v1, v2):
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2

class AABB:
    def __init__(self, min_x, min_y, max_x, max_y):
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y

class CosineLobe:
    def __init__(self, center_dir, power, weight):
        self.center_dir = center_dir
        self.power = power
        self.weight = weight

def project_to_xy(point_3d):
    # Standard projection onto XY plane for LPV face space [G]
    return Point2D(point_3d.x, point_3d.y)

def compute_barycentric_2d(p, tri):
    # Computes barycentric coordinates (w, u, v) for point p relative to tri [G]
    v0 = (tri.v1.x - tri.v0.x, tri.v1.y - tri.v0.y)
    v1 = (tri.v2.x - tri.v0.x, tri.v2.y - tri.v0.y)
    v2 = (p.x - tri.v0.x, p.y - tri.v0.y)
    dot00 = v0[0]*v0[0] + v0[1]*v0[1]
    dot01 = v0[0]*v1[0] + v0[1]*v1[1]
    dot02 = v0[0]*v2[0] + v0[1]*v2[1]
    dot11 = v1[0]*v1[0] + v1[1]*v1[1]
    dot12 = v1[0]*v2[0] + v1[1]*v2[1]
    inv_denom = 1.0 / (dot00 * dot11 - dot01 * dot01)
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom
    w = 1.0 - u - v
    return (w, u, v)

def interpolate_directions(dir0, dir1, dir2, bary):
    # Linear interpolation and normalization of 3D vectors [G]
    ix = bary[0]*dir0[0] + bary[1]*dir1[0] + bary[2]*dir2[0]
    iy = bary[0]*dir0[1] + bary[1]*dir1[1] + bary[2]*dir2[1]
    iz = bary[0]*dir0[2] + bary[1]*dir1[2] + bary[2]*dir2[2]
    length = math.sqrt(ix*ix + iy*iy + iz*iz)
    if length > 1e-9:
        return (ix/length, iy/length, iz/length)
    return (0.0, 0.0, 1.0)

def lerp_3d(a, b, t):
    # Linear interpolation between two 3D vectors [G]
    return (a[0]*(1-t) + b[0]*t, a[1]*(1-t) + b[1]*t, a[2]*(1-t) + b[2]*t)

def aabb_based_emission_direction_sampling(projected_tri, face_corners, triangle_dirs_3d, cosine_lobe_degree):
    # Step 1 & 2: Compute AABB of intersection polygon
    # face_corners is a list of 4 Point2D defining the LPV cell face rectangle
    inside_tri = [v for v in [projected_tri.v0, projected_tri.v1, projected_tri.v2] 
                  if face_corners[0].x <= v.x <= face_corners[2].x and face_corners[0].y <= v.y <= face_corners[2].y]
    inside_face = [c for c in face_corners 
                   if compute_barycentric_2d(c, projected_tri)[0] >= -1e-6 and compute_barycentric_2d(c, projected_tri)[1] >= -1e-6 and compute_barycentric_2d(c, projected_tri)[2] >= -1e-6]
    
    # Compute edge intersections
    tri_edges = [(projected_tri.v0, projected_tri.v1), (projected_tri.v1, projected_tri.v2), (projected_tri.v2, projected_tri.v0)]
    face_edges = [(face_corners[i], face_corners[(i+1)%4]) for i in range(4)]
    intersections = []
    for e1 in tri_edges:
        for e2 in face_edges:
            denom = (e1[0].x - e1[1].x)*(e2[0].y - e2[1].y) - (e1[0].y - e1[1].y)*(e2[0].x - e2[1].x)
            if abs(denom) > 1e-9:
                t = ((e1[0].x - e2[0].x)*(e2[0].y - e2[1].y) - (e1[0].y - e2[0].y)*(e2[0].x - e2[1].x)) / denom
                u = -((e1[0].x - e1[1].x)*(e1[0].y - e2[0].y) - (e1[0].y - e1[1].y)*(e1[0].x - e2[0].x)) / denom
                if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                    intersections.append(Point2D(e1[0].x + t*(e1[1].x - e1[0].x), e1[0].y + t*(e1[1].y - e1[0].y)))
    
    all_points = inside_tri + inside_face + intersections
    if not all_points:
        return []
    
    min_x = min(p.x for p in all_points)
    min_y = min(p.y for p in all_points)
    max_x = max(p.x for p in all_points)
    max_y = max(p.y for p in all_points)
    aabb = AABB(min_x, min_y, max_x, max_y)
    
    # Step 3: Compute emission directions at AABB corners
    corners = [
        Point2D(aabb.min_x, aabb.min_y),
        Point2D(aabb.max_x, aabb.min_y),
        Point2D(aabb.max_x, aabb.max_y),
        Point2D(aabb.min_x, aabb.max_y)
    ]
    corner_dirs = []
    for corner in corners:
        bary = compute_barycentric_2d(corner, projected_tri)
        dir = interpolate_directions(triangle_dirs_3d[0], triangle_dirs_3d[1], triangle_dirs_3d[2], bary)
        corner_dirs.append(dir)
        
    # Step 4: Distribute cosine lobes
    lobes = []
    # Angular distribution grid based on cosine lobe degree [G]
    steps = max(1, cosine_lobe_degree)
    for i in range(steps + 1):
        for j in range(steps + 1):
            t_x = i / steps if steps > 0 else 0.0
            t_y = j / steps if steps > 0 else 0.0
            dir_bottom = lerp_3d(corner_dirs[0], corner_dirs[1], t_x)
            dir_top = lerp_3d(corner_dirs[3], corner_dirs[2], t_x)
            center_dir = lerp_3d(dir_bottom, dir_top, t_y)
            lobes.append(CosineLobe(center_dir=center_dir, power=cosine_lobe_degree, weight=1))
            
    # Step 5: Inject into LPV
    # Atomic update of SH coefficients and counters would occur here [S1, unofficial]
    return lobes
```

**Parameters:**
- `cosine_lobe_degree`: Determines the power of the cosine lobes and the angular distribution. Typical values are not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- The AABB of the intersection area projection can cover two LPV cells, potentially causing minor visual errors because a single radiance distribution is generated for the AABB [S1, unofficial].
- Concurrency problems can arise if several VPLs are injected into an LPV cell at the same time. Atomic operations must be used to update spherical harmonic coefficients and counters [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Simple to implement compared to spherical harmonic fitting for non-homogeneous lights. Efficient for LPV systems [S1, unofficial].
- **Limitations:** Can produce minor visual errors if the intersection area covers multiple LPV cells [S1, unofficial].
- **When to use:** When using LPV for global illumination and triangle meshes with varying emission directions [S1, unofficial].
- **When not to use:** When high accuracy is required for non-homogeneous lights, or when the intersection area is large and spans multiple LPV cells [S1, unofficial].

## Background
This method is part of the LPV voxelization sampling pipeline for handling non-homogeneous radiance distributions from triangle meshes [S1, unofficial]. It builds on the idea of using spherical harmonics to store radiance distributions in LPV cells [S1, unofficial].

## Sources
[S1] , https://www.scitepress.org/publishedPapers/2022/108416/pdf/index.html, fetched 2026-10-29 (unofficial)
