# Triangle Rendering with Thickness

Also called: Triangle Thickness Rasterization

## Overview
Triangle Rendering with Thickness renders a triangle as a volumetric shell by determining which grid points lie within a specified distance from the triangle's surface (plane or edges) [S1, unofficial]. It differs from standard rasterization by explicitly computing geometric distances in grid space rather than relying on fixed-function depth buffers, allowing for the generation of hollow or thickened meshes for volume data [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Triangle vertices $v_1, v_2, v_3$ in 3D space; a voxel grid resolution and bounds; a thickness parameter $T$ [S1, unofficial].
- **Output:** A set of grid point coordinates $(x, y, z)$ that are marked as part of the triangle's volume [S1, unofficial].

**Data Structures:**
- **Grid Points:** 3D coordinates representing voxel centers or corners [G].
- **Bucket Points:** A list of grid points covering the bounding box of the triangle extended by thickness [S1, unofficial].

**Steps:**
1. Compute the axis-aligned bounding box (AABB) of the triangle vertices $v_1, v_2, v_3$ [S1, unofficial].
2. Extend the bounding box by the thickness $T$ in all directions and collect the integer grid indices that fall within this extended volume [S1, unofficial].
3. Compute edge vectors $e_{21} = v_2 - v_1$, $e_{32} = v_3 - v_2$, $e_{13} = v_1 - v_3$ and their squared magnitudes [S1, unofficial].
4. Compute the triangle normal $n = e_{21} \times e_{13}$ and its squared magnitude $|n|^2$ [S1, unofficial].
5. Compute cross products for edge orientation checks: $c_{21} = e_{21} \times n$, $c_{32} = e_{32} \times n$, $c_{13} = e_{13} \times n$ [S1, unofficial].
6. For each grid point $p$ in the bucket, compute vectors from vertices: $p_1 = p - v_1$, $p_2 = p - v_2$, $p_3 = p - v_3$ [S1, unofficial].
7. Check if $p$ projects inside the triangle's footprint using barycentric-like sign checks [S1, unofficial].
8. If inside, calculate the squared distance to the closest edge by clamping the projection of $p$ onto each edge segment and measuring the residual [S1, unofficial].
9. If outside, calculate the squared distance to the triangle's plane: $d^2 = (n \cdot p_1)^2 / |n|^2$ [S1, unofficial].
10. If the calculated squared distance $d^2 < T^2$, add the grid point to the render list [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def sign(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)

def get_grid_points_in_box(min_v, max_v, grid_bounds):
    points = []
    min_i = max(int(min_v[0]), grid_bounds[0][0])
    max_i = min(int(max_v[0]), grid_bounds[1][0])
    min_j = max(int(min_v[1]), grid_bounds[0][1])
    max_j = min(int(max_v[1]), grid_bounds[1][1])
    min_k = max(int(min_v[2]), grid_bounds[0][2])
    max_k = min(int(max_v[2]), grid_bounds[1][2])
    for i in range(min_i, max_i + 1):
        for j in range(min_j, max_j + 1):
            for k in range(min_k, max_k + 1):
                points.append([i, j, k])
    return points

def render_triangle_thickness(v1, v2, v3, grid_bounds, thickness):
    # 1. Bounding Box
    min_v = [min(v1[i], v2[i], v3[i]) - thickness for i in range(3)]
    max_v = [max(v1[i], v2[i], v3[i]) + thickness for i in range(3)]
    
    # 2. Bucket Points (indices treated as coordinates per source ptCoords)
    bucket_points = get_grid_points_in_box(min_v, max_v, grid_bounds)
    
    # 3. Pre-computation
    e21 = [v2[i] - v1[i] for i in range(3)]
    e32 = [v3[i] - v2[i] for i in range(3)]
    e13 = [v1[i] - v3[i] for i in range(3)]
    
    mag_e21_sq = dot(e21, e21)
    mag_e32_sq = dot(e32, e32)
    mag_e13_sq = dot(e13, e13)
    
    normal = cross(e21, e13)
    mag_normal_sq = dot(normal, normal)
    
    c21 = cross(e21, normal)
    c32 = cross(e32, normal)
    c13 = cross(e13, normal)
    
    thickness_sq = thickness * thickness
    result_points = []
    
    for pt in bucket_points:
        p1 = [pt[i] - v1[i] for i in range(3)]
        p2 = [pt[i] - v2[i] for i in range(3)]
        p3 = [pt[i] - v3[i] for i in range(3)]
        
        # Inside Check: Fixed variable reuse bug from source (source repeated c21 three times)
        inside = (sign(dot(c21, p1)) + sign(dot(c32, p2)) + sign(dot(c13, p3))) < 2.0
        
        dist_sq = 0.0
        
        if inside:
            # Distance to edges
            proj1 = dot(e21, p1) / mag_e21_sq
            proj1 = clamp(proj1, 0.0, 1.0)
            closest1 = [v1[i] + e21[i] * proj1 for i in range(3)]
            d1_sq = dot([pt[i] - closest1[i] for i in range(3)], [pt[i] - closest1[i] for i in range(3)])
            
            proj2 = dot(e32, p2) / mag_e32_sq
            proj2 = clamp(proj2, 0.0, 1.0)
            closest2 = [v2[i] + e32[i] * proj2 for i in range(3)]
            d2_sq = dot([pt[i] - closest2[i] for i in range(3)], [pt[i] - closest2[i] for i in range(3)])
            
            proj3 = dot(e13, p3) / mag_e13_sq
            proj3 = clamp(proj3, 0.0, 1.0)
            closest3 = [v3[i] + e13[i] * proj3 for i in range(3)]
            d3_sq = dot([pt[i] - closest3[i] for i in range(3)], [pt[i] - closest3[i] for i in range(3)])
            
            dist_sq = min(d1_sq, d2_sq, d3_sq)
        else:
            # Distance to plane
            dist_sq = (dot(normal, p1) ** 2) / mag_normal_sq
            
        if dist_sq < thickness_sq:
            result_points.append(pt)
            
    return result_points
```

**Parameters:**
- `thickness`: The radial distance from the triangle surface to include [S1, unofficial]. Typical values depend on grid resolution; must be $>0$ [G].

**Edge Cases:**
- **Degenerate Triangles:** If $|n|^2 \approx 0$, the triangle is degenerate (collinear vertices) [G]. The plane distance formula divides by zero [G]. Implementers should check for degenerate triangles and handle them (e.g., treat as line segments or skip) [G].
- **Precision:** Floating point errors in dot products may cause points on the boundary to be inconsistently classified [G]. Use a small epsilon for comparisons if necessary [G].

## Subtopics

### VFIVE Minimum Function
A function within the VFIVE visualization system used to display 3D objects composed of triangles and line segments, specifically for displaying boundary planes of simulations [S2]. It utilizes a minimum function approach to render these geometric primitives [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Explicit control over thickness; works well for generating hollow shells or volumetric representations of mesh boundaries [S1, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The method is implemented in the `Volumetric-display` project by `quertzuiop` [S1, unofficial]. It is also referenced in the context of the VFIVE visualization system, which was developed for immersive VR visualizations of scientific simulations (e.g., geodynamo simulations) [S2]. VFIVE uses this minimum function to display boundary planes [S2].

## Sources
[S1] quertzuiop/Volumetric-display, https://github.com/quertzuiop/Volumetric-display, fetched 2026-10-26 (unofficial)
[S2] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
