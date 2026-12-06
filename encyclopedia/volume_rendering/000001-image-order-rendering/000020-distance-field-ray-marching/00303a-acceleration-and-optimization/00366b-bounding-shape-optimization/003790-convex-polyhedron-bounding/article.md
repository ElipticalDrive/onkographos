# Convex Polyhedron Bounding

Also called: PARC (Polygon assisted ray casting)

## Overview
Convex Polyhedron Bounding is a space-leaping technique for direct volume rendering that accelerates ray traversal by enclosing objects within a convex polyhedron [S1, unofficial]. It solves the problem of inefficiently stepping through empty space by allowing rays to skip large volumes of non-data voxels [S1, unofficial]. The method is specifically recommended for volumes containing only a few objects [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset containing one or few distinct objects [S1, unofficial].
*   **Output:** A convex polyhedron that encloses the object, used to cull empty space during ray marching [S1, unofficial].

**Data Structures:**
The exact layout is not specified in the sources [S1, unofficial].

**Steps:**
1.  **Object Identification:** Identify the voxels belonging to the object(s) in the volume [S1, unofficial].
2.  **Polyhedron Construction:** Compute a convex polyhedron that encloses all identified object voxels [S1, unofficial].
3.  **Ray Traversal Setup:** For each ray, determine the entry and exit points of the ray with respect to the convex polyhedron [S1, unofficial].
4.  **Space Leaping:** If the ray does not intersect the polyhedron, skip the ray entirely [S1, unofficial]. If it intersects, traverse only the segment within the polyhedron using standard volume rendering techniques [S1, unofficial].

**Formulas:**
The exact mathematical formulation is not given in the sources [S1, unofficial].

**Parameters:**
*   **Number of Objects:** The method is recommended for volumes with "few objects" [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Multiple Objects:** If the volume contains many objects, the convex hull may become too large or complex, reducing efficiency [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convex_polyhedron_bounding(volume_data, object_mask):
    # 1. Identify object voxels
    object_voxels = []
    for z in range(volume_data.shape[0]):
        for y in range(volume_data.shape[1]):
            for x in range(volume_data.shape[2]):
                if object_mask[z, y, x]:
                    object_voxels.append((x, y, z))
    
    # 2. Build convex polyhedron
    # Note: Specific algorithm for convex hull construction is not provided in sources [S1, unofficial]
    polyhedron_planes = [] 
    
    # 3. For each ray
    for ray_origin, ray_direction in rays:
        # 4. Intersect ray with polyhedron
        t_min = -float('inf')
        t_max = float('inf')
        miss = False
        for n, d in polyhedron_planes:
            denom = n[0]*ray_direction[0] + n[1]*ray_direction[1] + n[2]*ray_direction[2]
            if abs(denom) > 1e-8:
                t = (d - (n[0]*ray_origin[0] + n[1]*ray_origin[1] + n[2]*ray_origin[2])) / denom
                if denom > 0:
                    if t < t_max: t_max = t
                else:
                    if t > t_min: t_min = t
            else:
                if n[0]*ray_origin[0] + n[1]*ray_origin[1] + n[2]*ray_origin[2] > d:
                    miss = True
                    break
        if miss or t_max < t_min:
            continue
            
        # 5. March ray within the bounding volume
        step = 0.01
        t = t_min
        while t <= t_max:
            pos = (ray_origin[0] + t*ray_direction[0], ray_origin[1] + t*ray_direction[1], ray_origin[2] + t*ray_direction[2])
            render_segment(pos, volume_data)
            t += step

def render_segment(pos, volume_data):
    # Standard volume rendering step at pos [S1, unofficial]
    pass
```

## Subtopics

### [Bounding Volume Extrusion](8410-bounding-volume-extrusion.md)
Computes tight convex hulls for caustic beams using 6-triangle hulls, superior to planar prism approximations for warped beams.

### [Implicit Convex Hulls](15694-implicit-convex-hulls.md)
Represents the bound as a reduced set of half-spaces for efficient distance queries, clustering orientations to minimize plane count.

### [Approximate Convex Decomposition](15700-approximate-convex-decomposition.md)
Decomposes point sets into a union of tighter convex volumes via recursive cutting planes, better for concave shapes than a single hull.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Effective for volumes with few objects [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].

## Background
The method was introduced in the context of Direct Volume Rendering Techniques, specifically as part of the PARC (Polygon assisted ray casting) approach [S1, unofficial]. It is designed for space-leaping in volumes with few objects [S1, unofficial].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
