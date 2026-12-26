# Local Marching Cubes Angle Improvement


## Overview
Local Marching Cubes Angle Improvement modifies the triangulation of intersection polygons within individual voxels to mitigate poor triangle quality [S1, unofficial]. Standard Marching Cubes frequently produces degenerate triangles and angles ranging from 0 to 170 degrees with high dispersion [S1, unofficial]. This method concentrates the angle distribution around 40–60 degrees by dynamically connecting polygon vertices based on their internal geometry [S1, unofficial]. It sets itself apart from global smoothing techniques by operating strictly locally within a voxel's intersection polygon without requiring mesh-wide repositioning or iterative relaxation [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The set of intersection points on the edges of a single voxel, determined by the standard Marching Cubes case index and linear interpolation [G].
*   **Output:** A set of triangles covering the polygon, with connections chosen to maximize internal angles [S1, unofficial].

**Data Structures**
*   **Polygon Vertices:** A list of 3D points $(x, y, z)$ representing the intersection points on the voxel edges, ordered along the polygon perimeter [G].
*   **Internal Vertex:** An optional 3D point located inside the polygon, used in the first connection case [G].

**Algorithm Steps**
The method replaces the standard fixed triangulation pattern of Marching Cubes with a dynamic connection strategy based on the polygon's geometry [S1, unofficial].

1.  **Identify Polygon Vertices:** Determine the vertices of the intersection polygon within the current voxel based on the sign of the scalar field at the voxel corners relative to the isovalue [G].
2.  **Check for Internal Inserted Vertex:** Determine if a new vertex has been inserted inside the remaining polygon [S1, unofficial].
3.  **Fan Triangulation (Internal Vertex Exists):** If an internal vertex exists, connect all polygon border vertices to this internal vertex to form a fan triangulation [S1, unofficial].
4.  **Iterative Angle Splitting (No Internal Vertex):** If no internal vertex exists, iterate until the polygon is fully triangulated [S1, unofficial].
5.  **Calculate Internal Angles:** Compute the internal angle at each border vertex of the current polygon [G].
6.  **Select Pivot Vertex:** Identify the border vertex with the largest internal angle [S1, unofficial].
7.  **Select Target Vertex:** Identify the border vertex at a distance of two edges along the perimeter that has the larger internal angle among the candidates at that distance [S1, unofficial].
8.  **Form Triangle:** Create a triangle using the selected pivot vertex, its immediate neighbor, and the target vertex at distance two [S1, unofficial]. This splits the largest angle [S1, unofficial].
9.  **Update Polygon:** Remove the immediate neighbor from the polygon list and repeat steps 5–8 until only three vertices remain, which form the final triangle [G].

**Formulas**
*   **Internal Angle Calculation:** For a vertex $V_i$ with neighbors $V_{i-1}$ and $V_{i+1}$ in the polygon perimeter:
    $$ \theta_i = \arccos\left(\frac{\vec{v}_{prev} \cdot \vec{v}_{next}}{|\vec{v}_{prev}| |\vec{v}_{next}|}\right) $$
    where $\vec{v}_{prev} = V_{i-1} - V_i$ and $\vec{v}_{next} = V_{i+1} - V_i$ [G].

**Parameters**
*   **Isovalue:** Standard Marching Cubes isovalue [G].
*   **Grid Resolution:** The method's effectiveness is evaluated on specific resolutions:
    *   Sphere test: $10^3$ voxels (10 subdivisions per axis) [S1, unofficial].
    *   Hyperboloid and Grid tests: $40^3$ voxels (40 subdivisions per axis) [S1, unofficial].

**Pitfalls and Edge Cases**
*   **Degenerate Triangles:** Standard Marching Cubes produces degenerated triangles around sphere centers and many triangles with small angles (0–5 degrees) even with high subdivision counts [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def local_marching_cubes_angle_improvement(polygon_vertices, internal_vertex=None):
    """
    Triangulates a polygon using the Local Marching Cubes Angle Improvement method.
    
    Args:
        polygon_vertices: List of 3D points representing the polygon perimeter in order.
        internal_vertex: Optional 3D point inside the polygon.
        
    Returns:
        List of triangles, where each triangle is a tuple of three 3D points.
    """
    triangles = []
    current_vertices = list(polygon_vertices)
    
    # Case 1: Internal vertex exists
    if internal_vertex is not None:
        for i in range(len(current_vertices)):
            v1 = current_vertices[i]
            v2 = current_vertices[(i + 1) % len(current_vertices)]
            triangles.append((internal_vertex, v1, v2))
        return triangles
    
    # Case 2: No internal vertex, iterative angle-based connection
    while len(current_vertices) > 3:
        n = len(current_vertices)
        angles = []
        
        # Calculate internal angles for all current vertices
        for i in range(n):
            v_prev = current_vertices[(i - 1) % n]
            v_curr = current_vertices[i]
            v_next = current_vertices[(i + 1) % n]
            
            vec_prev = (v_prev[0] - v_curr[0], v_prev[1] - v_curr[1], v_prev[2] - v_curr[2])
            vec_next = (v_next[0] - v_curr[0], v_next[1] - v_curr[1], v_next[2] - v_curr[2])
            
            dot_prod = vec_prev[0]*vec_next[0] + vec_prev[1]*vec_next[1] + vec_prev[2]*vec_next[2]
            mag_prev = math.sqrt(vec_prev[0]**2 + vec_prev[1]**2 + vec_prev[2]**2)
            mag_next = math.sqrt(vec_next[0]**2 + vec_next[1]**2 + vec_next[2]**2)
            
            if mag_prev > 0 and mag_next > 0:
                cos_theta = max(-1.0, min(1.0, dot_prod / (mag_prev * mag_next)))
                angles.append(math.acos(cos_theta))
            else:
                angles.append(0.0)
                
        # Find vertex with the biggest angle
        max_idx = max(range(n), key=lambda i: angles[i])
        
        # Target is at distance of two edges; pick the one with the bigger angle
        if n == 4:
            target_idx = (max_idx + 2) % n
        else:
            idx_left = (max_idx - 2) % n
            idx_right = (max_idx + 2) % n
            target_idx = idx_left if angles[idx_left] >= angles[idx_right] else idx_right
            
        next_idx = (max_idx + 1) % n
        
        # Form triangle and remove the intermediate vertex
        triangles.append((current_vertices[max_idx], current_vertices[next_idx], current_vertices[target_idx]))
        del current_vertices[next_idx]
        
    if len(current_vertices) == 3:
        triangles.append(tuple(current_vertices))
        
    return triangles
```

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel, as Marching Cubes intersection polygons contain a fixed maximum number of vertices (typically 3 to 6) [G].
*   **Memory Complexity:** $O(1)$ per voxel for storing polygon vertices and intermediate angles [G].
*   **Measured Performance:**
    *   Sphere ($10^3$ voxels): Standard MC produces 524 triangles with angles 5–145 degrees. The proposed method produces 852 triangles with angles 20–130 degrees [S1, unofficial].
    *   Hyperboloid ($40^3$ voxels): Standard MC produces 15,308 triangles. The proposed method produces 25,179 triangles [S1, unofficial].
    *   Grid ($40^3$ voxels): Standard MC produces 10,457 triangles. The proposed method produces 25,077 triangles [S1, unofficial].
*   **Strengths:** Concentrates angles around 40–60 degrees with less dispersion compared to the more uniform distribution of standard MC. Eliminates many degenerate triangles and very small angles (0–5 degrees) [S1, unofficial].
*   **Limitations:** Significantly increases the number of triangles generated (e.g., ~2.4x increase on the Grid test) [S1, unofficial]. The increased triangle count impacts rendering performance and memory usage [G]. The method is local and does not consider global mesh smoothness [S1, unofficial].
*   **When to use:** When visual quality of the mesh is critical and the increased triangle count is acceptable, particularly on coarse grids where MC artifacts are prominent [S1, unofficial].
*   **When not to use:** When real-time performance is paramount and the slight improvement in triangle quality does not justify the increased triangle count [G].

## Background
The method introduces local changes to the Marching Cubes algorithm performed strictly inside a voxel [S1, unofficial]. It addresses the known issue that Marching Cubes produces degenerated triangles and poor angle distributions, especially around complex features like sphere centers or hyperboloids [S1, unofficial]. Future work suggests using global mesh information to reposition border vertices with small angles and extending the approach to entire volumes [S1, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2015/53092/, fetched 2026-10-30 (unofficial)
