# Regular Isosurface Extraction

Also called: Edge Intersection Method, Zero-Isovalue Polygonization

## Overview
Regular Isosurface Extraction computes the zero-isovalue intersection curve on a cube by finding edge crossings, grouping them by face, sorting them, and connecting adjacent pairs with line segments [S1, unofficial]. It differs from standard Marching Cubes by explicitly constructing the intersection geometry through face-local sorting and pairing rather than relying on a precomputed lookup table for triangle topology, making it a direct polygonization of the zero-level set [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar field value $d$ for each of the 8 vertices of a unit cube, and the 3D positions of those 8 vertices [S1, unofficial].
*   **Output:** A set of line segments (or cylinders) representing the intersection of the zero-isovalue surface with the cube [S1, unofficial].

**Data Structures**
The algorithm uses the following fixed layouts for a single cube centered at the origin with coordinates ranging from $a = -0.5$ to $b = 0.5$ [S1, unofficial]:

1.  **Vertices:** An array of 8 `Vector3` objects [S1, unofficial]. The indices are fixed as follows [S1, unofficial]:
    *   0: $(a, a, a)$
    *   1: $(b, a, a)$
    *   2: $(a, b, a)$
    *   3: $(b, b, a)$
    *   4: $(a, a, b)$
    *   5: $(b, a, b)$
    *   6: $(a, b, b)$
    *   7: $(b, b, b)$
2.  **Edges:** An array of 12 pairs of vertex indices (0-7), defining the 12 edges of the cube [S1, unofficial]:
    *   Front face: $[0,1], [0,2], [1,3], [2,3]$
    *   Side edges: $[0,4], [1,5], [2,6], [3,7]$
    *   Back face: $[4,5], [4,6], [5,7], [6,7]$
3.  **EdgeToFaces:** An array of 12 pairs of face indices (0-5), mapping each edge to the two faces it belongs to [S1, unofficial]:
    *   Front edges: $[0,2], [0,1], [0,4], [0,3]$
    *   Side edges: $[1,2], [2,4], [1,3], [3,4]$
    *   Back edges: $[2,5], [1,5], [4,5], [3,5]$
4.  **Faces:** An array of 6 empty arrays, initially storing indices into the `IntersectionPoints` list [S1, unofficial].
5.  **FaceAsymptoticSort:** A fixed array `[0, 2, 0, 0, 2, 0]` mapping face indices to the coordinate axis (0=x, 1=y, 2=z) used for sorting intersection points on that face [S1, unofficial].
6.  **IntersectionPoints:** A dynamic list of `Vector3` objects storing the computed intersection coordinates [S1, unofficial].

**Parameters**
*   $a = -0.5$, $b = 0.5$: The minimum and maximum coordinates defining the unit cube centered at the origin [S1, unofficial].
*   `SphereRadius`: A radius parameter used to visualize the computed intersection points as spheres (visualization only) [S1, unofficial].

**Steps**
1.  Initialize an empty list `IntersectionPoints` and an array `Faces` containing six empty lists [S1, unofficial].
2.  Iterate over the 12 predefined cube edges using index $i$ from 0 to 11 [S1, unofficial].
3.  For each edge $i$, retrieve the scalar field values $u$ and $v$ at its endpoints (vertex indices $e[0]$ and $e[1]$) and their 3D positions `upos` and `vpos` [S1, unofficial].
4.  Check if the edge crosses the zero isovalue using the condition $u \cdot v \le 0$ [S1, unofficial].
5.  If a crossing is detected:
    a. Compute the interpolation parameter $t = \frac{u}{u - v}$ [S1, unofficial].
    b. Calculate the intersection point $P = \text{lerp}(\text{upos}, \text{vpos}, t)$ [S1, unofficial].
    c. Append $P$ to `IntersectionPoints` [S1, unofficial].
    d. Record the index of the newly added point (i.e., `len(IntersectionPoints) - 1`) in the two face arrays specified by `EdgeToFaces[i]` [S1, unofficial].
6.  For each of the six faces (index $f$ from 0 to 5):
    a. If the face contains more than one intersection point, sort the points in `Faces[f]` by the coordinate component specified in `FaceAsymptoticSort[f]` [S1, unofficial].
    b. Iterate through the sorted face points in steps of two [S1, unofficial]. For each pair, create a line segment (or cylinder) connecting them [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_regular_isosurface(cube_data, vertices):
    """
    cube_data: list of 8 scalar values at the cube vertices
    vertices: list of 8 Vector3 objects defining the cube geometry
    Returns: list of line segments (pairs of Vector3)
    """
    # Fixed cube geometry definitions
    a = -0.5
    b = 0.5
    
    # Edges: 12 pairs of vertex indices
    Edges = [
        [0, 1], [0, 2], [1, 3], [2, 3], # front
        [0, 4], [1, 5], [2, 6], [3, 7], # side
        [4, 5], [4, 6], [5, 7], [6, 7]  # back
    ]
    
    # EdgeToFaces: 12 pairs of face indices (0-5)
    EdgeToFaces = [
        [0, 2], [0, 1], [0, 4], [0, 3], # front edges
        [1, 2], [2, 4], [1, 3], [3, 4], # side edges
        [2, 5], [1, 5], [4, 5], [3, 5]  # back edges
    ]
    
    # FaceAsymptoticSort: coordinate axis index (0=x, 1=y, 2=z) for sorting
    FaceAsymptoticSort = [0, 2, 0, 0, 2, 0]
    
    IntersectionPoints = []
    Faces = [[], [], [], [], [], []]
    
    # Step 1: Find intersections on edges
    for i, edge in enumerate(Edges):
        u = cube_data[edge[0]]
        v = cube_data[edge[1]]
        upos = vertices[edge[0]]
        vpos = vertices[edge[1]]
        
        # Check for zero-isovalue crossing
        if u * v <= 0:
            # Compute interpolation parameter
            t = u / (u - v)
            
            # Linear interpolation
            P = upos + t * (vpos - upos)
            
            point_index = len(IntersectionPoints)
            IntersectionPoints.append(P)
            
            # Add point index to the two faces this edge belongs to
            Faces[EdgeToFaces[i][0]].append(point_index)
            Faces[EdgeToFaces[i][1]].append(point_index)
            
    # Step 2: Sort and connect points on each face
    segments = []
    for f_idx in range(6):
        face_points_indices = Faces[f_idx]
        
        if len(face_points_indices) < 2:
            continue
            
        # Sort points based on the specified axis
        axis = FaceAsymptoticSort[f_idx]
        sorted_indices = sorted(face_points_indices, key=lambda idx: IntersectionPoints[idx][axis])
        
        # Connect adjacent pairs
        for j in range(0, len(sorted_indices) - 1, 2):
            p1 = IntersectionPoints[sorted_indices[j]]
            p2 = IntersectionPoints[sorted_indices[j+1]]
            segments.append((p1, p2))
            
    return segments
```

**Edge Cases and Pitfalls**
*   **Odd Point Count:** The algorithm assumes an even number of intersection points per face [S1, unofficial]. The loop `j+=2` will skip the last point if the count is odd, which can occur in degenerate cases or with non-zero isovalue thresholds [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is described in the context of interactive isosurface extraction tools, specifically within the `weinkauf/InteractiveIsosurfaceExtraction` repository [S1, unofficial].

## Sources
[S1] weinkauf/InteractiveIsosurfaceExtraction, https://github.com/weinkauf/InteractiveIsosurfaceExtraction, fetched 2026-10-27 (unofficial)
