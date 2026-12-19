# Domain Search Isosurface Extraction
## Overview
Domain Search Isosurface Extraction converts a discretized volumetric scalar field into a triangular mesh by evaluating tetrahedral cell configurations against a threshold isovalue [S1, unofficial]. It solves the problem of extracting continuous surfaces from discrete grids by computing edge intersections and outputting vertex coordinates directly into a pre-allocated buffer [S1, unofficial]. It distinguishes itself from sibling methods like [Marching Cubes](23845-marching-cubes.md) by operating on a tetrahedral decomposition with explicit case-based vertex generation and a fixed-size output buffer guard [S1, unofficial].

## How it works
The method processes a volumetric grid decomposed into tetrahedra [S1, unofficial]. For each tetrahedron, it determines which vertices lie below the isovalue, computes intersection points on the edges, and outputs a set of vertices representing the surface within that cell [S1, unofficial].

### Inputs and Outputs
*   **Input:**
    *   `Vertices`: Array of 3D positions for the grid vertices [S1, unofficial].
    *   `col`: Vector of integers storing scalar field values for the four vertices of the current tetrahedron [S1, unofficial].
    *   `isolevel`: The scalar threshold value defining the isosurface [S1, unofficial].
    *   `x_axis`, `y_axis`, `z_axis`: Dimensions of the volumetric grid. Typical values are $256$, $256$, $256$ [S1, unofficial].
*   **Output:**
    *   `newvert`: Array of `Vector3f` with size $256 \times 256 \times 400$, storing extracted isosurface vertices [S1, unofficial].
    *   `p`: An integer index pointer into `newvert` that increments as vertices are generated [S1, unofficial].

### Data Structures
*   **`col`**: A vector of integers storing the scalar field values for the four vertices of the current tetrahedron, denoted $c_0, c_1, c_2, c_3$ [S1, unofficial].
*   **`index`**: An 8-bit unsigned integer representing the tetrahedron configuration. Bit $i$ is set if $c_i < \text{isolevel}$ [S1, unofficial].
*   **`newvert`**: A pre-allocated buffer of `Vector3f` structures, each containing `x`, `y`, `z` coordinates [S1, unofficial].
*   **`p`**: An integer tracking the current write position in `newvert` [S1, unofficial].

### Algorithm Steps
1.  **Compute Case Index**: For the current tetrahedron with scalar values $c_0, c_1, c_2, c_3$ and isovalue $I$:
    *   Initialize `index` = 0 [S1, unofficial].
    *   For each vertex $i \in \{0, 1, 2, 3\}$:
        *   If $c_i < I$, set bit $i$ in `index`: `index |= (1 << i)` [S1, unofficial].
2.  **Boundary Check**: Before generating vertices, verify the buffer pointer `p` allows for the maximum possible vertex output to prevent overflow [S1, unofficial]. The source checks `if (p < (ind - 20))` [S1, unofficial]. If the condition fails, skip vertex generation for this cell [S1, unofficial].
3.  **Process Case**: Based on `index`, generate intersection vertices [S1, unofficial]:
    *   **Case 0x00 (0000)**: All vertices outside. Do nothing [S1, unofficial].
    *   **Case 0x0F (1111)**: All vertices inside. Do nothing [S1, unofficial].
    *   **Case 0x01 (0001)**: Only vertex 0 inside. Generate 3 vertices by interpolating between vertex 0 and vertices 1, 3, and 2 respectively. Increment `p` by 3 [S1, unofficial].
    *   **Case 0x02 (0010)**: Only vertex 1 inside. Generate 3 vertices by interpolating between vertex 1 and vertices 0, 2, and 3 respectively. Increment `p` by 3 [S1, unofficial].
    *   **Case 0x04 (0100)**: Only vertex 2 inside. Generate 3 vertices by interpolating between vertex 2 and vertices 0, 3, and 1 respectively. Increment `p` by 3 [S1, unofficial].
    *   **Case 0x08 (1000)**: Only vertex 3 inside. Generate 3 vertices by interpolating between vertex 3 and vertices 1, 2, and 0 respectively. Increment `p` by 3 [S1, unofficial].
    *   **Cases 0x03, 0x05, 0x06, 0x09, 0x0A, 0x0C**: Two vertices inside. Generate 6 vertices forming two triangles. The specific edge interpolations are determined by the pairs of inside vertices. Increment `p` by 6 [S1, unofficial].
    *   **Other Cases**: The provided source snippet explicitly handles cases up to 0x0C and breaks on 0x00/0x0F; cases involving three or four vertices inside are not detailed in the excerpt [S1, unofficial].

### Interpolation Formula
To find the position of the intersection point on an edge between two vertices $V_a$ and $V_b$ with scalar values $a$ and $b$:
1.  If $a == b$, the intersection is the midpoint:
    $$ z = \frac{x_a + x_b}{2.0} $$
    (Applied to x, y, and z components separately) [S1, unofficial].
2.  Otherwise, compute the interpolation factor:
    $$ \text{interp} = \left| \frac{I - a}{b - a} \right| $$
    $$ \text{oneMinusInterp} = 1 - \text{interp} $$
    $$ z = x_a \cdot \text{oneMinusInterp} + x_b \cdot \text{interp} $$
    (Applied to x, y, and z components separately) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

def interpolate(coord1, coord2, val1, val2, isolevel):
    """Computes the scalar intersection coordinate on an edge between two vertices."""
    if val1 == val2:
        return (coord1 + coord2) / 2.0
    interp = abs((isolevel - val1) / (val2 - val1))
    one_minus_interp = 1.0 - interp
    return coord1 * one_minus_interp + coord2 * interp

def domain_search_isosurface_extraction(tetrahedra, isolevel, buffer_size):
    """Extracts isosurface vertices from a tetrahedral decomposition."""
    newvert = [None] * buffer_size
    p = 0
    max_p = buffer_size - 20
    
    for tet in tetrahedra:
        v0, v1, v2, v3 = tet.vertices
        c0, c1, c2, c3 = tet.scalars
        
        # 1. Compute case index
        index = 0
        if c0 < isolevel: index |= 1
        if c1 < isolevel: index |= 2
        if c2 < isolevel: index |= 4
        if c3 < isolevel: index |= 8
        
        # 2. Boundary check
        if p >= max_p:
            continue
            
        # 3. Process case
        if index == 0x00 or index == 0x0F:
            continue
        elif index == 0x01:
            newvert[p] = Vector3(interpolate(v0.x, v1.x, c0, c1, isolevel), interpolate(v0.y, v1.y, c0, c1, isolevel), interpolate(v0.z, v1.z, c0, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v3.x, c0, c3, isolevel), interpolate(v0.y, v3.y, c0, c3, isolevel), interpolate(v0.z, v3.z, c0, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
        elif index == 0x02:
            newvert[p] = Vector3(interpolate(v1.x, v0.x, c1, c0, isolevel), interpolate(v1.y, v0.y, c1, c0, isolevel), interpolate(v1.z, v0.z, c1, c0, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v2.x, c1, c2, isolevel), interpolate(v1.y, v2.y, c1, c2, isolevel), interpolate(v1.z, v2.z, c1, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
        elif index == 0x04:
            newvert[p] = Vector3(interpolate(v2.x, v0.x, c2, c0, isolevel), interpolate(v2.y, v0.y, c2, c0, isolevel), interpolate(v2.z, v0.z, c2, c0, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v2.x, v3.x, c2, c3, isolevel), interpolate(v2.y, v3.y, c2, c3, isolevel), interpolate(v2.z, v3.z, c2, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v2.x, v1.x, c2, c1, isolevel), interpolate(v2.y, v1.y, c2, c1, isolevel), interpolate(v2.z, v1.z, c2, c1, isolevel)); p += 1
        elif index == 0x08:
            newvert[p] = Vector3(interpolate(v3.x, v1.x, c3, c1, isolevel), interpolate(v3.y, v1.y, c3, c1, isolevel), interpolate(v3.z, v1.z, c3, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v3.x, v2.x, c3, c2, isolevel), interpolate(v3.y, v2.y, c3, c2, isolevel), interpolate(v3.z, v2.z, c3, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v3.x, v0.x, c3, c0, isolevel), interpolate(v3.y, v0.y, c3, c0, isolevel), interpolate(v3.z, v0.z, c3, c0, isolevel)); p += 1
        elif index == 0x03:
            # Edges: (0,3), (0,2), (1,3), (0,2), (2,1), (1,3)
            newvert[p] = Vector3(interpolate(v0.x, v3.x, c0, c3, isolevel), interpolate(v0.y, v3.y, c0, c3, isolevel), interpolate(v0.z, v3.z, c0, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v2.x, v1.x, c2, c1, isolevel), interpolate(v2.y, v1.y, c2, c1, isolevel), interpolate(v2.z, v1.z, c2, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
        elif index == 0x05:
            # Edges: (0,1), (0,3), (1,2), (2,1), (0,3), (3,2)
            newvert[p] = Vector3(interpolate(v0.x, v1.x, c0, c1, isolevel), interpolate(v0.y, v1.y, c0, c1, isolevel), interpolate(v0.z, v1.z, c0, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v3.x, c0, c3, isolevel), interpolate(v0.y, v3.y, c0, c3, isolevel), interpolate(v0.z, v3.z, c0, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v2.x, c1, c2, isolevel), interpolate(v1.y, v2.y, c1, c2, isolevel), interpolate(v1.z, v2.z, c1, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v2.x, v1.x, c2, c1, isolevel), interpolate(v2.y, v1.y, c2, c1, isolevel), interpolate(v2.z, v1.z, c2, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v3.x, c0, c3, isolevel), interpolate(v0.y, v3.y, c0, c3, isolevel), interpolate(v0.z, v3.z, c0, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v3.x, v2.x, c3, c2, isolevel), interpolate(v3.y, v2.y, c3, c2, isolevel), interpolate(v3.z, v2.z, c3, c2, isolevel)); p += 1
        elif index == 0x06:
            # Edges: (0,1), (1,3), (0,2), (0,2), (1,3), (3,2)
            newvert[p] = Vector3(interpolate(v0.x, v1.x, c0, c1, isolevel), interpolate(v0.y, v1.y, c0, c1, isolevel), interpolate(v0.z, v1.z, c0, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v3.x, v2.x, c3, c2, isolevel), interpolate(v3.y, v2.y, c3, c2, isolevel), interpolate(v3.z, v2.z, c3, c2, isolevel)); p += 1
        elif index == 0x09:
            # Edges: (0,1), (1,3), (0,2), (3,1), (2,3), (0,2)
            newvert[p] = Vector3(interpolate(v0.x, v1.x, c0, c1, isolevel), interpolate(v0.y, v1.y, c0, c1, isolevel), interpolate(v0.z, v1.z, c0, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v3.x, v1.x, c3, c1, isolevel), interpolate(v3.y, v1.y, c3, c1, isolevel), interpolate(v3.z, v1.z, c3, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v2.x, v3.x, c2, c3, isolevel), interpolate(v2.y, v3.y, c2, c3, isolevel), interpolate(v2.z, v3.z, c2, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
        elif index == 0x0A:
            # Source snippet cuts off; interpolation edges not fully specified [S1, unofficial]
            pass
        elif index == 0x0C:
            # Edges: (3,1), (0,3), (0,2), (0,2), (1,3), (1,2)
            newvert[p] = Vector3(interpolate(v3.x, v1.x, c3, c1, isolevel), interpolate(v3.y, v1.y, c3, c1, isolevel), interpolate(v3.z, v1.z, c3, c1, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v3.x, c0, c3, isolevel), interpolate(v0.y, v3.y, c0, c3, isolevel), interpolate(v0.z, v3.z, c0, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v0.x, v2.x, c0, c2, isolevel), interpolate(v0.y, v2.y, c0, c2, isolevel), interpolate(v0.z, v2.z, c0, c2, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v3.x, c1, c3, isolevel), interpolate(v1.y, v3.y, c1, c3, isolevel), interpolate(v1.z, v3.z, c1, c3, isolevel)); p += 1
            newvert[p] = Vector3(interpolate(v1.x, v2.x, c1, c2, isolevel), interpolate(v1.y, v2.y, c1, c2, isolevel), interpolate(v1.z, v2.z, c1, c2, isolevel)); p += 1
            
    return newvert[:p]
```

### Edge Cases and Pitfalls
*   **Division by Zero**: If the scalar values at the two endpoints of an edge are equal ($a == b$), the interpolation formula involves division by zero. The source code handles this by printing a warning ('1') and using the midpoint formula $(x+y)/2.0$ [S1, unofficial].
*   **Buffer Overflow**: The algorithm checks `p < (ind - 20)` before writing to `newvert`. If this condition is not met, vertex generation is skipped to prevent out-of-bounds memory access [S1, unofficial].
*   **Incomplete Case Handling**: The provided source code [S1, unofficial] does not explicitly handle all 16 tetrahedral cases (e.g., cases with 3 or 4 vertices inside, or cases like 0x0B, 0x0D, 0x0E). A complete implementation must define the interpolation logic for all cases [S1, unofficial].

## Subtopics

### [Octree-Based Isosurface Extraction](7786-octree-based-isosurface-extraction.md)
This method extracts isosurfaces from volumetric scalar data by traversing a hierarchical octree structure to identify active regions, thereby avoiding the processing of empty or uniform space. It distinguishes itself from sibling methods like [LOD-Aware Hierarchical Isosurface Search](10909-lod-aware-hierarchical-isosurface-search.md) by relying on implicit spatial subdivision (recursive even subdivision) rather than explicit spatial indexing structures like kd-trees, which reduces memory overhead at the cost of potentially less efficient range pruning for non-spatially clustered data.

### [LOD-Aware Hierarchical Isosurface Search](10909-lod-aware-hierarchical-isosurface-search.md)
LOD-Aware Hierarchical Isosurface Search (DYNAISOLOD) is a method for extracting isosurfaces from structured grid data by searching a multi-resolution voxel tree (LODTree) for cells containing the isovalue at a user-specified level-of-detail (LOD). It solves the problem of interactive exploration of large simulation datasets where the isosurface threshold is unknown or dynamic, allowing scientists to select the detail of the resulting surface to maintain interactive frame rates. Unlike [Octree-Based Isosurface Extraction](7786-octree-based-isosurface-extraction.md) which operates in geometry space assuming stable underlying geometry, DYNAISOLOD operates in voxel space, representing LOD as differently sized virtual voxels (e.g., 1x1x1, 2x2x2). This approach is necessary because dynamic isosurface thresholds imply no stable underlying geometry.

### Distance Field Computation with BVH
Computes distance fields for isosurfaces using bounding volume hierarchies (BVH-trees) accelerated by a pre-computed upper bound from heuristic sampling [S2]. The downsampling factor for distance fields is typically 8 in each dimension [S2]. Lower resolution distance fields (downscale 8) introduce an average difference of 1.5% in similarity map entries compared to higher resolution (downscale 4), which is deemed acceptable for performance [S2]. Downscaling by 8 reduces computation time significantly; increasing accuracy to a downscale of 4 increases total time 3.5-fold and similarity map calculation 7.8× longer [S2]. Using downscale 8 instead of 4 yields a 7.8× speedup for similarity map calculation at the cost of a 1.5% average difference in map entries [S2].

### Isosurface-based Partial DMV
Generates a partial Diamond Multiresolution Volume (DMV) by retaining all diamonds whose range intersects the predetermined isovalue(s) [S3]. It also retains ancestors of required diamonds to ensure transitive closure, even if their range does not intersect the isovalue [S3].

## Operating characteristics
*   **Time Complexity**: The method processes each tetrahedron in the domain. The complexity is linear with respect to the number of tetrahedra, $O(N)$, where $N$ is the number of cells [S1, unofficial]. The specific implementation includes a buffer overflow check that may skip processing, potentially affecting performance predictability [S1, unofficial].
*   **Memory Complexity**: The output vertex array `newvert` size is bounded by the source code's definition ($256 \times 256 \times 400$) [S1, unofficial].
*   **Strengths**: Simple implementation, direct mapping to tetrahedral grids, explicit handling of edge cases (via midpoint fallback) [S1, unofficial].
*   **Limitations**: The provided source code [S1, unofficial] is incomplete (missing cases), uses a fixed buffer size, and relies on a specific interpolation formula with `abs()` which may deviate from standard linear interpolation [S1, unofficial].

## Background
The method is based on the "Domain search" implementation found in a GitHub repository [S1, unofficial]. The code is licensed under the GNU General Public License [S1, unofficial]. The specific algorithm details, including the interpolation formula and case handling, are derived from the source code provided in [S1, unofficial]. The method is related to tetrahedral marching cubes, a variant of the marching cubes algorithm that decomposes cubes into tetrahedra to avoid ambiguities [S1, unofficial].

## Sources
[S1] yashwanth850/Domain-search-isosurface-extraction, https://github.com/yashwanth850/Domain-search-isosurface-extraction, fetched 2026-10-27 (unofficial)
[S2] Efficient GPU-Accelerated Computation of Isosurface ..., https://academicweb.nd.edu/~cwang11/papers/pvis17-ism.pdf, fetched 2026-10-30
[S3] Supercubes: A High-Level Primitive for Diamond Hierarchies, https://doi.org/10.1109/tvcg.2009.186, fetched 2026-10-28
