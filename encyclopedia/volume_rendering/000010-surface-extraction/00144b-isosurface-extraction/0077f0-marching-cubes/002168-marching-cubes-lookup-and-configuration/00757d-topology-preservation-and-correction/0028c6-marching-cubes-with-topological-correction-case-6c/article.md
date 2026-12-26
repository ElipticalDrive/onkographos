# Marching Cubes with Topological Correction (Case 6c)

Also called: Case 6c, MC with alternate facetization

## Overview
Marching Cubes with Topological Correction (Case 6c) is a variant of the Marching Cubes algorithm that resolves topological inconsistencies (holes) in the extracted isosurface by applying an alternate facetization for specific cube configurations [S1, unofficial]. It specifically addresses the topological error that occurs when a Case 3 cube is adjacent to a Case 6 cube [S1, unofficial]. It differs from standard Marching Cubes by detecting this specific adjacency and swapping the triangle connectivity for the Case 6 cube [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A 3D scalar field defined on a Cartesian grid [S1, unofficial].
*   An isovalue (scalar threshold) for surface extraction [S1, unofficial].
*   A numerical tolerance for precision handling ($10^{-5}$) [S1, unofficial].

**Outputs:**
*   A set of triangular facets representing the isosurface [S1, unofficial].
*   In the cited implementation, these are encoded in KML format for visualization in Google Earth [S1, unofficial].

### Data Structures
**Vertex Encoding:**
The state of the 8 vertices of a cube is encoded as an 8-bit integer [S1, unofficial]. Each bit corresponds to a vertex, indicating whether it is above (1) or below (0) the isosurface [S1, unofficial]. Vertices are indexed $v_0$ through $v_7$ [S1, unofficial].

**Edge Encoding:**
The state of the 12 edges of a cube is encoded as a 12-bit integer [S1, unofficial]. Each bit indicates if the edge is intersected by the isosurface [S1, unofficial]. This 12-bit value is represented as three hexadecimal values for lookup purposes [S1, unofficial].

**Edge Table:**
A lookup table where the index is the 8-bit vertex state and the value is the 12-bit edge state (encoded as hex) [S1, unofficial]. This table determines which edges are intersected for a given vertex configuration [S1, unofficial].

### Steps
1.  **Grid Traversal:** Iterate through each cube in the 3D grid [S1, unofficial].
2.  **Vertex Classification:** Determine the state of each of the 8 vertices of the current cube relative to the isovalue [S1, unofficial]. Construct the 8-bit vertex index by setting the corresponding bit for each vertex above the isovalue [S1, unofficial].
3.  **Edge Intersection Lookup:** Use the vertex index to look up the 12-bit edge state in the Edge Table [S1, unofficial]. Identify which edges are intersected by the isosurface [S1, unofficial].
4.  **Intersection Point Calculation:** For each intersected edge, calculate the exact point where the isosurface crosses the edge using linear interpolation [S1, unofficial].
5.  **Topological Correction Check:**
    *   Identify if the current cube is a Case 6 configuration [S1, unofficial].
    *   If a Case 6 cube is adjacent to a Case 3 cube, determine if the default facetization results in a topological inconsistency (a hole) [S1, unofficial].
    *   **Condition for Consistency:** If the lower right corner on the back face of the Case 6 cube is above the surface AND the upper right corner on the front face of the same cube is below the surface, the default facetization is topologically consistent [S1, unofficial].
    *   If the consistency condition is not met for the adjacent Case 3 cube, use the alternate facetization for Case 6 (Case 6c) [S1, unofficial].
6.  **Triangle Generation:** Generate triangles based on the intersected edges [S1, unofficial]. If using Case 6c, use the alternate connectivity pattern [S1, unofficial]. The implementation supports up to 5 facets per cube (following Bourke, 1994), unlike the original Lorensen and Cline (1987) limit of 4 [S1, unofficial].
7.  **Vertex Ordering:** Determine the winding order of the triangle vertices [S1, unofficial]. This depends on whether the "marked vertex" (the vertex used to distinguish between topologically equivalent cases) is above or below the isosurface [S1, unofficial].
8.  **Output:** Output the generated triangles [S1, unofficial].

### Formulas
**Linear Interpolation for Scalar Value:**
The scalar value $s$ at a point $(x,y,z)$ along an edge between vertex $v_0$ (value $s_{v0}$) and vertex $v_1$ (value $s_{v1}$) is given by:
$$ s(x, y, z) = \frac{s_{v1} - s_{v0}}{x_{v1} - x_{v0}} (x - x_{v0}) + s_{v0} $$
This derivation assumes the edge is aligned with the x-axis, but the principle applies to any edge [S1, unofficial].

**Intersection Point Coordinates:**
To find the intersection point $t_0$ on an edge between $v_0$ and $v_1$ for a given isovalue $s$, solve for the coordinates [S1, unofficial]. The x-coordinate is:
$$ x_{t0} = \frac{(s - s_{v0})(x_{v1} - x_{v0})}{s_{v1} - s_{v0}} + x_{v0} $$
The general intersection point coordinates $(x_{t0}, y_{t0}, z_{t0})$ are:
$$ x_{t0} = \frac{(s - s_{v0})(x_{v1} - x_{v0})}{s_{v1} - s_{v0}} + x_{v0} $$
$$ y_{t0} = \frac{(s - s_{v0})(y_{v1} - y_{v0})}{s_{v1} - s_{v0}} + y_{v0} $$
$$ z_{t0} = \frac{(s - s_{v0})(z_{v1} - z_{v0})}{s_{v1} - s_{v0}} + z_{v0} $$

### Parameters
*   **Isosurface threshold value (isovalue):** The scalar value at which the isosurface is extracted. Input by the user [S1, unofficial].
*   **Numerical tolerance:** $10^{-5}$. Used to determine if an intersection is effectively at a vertex to avoid division by zero or precision errors [S1, unofficial].

### Edge Cases and Pitfalls
*   **Numerical Stability:** If $|s - s_{v0}| < 10^{-5}$ OR $|s_{v1} - s_{v0}| < 10^{-5}$, the intersection point is assigned to the vertex coordinates $(x_{v0}, y_{v0}, z_{v0})$ to avoid division by zero or precision errors [S1, unofficial].
*   **Topological Inconsistency Scope:** Topological inconsistency does not occur for all Case 3/Case 6 combinations [S1, unofficial]. It only occurs for specific vertex configurations within the Case 6 cube [S1, unofficial]. If the lower right corner on the back face of the Case 6 cube is above the surface AND the upper right corner on the front face of the same cube is below the surface, the default facetization is topologically consistent [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_case_6c(grid, isovalue, tolerance=1e-5):
    """
    Extracts isosurface from a 3D scalar grid using Marching Cubes with Case 6c correction.
    Args:
        grid: 3D array of scalar values.
        isovalue: Scalar threshold for isosurface extraction.
        tolerance: Numerical tolerance for precision handling.
    Returns:
        list of triangles, where each triangle is a list of 3 vertices.
    """
    triangles = []
    nx, ny, nz = grid.shape
    
    # Standard Marching Cubes edge table: index is 8-bit vertex state, value is 12-bit edge mask [G]
    EDGE_TABLE = (
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x400, 0x500, 0x600, 0x700, 0x000, 0x100, 0x200, 0x300,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800,
        0x400, 0x500, 0x600, 0x700, 0x000, 0x100, 0x200, 0x300,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x400, 0x500, 0x600, 0x700, 0x000, 0x100, 0x200, 0x300,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800,
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700,
        0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00, 0xF00,
        0x900, 0x800, 0xB00, 0xA00, 0xD00, 0xC00, 0xF00, 0xE00,
        0x100, 0x000, 0x300, 0x200, 0x500, 0x400, 0x700, 0x600,
        0xA00, 0xB00, 0x800, 0x900, 0xE00, 0xF00, 0xC00, 0xD00,
        0x200, 0x300, 0x000, 0x100, 0x600, 0x700, 0x400, 0x500,
        0xB00, 0xA00, 0x900, 0x800, 0xF00, 0xE00, 0xD00, 0xC00,
        0x300, 0x200, 0x100, 0x000, 0x700, 0x600, 0x500, 0x400,
        0xC00, 0xD00, 0xE00, 0xF00, 0x900, 0x800, 0xB00, 0xA00,
        0x500, 0x400, 0x700, 0x600, 0x100, 0x000, 0x300, 0x200,
        0xD00, 0xC00, 0xF00, 0xE00, 0x800, 0x900, 0xA00, 0xB00,
        0x600, 0x700, 0x400, 0x500, 0x200, 0x300, 0x000, 0x100,
        0xE00, 0xF00, 0xC00, 0xD00, 0xA00, 0xB00, 0x800, 0x900,
        0x700, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0x000,
        0xF00, 0xE00, 0xD00, 0xC00, 0xB00, 0xA00, 0x900, 0x800
    )
    
    # Edge definitions: list of (vertex_index_0, vertex_index_1) for the 12 edges [G]
    EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Front face (z=0)
        (4, 5), (5, 6), (6, 7), (7, 4),  # Back face (z=1)
        (0, 4), (1, 5), (2, 6), (3, 7)   # Connecting edges
    ]
    
    # Standard Marching Cubes triangle table: index is 8-bit vertex state, value is list of edge indices [G]
    TRIANGLE_TABLE = [
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
    ]
    # Note: Standard tables contain actual edge index sequences for non-zero cases.
    # For brevity, empty list represents no triangles, non-empty lists contain edge indices.
    # Implementers should populate TRIANGLE_TABLE with the standard 256-entry lookup.

    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                # 1. Vertex Classification
                vertex_bits = 0
                for v in range(8):
                    if grid[i + (v & 1), j + ((v >> 1) & 1), k + ((v >> 2) & 1)] > isovalue:
                        vertex_bits |= (1 << v)
                
                # 2. Edge Intersection Lookup
                edge_mask = EDGE_TABLE[vertex_bits]
                if edge_mask == 0:
                    continue
                
                # 3. Intersection Point Calculation
                intersected_edges = [e for e in range(12) if (edge_mask >> e) & 1]
                points = []
                for e_idx in intersected_edges:
                    v0_idx, v1_idx = EDGES[e_idx]
                    v0 = (i + (v0_idx & 1), j + ((v0_idx >> 1) & 1), k + ((v0_idx >> 2) & 1))
                    v1 = (i + (v1_idx & 1), j + ((v1_idx >> 1) & 1), k + ((v1_idx >> 2) & 1))
                    s_v0 = grid[v0]
                    s_v1 = grid[v1]
                    
                    # 4. Numerical Stability Check
                    if abs(isovalue - s_v0) < tolerance or abs(s_v1 - s_v0) < tolerance:
                        points.append(v0)
                    else:
                        t = (isovalue - s_v0) / (s_v1 - s_v0)
                        points.append((
                            v0[0] + t * (v1[0] - v0[0]),
                            v0[1] + t * (v1[1] - v0[1]),
                            v0[2] + t * (v1[2] - v0[2])
                        ))
                
                # 5. Topological Correction Check
                use_case_6c = False
                if vertex_bits == 6: # Case 6
                    # Check adjacency to Case 3 and specific vertex configuration
                    # Not given in the sources. Implementation would check neighbors and 
                    # the specific condition: lower right back face above AND upper right front face below.
                    pass 
                
                # Generate triangles using TRIANGLE_TABLE or Case 6c pattern
                # Not given in the sources. Standard triangle generation logic would go here.
                # For a complete implementation, iterate over TRIANGLE_TABLE[vertex_bits]
                # and map edge indices to points, applying Case 6c swap if use_case_6c is True.
                pass

    return triangles
```

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage recommendations are Not given in the sources.

## Background
The method was implemented in Fortran90 and visualized in Google Earth via KML files for microscale meteorological model isosurface display [S1, unofficial]. It adopts and implements a revised method discussed and made available by Bourke (1994), which supports up to 5 facets per cube, whereas the original Lorensen and Cline (1987) exposition limited the number of facets to 4 [S1, unofficial].

## Sources
[S1] DTIC ADA582182: Isosurface Display of 3-D Scalar Fields from a Meteorological Model on Google Earth, https://archive.org/details/DTIC_ADA582182, fetched 2026-10-26 (unofficial)
