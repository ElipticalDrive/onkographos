# Performance Optimization via Lookup Table

Also called: Pre-computed connectivity

## Overview
This method accelerates isosurface extraction on arbitrary polyhedral grids by pre-computing vertex connectivity for all possible sign configurations and storing them in a lookup table for rapid access during extraction [S1]. It solves the problem of high computational cost in general cell geometries by replacing on-the-fly topological analysis with table lookups [G].

## How it works
**Inputs:** Scalar field values at cell vertices, cell geometry (vertex coordinates), and isovalue $\tilde{\phi}$ [G].
**Outputs:** Isosurface mesh (vertices and triangles) [G].

**Data Structures:**
*   **Lookup Table (LUT):** A data structure storing pre-computed connectivity for each possible cell configuration (e.g., $2^8$ for cubes) for rapid access during extraction [S1].
*   **Cell Configuration Index:** An integer derived from the sign patterns of the scalar field values relative to the isovalue for all vertices in a cell [G].

**Steps:**
1.  **Pre-computation:** For each cell type, determine the isosurface connectivity for all possible sign patterns and store them in the LUT [S1].
2.  **Iteration:** For each cell in the grid:
    a. Evaluate the scalar field $\phi_v$ at each vertex $v$ [G].
    b. Compute the sign pattern relative to $\tilde{\phi}$ for each vertex [G].
    c. Construct the configuration index from the sign pattern [G].
    d. Retrieve the connectivity list from the LUT using the configuration index [G].
    e. Generate intersection points and triangles based on the retrieved connectivity and linear interpolation [G].

**Formulas:**
Not given in the sources.

**Parameters:**
*   $\tilde{\phi}$: Isosurface value. Specific test values include 0.5 and 1.05 [S1].

**Edge Cases:**
*   **Degenerate Cases:** When $\phi_v = \tilde{\phi}$, consistent tie-breaking rules must be applied to ensure topological consistency [G].
*   **Precision:** Floating-point comparisons for sign determination must be robust to avoid missing intersections or generating artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_isosurface_lookup_table(grid, isovalue, lut):
    """
    Extract isosurface using pre-computed lookup table.
    
    Args:
        grid: Object containing cells and vertex scalar values.
        isovalue: The scalar value for the isosurface.
        lut: Pre-computed lookup table mapping configuration index to vertex triplets.
        
    Returns:
        List of triangles (triplets of interpolated vertex positions).
    """
    triangles = []
    
    for cell in grid.cells:
        # 1. Get scalar values at cell vertices
        vertex_scalars = [grid.scalar_values[v] for v in cell.vertices]
        
        # 2. Determine configuration index from sign patterns
        config_index = 0
        for i, scalar in enumerate(vertex_scalars):
            if scalar >= isovalue:
                config_index |= (1 << i)
        
        # 3. Retrieve connectivity from LUT
        # LUT entries store vertex indices that form triangles for this configuration
        connectivity = lut[config_index]
        
        # 4. Generate triangles based on connectivity
        for tri_indices in connectivity:
            p0 = interpolate_vertex(cell.vertices[tri_indices[0]], cell.vertices[tri_indices[1]], 
                                    vertex_scalars[tri_indices[0]], vertex_scalars[tri_indices[1]], isovalue)
            p1 = interpolate_vertex(cell.vertices[tri_indices[1]], cell.vertices[tri_indices[2]], 
                                    vertex_scalars[tri_indices[1]], vertex_scalars[tri_indices[2]], isovalue)
            p2 = interpolate_vertex(cell.vertices[tri_indices[2]], cell.vertices[tri_indices[0]], 
                                    vertex_scalars[tri_indices[2]], vertex_scalars[tri_indices[0]], isovalue)
            triangles.append((p0, p1, p2))
            
    return triangles

def interpolate_vertex(v1, v2, s1, s2, isovalue):
    """Linear interpolation of vertex position based on scalar values."""
    if s2 == s1:
        return v1
    t = (isovalue - s1) / (s2 - s1)
    return v1 + t * (v2 - v1)
```

## Subtopics

### [Tetrahedral Marching Cubes (5-tetrahedra method)](4547-tetrahedral-marching-cubes-5-tetrahedra-method.md)
Extracts isosurfaces from regular voxel grids by decomposing cubes into five tetrahedra and performing linear interpolation within each tetrahedron. It covers all 81 possible sign patterns, including degenerate cases, and is deterministic and topology-agnostic, solving $V - L = 0$ directly. Choose it when avoiding the topological ambiguities of standard Marching Cubes is critical.

### [Tetrahedral Marching Cubes Neighbor Lookup](11620-tetrahedral-marching-cubes-neighbor-lookup.md)
Provides anchor displacements ($\Delta_i$) and neighbor tetrahedron offsets ($t_i$) for vertices surrounding a specific cube corner to map tetrahedra for isosurface extraction. It serves as a performance optimization component for the 5-tetrahedra method. Choose it when optimizing the neighbor traversal speed of the 5-tetrahedra method.

## Operating characteristics
**Time Complexity:** $O(1)$ per cell for lookup, after $O(2^N)$ pre-computation [G].
**Memory Complexity:** $O(2^N)$ for the LUT, where $N$ is the number of vertices per cell [G].
**Measured Performance:** On an iMac Pro (2017, 2.3 GHz Intel Xeon W), using `-fopenmp` with all available threads achieves a $\times 6$ speedup compared to single-threaded execution of the proposed algorithm [S1]. The proposed algorithm without LUT optimization is on average 1.8 times slower than the method in [19] on the same hardware [S1].
**Strengths:** Generalizes to arbitrary cell geometries and provides fast runtime with pre-computation [G].
**Limitations:** High memory usage for cells with many vertices ($2^N$ entries) and upfront pre-computation cost [G].
**When to use:** Use when extracting isosurfaces from arbitrary polyhedral grids requires CPU acceleration and memory budget allows storing the connectivity table [G].
**When not to use:** Avoid when cell vertex counts are highly variable or extremely large, as the $2^N$ memory requirement becomes prohibitive [G].

## Background
Described in the context of a new isosurface extraction approach on arbitrary grids [S1]. The work applies to several grid types and notes that pre-computing connectivity could accelerate CPU time to obtain efficiency similar to marching cubes [S1].

## Sources
[S1] A new isosurface extraction method on arbitrary grids, https://doi.org/10.1016/j.jcp.2021.110579, fetched 2026-10-26
