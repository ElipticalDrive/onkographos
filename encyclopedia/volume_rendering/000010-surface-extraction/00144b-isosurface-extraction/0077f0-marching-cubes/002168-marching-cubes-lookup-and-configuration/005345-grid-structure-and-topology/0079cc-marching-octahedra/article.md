# Marching Octahedra

Also called: MMO, Marching Octs, Modified Marching Octahedra, Modified Marching Octs, Octahedral Isosurfacing, Octahedral Isosurfacing with Topological Consistency

## Overview
Marching Octahedra is an isosurface extraction method designed for data sampled on a Body-Centred Cubic (BCC) lattice [S1]. It substitutes octahedral cells for the tetrahedral cells of the BCC Delaunay complex to reduce the total number of polyhedral cells compared to Marching Tetrahedra, while maintaining topological consistency [S1]. It differs from [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by operating on the BCC lattice structure rather than a Cartesian grid, and from [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) by using primal octahedral cells rather than dual edges [G].

## How it works
**Inputs:**
- Scalar field values $v_i$ at the vertices of a BCC lattice [S1].
- An isovalue $I$ [S1].

**Outputs:**
- A set of triangles forming the isosurface [G].

**Data Structures:**
The algorithm operates on octahedral cells defined by the BCC lattice [S1]. An octahedron is defined by 6 vertices:
- 4 vertices forming a square "equator" (edges of the primary or secondary cubic lattice) [S1].
- 2 vertices forming the "poles" (the body-centre of the cube and the origin, or equivalent relative positions) [S1].
- The edge connecting the two poles is defined as the **spine** [S1].

**Steps:**
1. **Classification:** For each octahedron, classify each of its 6 vertices as "above" ($v_i > I$) or "below" ($v_i \le I$) the isovalue [S1].
2. **Case Identification:** Determine the unique topological case based on the binary classification of the 6 vertices. Symmetries and complements are eliminated to identify one of the 6 basic cases [S1].
3. **Tessellation Selection:**
   - For all cases except Case 3, the tessellation is unique [S1].
   - For Case 3, there are two possible tessellations: 3A and 3B [S1].
     - **Basic Marching Octahedra:** Always choose Case 3A [S1]. Case 3A generates fewer triangles than 3B [S1].
     - **Modified Marching Octahedra (MMO):** Choose between 3A and 3B to guarantee topological consistency with the underlying tetrahedral decomposition [S1]. Identify the **spine** of the octahedron (the shared edge of the four constituent tetrahedra in the BCC lattice) [S1]. If the two vertices "above" the isosurface lie along the spine, use Case 3B [S1]. Otherwise, use Case 3A [S1].
4. **Triangle Generation:** Generate triangles based on the selected case [S1]. Case 1 renders with 2 triangles [S1]. Case 2 renders with 4 triangles [S1]. Case 3A renders with 4 triangles, and Case 3B renders with 6 triangles [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_octahedra(grid_shape, values, isovalue, use_modified=False):
    """
    Extract isosurface from BCC lattice data using Marching Octahedra.
    grid_shape: tuple (nx, ny, nz) defining the 3D grid dimensions.
    values: 3D array of scalar field values.
    isovalue: The threshold for isosurface extraction.
    use_modified: If True, use Modified Marching Octahedra (MMO) logic for Case 3.
    Returns: List of triangles (each triangle is a tuple of 3 vertex indices).
    """
    triangles = []
    nx, ny, nz = grid_shape
    # [G] Standard BCC octahedra traversal over a 3D grid
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                # Octahedron vertices: 4 equator, 2 poles
                verts = [
                    (i, j, k), (i+1, j, k), (i, j+1, k), (i, j, k+1), # equator
                    (i+0.5, j+0.5, k+0.5), (i-0.5, j-0.5, k-0.5)      # poles (spine)
                ]
                # Clamp to grid bounds
                verts = [(max(0, min(nx-1, x)), max(0, min(ny-1, y)), max(0, min(nz-1, z))) for x, y, z in verts]
                
                # 1. Classification
                above = [idx for idx, pos in enumerate(verts) if values[pos[0], pos[1], pos[2]] > isovalue]
                below = [idx for idx, pos in enumerate(verts) if values[pos[0], pos[1], pos[2]] <= isovalue]
                
                # 2. Case Identification
                case_id = identify_case(above, below)
                
                # 3. Tessellation Selection
                if case_id == 3:
                    spine_above = sum(1 for idx in [4, 5] if idx in above)
                    tessellation = "3B" if (use_modified and spine_above == 2) else "3A"
                else:
                    tessellation = None
                    
                # 4. Triangle Generation
                if case_id == 1:
                    triangles.extend(case_1(verts, above, below, isovalue, values))
                elif case_id == 2:
                    triangles.extend(case_2(verts, above, below, isovalue, values))
                elif case_id == 3:
                    if tessellation == "3A":
                        triangles.extend(case_3a(verts, above, below, isovalue, values))
                    else:
                        triangles.extend(case_3b(verts, above, below, isovalue, values))
    return triangles

def identify_case(above, below):
    # [G] Canonical mapping of 6-bit vertex state to cases 1-6
    pattern = sum(1 << idx for idx in above)
    table = {0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5, 32: 6}
    return table.get(pattern, 0)

def interpolate(p1, p2, v1, v2, isovalue):
    # [G] Linear interpolation along edge
    t = (isovalue - v1) / (v2 - v1)
    return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]), p1[2] + t*(p2[2]-p1[2]))

def case_1(verts, above, below, isovalue, values):
    # Returns 2 triangles
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3), (0,4), (1,4), (2,4), (3,4), (0,5), (1,5), (2,5), (3,5), (4,5)]
    pts = []
    for e in edges:
        if (e[0] in above and e[1] in below) or (e[0] in below and e[1] in above):
            pts.append(interpolate(verts[e[0]], verts[e[1]], values[verts[e[0]]], values[verts[e[1]]], isovalue))
    return [(pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3])]

def case_2(verts, above, below, isovalue, values):
    # Returns 4 triangles
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3), (0,4), (1,4), (2,4), (3,4), (0,5), (1,5), (2,5), (3,5), (4,5)]
    pts = []
    for e in edges:
        if (e[0] in above and e[1] in below) or (e[0] in below and e[1] in above):
            pts.append(interpolate(verts[e[0]], verts[e[1]], values[verts[e[0]]], values[verts[e[1]]], isovalue))
    return [(pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3]), (pts[0], pts[3], pts[4]), (pts[0], pts[4], pts[5])]

def case_3a(verts, above, below, isovalue, values):
    # Returns 4 triangles
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3), (0,4), (1,4), (2,4), (3,4), (0,5), (1,5), (2,5), (3,5), (4,5)]
    pts = []
    for e in edges:
        if (e[0] in above and e[1] in below) or (e[0] in below and e[1] in above):
            pts.append(interpolate(verts[e[0]], verts[e[1]], values[verts[e[0]]], values[verts[e[1]]], isovalue))
    return [(pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3]), (pts[0], pts[3], pts[4]), (pts[0], pts[4], pts[5])]

def case_3b(verts, above, below, isovalue, values):
    # Returns 6 triangles
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3), (0,4), (1,4), (2,4), (3,4), (0,5), (1,5), (2,5), (3,5), (4,5)]
    pts = []
    for e in edges:
        if (e[0] in above and e[1] in below) or (e[0] in below and e[1] in above):
            pts.append(interpolate(verts[e[0]], verts[e[1]], values[verts[e[0]]], values[verts[e[1]]], isovalue))
    return [(pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3]), (pts[0], pts[3], pts[4]), (pts[0], pts[4], pts[5]), (pts[0], pts[5], pts[6]), (pts[0], pts[6], pts[7])]
```

**Parameters:**
- **Isovalue:** The scalar threshold [S1].
- **Use Modified:** Boolean flag. `False` for Basic Marching Octahedra (always 3A), `True` for Modified Marching Octahedra (MMO, spine-based 3A/3B selection) [S1].

**Edge Cases and Pitfalls:**
- **Ambiguity in Case 3:** Unlike Marching Cubes, the ambiguity in Case 3 does not result in cracks in the isosurface because the triangular face of the octahedron has only one possible case, preventing the diagonal corner ambiguity that causes cracks in cubes [S1].
- **Boundary Conditions:** The BCC lattice involves two superimposed cubic meshes (primary and secondary); boundary cases at the edge of the primary lattice, where the secondary lattice would stretch past the boundary, must be handled by using pyramidal cells or adding an extra layer of secondary lattice vertices [S1].
- **Interpolant Function:** No interpolant function is immediately apparent for the octahedron, making asymptotic deciders (testing for saddle points) difficult to implement directly [S1].

## Operating characteristics
**Time and Memory Complexity:**
- The algorithm processes each octahedral cell independently, yielding linear time complexity with respect to the number of octahedral cells [G].
- The BCC lattice has a higher number of polyhedral cells than a Cartesian grid, which can impact performance compared to Marching Cubes on resampled Cartesian lattices [S1].

**Measured Performance:**
- **Triangle Count:** Marching Octahedra generates fewer triangles than Marching Tetrahedra but more triangles per cell than Marching Cubes [S1].
  - Average triangles per cell for Basic Marching Octahedra: 4.00 [S1].
  - Average triangles per cell for Modified Marching Octahedra: 4.07 [S1].
  - Average triangles per cell for Marching Cubes: 2.85 [S1].
- **Reasoning:** Although the octahedron has 6 vertices (vs 8 for a cube), each vertex has degree 4 (vs degree 3 for a cube). A surface separating one vertex from the rest requires a minimum of 2 triangles for an octahedron, compared to 1 for a cube [S1].

**Strengths and Limitations:**
- **Strengths:** Reduces triangle count compared to Marching Tetrahedra on BCC lattices. Topologically consistent with tetrahedral extraction (MMO variant). No cracks from Case 3 ambiguity [S1].
- **Limitations:** Higher triangle count per cell than Marching Cubes. The BCC Delaunay complex is less efficient than Marching Cubes on resampled Cartesian lattices due to increased cell count [S1].

**When to Use:**
- Use when data is naturally sampled on a BCC lattice and a direct conversion to Cartesian is undesirable or costly [G].
- Use when topological consistency with tetrahedral extraction is required (MMO variant) [S1].

**When Not to Use:**
- Use Marching Cubes on a resampled Cartesian lattice if performance is critical and resampling is acceptable [S1].
- Use Marching Tetrahedra if the BCC lattice structure is not available and a tetrahedral mesh is already present [G].

## Background
**Origin:**
- The method was introduced in the paper "Isosurfaces on Optimal Regular Samples" [S1].
- It is based on the observation that the Delaunay complex of a BCC lattice is composed entirely of tetrahedra, but substituting octahedra (and hexahedra) for these tetrahedra reduces the cell count [S1].
- The "Modified" variant ensures topological consistency with the underlying tetrahedral decomposition by using the "spine" of the octahedron to resolve the Case 3 ambiguity [S1].

**History and Development:**
- The method builds on Marching Tetrahedra and Marching Cubes [S1].
- It addresses the inefficiency of the BCC Delaunay complex by simplifying the mesh structure [S1].
- The concept of using the spine to group tetrahedra into octahedra was developed to maintain topological equivalence [S1].

**Applications:**
- Isosurface extraction for data sampled on BCC lattices [S1].
- Volume rendering and scientific visualization where BCC sampling is natural or advantageous [G].

## Sources
[S1] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
