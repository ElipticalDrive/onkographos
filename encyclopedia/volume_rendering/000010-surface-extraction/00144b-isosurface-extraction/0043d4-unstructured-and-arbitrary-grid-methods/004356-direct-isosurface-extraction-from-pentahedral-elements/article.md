# Direct Isosurface Extraction from Pentahedral Elements

Also called: Hybrid Grid Isosurface Extraction, Pentahedral Marching Cubes

## Overview
This method extracts isosurfaces from scalar fields defined on hybrid unstructured grids containing pentahedral elements (square pyramids and right triangular prisms) directly, avoiding the need to subdivide non-tetrahedral cells into tetrahedra or use indirect triangulation methods [S1]. It sets itself apart from siblings like [Isosurface extraction on arbitrary polyhedral grids](951-isosurface-extraction-on-arbitrary-polyhedral-grids.md) by leveraging specific topological look-up tables for pentahedral shapes, maintaining the efficiency and topological correctness of marching algorithms without the overhead of cell decomposition [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A hybrid unstructured grid containing square pyramids and right triangular prisms, with a scalar value assigned to each vertex [S1]. A target isovalue $v_{\text{iso}}$ is specified [G].
*   **Output:** A triangular mesh representing the isosurface [G].

**Data Structures:**
Two pre-computed look-up tables (LUTs) are required, one for square pyramidal cells and one for triangular prismatic cells [S1].
*   **Square Pyramid LUT:** Maps the 5-bit vertex sign classification to a set of triangle connectivity indices [G].
*   **Triangular Prism LUT:** Maps the 6-bit vertex sign classification to a set of triangle connectivity indices [G].
*   **Edge Interpolation:** For each intersected edge, the intersection point is computed via linear interpolation between vertex values [G].

**Numbered Steps:**
1.  **Grid Traversal:** Iterate through all cells in the hybrid grid [G]. Identify pentahedral cells (square pyramids or triangular prisms) [S1]. Skip or delegate other cell types to sibling methods [G].
2.  **Vertex Classification:** For each pentahedral cell, determine the sign of the scalar value at each vertex relative to $v_{\text{iso}}$ [G]. Let $s_i = \text{sign}(v_i - v_{\text{iso}})$ for vertex $i$, treating $s_i = 0$ as positive for deterministic tie-breaking [G].
3.  **Index Lookup:** Construct a bit-mask index from the signs: 5 bits for a square pyramid, 6 bits for a triangular prism [G]. Use this index to retrieve the pre-computed topology from the corresponding LUT [S1].
4.  **Edge Intersection Calculation:** For each edge specified in the LUT entry, calculate the intersection point $P$ between vertices $A$ and $B$ with values $v_A$ and $v_B$:
    $$ P = A + \frac{v_{\text{iso}} - v_A}{v_B - v_A} (B - A) $$
    [G]
5.  **Triangle Generation:** Assemble triangles using the computed intersection points according to the connectivity pattern from the LUT [S1].
6.  **Output Assembly:** Append the generated triangles to the output mesh [G].

**Parameters:**
*   $v_{\text{iso}}$: The scalar isovalue [G].
*   LUTs: Pre-computed tables derived from topological analysis of pentahedral shapes [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Cases:** If a vertex lies exactly on the isosurface ($v_i = v_{\text{iso}}$), a consistent tie-breaking rule (e.g., treating zero as positive) must be applied to ensure deterministic topology [G].
*   **Topological Consistency:** LUTs must be constructed with accurate topological considerations to guarantee shared edges between adjacent cells produce consistent intersection points and connectivity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_isosurface_pentahedral(grid, isovalue):
    """
    Extract isosurface from a grid containing pentahedral cells.
    grid: A list of cells. Each cell has a type ('pyramid' or 'prism'),
          a list of vertex indices, a list of vertex scalar values,
          a list of vertex positions, and a list of edge vertex pairs.
    isovalue: The target scalar value.
    Returns: A list of triangles, where each triangle is a tuple of 3 vertex positions.
    """
    triangles = []
    # LUTs map case indices to lists of triangles.
    # Each triangle is a list of 3 edge indices.
    # Exact topology entries are derived from topological analysis of pentahedral shapes [S1].
    pyramid_lut = {0: [], ..., 31: []}  # 5-bit index
    prism_lut = {0: [], ..., 63: []}    # 6-bit index

    for cell in grid.cells:
        if cell.type not in ('pyramid', 'prism'):
            continue

        # Step 2: Vertex Classification
        signs = [1 if cell.vertex_scalars[v] >= isovalue else -1 for v in cell.vertex_indices]

        # Step 3: Index Lookup
        if cell.type == 'pyramid':
            case_index = sum((1 << i) for i, s in enumerate(signs) if s == 1)
            topology_entries = pyramid_lut[case_index]
        else:
            case_index = sum((1 << i) for i, s in enumerate(signs) if s == 1)
            topology_entries = prism_lut[case_index]

        # Step 4 & 5: Edge Intersection and Triangle Generation
        for tri_edges in topology_entries:
            points = []
            for e_idx in tri_edges:
                v1_idx, v2_idx = cell.edge_vertices[e_idx]
                v1_pos, v2_pos = cell.vertex_positions[v1_idx], cell.vertex_positions[v2_idx]
                v1_val, v2_val = cell.vertex_scalars[v1_idx], cell.vertex_scalars[v2_idx]
                # Linear interpolation [G]
                t = (isovalue - v1_val) / (v2_val - v1_val)
                points.append(v1_pos + t * (v2_pos - v1_pos))
            triangles.append(tuple(points))
    return triangles
```

## Subtopics

### [Parametric Isosurface Interpolation for Pentahedral Cells](25685-parametric-isosurface-interpolation-for-pentahedral-cells.md)
Parametric isosurface interpolation extracts isosurfaces of scalar fields defined on hybrid unstructured grids containing pentahedral elements directly, avoiding subdivision into tetrahedra or indirect triangulation. It sets itself apart from sibling methods by defining a continuous parametric representation using barycentric coordinates and an axial parameter, ensuring continuity across element boundaries without intermediate mesh conversion.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of pentahedral cells, $O(N)$, where $N$ is the number of pentahedral cells in the grid [G]. The lookup and interpolation steps are constant time per cell [G].
*   **Memory Complexity:** Dominated by the storage of the grid and the two small look-up tables [G]. The LUTs are small and fixed size [G].
*   **Strengths:** Direct processing of hybrid grids without subdivision; maintains topological correctness; efficient due to LUT-based approach [S1].
*   **Limitations:** Only handles pentahedral elements directly; other cell types require separate handling or conversion [S1]. The construction of the LUTs requires careful topological analysis [S1].
*   **When to use:** When working with hybrid unstructured grids that contain square pyramids and triangular prisms, and when avoiding the overhead of tetrahedral subdivision is desired [S1].
*   **When not to use:** When the grid contains only tetrahedra or hexahedra (use Marching Tetrahedra or Marching Cubes respectively), or when the grid contains arbitrary polyhedra without pentahedral structure [G].

## Background
The method is based on the basic ideas underlying the well-established marching cubes and marching tetrahedra algorithms, which are applied to hexahedral and tetrahedral elements, respectively [S1]. It was developed to address the limitations of indirect methods that subdivide non-tetrahedral cells into tetrahedra or triangulate intersection points using standard algorithms, which can introduce errors or inefficiencies [S1]. By using appropriate look-up tables, it is possible to process nearly all types of hybrid unstructured grids used in practical applications without the need for indirect methods [S1].

## Sources
[S1] ISOSURFACE EXTRACTION FROM HYBRID UNSTRUCTURED GRIDS CONTAINING PENTAHEDRAL ELEMENTS, https://doi.org/10.5220/0003852506600669, fetched 2026-10-26
