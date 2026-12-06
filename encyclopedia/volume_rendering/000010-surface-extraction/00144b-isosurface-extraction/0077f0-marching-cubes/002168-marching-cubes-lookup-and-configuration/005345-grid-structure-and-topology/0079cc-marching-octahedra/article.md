# Marching Octahedra

Also called: MMO, Marching Octs, Modified Marching Octahedra, Modified Marching Octs, Octahedral Isosurfacing, Octahedral Isosurfacing with Topological Consistency

## Overview
Marching Octahedra is an isosurface extraction method designed for data sampled on a Body-Centred Cubic (BCC) lattice [S1]. It substitutes octahedral cells for the tetrahedral cells of the BCC Delaunay complex to reduce the total cell count compared to Marching Tetrahedra, while maintaining topological consistency [S1]. It differs from its sibling [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by operating on a BCC lattice structure rather than a Cartesian grid, and from [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) by using explicit polyhedral cell decomposition rather than dual mesh construction [G]. The method is distinguished by its handling of Case 3 ambiguity, which does not produce surface cracks due to the triangular face topology of the octahedron [S1].

## How it works
### Inputs and Outputs
- **Input**: Scalar field values $v_i$ defined on the vertices of a BCC lattice [S1]. The lattice consists of a primary cubic lattice and a secondary lattice offset by $(0.5, 0.5, 0.5)$ relative to the primary [S1].
- **Output**: A set of triangles representing the isosurface at a specified `isovalue` [S1].

### Data Structures
The algorithm processes individual octahedral cells [S1]. An octahedron in the BCC lattice is defined by 6 vertices [S1]. The vertices are indexed $0$ to $5$ [G]. The specific connectivity depends on whether the octahedron is formed around a primary lattice point or a secondary lattice point [S1]. For implementation, the local vertex indices must map to global lattice coordinates [G].

The core data structure is the **Case Table**, which maps a 6-bit case index to a list of triangle edge indices [G]. Unlike Marching Cubes which has 12 edges, an octahedron has 12 edges as well, but the connectivity is different [S1].

### Numbered Steps

1.  **Lattice Decomposition**: Decompose the BCC lattice into octahedral cells [S1]. Each octahedron is associated with a shared edge, referred to as the **spine** [S1]. The spine is an edge shared by four tetrahedra in the underlying Delaunay complex [S1]. In the primary/secondary lattice view, the spine connects a primary vertex to a secondary vertex, or vice versa, depending on the specific decomposition choice [S1].

2.  **Vertex Classification**: For each octahedron, classify each of its 6 vertices $v_j$ as above or below the `isovalue` [S1].
    $$ b_j = \begin{cases} 1 & \text{if } v_j < \text{isovalue} \\ 0 & \text{otherwise} \end{cases} $$
    Compute the case index $C$ by packing these bits [S1]. The bit order must be consistent with the Case Table [G].
    $$ C = \sum_{j=0}^{5} b_j 2^j $$

3.  **Case Selection**:
    -   There are 6 basic topological cases for an octahedron (excluding symmetries and complements) [S1].
    -   **Case 3** is ambiguous in terms of triangle count [S1]. It can be tessellated as **3A** (2 triangles) or **3B** (4 triangles) [S1].
    -   **Basic Marching Octahedra**: Always choose Case 3A [S1]. This minimizes triangle count but may not match the topology of the underlying tetrahedral decomposition [S1].
    -   **Modified Marching Octahedra (MMO)**: Choose between 3A and 3B based on the spine to guarantee topological consistency with the underlying tetrahedral mesh [S1].
        -   Identify the two vertices "above" the isovalue in Case 3 [S1].
        -   If these two vertices lie along the **spine** of the octahedron, use **Case 3B** [S1].
        -   Otherwise, use **Case 3A** [S1].

4.  **Edge Intersection Calculation**: For each edge of the octahedron that connects a vertex with $b=0$ to a vertex with $b=1$, compute the intersection point [S1]. Let the edge connect vertices $P_1$ (value $v_1$) and $P_2$ (value $v_2$) [G].
    $$ t = \frac{\text{isovalue} - v_1}{v_2 - v_1} $$
    $$ P_{intersect} = P_1 + t (P_2 - P_1) $$
    If $|v_2 - v_1| < \epsilon$, use the midpoint [G].

5.  **Triangle Generation**: Look up the triangle definitions for the selected case (3A or 3B) in the Case Table [S1]. Each entry in the table specifies a sequence of edge indices [G]. For each triplet of edge indices $(e_1, e_2, e_3)$, create a triangle using the precomputed intersection points on those edges [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_case_index(values, isovalue):
    """Computes the 6-bit case index for an octahedron."""
    case_index = 0
    for i in range(6):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def interpolate_edge(p1, p2, v1, v2, isovalue):
    """Interpolates the intersection point on an edge of the octahedron."""
    denom = v2 - v1
    if abs(denom) < 1e-8:
        return (p1 + p2) / 2.0
    t = (isovalue - v1) / denom
    return p1 + t * (p2 - p1)

def extract_triangles(case_index, vertex_positions, vertex_values, isovalue, spine_indices):
    """Extracts triangles for a single octahedron."""
    # Map each of the 12 octahedron edges to its two vertex indices (0-5)
    edge_to_vertices = [
        (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3),
        (1, 4), (2, 3), (2, 4), (3, 4), (0, 5), (5, 1)
    ]
    
    # Precompute intersection points for all 12 edges
    edge_intersections = []
    for e_idx in range(12):
        v_a, v_b = edge_to_vertices[e_idx]
        edge_intersections.append(interpolate_edge(
            vertex_positions[v_a], vertex_positions[v_b],
            vertex_values[v_a], vertex_values[v_b],
            isovalue
        ))

    # Determine whether to use Case 3A or 3B
    above_count = sum(1 for v in vertex_values if v < isovalue)
    use_3b = False
    if above_count == 3:
        # Case 3 is ambiguous; Modified Marching Octahedra uses the spine to decide
        if all(vertex_values[i] < isovalue for i in spine_indices):
            use_3b = True

    # Lookup triangle definitions from the precomputed case table [S1]
    # The table maps a 6-bit case index to a list of triangles, where each triangle is a tuple of 3 edge indices.
    # For Case 3, the table contains separate entries for 3A and 3B.
    triangles = lookup_octahedron_triangles(case_index, use_3b)

    result = []
    for tri_edges in triangles:
        p1 = edge_intersections[tri_edges[0]]
        p2 = edge_intersections[tri_edges[1]]
        p3 = edge_intersections[tri_edges[2]]
        result.append((p1, p2, p3))
    return result

def lookup_octahedron_triangles(case_index, use_3b):
    """Returns the list of edge triplets for the given case and 3A/3B selection."""
    # Sources do not provide the full 64-entry table; it is precomputed per [S1].
    # Implementation uses a static array of size 64x2 mapping to edge triplets.
    return []
```

### Parameters
- **isovalue**: The scalar threshold [S1].
- **Topology Mode**: `Basic` (always 3A) or `Modified` (spine-based selection) [S1].

### Edge Cases and Pitfalls
- **Ambiguity Resolution**: Unlike Marching Cubes, Case 3 in Marching Octahedra does not cause cracks because the triangular faces of the octahedron have only one possible case configuration [S1]. Therefore, choosing 3A or 3B does not affect surface continuity, only topology and triangle count [S1].
- **Spine Identification**: In Modified Marching Octahedra, correctly identifying the spine is critical for topological consistency with the underlying tetrahedral mesh [S1]. The spine is the edge shared by the four constituent tetrahedra [S1].
- **Boundary Conditions**: The BCC lattice has primary and secondary sub-lattices [S1]. Boundary handling requires care, as secondary vertices may lie outside the primary domain [S1]. Solutions include using pyramidal cells or adding an extra layer of secondary vertices [S1].

## Operating characteristics
- **Triangle Count**: Marching Octahedra generates fewer triangles than Marching Tetrahedra but more triangles per cell than Marching Cubes [S1]. The expected number of triangles per cell is 4.00 for Basic Marching Octahedra and 4.07 for Modified Marching Octahedra, compared to 2.85 for Marching Cubes [S1]. This is because octahedron vertices have degree 4 (requiring a minimum of 2 triangles to separate one vertex) compared to cube vertices with degree 3 (minimum 1 triangle) [S1].
- **Complexity**: Time complexity is linear with respect to the number of octahedral cells [G]. Memory complexity is dominated by the storage of the scalar field and the output triangle mesh [G].
- **Performance**: While it reduces the cell count compared to the full Delaunay tetrahedral mesh, the reduction in triangle count is not sufficient to compete with Marching Cubes on a resampled Cartesian lattice in terms of raw rendering performance [S1].

## Background
- **Origin**: Introduced by [S1] (Isosurfaces on Optimal Regular Samples, 2003) [S1].
- **Development**: The method was developed to address the inefficiency of the Delaunay complex on BCC lattices, which has a substantially increased number of polyhedral cells compared to Cartesian grids [S1]. By substituting octahedra (and later hexahedra) for tetrahedra, the authors aimed to reduce the computational cost while maintaining the benefits of BCC sampling [S1].
- **Usage**: Used in volume rendering and scientific visualization where BCC sampling is natural or advantageous, such as in certain image processing or physical simulation contexts [S1].

## Sources
[S1] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
