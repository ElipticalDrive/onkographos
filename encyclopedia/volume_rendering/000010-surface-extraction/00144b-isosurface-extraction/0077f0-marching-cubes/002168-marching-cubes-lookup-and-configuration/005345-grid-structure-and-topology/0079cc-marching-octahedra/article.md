# Marching Octahedra

Also called: MMO, Modified Marching Octahedra, Modified Marching Octs, Octahedral Isosurfacing, Octahedral Isosurfacing with Topological Consistency

## Overview
Marching Octahedra is an isosurface extraction method designed for data sampled on a Body-Centred Cubic (BCC) lattice. It substitutes octahedral cells for the tetrahedral cells of the BCC Delaunay complex to reduce the total cell count compared to Marching Tetrahedra, while maintaining topological consistency. It differs from its sibling [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by operating on a BCC lattice structure rather than a Cartesian grid, and from [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) by using explicit polyhedral cell decomposition rather than dual mesh construction. The method is distinguished by its handling of Case 3 ambiguity, which does not produce surface cracks due to the triangular face topology of the octahedron.

## How it works
### Inputs and Outputs
- **Input**: Scalar field values $v_i$ defined on the vertices of a BCC lattice. The lattice consists of a primary cubic lattice and a secondary lattice offset by $(0.5, 0.5, 0.5)$ relative to the primary.
- **Output**: A set of triangles representing the isosurface at a specified `isovalue`.

### Data Structures
The algorithm processes individual octahedral cells. An octahedron in the BCC lattice is defined by 6 vertices. The vertices are indexed $0$ to $5$. The specific connectivity depends on whether the octahedron is formed around a primary lattice point or a secondary lattice point. For implementation, the local vertex indices must map to global lattice coordinates.

The core data structure is the **Case Table**, which maps a 6-bit case index to a list of triangle edge indices. Unlike Marching Cubes which has 12 edges, an octahedron has 12 edges as well, but the connectivity is different.

### Numbered Steps

1.  **Lattice Decomposition**: Decompose the BCC lattice into octahedral cells. Each octahedron is associated with a shared edge, referred to as the **spine**. The spine is an edge shared by four tetrahedra in the underlying Delaunay complex. In the primary/secondary lattice view, the spine connects a primary vertex to a secondary vertex, or vice versa, depending on the specific decomposition choice (Section 6 of [S1]).

2.  **Vertex Classification**: For each octahedron, classify each of its 6 vertices $v_j$ as above or below the `isovalue`.
    $$ b_j = \begin{cases} 1 & \text{if } v_j > \text{isovalue} \\ 0 & \text{otherwise} \end{cases} $$
    Compute the case index $C$ by packing these bits. The bit order must be consistent with the Case Table.
    $$ C = \sum_{j=0}^{5} b_j 2^j $$

3.  **Case Selection**:
    -   There are 6 basic topological cases for an octahedron (excluding symmetries and complements).
    -   **Case 3** is ambiguous in terms of triangle count. It can be tessellated as **3A** (2 triangles) or **3B** (4 triangles).
    -   **Basic Marching Octahedra**: Always choose Case 3A. This minimizes triangle count but may not match the topology of the underlying tetrahedral decomposition.
    -   **Modified Marching Octahedra (MMO)**: Choose between 3A and 3B based on the spine to guarantee topological consistency with the underlying tetrahedral mesh.
        -   Identify the two vertices "above" the isovalue in Case 3.
        -   If these two vertices lie along the **spine** of the octahedron, use **Case 3B**.
        -   Otherwise, use **Case 3A**.

4.  **Edge Intersection Calculation**: For each edge of the octahedron that connects a vertex with $b=0$ to a vertex with $b=1$, compute the intersection point. Let the edge connect vertices $P_1$ (value $v_1$) and $P_2$ (value $v_2$).
    $$ t = \frac{\text{isovalue} - v_1}{v_2 - v_1} $$
    $$ P_{intersect} = P_1 + t (P_2 - P_1) $$
    If $|v_2 - v_1| < \epsilon$, use the midpoint $[G]$.

5.  **Triangle Generation**: Look up the triangle definitions for the selected case (3A or 3B) in the Case Table. Each entry in the table specifies a sequence of edge indices. For each triplet of edge indices $(e_1, e_2, e_3)$, create a triangle using the precomputed intersection points on those edges.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_octahedron_case_index(vertex_values, isovalue):
    """
    Computes the 6-bit case index for an octahedron.
    vertex_values: list of 6 scalar values at the octahedron vertices.
    isovalue: the threshold value.
    Returns: integer case index 0-63.
    """
    case_index = 0
    for i in range(6):
        if vertex_values[i] > isovalue:
            case_index |= (1 << i)
    return case_index

def interpolate_octahedron_edge(p1, p2, v1, v2, isovalue):
    """
    Interpolates the intersection point on an edge of the octahedron.
    p1, p2: 3D coordinates of the edge vertices.
    v1, v2: scalar values at p1 and p2.
    isovalue: the threshold value.
    Returns: 3D coordinate of the intersection.
    """
    denom = v2 - v1
    if abs(denom) < 1e-8:
        return (p1 + p2) / 2.0
    t = (isovalue - v1) / denom
    return p1 + t * (p2 - p1)

def get_case_triangles(case_index, isovalue, vertex_values, vertex_positions, spine_vertices):
    """
    Extracts triangles for a single octahedron.
    case_index: precomputed case index.
    spine_vertices: tuple of two vertex indices that form the spine of this octahedron.
    """
    # Determine if we use 3A or 3B for Case 3
    # Case 3 corresponds to specific bit patterns. 
    # In the basic 6-case model, Case 3 is the one with 3 vertices above and 3 below,
    # where the topology allows two tessellations.
    # We need to identify if the current case_index corresponds to the ambiguous Case 3.
    # Based on [S1], Case 3 has 3 vertices above.
    # We check if the two "above" vertices are the spine vertices.
    
    above_vertices = [i for i in range(6) if vertex_values[i] > isovalue]
    
    use_3b = False
    # Check if this is the ambiguous case (3 above, 3 below)
    if len(above_vertices) == 3:
        # Check if the two above vertices are the spine vertices
        # Note: The spine has 2 vertices. The case 3 has 3 above vertices.
        # [S1] states: "if the two vertices 'above' the isosurface are along the spine"
        # This implies that in the specific configuration of Case 3, 
        # the "above" set includes the spine endpoints? 
        # Re-reading [S1]: "if the two vertices 'above' the isosurface are along the spine"
        # This phrasing is slightly ambiguous. It likely means: 
        # In the tetrahedral decomposition, the spine is the shared edge.
        # If the two vertices of the spine are both above the isovalue, then use 3B.
        # Let's assume spine_vertices contains the indices of the two spine endpoints.
        
        spine_set = set(spine_vertices)
        above_set = set(above_vertices)
        
        # If both spine vertices are above the isovalue
        if spine_set.issubset(above_set):
            use_3b = True
            
    # Lookup table for octahedra. 
    # Structure: case_index -> list of triangles. 
    # Each triangle is a tuple of 3 edge indices.
    # Edge indices 0-11 correspond to the 12 edges of the octahedron.
    # The mapping of edge indices to vertex pairs must be consistent.
    # Example structure (simplified, actual indices depend on vertex ordering):
    # OCTAHEDRA_TABLE = {
    #     0: [], # No intersection
    #     ...
    #     case_3a_index: [(e1, e2, e3), ...],
    #     case_3b_index: [(e1, e2, e3), ...],
    # }
    
    # Since the exact table is not provided in text, we assume a function exists
    # that returns the correct edge triplets for the given case and 3A/3B choice.
    triangles = get_octahedra_table_triangles(case_index, use_3b)
    
    result_triangles = []
    for tri_edges in triangles:
        p1 = interpolate_octahedron_edge(
            vertex_positions[tri_edges[0].v1], 
            vertex_positions[tri_edges[0].v2], 
            vertex_values[tri_edges[0].v1], 
            vertex_values[tri_edges[0].v2], 
            isovalue
        )
        p2 = interpolate_octahedron_edge(
            vertex_positions[tri_edges[1].v1], 
            vertex_positions[tri_edges[1].v2], 
            vertex_values[tri_edges[1].v1], 
            vertex_values[tri_edges[1].v2], 
            isovalue
        )
        p3 = interpolate_octahedron_edge(
            vertex_positions[tri_edges[2].v1], 
            vertex_positions[tri_edges[2].v2], 
            vertex_values[tri_edges[2].v1], 
            vertex_values[tri_edges[2].v2], 
            isovalue
        )
        result_triangles.append((p1, p2, p3))
        
    return result_triangles
```

### Parameters
- **isovalue**: The scalar threshold.
- **Topology Mode**: `Basic` (always 3A) or `Modified` (spine-based selection).

### Edge Cases and Pitfalls
- **Ambiguity Resolution**: Unlike Marching Cubes, Case 3 in Marching Octahedra does not cause cracks because the triangular faces of the octahedron have only one possible case configuration [S1]. Therefore, choosing 3A or 3B does not affect surface continuity, only topology and triangle count.
- **Spine Identification**: In Modified Marching Octahedra, correctly identifying the spine is critical for topological consistency with the underlying tetrahedral mesh. The spine is the edge shared by the four constituent tetrahedra [S1].
- **Boundary Conditions**: The BCC lattice has primary and secondary sub-lattices. Boundary handling requires care, as secondary vertices may lie outside the primary domain. Solutions include using pyramidal cells or adding an extra layer of secondary vertices [S1].

## Operating characteristics
- **Triangle Count**: Marching Octahedra generates fewer triangles than Marching Tetrahedra but more triangles per cell than Marching Cubes. The average number of triangles per cell for Basic Marching Octahedra is 4.00, and for Modified Marching Octahedra is 4.07, compared to 2.85 for Marching Cubes [S1]. This is because octahedron vertices have degree 4 (requiring a minimum of 2 triangles to separate one vertex) compared to cube vertices with degree 3 (minimum 1 triangle) [S1].
- **Complexity**: Time complexity is linear with respect to the number of octahedral cells. Memory complexity is dominated by the storage of the scalar field and the output triangle mesh.
- **Performance**: While it reduces the cell count compared to the full Delaunay tetrahedral mesh, the reduction in triangle count is not sufficient to compete with Marching Cubes on a resampled Cartesian lattice in terms of raw rendering performance [S1].

## Background
- **Origin**: Introduced by [S1] (Isosurfaces on Optimal Regular Samples, 2003).
- **Development**: The method was developed to address the inefficiency of the Delaunay complex on BCC lattices, which has a substantially increased number of polyhedral cells compared to Cartesian grids. By substituting octahedra (and later hexahedra) for tetrahedra, the authors aimed to reduce the computational cost while maintaining the benefits of BCC sampling.
- **Usage**: Used in volume rendering and scientific visualization where BCC sampling is natural or advantageous, such as in certain image processing or physical simulation contexts.

## Sources
[S1] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
