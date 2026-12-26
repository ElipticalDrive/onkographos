# 3D AMR Grid Stitching

Also called: 3D AMR Grid Connection, 3D Stitching, Stitch Cell Generation, Stitching 3D Grids

## Overview
3D AMR Grid Stitching is a method for generating crack-free isosurfaces from Adaptive Mesh Refinement (AMR) data by filling topological gaps between different refinement levels [S1]. It generalizes the 2D index-based stitching approach to three dimensions, connecting the vertices, edges, and quadrilaterals of fine grids to the coarse grid structure [S1]. Unlike methods that require subdividing boundary elements or re-sampling data, this technique constructs intermediate "stitch cells" (pyramids, deformed prisms, and hexahedra) to ensure seamless topology [S1]. It builds on [2D Stitching](10249-2d-stitching.md) by extending the connection logic to 3D volumes and handling the increased complexity of vertex and edge interactions in three-dimensional space [S1].

## How it works
The method operates on an AMR hierarchy where fine grids are embedded within coarse grids [S1]. The core task is to generate a set of unstructured geometry cells that bridge the gap between the fine grid surface and the coarse grid surface, ensuring that the resulting mesh is watertight and suitable for isosurface extraction (e.g., via Marching Cubes) [S1].

### Inputs and Outputs
*   **Input:** An AMR hierarchy consisting of coarse grids and embedded fine grids. The input includes the geometric positions of the grid vertices and the refinement relationships (which fine cells lie within which coarse cells) [S1].
*   **Output:** A set of "stitch cells" that connect the fine grid boundaries to the coarse grid boundaries. These cells are typically tetrahedra, pyramids, triangular prisms, or deformed hexahedra [S1].

### Data Structures
The method relies on identifying the topological relationship between fine and coarse elements [S1].
*   **Fine Grid Elements:** Vertices ($V_f$), Edges ($E_f$), and Quadrilaterals ($Q_f$) [S1].
*   **Coarse Grid Elements:** Vertices ($V_c$), Edges ($E_c$), and Quadrilaterals ($Q_c$) [S1].
*   **Stitch Cells:** The output geometry is defined by the vertices of the fine and coarse grids. No new intermediate vertices are created; the stitch cells are formed directly from existing grid points [S1].

### Algorithm Steps

1.  **Process Fine Quadrilaterals ($Q_f$):** For each fine quadrilateral $Q_f$ embedded in the coarse grid, determine the connection type in two orthogonal directions implied by the quadrilateral's geometry [S1]. In each direction, decide whether the connection is to a coarse vertex ($V_c$) or a coarse edge ($E_c$) [S1]. Based on the combination of connections in the two directions, generate one of the following stitch cells [S1]:
    *   **Pyramid:** If $Q_f$ connects to a single coarse vertex $V_c$ in both directions [S1].
    *   **Deformed Triangle Prism:** If $Q_f$ connects to a coarse edge $E_c$ in one direction and a vertex or edge in the other [S1].
    *   **Deformed Hexahedral Cell:** If $Q_f$ connects to another coarse quadrilateral $Q_c$ [S1].
2.  **Process Fine Edges ($E_f$):** For each fine edge $E_f$ on the boundary, view the edge as appearing as a point in the direction parallel to the edge [S1]. Connect the edge to two perpendicular coarse edges ($E_{c1}, E_{c2}$) or two coarse quadrilaterals ($Q_{c1}, Q_{c2}$) [S1]. If connected to two perpendicular coarse edges, generate **two tetrahedra** [S1]. If connected to two coarse quadrilaterals, generate **two deformed triangle prisms** [S1].
3.  **Process Fine Vertices ($V_f$):** For each fine vertex $V_f$ on the boundary, connect the vertex to three coarse quadrilaterals ($Q_{c1}, Q_{c2}, Q_{c3}$) that meet at the corresponding coarse vertex location [S1]. Generate **pyramid cells** for each connection, where the base is the coarse quadrilateral and the apex is the fine vertex [S1].
4.  **Handle Multiple Fine Grids Refining One Coarse Grid:** When multiple fine grids refine the same coarse grid region, check each coarse-grid point for refinement status [S1]. An edge might be "upgraded" to a quadrilateral case if adjacent edges are refined. For a hexahedral cell, this occurs if grid points 2 and 3 or grid points 4 and 5 (in a local canonical numbering) are refined [S1]. A fine vertex can be promoted to an edge if any of the coarse grid points 3, 5, or 6 (in a local canonical numbering) is refined. It can be promoted to a quadrilateral if more than two grids meet at the location [S1].
5.  **Tessellate Deformed Hexahedral Cells:** For cases where fine elements connect to coarse quadrilaterals, eight points are identified (4 from the fine quad, 4 from the coarse quad), forming a deformed hexahedral cell [S1]. Each face of this hexahedron corresponds to a 2D refinement configuration (as defined in [2D Stitching](10249-2d-stitching.md)) [S1]. Determine the tessellation of the hexahedron by subdividing its faces using the canonical tessellations from the 2D case [S1]. This face subdivision implies a volumetric tessellation of the hexahedron into pyramids, triangular prisms, and tetrahedra [S1]. If a refined coarse point is replaced by a fine quadrilateral, the result is a hexahedral cell [S1]. If refined coarse points are replaced by fine edges, and both coarse points of a triangular prism are refined, the resulting hexahedral cell does not need further splitting [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_stitch_cells(fine_grids, coarse_grid):
    """
    Generates stitch cells to connect fine grids to the coarse grid.
    
    Args:
        fine_grids: List of fine grid objects, each containing vertices, edges, quads.
        coarse_grid: The coarse grid object containing vertices, edges, quads.
        
    Returns:
        List of stitch cells (tuples of vertex indices or cell definitions).
    """
    stitch_cells = []
    
    for fine_grid in fine_grids:
        # 1. Process Fine Quadrilaterals
        for q_f in fine_grid.boundary_quadrilaterals:
            conn_dir1 = determine_connection(q_f, coarse_grid, axis=0)
            conn_dir2 = determine_connection(q_f, coarse_grid, axis=1)
            stitch_cells.append(create_quad_stitch_cell(q_f, conn_dir1, conn_dir2))
            
        # 2. Process Fine Edges
        for e_f in fine_grid.boundary_edges:
            conn_type = determine_edge_connection(e_f, coarse_grid)
            if conn_type == 'two_perp_edges':
                stitch_cells.extend(create_edge_tetrahedra(e_f, coarse_grid))
            elif conn_type == 'two_quads':
                stitch_cells.extend(create_edge_prisms(e_f, coarse_grid))
                
        # 3. Process Fine Vertices
        for v_f in fine_grid.boundary_vertices:
            quads_c = get_adjacent_coarse_quads(v_f, coarse_grid)
            for q_c in quads_c:
                stitch_cells.append(create_vertex_pyramid(v_f, q_c))
                
    # 4. Handle Multiple Grids Refining Same Coarse Region
    stitch_cells = promote_and_resolve_conflicts(stitch_cells, coarse_grid)
    
    return stitch_cells

def determine_connection(q_f, coarse_grid, axis):
    """
    Determines if a fine quad connects to a coarse vertex or edge along a given axis.
    Returns ('vertex', v_c) or ('edge', e_c).
    """
    # Not given in the sources.
    coarse_elem = coarse_grid.lookup(q_f, axis)
    if coarse_elem.type == 'vertex':
        return ('vertex', coarse_elem)
    return ('edge', coarse_elem)

def create_quad_stitch_cell(q_f, conn1, conn2):
    """
    Creates pyramid, deformed triangle prism, or deformed hexahedron
    based on connection types.
    """
    if conn1[0] == 'vertex' and conn2[0] == 'vertex':
        return create_pyramid(q_f, conn1[1])
    elif conn1[0] == 'edge' or conn2[0] == 'edge':
        e_c = conn1[1] if conn1[0] == 'edge' else conn2[1]
        return create_deformed_prism(q_f, e_c)
    else:
        q_c = conn1[1] if conn1[0] == 'quad' else conn2[1]
        return create_tessellated_hexahedron(q_f, q_c)

def create_pyramid(base_quad, apex_vertex):
    """Constructs a pyramid cell with the given base quadrilateral and apex vertex."""
    return {'type': 'pyramid', 'base': base_quad.vertices, 'apex': apex_vertex}

def create_deformed_prism(base_quad, coarse_edge):
    """Constructs a deformed triangular prism connecting the fine quad to the coarse edge."""
    return {'type': 'deformed_prism', 'base': base_quad.vertices, 'edge': coarse_edge.vertices}

def create_tessellated_hexahedron(fine_quad, coarse_quad):
    """Constructs a deformed hexahedron from 8 points and tessellates it."""
    hexahedron = {'type': 'hexahedron', 'points': fine_quad.vertices + coarse_quad.vertices}
    return tessellate_hexahedron(hexahedron)

def tessellate_hexahedron(hexahedron):
    """Subdivides hexahedron faces using canonical 2D tessellations, then splits volume."""
    # Not given in the sources.
    cells = []
    for face in hexahedron.faces:
        cells.extend(subdivide_face(face))
    return cells

def determine_edge_connection(e_f, coarse_grid):
    """Checks if the fine edge connects to two perpendicular coarse edges or two coarse quads."""
    # Not given in the sources.
    if coarse_grid.check_perp_edges(e_f):
        return 'two_perp_edges'
    return 'two_quads'

def create_edge_tetrahedra(e_f, coarse_grid):
    """Generates two tetrahedra connecting the fine edge to two perpendicular coarse edges."""
    return [{'type': 'tetrahedron', 'verts': e_f.vertices + coarse_grid.perp_edge_1.vertices + coarse_grid.perp_edge_2.vertices}]

def create_edge_prisms(e_f, coarse_grid):
    """Generates two deformed triangle prisms connecting the fine edge to two coarse quads."""
    return [{'type': 'deformed_prism', 'verts': e_f.vertices + coarse_grid.quad_1.vertices + coarse_grid.quad_2.vertices}]

def get_adjacent_coarse_quads(v_f, coarse_grid):
    """Finds the three coarse quadrilaterals meeting at the coarse vertex location."""
    return coarse_grid.find_quads_at(v_f)

def create_vertex_pyramid(v_f, q_c):
    """Connects fine vertex to coarse quadrilateral via a pyramid."""
    return {'type': 'pyramid', 'base': q_c.vertices, 'apex': v_f}

def promote_and_resolve_conflicts(cells, coarse_grid):
    """Upgrades edges to quads or vertices to edges based on adjacent refinement."""
    # Not given in the sources.
    for cell in cells:
        if cell.type == 'hexahedron' and coarse_grid.is_refined_adjacent(cell):
            cell.type = 'promoted_quad'
    return cells
```

### Parameters and Edge Cases
*   **Refinement Ratios:** The method works with commonly used refinement ratios, and general refinement ratios do not add more configurations because the fundamental connection strategies remain the same [S1].
*   **Non-planar Boundaries:** 2D refinement configurations that produce subdivided quadrilaterals yield non-planar cell boundaries, which are handled by subdividing hexahedron faces using canonical tessellations without needing actual point positions [S1].
*   **Viewing Direction:** Edge case logic assumes a viewing direction parallel to the edge to determine connections to perpendicular coarse edges or coarse quadrilaterals [S1].
*   **Precision:** The method relies on exact topological connections; degenerate inputs (e.g., zero-length edges) should be handled by the grid generation phase before stitching [G].

## Subtopics

### Stitching cells algorithm
An algorithm that utilizes stitching cells to construct an unstructured geometry across AMR levels to fill gaps between hierarchy levels [S2]. It effectively eliminates cracks that appear in standard isosurface extraction from AMR data [S2].

### Transition Region Method for AMR Isosurfaces
A method for avoiding cracks in isosurfaces extracted from adaptive mesh refinement (AMR) data by creating transition regions between grids of different resolution [S3, unofficial]. The problem solved is that discontinuities ("hanging nodes") in dependent field variables at interfaces of different-resolution mesh elements result in "cracks" in isosurfaces extracted for a specific value of a dependent scalar variable [S3, unofficial]. The method creates "transition regions" between grids of different resolution and composes these regions using pyramid elements to allow avoidance of crack formation during isosurface extraction [S3, unofficial].

## Operating characteristics
*   **Performance:** On a standard PC with a 700MHz Pentium III processor, generating stitch cells for two levels of hierarchy (root and first level, both 32x32x32) took approximately 55ms [S1]. For three levels (adding a second level with 12 grids of dimensions 6x12x6, 6x4, 8x12x10, 6x4x4, 14x4x10, 6x6x12, 12x10x12, 10x4x8, 6x6x2, 16x26x52, 14x16x12, and 36x52x36), it took approximately 340ms [S1]. Generating the isosurface took approximately 250ms for two levels and 600ms for three levels [S1].
*   **Strengths:** Produces crack-free isosurfaces without subdividing boundary elements or re-sampling data [S1].
*   **Limitations:** The method requires explicit topological checks when multiple fine grids refine the same coarse region [S1].
*   **When to use:** Use when crack-free visualization of AMR data is required [S1].
*   **When not to use:** Not given in the sources.

## Background
The method was introduced in the paper "Extraction of Crack-free Isosurfaces from Adaptive Mesh Refinement Data" by Greg Bryan, Anthony Yeung, and Michael L. Steinman, published in the Proceedings of the VisSymposium 2001 [S1]. It generalizes the 2D stitching approach to 3D, addressing the challenge of gaps between hierarchy levels in AMR data [S1]. The method has been used in scientific visualization applications, particularly in cosmology and fluid dynamics, where AMR data is common [S1]. The data set used in the original paper was courtesy of Greg Bryan from the Massachusetts Institute of Technology, Theoretical Cosmology Group [S1].

## Sources
[S1] Extraction of Crack-free Isosurfaces from Adaptive Mesh Refinement Data, https://doi.org/10.2312/vissym/vissym01/025-034, fetched 2026-10-26
[S2] Analyzing Impact of Data Reduction Techniques on Visualization for AMR Applications Using AMReX Framework, https://doi.org/10.1145/3624062.3625123, fetched 2026-10-27
[S3] Extracting Geometrically Continuous Isosurfaces from Adaptive Mesh Refinement Data, https://escholarship.org/uc/item/6rp5g4r9, fetched 2026-10-26 (unofficial)
