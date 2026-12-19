# Dual Grid Isosurface Extraction with Stitch Cells

Also called: Crack-free Isosurface Extraction via Dual Grids and Stitch Cells, Dual Grid Method, First Approach

## Overview
This method extracts crack-free isosurfaces from cell-centered Adaptive Mesh Refinement (AMR) data by constructing a dual grid from cell centers and filling inter-level gaps with specific geometric primitives called "stitch cells" [S1, S2, unofficial]. Unlike standard Marching Cubes which requires vertex-centered data and creates dangling nodes (and thus cracks) when applied to cell-centered AMR, this approach preserves original data values and topological consistency without interpolation artifacts [S2, unofficial]. It sets itself apart from previous crack-fixing solutions (such as polygon filling or triangle fans) by using a rigorous tessellation scheme that ensures only vertices, edges, and complete faces are shared between cells [S2, unofficial].

## How it works
**Inputs:**
*   An AMR hierarchy of cell-centered scalar fields.
*   An isovalue $v_{iso}$.

**Outputs:**
*   A manifold triangle mesh representing the isosurface.

**Data Structures:**
1.  **Original Grid:** Standard AMR structure where each cell $C$ has a center position $\mathbf{p}_c$ and a scalar value $v_c$.
2.  **Dual Grid:** A new grid where the vertices are the centers of the original cells. Each dual cell corresponds to an original cell.
3.  **Stitch Cells:** Geometric primitives used to fill gaps between coarse and fine dual grids. Types include:
    *   Tetrahedra (in 2D or specific 3D configurations, though 3D gaps primarily use other shapes to maintain quadrilateral faces).
    *   Pyramids.
    *   Triangle prisms.
    *   Deformed cubes.
    *   *Constraint:* In 3D, cells must share complete quadrilateral faces. Pure tetrahedra are generally avoided in the gap filling if they result in triangular faces shared with quadrilateral faces of the dual grid, unless the topology is managed via edge/vertex sharing only [S2, unofficial].

**Algorithm Steps:**

1.  **Construct Dual Grid:**
    For each patch in the AMR hierarchy, interpret the cell centers as the vertices of a new patch. Connect adjacent cell centers to form the dual grid cells. The scalar value for each dual cell is the original cell-centered value $v_c$ [S1, S2, unofficial].

2.  **Extract Isosurfaces in Dual Grids:**
    Apply the standard Marching Cubes algorithm to each dual grid cell.
    *   Use the original cell-centered values directly.
    *   Do not interpolate values to vertices; Marching Cubes performs linear interpolation along edges based on the corner values [S2, unofficial].
    *   This eliminates dangling nodes because every vertex in the dual grid corresponds to a valid data point in the original grid [S2, unofficial].

3.  **Identify Gaps:**
    Identify regions where fine-level dual grids meet coarse-level dual grids. These gaps arise because the dual grid vertices of the fine level do not align with the dual grid vertices of the coarse level [S1, S2, unofficial].

4.  **Tessellate Gaps with Stitch Cells:**
    Fill the identified gaps using a procedural tessellation scheme.
    *   **Constraints:**
        1.  Only the gap region is tessellated.
        2.  The complete gap region is tessellated (no holes).
        3.  Adjacent cells share only vertices, edges, and complete faces (quadrilaterals in 3D) [S2, unofficial].
    *   **Procedure:**
        *   Determine the boundary between the coarse and fine dual grids.
        *   Generate stitch cells (pyramids, prisms, deformed cubes) that bridge the coarse dual vertices to the fine dual vertices.
        *   Ensure that the faces of the stitch cells that interface with the dual grids are quadrilaterals to maintain compatibility with the dual grid's topology [S2, unofficial].

5.  **Extract Isosurfaces in Stitch Cells:**
    Apply Marching Cubes to the stitch cells.
    *   Define appropriate case tables for the specific geometry of each stitch cell type (tetrahedra, pyramids, prisms, deformed cubes) [S1, unofficial].
    *   Use the scalar values associated with the vertices of the stitch cells. These values are derived from the original cell-centered data of the adjacent coarse and fine cells [S1, unofficial].

6.  **Handle Multiple Patches:**
    When multiple fine patches are adjacent:
    *   Merge adjacent fine grids.
    *   "Upgrade" edges to quadrilaterals and vertices to edges to handle the connectivity correctly between neighboring fine patches and the coarse background [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_isosurface_amr_dual_grid(AMR_hierarchy, isovalue):
    """
    Extracts a crack-free isosurface from cell-centered AMR data using dual grids and stitch cells.
    """
    mesh_triangles = []
    
    # Step 1 & 2: Process each patch in the AMR hierarchy
    for patch in AMR_hierarchy:
        # Construct dual grid vertices from cell centers
        dual_vertices = [cell.center for cell in patch.cells]
        # Dual grid cells correspond to original cells
        dual_cells = patch.cells 
        
        # Extract isosurface using standard Marching Cubes on dual cells
        # Values are taken directly from cell centers
        patch_triangles = marching_cubes_dual(dual_vertices, dual_cells, isovalue)
        mesh_triangles.extend(patch_triangles)

    # Step 3 & 4: Identify and fill gaps between levels
    gaps = identify_gaps(AMR_hierarchy)
    
    for gap in gaps:
        # Determine stitch cell types based on gap geometry
        # Constraints: Share only vertices, edges, and quad faces
        stitch_cells = generate_stitch_cells(gap.coarse_boundary, gap.fine_boundary)
        
        # Step 5: Extract isosurface in stitch cells
        for cell in stitch_cells:
            # Use specific case tables for the stitch cell geometry
            # Values interpolated from original cell centers at the stitch cell vertices
            cell_triangles = marching_cubes_stitch(cell, isovalue)
            mesh_triangles.extend(cell_triangles)

    # Step 6: Handle adjacent fine patches
    # Merge adjacent fine grids and upgrade topology
    mesh_triangles = merge_adjacent_fine_patches(mesh_triangles, AMR_hierarchy)
    
    return mesh_triangles

def marching_cubes_dual(vertices, cells, isovalue):
    """
    Standard Marching Cubes on dual grid.
    Vertices are cell centers. Values are cell-centered values.
    """
    triangles = []
    for cell in cells:
        # Get values at the 8 corners of the dual cell
        # Note: In dual grid, corners of a cell are centers of neighboring original cells
        corner_values = get_corner_values(cell)
        # Perform standard MC lookup and edge interpolation
        cell_triangles = standard_marching_cubes_step(corner_values, isovalue)
        triangles.extend(cell_triangles)
    return triangles

def marching_cubes_stitch(cell, isovalue):
    """
    Marching Cubes for stitch cells (pyramids, prisms, etc.).
    Requires specific case tables for non-hexahedral geometries.
    """
    # Determine geometry type (pyramid, prism, etc.)
    geom_type = cell.geometry_type
    # Get values at vertices
    corner_values = get_vertex_values(cell)
    # Use pre-defined case tables for this specific stitch cell type
    cell_triangles = marching_cubes_stitch_step(geom_type, corner_values, isovalue)
    return cell_triangles

def generate_stitch_cells(coarse_boundary, fine_boundary):
    """
    Procedurally generate stitch cells to fill the gap.
    Ensures quad faces are shared with dual grids.
    """
    stitch_cells = []
    # Algorithm to tessellate the volume between coarse and fine boundaries
    # using pyramids, prisms, and deformed cubes.
    # Implementation details depend on the specific topology of the boundary.
    # [G] Specific tessellation logic is complex and depends on the number of 
    # refined points on the coarse face.
    return stitch_cells
```

**Parameters:**
*   **Isovalue:** The scalar threshold for extraction.
*   **Stitch Cell Types:** Tetrahedra, pyramids, triangle prisms, deformed cubes [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Dangling Nodes:** Standard Marching Cubes on cell-centered data creates dangling nodes (vertices present only in fine levels) causing cracks. The dual grid approach eliminates this by using cell centers [S2, unofficial].
*   **T-Junctions:** If gaps are not filled with stitch cells that share complete faces, t-junctions will lead to visible cracks [S1, unofficial].
*   **3D Face Constraints:** In 3D, cells must share quadrilateral faces. Pure tetrahedra cannot be used if they result in triangular faces shared with quadrilateral faces of the dual grid [S2, unofficial].
*   **Adjacent Fine Patches:** Special care is required when multiple fine patches are adjacent. Edges must be upgraded to quadrilaterals and vertices to edges to maintain connectivity [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of cells in the AMR hierarchy, plus the overhead of generating and processing stitch cells. The complexity of stitch cell generation depends on the boundary complexity between coarse and fine levels.
*   **Memory Complexity:** Requires storage for the dual grid (same number of cells as original, but different connectivity) and the stitch cells. The stitch cells add overhead proportional to the surface area of the refinement boundaries.
*   **Measured Performance:** Tested on an AMR simulation of star cluster formation (Root level 32x32x32) [S2, unofficial].
*   **Strengths:**
    *   Crack-free isosurfaces.
    *   No interpolation of data values (uses original cell-centered values), avoiding interpolation artifacts [S2, unofficial].
    *   Maintains topological consistency.
*   **Limitations:**
    *   Complex implementation due to the need for multiple stitch cell types and case tables.
    *   Requires careful handling of adjacent fine patches.
    *   The dual grid structure may not preserve the "identity" of original cells as easily as node-centered methods (e.g., Fang et al. [S1, unofficial]).

## Background
*   **Origin:** Developed by Weber et al. (2001b, 2003a) [S1, unofficial].
*   **History:** Previous crack-fixing solutions for AMR isosurfaces included creating polygons to fit cracks (Shu et al., 1995), collapsing polylines to lines (Shekhar et al., 1996), and creating triangle fans (Westermann et al., 1999) [S2, unofficial]. The dual grid method was introduced as a "First Approach" to avoid interpolation and maintain topological consistency [S2, unofficial].
*   **Usage:** Used in the visualization of AMR data, particularly in scientific domains like astrophysics (e.g., star cluster formation simulations) [S2, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Visualization Tools for Adaptive Mesh Refinement Data, https://www.vacet.org/publications/AMRVisJune2007.pdf, fetched 2026-10-27 (unofficial)
