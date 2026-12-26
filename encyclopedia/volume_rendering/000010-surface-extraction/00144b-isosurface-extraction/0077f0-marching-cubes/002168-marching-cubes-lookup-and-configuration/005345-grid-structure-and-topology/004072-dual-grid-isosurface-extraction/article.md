# Dual Grid Isosurface Extraction

Also called: Dual Grid Marching Cubes, Weber et al. (2001b, 2003a) method

## Overview
Dual Grid Isosurface Extraction extracts crack-free isosurfaces from cell-centered Adaptive Mesh Refinement (AMR) data by interpreting cell centers as vertices of a new dual grid, thereby avoiding the dangling nodes that cause discontinuities in standard vertex-centered Marching Cubes [S1][S2, unofficial]. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md), which requires vertex-centered data, this method natively handles cell-centered AMR data without resampling [S1][S2, unofficial]. It differs from polygon-filling or triangle-fan approaches by using a procedural tessellation scheme to fill inter-level gaps with specific geometric primitives, ensuring no t-junctions are produced [S2, unofficial].

## How it works
**Inputs and Outputs:** The input is a hierarchical AMR dataset containing cell-centered scalar values [S1][S2, unofficial]. The output is a manifold, crack-free triangular mesh representing the isosurface [S1][S2, unofficial].

**Data Structures:** The method operates on the original AMR grid, which defines cell boundaries and cell-centered values [S1]. It constructs a dual grid, a vertex-centered structure where each vertex corresponds to a cell center from the original grid and stores the original scalar value [S1][S2, unofficial]. It also uses stitch cells, which are geometric primitives (tetrahedra, pyramids, triangle prisms, and deformed cubes) used to fill gaps between dual grids of different refinement levels [S2, unofficial]. Exact memory layouts, bit packing, and field sizes are not given in the sources [S1][S2, unofficial].

**Steps:**
1. Construct the dual grid by mapping each cell center of the original AMR grid to a vertex in the dual grid [S1].
2. Recognize that the dual grid shrinks by one cell in each axial direction relative to the original grid, creating a geometric gap between coarse and fine dual grids [S1].
3. Fill the gaps between hierarchy levels with stitch cells using a procedural scheme [S2, unofficial]. The scheme constrains the stitch mesh by the boundaries of the coarse and fine dual grids and ensures no t-junctions are produced, as t-junctions would lead to cracks [S1][S2, unofficial].
4. Extract isosurface portions within the rectilinear cells of the dual grids utilizing the standard Marching Cubes algorithm [S2, unofficial].
5. Extract isosurface portions within the gaps using Marching Cubes adapted for the specific geometry of the stitch cells, which requires appropriate case tables for these non-rectilinear cell types [S2, unofficial].

**Formulas:** Not given in the sources [S1][S2, unofficial].

**Parameters:** Not given in the sources [S1][S2, unofficial].

**Pitfalls:** If the tessellation filling the gaps does not share complete boundary faces with the rectilinear cells of the dual grid, cracks can result [S2, unofficial]. This occurs because the same curved contour on the boundary may be represented at different detail levels, such as a single line on a rectilinear face versus a polyline on triangular faces [S2, unofficial].

## Subtopics

### [Dual Grid Isosurface Extraction with Stitch Cells](10500-dual-grid-isosurface-extraction-with-stitch-cells.md)
This variant extracts crack-free isosurfaces from cell-centered AMR data by constructing a dual grid and filling inter-level gaps with specific geometric primitives called "stitch cells". It sets itself apart from previous crack-fixing solutions by using a rigorous tessellation scheme that ensures only vertices, edges, and complete faces are shared between cells. Choose this variant when working with cell-centered AMR data and topological consistency is required without interpolation artifacts.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Measured Performance and Scaling:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:** Produces crack-free isosurfaces from cell-centered AMR data and maintains topological consistency by avoiding dangling nodes [S1][S2, unofficial].
*   **Limitations:** Requires implementation of Marching Cubes for non-rectilinear cell types (stitch cells) and procedural generation of stitch cells adds implementation complexity [S2, unofficial].
*   **When to use:** When extracting isosurfaces from cell-centered AMR data and crack-free results are required without resampling to vertex-centered formats [S1][S2, unofficial].
*   **When not to use:** When data is already vertex-centered and standard Marching Cubes suffices, or when computational overhead of handling complex stitch cell topology is prohibitive [S2, unofficial].

## Background
The method was developed by Weber et al. in 2001 and 2003 [S2, unofficial]. It addresses the problem of "dangling nodes" in fine levels of AMR hierarchies, which cause cracks in extracted isosurfaces even if values are consistent with interpolation schemes [S1]. The approach interprets cell centers as vertices of a dual grid, leveraging the natural gap created by this transformation to prevent dangling nodes [S1].

## Sources
[S1] Extraction of Crack-free Isosurfaces from Adaptive Mesh Refinement Data, https://doi.org/10.2312/vissym/vissym01/025-034, fetched 2026-10-26
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
