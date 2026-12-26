# 2D Stitching
Also called: Stitching 2D Grids

## Overview
2D Stitching is an index-based tessellation scheme that fills topological gaps between dual grids of different Adaptive Mesh Refinement (AMR) levels using "stitch cells," allowing seamless merging of levels without subdividing boundary elements [S1]. It is distinguished from constrained Delaunay triangulation by avoiding the subdivision of quadrilateral boundary faces, which is non-unique and causes cracks in 3D Marching Cubes extraction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Two adjacent 2D AMR grids (a coarse grid $\Lambda_{coarse}$ and a fine grid $\Lambda_{fine}$) represented by their dual grid vertices and edges, along with an integer refinement ratio $r$ [S1].
*   **Output:** A set of stitch cells (triangles and deformed quadrilaterals) that connect the boundary of the fine grid to the coarse grid [S1].

**Data Structures:**
The method operates on the dual grid representation [S1].
*   **Vertices:** Grid points from the coarse and fine dual grids [S1].
*   **Edges:** Boundary segments of the fine grid dual representation [S1].
*   **Stitch Cells:** Geometric primitives (triangles, quads) defined by vertex indices; no new vertices are generated, only existing vertices from the coarse and fine grids are used [S1].

**Steps:**
1.  Identify the boundary edges and vertices of the fine grid adjacent to the coarse grid [S1].
2.  For each boundary edge, determine the corresponding coarse grid location using the regular grid structure [G].
3.  Check the refinement status of the coarse grid points adjacent to the connection [S1].
4.  Generate edge stitch cells by connecting fine edges to coarse points or edges according to $r$ and the refinement status [S1].
5.  For each boundary vertex, generate vertex stitch cells by connecting it to the coarse grid via two triangles [S1].
6.  Assemble the stitch cells with the original dual grid elements into a single mesh [S1].

**Formulas and Logic:**
**Refinement Ratio:**
Let $r$ be the integer refinement ratio ($r \ge 2$) [S1]. $r$ fine grid cells fit into one coarse grid cell [S1].

**Edge Connections (General $r$):**
For a boundary edge of the fine grid, the connection to the coarse grid depends on $r$:
*   Connect $(r-1)$ consecutive fine edge segments to one common coarse-grid point [S1].
*   Connect every $r$-th fine edge to a coarse edge [S1].

**Edge Connections ($r=2$ Specifics):**
For $r=2$, each fine edge is connected alternatingly to either a vertex or an edge of the coarse grid [S1]. The specific topology depends on whether the coarse grid points adjacent to the connection are refined:
*   If a fine edge connects to a coarse point that is refined, connect it to another fine edge to form a rectilinear cell (quadrilateral) [S1].
*   If both endpoints of a coarse edge are refined, connect the fine edge to another fine edge [S1].
*   If only one endpoint of a coarse edge is refined, apply the same tessellation as other edge cases to maintain consistency [S1].

**Vertex Connections:**
For a boundary vertex $v$ of the fine grid:
*   Connect the vertex to the coarse grid via two triangles [S1].
*   Connect each edge of the vertex to the two coarse edges that are "visible" from it [S1].
*   If a coarse grid point is refined, promote the border vertex to a border-edge segment by connecting it to the other refined grid point, then apply the edge connection logic [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_stitch_cells(fine_boundary_edges, fine_boundary_vertices, coarse_grid, r):
    """
    Generates stitch cells for the boundary between a coarse and fine AMR grid.
    Args:
        fine_boundary_edges: List of edge objects with attributes .v1, .v2
        fine_boundary_vertices: List of vertex objects with attributes .idx
        coarse_grid: Object with methods .is_refined(idx), .get_coarse_edge(idx), .get_visible_coarse_edges(idx), .get_neighbors(idx)
        r: Integer refinement ratio
    Returns:
        List of stitch cells (each cell is a list of vertex indices)
    """
    stitch_cells = []
    edge_index = 0

    # Process boundary edges
    for edge in fine_boundary_edges:
        v1, v2 = edge.v1, edge.v2
        # Coarse index derived from regular grid layout [G]
        coarse_idx = get_coarse_index_from_edge(edge)
        coarse_refined = coarse_grid.is_refined(coarse_idx)

        if coarse_refined:
            # Connect to adjacent fine edge to form rectilinear cell
            adj_edge = None
            for e in fine_boundary_edges:
                if e is not edge and (e.v1 == v2 or e.v2 == v1):
                    adj_edge = e
                    break
            if adj_edge:
                v3, v4 = adj_edge.v1, adj_edge.v2
                stitch_cells.append([v1, v2, v4, v3])
        else:
            # (r-1) segments to coarse point, r-th to coarse edge
            if edge_index % r == 0:
                c1, c2 = coarse_grid.get_coarse_edge(coarse_idx).v1, coarse_grid.get_coarse_edge(coarse_idx).v2
                stitch_cells.append([v1, v2, c2, c1])
            else:
                stitch_cells.append([v1, v2, coarse_idx])
        edge_index += 1

    # Process boundary vertices
    for vertex in fine_boundary_vertices:
        v_idx = vertex.idx
        coarse_v_idx = get_coarse_index_from_vertex(vertex)

        if coarse_grid.is_refined(coarse_v_idx):
            # Promote to border-edge segment by connecting to adjacent refined coarse point
            adj_refined = None
            for neighbor in coarse_grid.get_neighbors(coarse_v_idx):
                if coarse_grid.is_refined(neighbor):
                    adj_refined = neighbor
                    break
            if adj_refined is not None:
                # Apply edge connection logic to the promoted segment [S1]
                pass
        else:
            # Connect via two triangles to visible coarse edges
            visible_edges = coarse_grid.get_visible_coarse_edges(v_idx)
            for i in range(len(visible_edges) - 1):
                c1 = visible_edges[i].v1
                c2 = visible_edges[i+1].v2
                stitch_cells.append([v_idx, c1, c2])

    return stitch_cells

def get_coarse_index_from_edge(edge):
    # Standard index mapping based on regular grid structure [G]
    return edge.v1 // r

def get_coarse_index_from_vertex(vertex):
    # Standard index mapping based on regular grid structure [G]
    return vertex.idx // r
```

**Parameters:**
*   **Refinement ratio $r$:** An integer specifying how many fine grid cells fit into a coarse grid cell [S1]. Typical values are 2 and 4 [S1].

**Edge Cases and Pitfalls:**
*   **Quadrilateral Subdivision:** Quadrilaterals formed by stitching must not be subdivided, as subdivision is not unique and causes cracks in 3D [S1].
*   **Mixed Refinement:** Cases where only one endpoint of a coarse edge is refined must be handled consistently with other edge cases to avoid topological errors [S1].

## Subtopics

### [3D AMR Grid Stitching](10250-3d-amr-grid-stitching.md)
Generalizes the 2D index-based stitching to 3D volumes by constructing intermediate "stitch cells" (pyramids, deformed prisms, hexahedra) to connect fine grid vertices/edges to the coarse grid. It handles the increased complexity of 3D vertex and edge interactions.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Ensures crack-free isosurfaces in 3D by avoiding non-unique quadrilateral subdivision [S1].
*   **Limitations:** Requires dual grid representation and integer refinement ratios [S1].
*   **When to use:** When extracting isosurfaces from AMR data where crack-free connectivity between different refinement levels is critical [S1].
*   **When not to use:** When the grid structure is not hierarchical AMR or when non-integer refinement ratios are required [S1].

## Background
The method was introduced in the context of extracting crack-free isosurfaces from Adaptive Mesh Refinement (AMR) data [S1]. It addresses the problem of gaps between dual grids of different AMR levels that lead to discontinuities in the extracted isosurface [S1]. The approach was chosen over constrained Delaunay triangulation because the latter requires subdividing quadrilateral boundary faces, which is problematic for 3D Marching Cubes extraction [S1].

## Sources
[S1] Extraction of Crack-free Isosurfaces from Adaptive Mesh Refinement Data, https://doi.org/10.2312/vissym/vissym01/025-034, fetched 2026-10-26
