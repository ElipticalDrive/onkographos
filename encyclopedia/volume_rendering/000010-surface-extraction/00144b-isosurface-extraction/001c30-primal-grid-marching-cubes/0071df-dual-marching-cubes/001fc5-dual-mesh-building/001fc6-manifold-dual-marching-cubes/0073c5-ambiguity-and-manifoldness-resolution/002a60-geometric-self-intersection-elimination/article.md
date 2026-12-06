# Geometric Self-Intersection Elimination

Also called: Ambiguous face treatment, Ju et al. intersection removal

## Overview
Geometric Self-Intersection Elimination is a post-processing step applied to dual mesh isosurfaces extracted from adaptive octrees to remove polygonal self-intersections [S1, unofficial]. It solves the problem where standard dual triangulation of ambiguous faces (configurations 2B or 3B) results in intersecting triangles, which violates manifoldness and causes rendering artifacts [S1, unofficial]. It sets itself apart from regular ambiguity treatments by explicitly increasing vertex and triangle counts to guarantee a self-intersection-free surface, whereas regular treatments preserve manifoldness without necessarily increasing mesh density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of meta-cells representing adjacent grid cells in an adaptive octree; a scalar field defining the volume; the Manifold Dual Marching Cubes (MDMC) lookup table; a resolution strategy (typically 'geometric_fan' or 'hybrid').
*   **Output:** A manifold triangular mesh where ambiguous faces are resolved without self-intersections.

**Data Structures:**
*   **Meta-cell:** Contains a list of faces. Each face has attributes: `adjacent_cells` (list of two cell objects), `edges` (list of edge objects), `vertices` (list of vertex objects).
*   **Cell:** Contains `dual_vertex` (the vertex inside the cell) and `scalar_value`.
*   **Edge:** Contains `length` and `vertices` (list of two grid vertices).
*   **Face:** Contains `edges` (list of four edge objects) and `vertices` (list of four grid vertices).

**Numbered Steps:**
1.  **Identify Ambiguous Faces:** Iterate through all faces in all meta-cells. For each face, retrieve the configurations of the two adjacent cells using the MDMC lookup table. If either cell has configuration 2B or 3B, mark the face as ambiguous [S1, unofficial].
2.  **Select Minimum Edge:** For each ambiguous face, identify the edge with the minimum length among its four edges. Let this edge be $e$ [S1, unofficial].
3.  **Collect Vertices:**
    *   Let $v_e$ be the dual vertex located on edge $e$ (primal vertex).
    *   Let $V_f$ be the set of vertices on the faces of the adjacent cells that contain edge $e$. These are the dual vertices of the faces sharing $e$ [S1, unofficial].
    *   Let $V_c$ be the set of dual vertices located inside the adjacent cells. For a standard dual approach, these are the cell centers. In the hybrid method, they are the dual vertices of the cells [S1, unofficial].
4.  **Generate Triangle Fan:** Instead of a trivial triangulation (which may intersect), create a fan of triangles. Each triangle connects $v_e$ to a vertex $v_f \in V_f$ and a vertex $v_c \in V_c$ [S1, unofficial].
    *   In the basic hybrid method, this results in fans of 6 or 8 triangles per minimum edge [S1, unofficial].
5.  **Optimization (Hybrid Method):** To reduce the excessive polygon count from the basic fan, apply geometric rules from Ju et al. [2006] to substitute large fans with fewer triangles within a valid envelope [S1, unofficial].
6.  **Assemble Mesh:** Add the generated triangles to the mesh. Non-ambiguous faces are processed using standard trivial triangulation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eliminate_self_intersections(meta_cells, scalar_field, dmc_lut):
    """
    Eliminates self-intersections in adaptive dual mesh by replacing 
    trivial triangulations of ambiguous faces with triangle fans.
    """
    mesh = DualMesh()
    
    for meta_cell in meta_cells:
        for face in meta_cell.faces:
            cell_a, cell_b = face.adjacent_cells
            
            # Get configurations from MDMC LUT
            config_a = dmc_lut.get_configuration(cell_a, scalar_field)
            config_b = dmc_lut.get_configuration(cell_b, scalar_field)
            
            # Check for ambiguous cases 2B or 3B
            if config_a in [2, 3] or config_b in [2, 3]:
                # Step 2: Find minimum edge
                min_edge = min(face.edges, key=lambda e: e.length)
                
                # Step 3: Collect vertices
                # v_e is the primal vertex on the edge
                v_e = min_edge.vertex 
                
                # v_f are vertices on faces containing the edge
                # In dual mesh context, these are dual vertices of the faces
                v_f_list = get_face_dual_vertices_containing_edge(face, min_edge)
                
                # v_c are dual vertices inside the adjacent cells
                v_c_list = [cell_a.dual_vertex, cell_b.dual_vertex]
                
                # Step 4: Generate triangle fan
                triangles = []
                for v_f in v_f_list:
                    for v_c in v_c_list:
                        triangles.append(Triangle(v_e, v_f, v_c))
                
                # Step 5: Optimization (Hybrid)
                # Apply Ju et al. rules to reduce fan size if necessary
                # This is a placeholder for the specific geometric rules
                triangles = optimize_fan_size(triangles)
                
                mesh.add_triangles(triangles)
            else:
                # Non-ambiguous face: standard trivial triangulation
                mesh.add_trivial_triangulation(face)
                
    return mesh

def get_face_dual_vertices_containing_edge(face, edge):
    """
    Returns the dual vertices of the faces that share the given edge.
    In a dual mesh, each face has a dual vertex.
    """
    # The edge is shared by two faces in the meta-cell structure
    # We need to identify which faces in the meta_cell contain this edge
    # and return their dual vertices.
    # Note: The exact implementation depends on how 'face' and 'meta_cell' 
    # are structured in the parent article. Assuming 'face' object has 
    # access to its dual vertex or the meta_cell provides face-to-dual mapping.
    # For the purpose of this self-contained pseudocode, we assume 
    # the edge knows its adjacent face dual vertices.
    return edge.adjacent_face_dual_vertices

def optimize_fan_size(triangles):
    """
    Applies geometric rules from Ju et al. [2006] to reduce the number 
    of triangles in the fan while maintaining a valid envelope.
    Not given in the sources.
    """
    return triangles
```

**Parameters:**
*   **Ambiguous Configurations:** 2B and 3B from the Dual Marching Cubes lookup table [S1, unofficial].
*   **Fan Size:** Typically 6 or 8 triangles per minimum edge in the basic hybrid method [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Excessive Polygons:** The basic hybrid method creates an excessive number of polygons per fan [S1, unofficial].
*   **Geometric Rules:** The optimization rules from Ju et al. [2006] are complex and require specific geometric checks to substitute fans with fewer triangles [S1, unofficial].

## Subtopics

### Hybrid Primal-Dual Method
A hybrid method combining primal (vertices on edges) and dual (vertices inside cells) approaches to create intersection-free surfaces in adaptive octrees [S1, unofficial]. It creates a fan of triangles from the minimum edge $e$, connecting vertex $v_e$ (on the edge) to vertices $v_f$ (on faces containing $e$) and dual vertices $v_c$ (inside cells) [S1, unofficial]. It creates fans of eight or six triangles for each minimum edge [S1, unofficial]. A pitfall is the excessive number of polygons created per fan; Ju et al. [2006] provide geometric rules to substitute fans with fewer triangles within a valid envelope [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** The method increases the number of vertices and triangles in the mesh. For a Level 6 tree, vertices increase from 85,220 to 87,138 (+2.2%) and triangles from 41,690 to 44,596 (+7%) [S1, unofficial]. For a Level 7 tree, vertices increase from 299,016 to 302,839 (+1.3%) and triangles from 148,188 to 154,248 (+4.1%) [S1, unofficial].
*   **Time:** Processing time for meta-cells increases slightly. For a Level 6 tree, meta-cell processing time increases from 144s to 154s (+10s). The connection step increases by 2s [S1, unofficial]. For a Level 7 tree, meta-cell processing time increases from 161s to 171s (+10s) [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Ensures a self-intersection-free surface, which is critical for manifoldness in adaptive octrees [S1, unofficial].
*   **Limitations:** Increases mesh density (vertices and triangles) compared to regular ambiguity treatments, which do not increase vertex/face count but ensure manifoldness [S1, unofficial]. The basic hybrid method creates excessive polygons, requiring optimization [S1, unofficial].

**When to Use:**
*   Use when extracting isosurfaces from adaptive octrees where self-intersections are likely due to ambiguous face configurations [S1, unofficial].
*   Use when a strictly self-intersection-free surface is required, even at the cost of increased mesh size [S1, unofficial].

**When Not to Use:**
*   Use regular ambiguity treatment if mesh size is a critical constraint and self-intersections are not a concern (though this may compromise manifoldness in some cases) [S1, unofficial].

## Background
The method is based on the work of Ju et al. [2006], who proposed a hybrid primal-dual approach for extracting intersection-free isosurfaces from adaptive octrees [S1, unofficial]. It was implemented and evaluated in the context of salt dome isosurface extraction from massive binary volumes [S1, unofficial]. The method addresses the limitations of standard dual marching cubes in adaptive settings, where trivial triangulations can lead to self-intersections [S1, unofficial].

## Sources
[S1] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
