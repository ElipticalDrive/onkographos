# Geometric Self-Intersection Elimination

Also called: Ambiguous face treatment, Ju et al. intersection removal

## Overview
Geometric Self-Intersection Elimination is a geometric treatment applied when connecting dual vertices in an adaptive octree construction to eliminate self-intersections in the resulting surface [S1, unofficial]. It specifically targets faces shared by adjacent cells with Dual Marching Cubes (DMC) configurations 2B or 3B, which cause non-manifold vertices or self-intersecting triangles under standard connectivity logic [S1, unofficial]. Unlike ambiguity treatments for regular grid constructions that ensure manifoldness without altering mesh density, this method modifies the triangulation geometry to guarantee a self-intersection-free surface, accepting a moderate increase in vertex and triangle counts [S1, unofficial].

## How it works
The method operates on a list of meta-cells, where each meta-cell contains a list of faces [S1, unofficial]. Each face is defined by attributes including `adjacent_cells` (a list of two cell objects), `edges` (a list of edge objects), and `vertices` (a list of grid vertices) [S1, unofficial].

### Inputs and Outputs
*   **Input:** A set of meta-cells representing the adaptive octree structure, where each cell has an associated dual vertex (typically the cell center or a QEF minimizer) and a DMC configuration index [S1, unofficial].
*   **Output:** A triangular mesh where ambiguous faces are resolved using triangle fans or hybrid triangulations, ensuring no self-intersections [S1, unofficial].

### Data Structures
*   **Meta-cell:** A container for a group of adjacent grid cells [S1, unofficial].
*   **Face:** Represents a shared boundary between two cells [S1, unofficial]. Attributes:
    *   `adjacent_cells`: List of two `Cell` objects [S1, unofficial].
    *   `edges`: List of `Edge` objects [S1, unofficial].
    *   `vertices`: List of grid vertices defining the face corners [S1, unofficial].
*   **Cell:** Represents a grid cell in the octree [S1, unofficial]. Attributes:
    *   `dual_vertex`: The 3D position of the dual node [S1, unofficial].
    *   `config`: The DMC configuration index (0-255) [S1, unofficial].

### Algorithm Steps
1.  **Identify Ambiguous Faces:** Iterate through all faces in the meta-cells and check if the face is shared by two adjacent cells and if the DMC configuration of either cell is 2B or 3B [S1, unofficial].
2.  **Detect Self-Intersection Risk:** For faces with configurations 2B or 3B, determine if the standard trivial triangulation (connecting dual vertices directly) would result in self-intersecting triangles [S1, unofficial].
3.  **Apply Hybrid Triangulation:** If a self-intersection is detected, replace the trivial triangulation with a hybrid approach combining primal and dual vertices [S1, unofficial]:
    *   Identify the minimum edge $e$ associated with the ambiguous configuration [S1, unofficial].
    *   Create a triangle fan originating from the primal vertex $v_e$ located on edge $e$ [S1, unofficial].
    *   Connect $v_e$ to primal vertices $v_f$ located on the faces adjacent to $e$ and dual vertices $v_c$ located inside the cells adjacent to $e$ [S1, unofficial].
    *   This fan consists of 6 or 8 triangles, depending on the number of adjacent cells and faces [S1, unofficial].
4.  **Optimize with Geometric Rules:** To reduce the excessive polygon count from the hybrid method, apply geometric rules from Ju et al. [2006] to substitute some fans with fewer triangles within a valid envelope [S1, unofficial]. This allows the use of trivial triangulations in cases where the geometry permits, reducing mesh density while maintaining self-intersection freedom [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eliminate_self_intersections(faces):
    """
    Processes DMC faces to eliminate self-intersections in adaptive octrees.
    Operates on pre-computed faces from the Dual Marching Cubes step.
    """
    output_triangles = []
    for face in faces:
        cell_a, cell_b = face.adjacent_cells
        config_a, config_b = cell_a.config, cell_b.config

        # Step 1 & 2: Identify ambiguous faces (2B or 3B)
        is_ambiguous = config_a in ("2B", "3B") or config_b in ("2B", "3B")

        if not is_ambiguous:
            # Non-ambiguous faces use standard trivial triangulation
            output_triangles.append((cell_a.dual_vertex, cell_b.dual_vertex, face.vertices[0]))
            continue

        # Step 3: Check for self-intersection risk in trivial triangulation
        # [G] Standard geometric overlap test: trivial triangulation intersects if dual vertices
        # lie on the same side of the face plane relative to the scalar field gradient,
        # or if the configuration index explicitly denotes a crossing path.
        intersects = True  # Placeholder for geometric overlap test

        if not intersects:
            output_triangles.append((cell_a.dual_vertex, cell_b.dual_vertex, face.vertices[0]))
            continue

        # Step 4: Apply hybrid triangulation
        # Identify the minimum edge e for the ambiguous configuration
        edge_e = face.minimum_edge
        v_e = edge_e.primal_vertex

        # Collect primal vertices on faces containing e
        v_f_list = [f.primal_vertex for f in face.faces_adjacent_to_edge]
        # Collect dual vertices inside adjacent cells
        v_c_list = [cell_a.dual_vertex, cell_b.dual_vertex]

        # Create triangle fan from v_e
        # The evidence specifies fans of 6 or 8 triangles per minimum edge
        for i in range(len(v_f_list)):
            output_triangles.append((v_e, v_f_list[i], v_c_list[i % len(v_c_list)]))

        # Step 5: Optional optimization with Ju et al. rules
        # [G] Apply geometric envelope checks to substitute fans with fewer triangles
        # output_triangles = apply_ju_optimization(output_triangles)

    return output_triangles
```

### Parameters and Typical Values
*   **Ambiguous Configurations:** 2B and 3B from the DMC LUT [S1, unofficial].
*   **Fan Size:** 6 or 8 triangles per minimum edge [S1, unofficial].
*   **Optimization:** Geometric rules from Ju et al. [2006] to substitute fans with fewer triangles within a valid envelope [S1, unofficial].

### Edge Cases and Pitfalls
*   **Excessive Polygon Count:** The hybrid method creates an excessive number of polygons per fan (6-8 triangles) [S1, unofficial].
*   **Precision Issues:** The method relies on exact Euclidean distance calculations to avoid propagation errors common in distance transforms [S1, unofficial].
*   **Boundary Edges:** Edges on the boundary of the meta-cell are not processed in the same way as internal edges, requiring specific handling [S1, unofficial].

## Subtopics

### Hybrid Primal-Dual Method
A variant that combines primal vertices (on edges) and dual vertices (inside cells) to create intersection-free surfaces [S1, unofficial]. It creates a fan of triangles from the minimum edge $e$, connecting $v_e$ to primal vertices $v_f$ on adjacent faces and dual vertices $v_c$ inside cells [S1, unofficial]. This results in fans of 6 or 8 triangles per minimum edge [S1, unofficial]. A pitfall is the excessive number of polygons created; Ju et al. [2006] provide geometric rules to substitute these fans with fewer triangles within a valid envelope [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The geometric treatment adds a small overhead [S1, unofficial]. In Level 6 octrees, meta-cell processing time increases from 144s to 154s (+10s), and the connection step increases by 2s [S1, unofficial]. In Level 7, processing time increases from 161s to 171s (+10s) [S1, unofficial].
*   **Memory Complexity:** The method increases the number of vertices and triangles [S1, unofficial]. In Level 6, vertices increase from 85,220 to 87,138 (+2.2%) and triangles from 41,690 to 44,596 (+7%) [S1, unofficial]. In Level 7, vertices increase from 299,016 to 302,839 (+1.3%) and triangles from 148,188 to 154,248 (+4.1%) [S1, unofficial].
*   **Strengths:** Guarantees a self-intersection-free surface in adaptive octrees [S1, unofficial].
*   **Limitations:** Increases mesh density compared to non-treated or regular-grid ambiguity treatments [S1, unofficial].
*   **When to Use:** When extracting surfaces from adaptive octrees where self-intersections are a critical issue and mesh density increase is acceptable [S1, unofficial].
*   **When Not to Use:** When strict mesh density constraints exist or when using regular (uniform) grids, where ambiguity treatment does not increase vertex/face count [S1, unofficial].

## Background
The method is based on the work of Ju et al. [2006], who proposed a hybrid primal-dual approach for extracting intersection-free isosurfaces from adaptive octrees [S1, unofficial]. It was implemented and evaluated in the context of salt dome surface extraction from massive binary volumes, demonstrating its effectiveness in resolving self-intersections in adaptive constructions [S1, unofficial].

## Sources
[S1] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
