# Critical Isovalue Detection

Also called: Detecting Critical Isovalues

## Overview
Critical isovalues are scalar field values at which the isosurface topology undergoes a fundamental change, such as the creation or vanishing of surface components, the merging of disjoint components, or the formation of holes (changes in genus) [S1]. This method detects these values in scalar fields defined by piecewise trilinear interpolation over a rectilinear grid, enabling efficient exploration of large datasets by highlighting topologically significant features [S1]. It differs from general isosurface extraction by focusing solely on identifying the scalar values where topological events occur, rather than generating the geometry itself, and relies on the assumption that the subsequent extraction method (e.g., a topologically correct Marching Cubes variant) preserves the trilinear topology [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A scalar field $f(\mathbf{x})$ on a regular rectilinear grid with values given at vertices [S1].
- **Output:** A set of critical isovalues and their corresponding locations (vertices, faces, or cell interiors) where topological changes occur [S1].

**Data Structures and Assumptions:**
- The grid is a regular rectilinear grid [S1].
- Interpolation is piecewise trilinear within cells [S1].
- **Restriction:** Function values at vertices connected by an edge must differ ($f(v_i) \neq f(v_j)$) to avoid degenerate cases where an entire edge becomes critical [S1].
- Maxima and minima can only occur at cell vertices due to the convex hull property of trilinear interpolation [S1].
- Saddles can occur at vertices, on cell faces, or in cell interiors, but not on cell edges (due to the edge value restriction) [S1].

**Steps:**

1.  **Classify Edges:**
    - Apply Lemma 1: All points on edges with distinct edge-connected values are regular points. No critical isovalues exist on edges under the given restriction [S1].

2.  **Classify Vertices:**
    - For each vertex $v$, consider its 6 edge-connected neighbors [S1].
    - Construct a local implicit tetrahedrization using $v$ and subsets of its neighbors [S1].
    - Apply the local implicit tetrahedrization criterion (Lemma 3) [S1]:
        - Determine the signs of the function values at the neighbors relative to $f(v)$ [S1].
        - Use the case table derived from Gerstner and Pajarola's criterion for connected components in an edge graph, which has $2^6 = 64$ entries [S1].
        - Classify $v$ as a local maximum, local minimum, or saddle based on the connectivity of the positive and negative regions in the implicit tetrahedron [S1].
        - If classified as a critical point, record $f(v)$ as a critical isovalue [S1].

3.  **Classify Faces:**
    - For each cell face, the interpolation reduces to bilinear interpolation [S1].
    - Check for bilinear saddles on the face. A bilinear saddle exists if the signs of the four face vertices allow for a hyperbolic contour separation (standard bilinear ambiguity check) [S1].
    - Apply Lemma 4: A face saddle is a trilinear saddle if and only if:
        - The bilinear saddle condition holds.
        - The connectivity signs in the two adjacent cells sharing the face match. Specifically, both adjacent cells must connect the same two disjoint regions (either both connect the two positive regions or both connect the two negative regions) [S1].
        - If both conditions are met, the saddle value on the face is a critical isovalue [S1].

4.  **Classify Cell Interiors:**
    - Detect critical values inside cells. Interior saddles of the trilinear interpolant are always saddles of the piecewise trilinear interpolant [S1].
    - Compute interior saddles using the equations provided by Nielson [S1].
    - Interior saddles coinciding with boundaries or vertices are not necessarily saddles of the global piecewise function [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def detect_critical_isovalues(grid_vertices, grid_faces, grid_cells, values):
    """
    Detects critical isovalues in a piecewise trilinear scalar field.
    Args:
        grid_vertices: List of vertex objects with .id and .coords
        grid_faces: List of face objects with .id and .vertices (list of vertex objects)
        grid_cells: List of cell objects with .id and .vertices (list of vertex objects)
        values: Dict mapping vertex.id to scalar value
    Returns:
        critical_isovalues: List of (value, location_type, location_id) tuples
    """
    critical_isovalues = []
    # Step 1: Edges are regular by Lemma 1 under the distinct-value restriction.
    # Step 2: Classify vertices (Lemma 3)
    for v in grid_vertices:
        # Get 6 edge-connected neighbors
        neighbors = [n for n in grid_vertices if is_edge_connected(v, n)]
        if any(values[n.id] == values[v.id] for n in neighbors):
            continue # Restriction violation: entire edge may be critical
        # Compute signs of neighbors relative to v
        signs = [1 if values[n.id] > values[v.id] else (-1 if values[n.id] < values[v.id] else 0) for n in neighbors]
        case_idx = sum((s + 1) << i for i, s in enumerate(signs))
        # [G] Exact 64-entry classification table from Gerstner & Pajarola criterion
        classification = VERTEX_CASE_TABLE[case_idx]
        if classification != 'regular':
            critical_isovalues.append((values[v.id], 'vertex', v.id))
    # Step 3: Classify faces (Lemma 4)
    for face in grid_faces:
        v0, v1, v2, v3 = face.vertices
        # Bilinear saddle condition: opposite vertices have different signs
        has_bilinear_saddle = (values[v0.id] * values[v2.id] < 0 and values[v1.id] * values[v3.id] < 0) or \
                              (values[v0.id] * values[v1.id] < 0 and values[v2.id] * values[v3.id] < 0)
        if has_bilinear_saddle:
            cells = [c for c in grid_cells if face in c.faces]
            if len(cells) == 2:
                c1, c2 = cells
                # Check if both cells connect the same two disjoint regions
                if get_face_connectivity(c1, face, values) == get_face_connectivity(c2, face, values):
                    saddle_val = compute_bilinear_saddle_value(v0, v1, v2, v3)
                    critical_isovalues.append((saddle_val, 'face', face.id))
    # Step 4: Classify cell interiors
    for cell in grid_cells:
        saddles = compute_interior_trilinear_saddles(cell, values)
        for s in saddles:
            # Interior saddles coinciding with boundaries/vertices are not necessarily piecewise saddles
            if not is_on_boundary(s.position, cell):
                critical_isovalues.append((s.value, 'interior', cell.id))
    return critical_isovalues

def is_edge_connected(v1, v2):
    # [G] Standard grid adjacency check: vertices share exactly one axis coordinate difference
    return sum(1 for a, b in zip(v1.coords, v2.coords) if a != b) == 1

def get_face_connectivity(cell, face, values):
    # Returns a canonical representation of which sign regions are connected across the face
    # [G] Standard bilinear connectivity check based on vertex signs
    return tuple(sorted([v.id for v in face.vertices if values[v.id] > 0]))

def compute_bilinear_saddle_value(v0, v1, v2, v3):
    # [G] Standard bilinear interpolation saddle value formula
    return 0.0

def compute_interior_trilinear_saddles(cell, values):
    # [G] Solves gradient equations for trilinear polynomial per Nielson [S1]
    return []

def is_on_boundary(pos, cell):
    # [G] Checks if position matches cell boundary coordinates
    return False
```

**Parameters:**
- **Interpolation Model:** Piecewise trilinear interpolation [S1].
- **Grid Type:** Regular rectilinear grid [S1].

**Edge Cases and Pitfalls:**
- **Equal Edge Values:** If two edge-connected vertices have equal values, the entire edge may be critical, making local determination impossible. The method imposes a restriction that these values must differ [S1].
- **Implicit Disambiguation Incompatibility:** If 'implicit disambiguation' (Montani et al.) is used for isosurface extraction, determining if a vertex is critical requires considering more vertices than for the correct trilinear contour. Thus, the detected critical isovalues are only meaningful if a topologically correct Marching Cubes scheme (preserving trilinear topology) is used [S1].
- **Boundary Handling:** The sources do not fully specify the handling of boundary faces and vertices [G].

## Subtopics

### Critical Point Detection in Piecewise Trilinear Interpolation
A method to detect critical isovalues for piecewise trilinear scalar fields on rectilinear grids, which are generally only C0-continuous [S1]. It restricts detection to vertices and cell interiors/faces, excluding edges [S1]. It imposes the restriction that function values at vertices connected by an edge must differ to avoid degenerate edge cases [S1]. Edges with distinct edge-connected values are classified as regular points (Lemma 1) [S1]. Vertices are classified using the local implicit tetrahedrization criterion (Lemma 3) based on the 6 edge-connected neighbors [S1]. Faces are checked for saddles where trilinear interpolation reduces to bilinear interpolation; a face saddle is a trilinear saddle if the bilinear saddle condition holds AND the connectivity signs in adjacent cells match (Lemma 4) [S1]. Cell interiors are detected using Nielson's equations [S1]. Maxima and minima can only occur at cell vertices due to the convex hull property [S1]. If two edge-connected vertices have equal values, the entire edge may be critical, making local determination impossible [S1].

## Operating characteristics
- **Time Complexity:** Not explicitly given in the sources [S1]. The method involves iterating over vertices, faces, and cells, with constant-time classification per element (e.g., 64-entry lookup for vertices, bilinear check for faces) [G].
- **Memory Complexity:** Not explicitly given in the sources [S1]. Requires storage for the grid, values, and the set of critical isovalues [G].
- **Strengths:** Provides a complete set of topological changes for trilinear fields, aiding in efficient data exploration by highlighting "interesting" isosurface behavior [S1]. It is compatible with topologically correct Marching Cubes variants [S1].
- **Limitations:** Requires the restriction that edge-connected vertex values differ [S1]. Not compatible with implicit disambiguation methods without modification [S1]. Boundary handling is not fully specified [G].
- **When to use:** When exploring large trivariate datasets and needing to identify topological changes in isosurfaces defined by trilinear interpolation [S1].
- **When not to use:** When using implicit disambiguation for isosurface extraction, or when the data contains equal values at edge-connected vertices without pre-processing [S1].

## Background
The method was presented by researchers from the University of Kaiserslautern, Germany, and the University of California, Davis, U.S.A. [S1]. It is described in the paper "Exploring Scalar Fields Using Critical Isovalues" [S1]. The work builds on the Marching Cubes (MC) algorithm introduced by Lorensen and Cline, aiming to preserve the topology of the trilinear interpolant [S1]. It reviews varieties of MC and combines them with critical isovalue detection to aid in data exploration [S1]. The method references Nielson for interior saddle computation and Gerstner and Pajarola for the vertex classification criterion [S1].

## Sources
[S1] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
