# Multi-Resolution Dual Marching Cubes with Manifold Preservation

Also called: Dual Surface Extraction on Generalized Octrees, MR-DMC

## Overview
Multi-Resolution Dual Marching Cubes with Manifold Preservation (MR-DMC) generates closed, manifold meshes from segmented volumetric data by extending Dual Marching Cubes (DMC) over a generalized octree [S1, unofficial]. It prevents non-manifold configurations by introducing a cell-based criterion for dual vertex generation, specifically resolving ambiguities where standard DMC cases 17 and 20 share an ambiguous face [S1, unofficial]. Unlike Manifold Dual Contouring (MDC), which uses a bottom-up strategy, MR-DMC employs a top-bottom refinement strategy suitable for large datasets, and unlike standard DMC, it guarantees manifold surfaces without post-processing [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   Indicator function $F(\mathbf{x}): \mathbb{R}^3 \rightarrow \mathbb{R}$, where $F(\mathbf{x}) = 1$ if $\mathbf{x}$ is inside the segmented object and $0$ otherwise [S1, unofficial].
*   Root cell of the octree $c$ [S1, unofficial].
*   `minLevel`: Minimal subdivision level of the octree [S1, unofficial].
*   `maxLevel`: Maximal subdivision level of the octree [S1, unofficial].
*   $\delta$: Curvature threshold parameter for subdivision, $\delta \in [0, 1]$ [S1, unofficial].

**Outputs:**
*   An octree regular until level `minLevel` and adaptive between `minLevel` and `maxLevel` [S1, unofficial].
*   A multi-resolution, closed manifold surface mesh [S1, unofficial].

### Data Structures
**Octree Cell Data:**
Each octree cell stores initial and final cell coordinates, cell corner values, and a collapsed flag [S1, unofficial]. The structure uses a Morton Code for compact integer representation of hierarchical relationships and position [S1, unofficial]. An iterative `toProcess` list manages the top-down traversal [S1, unofficial]. The generalized octree allows cells to subdivide in only one or two axial directions to handle anisotropic volumetric data [S2].

### Definitions
*   **Cell $c$**: A graph $c = \{V, E\}$ with eight vertices $V = \{v_0, \dots, v_7\}$ and twelve edges $E = \{e_0, \dots, e_{11}\}$ with cube connectivity [S1, unofficial].
*   **Solid Vertex**: A cell vertex inside the volume where $F(\mathbf{x}) = 1$ [S1, unofficial]. The set of solid vertices in cell $c$ is $S(c)$ [S1, unofficial].
*   **Empty Vertex**: A cell vertex outside the volume where $F(\mathbf{x}) = 0$ [S1, unofficial]. The set of empty vertices in cell $c$ is $E(c)$ [S1, unofficial].
*   **Solid-Edge**: An edge whose two endpoints are solid vertices [S1, unofficial].
*   **Empty-Edge**: An edge whose two endpoints are empty vertices [S1, unofficial].
*   **Intersection-Edge**: An edge with one solid endpoint and one empty endpoint [S1, unofficial].
*   **Ambiguous Face**: A face containing two interleaved solid vertices [S1, unofficial].
*   **Connected Component $\phi(c)_s$**: A sub-graph of solid vertices in cell $c$ where all two solid vertices are connected by a path of solid-edges [S1, unofficial]. $|\phi(c)_s|$ denotes the number of solid connected components [S1, unofficial].
*   **Connected Component $\phi(c)_e$**: A sub-graph of empty vertices in cell $c$ where all two empty vertices are connected by a path of empty-edges [S1, unofficial]. $|\phi(c)_e|$ denotes the number of empty connected components [S1, unofficial].
*   **Dual Vertices $D(c)$**: The set of dual vertices generated inside cell $c$ [S1, unofficial].
*   **Complex Face**: A face that intersects $F(\mathbf{x})$, has all vertices either inside or outside $F(\mathbf{x})$, AND at least one of its edges intersects $F(\mathbf{x})$ more than once [S1, unofficial].
*   **Complex Cell**: A cell $C$ is complex if at least one of its faces is complex [S1, unofficial].
*   **Homogeneous Cell**: A cell where all corners are either inside or outside $F(\mathbf{x})$ [S1, unofficial].
*   **Non-Homogeneous Cell**: A cell that is not homogeneous [S1, unofficial].

### Algorithm Steps

#### 1. Octree Construction (Top-Down Refinement)
The octree is built iteratively using a top-bottom refinement strategy suitable for large datasets [S1, unofficial]. Cells are subdivided if they are inhomogeneous or complex, unless they have reached `maxLevel` [S1, unofficial]. The algorithm checks `isNotComplex` first; if not complex, it checks `isNotPlanar` [S1, unofficial]. If `isNotPlanar` is true (inhomogeneous), it subdivides [S1, unofficial]. If `isNotPlanar` is false (planar/homogeneous), it marks the cell as a leaf and collapsed [S1, unofficial]. The curvature criterion is applied during subdivision to adapt resolution to the geometry of the boundary $\partial V$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mr_dmc_build_and_extract(root_cell, min_level, max_level, delta, F, get_normal):
    to_process = [root_cell]
    triangles = []

    # Phase 1: Build Octree
    while to_process:
        cell = to_process.pop(0)
        
        # Check subdivision bounds
        if cell.level < max_level:
            if not is_complex(cell):
                if not is_planar(cell):
                    subdivide(cell, to_process)
                else:
                    cell.is_leaf = True
                    cell.is_collapsed = True
            else:
                subdivide(cell, to_process)
        else:
            cell.is_leaf = True
            cell.is_collapsed = True

    # Phase 2: Extract Surface on Leaves
    for cell in collect_leaves(root_cell):
        generate_dual_vertices(cell, triangles)

    return triangles

def subdivide(cell, queue):
    dx, dy, dz = cell.max_coord - cell.min_coord
    for i in range(8):
        new_min = (
            cell.min_coord[0] + (i & 1) * dx / 2,
            cell.min_coord[1] + ((i >> 1) & 1) * dy / 2,
            cell.min_coord[2] + ((i >> 2) & 1) * dz / 2
        )
        new_max = (new_min[0] + dx / 2, new_min[1] + dy / 2, new_min[2] + dz / 2)
        child = Cell(new_min, new_max, cell.level + 1)
        child.parent = cell
        for k in range(8):
            child.corner_values[k] = F(child.min_coord + vertex_offset[k])
        queue.append(child)
        cell.children.append(child)

def is_complex(cell):
    for face in cell.faces:
        if is_complex_face(face):
            return True
    return False

def is_complex_face(face):
    if not face.has_intersection_edges:
        return False
    if not all_vertices_same_side(face):
        return False
    if not any_edge_intersects_multiple_times(face):
        return False
    return True

def is_planar(cell):
    return len(cell.solid_vertices) == 0 or len(cell.solid_vertices) == 8

def generate_dual_vertices(cell, triangles):
    # Rule 1: Only create dual vertices where 0 < |S(c)| < 8
    if not (0 < len(cell.solid_vertices) < 8):
        return

    # Rule 4: Check if cell is pre-marked with a component
    if cell.marked_component is not None:
        use_solid = (cell.marked_component == 'solid')
    else:
        # Rule 2: Determine component based on solid vertex count
        use_solid = (len(cell.solid_vertices) < 5)

    # Rule 3: Compute connected components and generate dual vertices
    if use_solid:
        components = compute_connected_components(cell.solid_vertices, cell.solid_edges)
        for comp in components:
            leaving_edges = get_leaving_intersection_edges(comp, cell)
            dual_pos = compute_centroid(leaving_edges) [G]
            cell.dual_vertices.append(dual_pos)
            # Rule 4: Propagate mark through ambiguous faces
            propagate_component_mark(cell, 'solid')
    else:
        components = compute_connected_components(cell.empty_vertices, cell.empty_edges)
        for comp in components:
            leaving_edges = get_leaving_intersection_edges(comp, cell)
            dual_pos = compute_centroid(leaving_edges) [G]
            cell.dual_vertices.append(dual_pos)
            propagate_component_mark(cell, 'empty')

    # Connect dual vertices to form triangles (standard DMC patching) [G]
    connect_dual_vertices_to_tris(cell, triangles)

def compute_connected_components(vertices, edges):
    visited = set()
    components = []
    for v in vertices:
        if v not in visited:
            comp = []
            stack = [v]
            while stack:
                curr = stack.pop()
                if curr in visited:
                    continue
                visited.add(curr)
                comp.append(curr)
                for neighbor in get_adjacent_solid_vertices(curr, edges):
                    if neighbor not in visited:
                        stack.append(neighbor)
            components.append(comp)
    return components

def propagate_component_mark(cell, component_type):
    for neighbor in cell.get_neighbors_through_ambiguous_faces():
        if neighbor.marked_component is None:
            neighbor.marked_component = component_type
```

#### 2. Multi-Resolution Refinement (Curvature Criterion)
Cells are subdivided based on curvature to adapt resolution to the geometry of the boundary $\partial V$ [S2]. 

**Criterion 1:**
Let $C$ be a cell and $I_i$ ($i=0 \dots n$) be its intersection points with $F(\mathbf{x})$ [S1, unofficial]. Let $n_i$ be the normals at $I_i$ [S1, unofficial]. If $\max_{i \neq j} (n_i \cdot n_j) > \delta$, $C$ must be subdivided [S1, unofficial].
*   $\delta \in [0, 1]$ [S1, unofficial].
*   $\delta \to 0$ produces an almost regular mesh [S1, unofficial].
*   $\delta \to 1$ generates a highly simplified surface, potentially losing sharp features [S1, unofficial].

#### 3. Dual Vertex Generation (Manifold Preservation)
Dual vertices are generated in cells that intersect the surface [S1, unofficial]. The algorithm considers at most four surface components inside a single cell, where every component must have a single connected boundary and be well approximated by a plane [S2].

**Rule 1:** Dual vertices are only created in cells where $0 < |S(c)| < 8$ [S1, unofficial].

**Rule 2:** If $|S(c)| < 5$, then $|D(c)| = |\phi(c)_s|$ [S1, unofficial]. If $|S(c)| \ge 5$, then $|D(c)| = |\phi(c)_e|$ [S1, unofficial].

**Rule 3:** For a non-homogeneous cell, every dual vertex $d_i \in D(c)$ generated from a solid connected component $\phi(c)_s$ is associated with the set of intersection-edges that leave $\phi(c)_s$ [S1, unofficial]. Similarly for empty components $\phi(c)_e$ [S1, unofficial].

**Rule 4 (Manifold Preservation):** If cell $c$ is marked with a component (solid/empty), generate dual vertices using that component [S1, unofficial]. Otherwise, use Rules 1-3 to determine the component (solid or empty) to be used [S1, unofficial]. If $c$ has ambiguous faces, mark every adjacent cell through an ambiguous face with the component that has been used for $c$ [S1, unofficial]. This rule spreads the topological choice through ambiguous faces to ensure manifold correctness, specifically resolving cases 17 and 20 of the DMC look-up table [S1, unofficial].

### Parameters
*   **$\delta$**: Curvature threshold, $[0, 1]$ [S1, unofficial].
*   **minLevel**: Minimal subdivision level [S1, unofficial].
*   **maxLevel**: Maximal subdivision level [S1, unofficial].

### Edge Cases and Pitfalls
*   **Non-manifold configurations**: Standard DMC can produce non-manifold edges when cases 17 and 20 of the look-up table share a common ambiguous face [S1, unofficial]. MR-DMC prevents this via Rule 4 [S1, unofficial].
*   **Sharp features**: If $\delta \to 1$, the generated surface may lose sharp features due to excessive simplification [S1, unofficial].
*   **Collapsed cells**: Cells that have not been subdivided until the maximal octree depth are marked as collapsed [S1, unofficial].
*   **Complex cells**: Complex cells (defined by topological properties of their faces) must be subdivided to ensure all intersected cells are processed [S1, unofficial].

## Operating characteristics
*   **Strategy**: Top-bottom refinement, suitable for large datasets [S1, unofficial].
*   **Manifold Guarantee**: Guarantees manifold surfaces by introducing a cell-based criterion for dual vertex generation, avoiding post-processing repairs [S1, unofficial].
*   **Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Generates multi-resolution, closed manifold surfaces; handles large datasets efficiently via top-down approach; no post-processing needed for manifold repair [S1, unofficial].
*   **Limitations**: High $\delta$ can lose sharp features; requires segmented volumetric data (indicator function) [S1, unofficial].

## Background
*   **Origin**: Proposed by Ricardo Uribe Lobello, Florent Dupont, and Florence Denis from Université de Lyon, CNRS, LIRIS [S1, unofficial].
*   **Publication**: Published in SCITEPRESS - Science and Technology Publications in 2012 [S1, unofficial].
*   **Context**: Addresses limitations of standard Dual Marching Cubes (which can produce non-manifold edges) and Manifold Dual Contouring (which uses a bottom-up strategy unsuitable for large datasets) [S1, unofficial].
*   **Development**: Extends DMC over a generalized octree and introduces a top-bottom refinement algorithm based on curvature [S1, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2012/38588/, fetched 2026-10-28 (unofficial)
[S2] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29
