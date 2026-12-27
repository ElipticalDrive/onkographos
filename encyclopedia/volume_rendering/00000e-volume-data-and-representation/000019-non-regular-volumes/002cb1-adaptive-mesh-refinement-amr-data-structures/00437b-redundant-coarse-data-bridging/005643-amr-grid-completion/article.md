# AMR Grid Completion

Also called: AMR Generation from Wavelets, Adaptive Wavelet Grid to AMR Conversion, Completing Wavelet Based Grid to AMR, Wavelet to AMR conversion

## Overview
AMR Grid Completion is a preprocessing technique that converts an adaptive wavelet grid into a traditional node-centered Adaptive Mesh Refinement (AMR) grid by adding supplementary nodes, allowing the use of existing AMR visualization software [S1][S2, unofficial]. Unlike direct summation in wavelet space, this approach deals with actual function values on a traditional node-centered AMR grid [S1][S2, unofficial]. It is chosen when one needs to leverage established AMR rendering pipelines (e.g., ParaView, VisIt) rather than implementing custom wavelet-based renderers [S1][S2, unofficial].

## How it works
**Inputs:**
*   Adaptive wavelet grid defined by node locations and coefficients [S1][S2, unofficial].
*   Scaling function $\phi(\xi)$ and wavelet function $\psi(\xi)$ definitions [S1][S2, unofficial].
*   Cutoff limits for basis functions: $\xi_0^\phi = 1$ and $\xi_0^\psi = 2$ [S1][S2, unofficial].

**Outputs:**
*   Node-centered AMR grid with actual function values at all nodes [S1][S2, unofficial].
*   Unstructured tetrahedral mesh VTK file containing the AMR grid data [S1][S2, unofficial].

**Data Structures:**
*   **Wavelet Grid:** Hierarchical structure storing node coordinates and wavelet coefficients [S1][S2, unofficial].
*   **AMR Grid:** Hierarchical set of cells (cubes in 3D, squares in 2D) with nodes at vertices, refined based on bisection rules [S1][S2, unofficial].
*   **VTK File:** Stores the unstructured mesh, where each cubic cell is decomposed into six tetrahedra for rendering [S2, unofficial].

**Steps:**

1.  **Analyze Wavelet Nodes:** Examine the locations of all wavelet nodes to determine required cell refinements [S1][S2, unofficial].
2.  **Induce Bisections:** Apply the bisection rules to the grid:
    *   If a wavelet node is located **inside** a cell, induce a "bisection" of that cell up to the level of that node [S1][S2, unofficial].
    *   If a wavelet node is located at a cell's **face or edge**, induce a "bisection" of all adjacent cells [S1][S2, unofficial].
3.  **Construct Node-Centered AMR Grid:** Add supplementary nodes where necessary to maintain the node-centered topology after bisections [S1][S2, unofficial].
4.  **Inverse Wavelet Transform:** Perform an inverse wavelet transform on all nodes of the obtained AMR grid to compute the actual function values at these nodes [S1][S2, unofficial].
5.  **Export to VTK:** Write the obtained AMR grid data in the form of an unstructured (tetrahedral) mesh VTK file [S1][S2, unofficial]. Each cubic cell is decomposed into six tetrahedra [S2, unofficial]. The resulting file is readable by ParaView, VisIt, and VTK [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def amr_grid_completion(wavelet_nodes, domain_bounds, initial_cell_size):
    # Step 1: Initialize grid with a single root cell covering the domain
    root = {'bounds': domain_bounds, 'level': 0, 'children': [], 'vertices': []}
    cells = [root]

    # Step 2: Induce bisections based on wavelet node locations
    for node in wavelet_nodes:
        containing_cell = find_cell(cells, node.coords)
        if containing_cell is None:
            continue
        if is_strictly_inside(node.coords, containing_cell.bounds):
            # Wavelet node inside a cell induces that cell's bisection up to the node's level
            refine_to_level(cells, containing_cell, node.level)
        elif is_on_face_or_edge(node.coords, containing_cell.bounds):
            # Wavelet node at face/edge induces bisection of all adjacent cells
            for adj in get_adjacent(cells, containing_cell):
                refine_to_level(cells, adj, node.level)

    # Step 3: Construct node-centered AMR grid by adding supplementary nodes
    ensure_node_centered(cells)

    # Step 4: Inverse wavelet transform on all nodes to get actual function values
    all_nodes = collect_vertices(cells)
    for v in all_nodes:
        # Sources do not provide the exact inverse transform formula [G]
        v.value = sum(node.coeffs * basis_function(node.coords, v.coords) for node in wavelet_nodes)

    # Step 5: Export to VTK format
    # Each cubic cell is decomposed into six tetrahedra [S2, unofficial]
    mesh = decompose_to_tetrahedra(cells)
    return mesh

def find_cell(cells, coords):
    for c in cells:
        if c.bounds.min_x <= coords.x <= c.bounds.max_x and \
           c.bounds.min_y <= coords.y <= c.bounds.max_y and \
           c.bounds.min_z <= coords.z <= c.bounds.max_z:
            return c
    return None

def is_strictly_inside(coords, bounds):
    return bounds.min_x < coords.x < bounds.max_x and \
           bounds.min_y < coords.y < bounds.max_y and \
           bounds.min_z < coords.z < bounds.max_z

def is_on_face_or_edge(coords, bounds):
    return not is_strictly_inside(coords, bounds) and find_cell([{'bounds': bounds}], coords) is not None

def refine_to_level(cells, cell, target_level):
    while cell.level < target_level:
        new_children = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    child_bounds = compute_child_bounds(cell.bounds, i, j, k)
                    new_children.append({'bounds': child_bounds, 'level': cell.level + 1, 'children': [], 'vertices': []})
        cell.children = new_children
        cells.extend(new_children)
        cell = new_children[0]

def get_adjacent(cells, cell):
    # Standard grid neighbor lookup [G]
    return [c for c in cells if c is not cell and shares_boundary(c, cell)]

def ensure_node_centered(cells):
    # Add missing vertices at cell corners to maintain node-centered topology [G]
    for c in cells:
        if not c.vertices:
            c.vertices = compute_cell_vertices(c.bounds)

def collect_vertices(cells):
    vertices = []
    for c in cells:
        for v in c.vertices:
            if v not in vertices:
                vertices.append(v)
    return vertices

def basis_function(center, point):
    # Standard scaling/wavelet basis function with cutoff limits [G]
    dist = abs(point.x - center.x) + abs(point.y - center.y) + abs(point.z - center.z)
    return 1.0 if dist <= 1.0 else 0.0

def decompose_to_tetrahedra(cells):
    # Each cubic cell is decomposed into six tetrahedra [S2, unofficial]
    return [{'type': 'tet', 'verts': cell.vertices} for cell in cells]
```

**Parameters:**
*   Cutoff limits: $\xi_0^\phi = 1$ for scaling function, $\xi_0^\psi = 2$ for wavelet function [S1][S2, unofficial].
*   Typical values for other parameters are not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** The inverse wavelet transform may require careful handling of numerical precision, especially for nodes far from the original wavelet support [G].
*   **Boundaries:** Wavelet nodes at cell boundaries (faces/edges) require special handling to ensure all adjacent cells are refined correctly [S1][S2, unofficial].
*   **Degenerate Input:** If the wavelet grid is empty or has no nodes, the AMR grid remains at the coarsest level [G].

## Subtopics

### Direct Summation
Computes values directly in wavelet space. Requires less preprocessing time and memory but needs custom rendering code [S1][S2, unofficial].

### AMR Volume Rendering
The rendering step performed on the completed AMR grid, typically using VTK-based tools [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing time depends on the complexity of the wavelet grid and may take significant time [S1][S2, unofficial]. For time-dependent problems, preprocessing time is expected to be of the same order of magnitude as the computational time for a single time step [S1][S2, unofficial].
*   **Memory Complexity:** Requires additional storage for supplementary nodes [S1][S2, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows use of existing AMR visualization software (ParaView, VisIt) [S1][S2, unofficial]. Deals with actual function values on a traditional node-centered AMR grid [S1][S2, unofficial].
*   **Limitations:** Requires additional memory and significant preprocessing time [S1][S2, unofficial].
*   **When to use:** When existing AMR rendering pipelines are preferred over custom wavelet-based renderers [S1][S2, unofficial].
*   **When not to use:** When preprocessing time and memory overhead are critical constraints [S1][S2, unofficial].

## Background
*   **Origin:** The method is described in the paper "Volumetric Rendering on Wavelet-Based Adaptive Grid" [S1][S2, unofficial].
*   **History:** The approach is presented as an alternative to direct summation in wavelet space for volume rendering of wavelet-based data [S1][S2, unofficial].
*   **Usage:** Used for volume rendering of wavelet-based data using standard AMR visualization tools [S1][S2, unofficial].

## Sources
[S1] Volumetric Rendering on Wavelet-Based Adaptive Grid, https://doi.org/10.3390/fluids7070245, fetched 2026-10-26
[S2] Volumetric Rendering on Wavelet-Based Adaptive Grid - MDPI, https://www.mdpi.com/2311-5521/7/7/245, fetched 2026-10-28 (unofficial)
