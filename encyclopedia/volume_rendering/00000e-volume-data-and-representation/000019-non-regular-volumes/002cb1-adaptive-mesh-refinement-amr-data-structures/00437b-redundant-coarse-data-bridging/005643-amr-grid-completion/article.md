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

1.  **Initialize AMR Grid:** Start with the coarsest level of the domain [S1][S2, unofficial].
2.  **Induce Bisections:** Analyze wavelet node locations to determine cell refinement:
    *   If a wavelet node is located **inside** a cell, induce a "bisection" of that cell up to the level of that node [S1][S2, unofficial].
    *   If a wavelet node is located at a cell's **face or edge**, induce a "bisection" of all adjacent cells [S1][S2, unofficial].
3.  **Construct Node-Centered AMR Grid:** Add supplementary nodes where necessary to maintain the node-centered topology [S1][S2, unofficial].
4.  **Inverse Wavelet Transform:** Perform an inverse wavelet transform on all nodes of the obtained AMR grid to compute the actual function values at these nodes [S1][S2, unofficial].
5.  **Export to VTK:** Write the obtained AMR grid data in the form of an unstructured (tetrahedral) mesh VTK file [S1][S2, unofficial]. Each cubic cell is decomposed into six tetrahedra [S2, unofficial]. The resulting file is readable by ParaView, VisIt, and VTK [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def amr_grid_completion(wavelet_nodes, domain_bounds, initial_cell_size):
    # Step 1: Initialize AMR grid with the coarsest level
    amr_grid = Grid(bounds=domain_bounds, cell_size=initial_cell_size)
    
    # Step 2: Induce bisections based on wavelet node locations
    for node in wavelet_nodes:
        cell = find_containing_cell(amr_grid, node.coordinates)
        if cell is None:
            continue
        if is_inside(node.coordinates, cell.bounds):
            # Wavelet node inside a cell induces bisection of that cell up to the node's level
            refine_cell(amr_grid, cell, node.level)
        elif is_on_face_or_edge(node.coordinates, cell.bounds):
            # Wavelet node at face/edge induces bisection of all adjacent cells
            for adj_cell in get_adjacent_cells(amr_grid, cell):
                refine_cell(amr_grid, adj_cell, node.level)
                
    # Step 3: Construct node-centered AMR grid by adding supplementary nodes
    # Sources do not specify the exact supplementary node insertion algorithm [G]
    ensure_node_centered(amr_grid)
    
    # Step 4: Inverse wavelet transform on all nodes to get actual function values
    for node in collect_all_nodes(amr_grid):
        node.value = inverse_wavelet_transform(node.coordinates, wavelet_nodes)
        # Exact inverse transform formula not provided in sources [G]
        
    # Step 5: Export to VTK format
    # Each cubic cell is decomposed into six tetrahedra
    vtk_mesh = decompose_to_tetrahedra(amr_grid)
    return amr_grid, vtk_mesh

def find_containing_cell(grid, coords):
    for cell in grid.cells:
        if cell.min_x <= coords.x <= cell.max_x and \
           cell.min_y <= coords.y <= cell.max_y and \
           cell.min_z <= coords.z <= cell.max_z:
            return cell
    return None

def is_inside(coords, bounds):
    return bounds.min_x < coords.x < bounds.max_x and \
           bounds.min_y < coords.y < bounds.max_y and \
           bounds.min_z < coords.z < bounds.max_z

def is_on_face_or_edge(coords, bounds):
    return not is_inside(coords, bounds) and find_containing_cell(None, coords) is not None

def refine_cell(grid, cell, level):
    while cell.level < level:
        grid.subdivide(cell)
        cell = grid.get_refined_cell(cell)

def get_adjacent_cells(grid, cell):
    return grid.neighbors(cell)

def ensure_node_centered(grid):
    # Add missing nodes at cell vertices to maintain node-centered topology
    # Sources do not specify the exact algorithm [G]
    pass

def collect_all_nodes(grid):
    return grid.vertices

def inverse_wavelet_transform(coords, wavelet_nodes):
    # Sum contributions from scaling and wavelet basis functions
    # Exact formula not provided in sources [G]
    return 0.0

def decompose_to_tetrahedra(grid):
    tetrahedra = []
    for cell in grid.cells:
        tetrahedra.extend(cell.to_tetrahedra())
    return tetrahedra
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
Computes values directly in wavelet space without converting to AMR. Faster preprocessing but requires custom rendering code [S1][S2, unofficial].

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
