# MPVONC

Also called: MPVO Non-Convex, MPVO with Non-Convexities, MPVONC heuristic, Meshed Polyhedra Visibility Ordering

## Overview
MPVONC is a heuristic sorting algorithm used to order non-convex polyhedral cells for back-to-front volume rendering [S1][S3, S4, unofficial][S4, unofficial]. It extends the exact MPVO algorithm by sorting exterior front-facing cells by centroid distance and performing a depth-first search to handle non-convex geometries where a pure topological sort is insufficient [S1][S3, S4, unofficial][S4, unofficial]. Unlike exact methods such as SXMPVO or A-buffer, MPVONC is not guaranteed to produce a correct visibility ordering, but it is significantly faster and considered "accurate enough" for most applications [S2, unofficial][S3, S4, unofficial].

## How it works
MPVONC operates on a mesh of polyhedral cells [S1][S3, S4, unofficial]. It assumes the adjacency graph of the mesh has already been constructed and that plane equation coefficients for shared faces are available [S5, unofficial].

**Inputs:**
*   A set of polyhedral cells forming a mesh [S1][S3, S4, unofficial].
*   A viewpoint position $v$.
*   Precomputed adjacency graph where nodes are cells and edges represent shared faces [S5, unofficial].
*   Plane equation coefficients for each shared face [S5, unofficial].

**Outputs:**
*   A total ordering of cells from back to front [S1][S3, S4, unofficial].

**Data Structures:**
*   **Adjacency Graph:** A directed graph $G = (C, E)$ where $C$ is the set of cells and $E$ is the set of directed edges representing shared faces [S5, unofficial].
*   **Plane Equations:** For each shared face between cell $A$ and cell $B$, a plane equation $ax + by + cz + d = 0$ is stored [S5, unofficial].

**Algorithm Steps:**

1.  **Preprocessing (Graph Construction):**
    *   Construct the adjacency graph of the mesh cells [S5, unofficial].
    *   For non-convex meshes, use techniques from [16–18, 34, 62] [S5, unofficial].
    *   Store plane equation coefficients for each shared face [S5, unofficial].

2.  **Determine Edge Directions (Behind Relation):**
    *   For each edge in the adjacency graph corresponding to a shared face between two cells, evaluate the plane equation of the shared face at the viewpoint $v$ [S5, unofficial].
    *   Direct the edge towards the cell whose containing half-space contains the viewpoint [S5, unofficial].
    *   This creates a directed visibility graph where an edge $A \to B$ implies $A$ is "behind" $B$ relative to the viewpoint [S5, unofficial].

3.  **Identify Exterior Front-Facing Cells:**
    *   Identify all cells that have at least one exterior face (a face not shared with another cell in the mesh) that is front-facing relative to the viewpoint [S1][S3, S4, unofficial].

4.  **Sort Exterior Cells:**
    *   Calculate the distance from the viewpoint $v$ to the centroid $c_i$ of each identified exterior front-facing cell $i$ [S4, unofficial].
    *   Sort these exterior cells in **decreasing** order of distance (farthest first) [S1][S3, S4, unofficial][S4, unofficial].

5.  **Depth-First Search (DFS) Augmentation:**
    *   Initialize the total ordering as empty [G].
    *   Conduct a depth-first search from each exterior cell, taken in sorted order, to construct the total visibility ordering [S1][S3, S4, unofficial][S4, unofficial].
    *   The DFS follows the directed edges established in Step 2 [G].

6.  **Topological Sort:**
    *   Perform a topological sort of the directed adjacency graph starting from sink cells (cells with no outgoing edges in the visibility graph) to generate the rendering order [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mpvonc_sort(cells, viewpoint, adjacency_graph, plane_equations):
    """
    Sorts cells for volume rendering using the MPVONC heuristic.
    
    Args:
        cells: List of cell objects, each having .id and .centroid() methods.
        viewpoint: 3D point (x, y, z).
        adjacency_graph: Dict mapping cell_id to list of neighbor_cell_ids.
        plane_equations: Dict mapping (cell_a_id, cell_b_id) tuple to plane coefficients (a, b, c, d).
                         Coefficients define the plane ax + by + cz + d = 0 for the shared face.
    
    Returns:
        List of cell_ids in back-to-front order.
    """
    
    # Step 1 & 2: Build directed visibility graph
    directed_graph = {cid: [] for cid in cells}
    
    for cell_a_id, neighbors in adjacency_graph.items():
        for cell_b_id in neighbors:
            # Retrieve plane coefficients. Assume consistent key ordering or bidirectional storage.
            if (cell_a_id, cell_b_id) in plane_equations:
                a, b, c, d = plane_equations[(cell_a_id, cell_b_id)]
            elif (cell_b_id, cell_a_id) in plane_equations:
                a, b, c, d = plane_equations[(cell_b_id, cell_a_id)]
            else:
                continue # Should not happen for valid mesh connectivity
            
            # Evaluate plane equation at viewpoint
            val = a * viewpoint[0] + b * viewpoint[1] + c * viewpoint[2] + d
            
            # Direct edge towards the cell whose containing half-space contains the viewpoint.
            # Assuming positive val means viewpoint is on the side of the normal.
            # If normal points A->B, positive val means viewpoint is in B's half-space.
            if val > 0:
                directed_graph[cell_a_id].append(cell_b_id)
            else:
                directed_graph[cell_b_id].append(cell_a_id)
                
    # Step 3 & 4: Identify and sort exterior front-facing cells
    exterior_cells = []
    for cell in cells:
        cid = cell.id
        # Check if cell has any exterior front-facing faces [G]
        if cell.has_exterior_front_facing_face(viewpoint):
            cx, cy, cz = cell.centroid()
            dist = ((cx - viewpoint[0])**2 + (cy - viewpoint[1])**2 + (cz - viewpoint[2])**2)**0.5
            exterior_cells.append((cid, dist))
            
    # Sort by decreasing distance (farthest first)
    exterior_cells.sort(key=lambda x: x[1], reverse=True)
    
    # Step 5: DFS Augmentation
    visited = set()
    ordered_cells = []
    
    for cid, _ in exterior_cells:
        if cid not in visited:
            stack = [cid]
            while stack:
                current = stack.pop()
                if current not in visited:
                    visited.add(current)
                    ordered_cells.append(current)
                    for neighbor in directed_graph.get(current, []):
                        if neighbor not in visited:
                            stack.append(neighbor)
                            
    # Step 6: Topological Sort (applied to the full directed graph to resolve remaining dependencies)
    in_degree = {cid: 0 for cid in cells}
    for u in directed_graph:
        for v in directed_graph[u]:
            in_degree[v] += 1
            
    queue = [cid for cid in cells if in_degree[cid] == 0]
    topo_order = []
    
    while queue:
        current = queue.pop(0)
        topo_order.append(current)
        for neighbor in directed_graph.get(current, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
                
    # Merge DFS heuristic order with topological constraints [G]
    # In practice, the DFS order from exterior cells is used as the primary rendering sequence,
    # with topological sort ensuring strict behind-relations for internal cells.
    return ordered_cells + [cid for cid in topo_order if cid not in visited]
```

**Edge Cases and Pitfalls:**
*   **Sorting Errors:** MPVONC may fail when one cell occludes another across a region where ray-gaps are possible, specifically if the occluding cell's centroid is farther from the viewpoint than the occluded cell's centroid [S1][S3, S4, unofficial][S4, unofficial].
*   **Visual Artifacts:** Because the sorting is not exact, visual artifacts may appear in the rendered image [S2, unofficial][S3, S4, unofficial].
*   **Geometric Degeneracies:** Implementation complexity increases with geometric degeneracies. Care must be taken when evaluating plane equations to handle cases where the viewpoint lies on or near a shared face [S5, unofficial].

## Subtopics

### Silva et al. Sweep Algorithm
A variant that removes the assumption that the mesh is convex by using a sweep algorithm in conjunction with MPVO [S3, unofficial]. It is substantially faster than previous exact methods for general meshes [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The sorting step is described as "very fast" [S1][S3, S4, unofficial]. The preprocessing involves constructing the adjacency graph and plane equations, which is $O(N)$ for $N$ cells [S5, unofficial]. The DFS traversal is $O(N+E)$ where $E$ is the number of shared faces [G].
*   **Memory Complexity:** Requires storage for the adjacency graph and plane equation coefficients [S5, unofficial].
*   **Strengths:** Fast execution; simple to implement compared to exact methods; "accurate enough" for most applications [S2, unofficial][S3, S4, unofficial].
*   **Limitations:** Not an exact sorting method; prone to sorting errors and visual artifacts in specific non-convex configurations [S1][S2, unofficial][S3, S4, unofficial].
*   **When to use:** When rendering speed is critical and minor visual artifacts are acceptable, particularly for non-convex meshes where exact sorting is too slow [S2, unofficial][S3, S4, unofficial].
*   **When not to use:** When exact visibility is required to prevent artifacts, or when the mesh contains complex non-convex structures likely to trigger the centroid-based sorting failure [S1][S3, S4, unofficial].

## Background
MPVONC was proposed by Williams [70] (cited as [27] in [S1][S3, S4, unofficial]) to extend the MPVO algorithm to non-convex meshes [S1][S2, unofficial][S3, S4, unofficial]. It is frequently used in combination with the Projected Tetrahedra (PT) technique for volume rendering of unstructured grids [S2, unofficial]. The method was developed to address the limitations of MPVO, which only works for convex meshes, by providing a fast heuristic ordering for non-convex geometries [S1][S3, S4, unofficial].

## Sources
[S1] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://doi.org/10.1109/tvcg.2004.45, fetched 2026-10-25
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S3] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S4] 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
[S5] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
