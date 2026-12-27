# Topological Sort for Cell Projection

Also called: Exact Meshed Polyhedra Visibility Ordering, Exact Visibility Ordering for Cell Projection, MPVO algorithm, Maximal Polyhedra Visibility Ordering, Meshed Polyhedra Visibility Ordering (MPVO)

## Overview
Topological Sort for Cell Projection, commonly known as MPVO, is an object-space visibility ordering algorithm that computes a visibility ordering sequence of cells in a convex mesh for direct volume rendering [S1][S6, unofficial][S7, unofficial]. It solves the problem of determining correct compositing order by constructing a directed adjacency graph based on pairwise occlusion relations across shared faces and performing a topological sort [S1][S5][S11, unofficial]. It sets itself apart from its siblings and nearest alternatives by relying on local topological connectivity and face orientation to achieve linear time complexity $O(n)$ for well-behaved meshes [S2][S3][S5]. Unlike [SXMPVO](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md) which uses image-space scan conversion, or [XMPVO](1363-xmpvo.md) which uses object-space ray shooting for non-convex meshes, MPVO is strictly limited to convex grids of convex cells but offers the highest performance for that subset [S1][S3].

## How it works
**Inputs and Outputs:**
- **Input:** A convex mesh consisting of convex polyhedral cells; a viewpoint $V$ (for perspective) or a view direction vector (for orthogonal projection) [S1][S5].
- **Output:** A total ordering sequence of cells such that if cell $A$ occludes cell $B$, $B$ appears before $A$ in the sequence [S1][S5].

**Data Structures:**
1. **Adjacency Graph:** A directed graph where nodes represent cells [S1]. An edge exists between two nodes if the corresponding cells share a common interior face [S9, book].
2. **Edge Attributes:** Each directed edge stores the direction of occlusion (from the occluded cell to the occluding cell) [S1][S5].
3. **In-degree Count:** An integer value `incount` for each cell, representing the number of incoming edges in the directed graph (i.e., the number of neighbors that occlude it) [S5].
4. **Queue:** A FIFO queue (or priority queue for canonical ordering) storing cells with `incount` equal to zero [S4, unofficial][S5].
5. **Output List:** A list accumulating the sorted cells [S5].
6. **Visited/Cycle Flags:** Boolean flags for cycle detection during Depth-First Search (DFS) based implementations [S1][S11, unofficial].

**Preprocessing:**
The adjacency graph structure and the plane equation coefficients for each shared face are computed once and stored [S6, unofficial][S7, unofficial]. This data is reusable for any viewpoint on the same static mesh [S6, unofficial][S7, unofficial].

**Step-by-Step Method:**

1. **Phase I: Construct Partial Ordering (Graph Edge Direction)** [S1]
   For every interior face $f$ shared by two cells $c_1$ and $c_2$:
   - Determine the plane equation of face $f$ [S1].
   - Let the plane be defined by normal $\mathbf{n}$ and distance $d$, such that a point $\mathbf{p}$ satisfies $\mathbf{n} \cdot \mathbf{p} + d = 0$ [G].
   - Evaluate the plane equation at the viewpoint $V$ (for perspective) or use the view direction vector (for orthogonal) [S11, unofficial].
   - Determine which half-space contains the viewpoint [S7, unofficial]. The directed edge (arrow) points from the cell *not* containing the viewpoint toward the cell *containing* the viewpoint [S9, book].
   - Formally, if $V$ is on the same side of face $f$ as cell $c_1$, then $c_1$ occludes $c_2$ (assuming convexity), so the relation is $c_2 <_{vp} c_1$ [S5].
   - *Note:* Geometric degeneracies (e.g., viewpoint lying exactly on the plane of a face) require careful handling [S6, unofficial][S7, unofficial].

2. **Phase II: Topological Sort**
   There are two common implementations for Phase II: Kahn's Algorithm (in-degree based) and DFS-based [S1][S5]. The DFS-based approach is described below as it allows for explicit cycle detection as described in the primary sources [S1][S11, unofficial].

   **Initialization:**
   - For all cells $C$, set $C.\text{incount} = 0$ [S5].
   - For all directed edges $c_2 \to c_1$ (where $c_2 <_{vp} c_1$), increment $c_1.\text{incount}$ [S5].
   - Initialize a `sink_cell_list` (or queue) with all cells $C$ where $C.\text{incount} == 0$ [S5].
   - Mark all cells with `visited = false` and `cycle_detection = false` [S1][S11, unofficial].

   **Traversal (DFS-based Topological Sort):**
   While `sink_cell_list` is not empty:
   1. Remove a cell $C$ from `sink_cell_list`.
   2. Call `RECURSIVE-DFS(C)`.

   **`RECURSIVE-DFS(currentCell)`:**
   1. Set `currentCell.visited = true` and `currentCell.cycle_detection = true` [S1].
   2. Identify eligible neighbors: Cells $N$ such that there is a directed edge $N \to currentCell$ (i.e., $N <_{vp} currentCell$) [S10, unofficial].
   3. For each eligible neighbor $N$:
      - If `N.visited` is false:
        - Call `RECURSIVE-DFS(N)`.
      - Else if `N.cycle_detection` is true:
        - A visibility cycle is detected. Output a warning/error and terminate [S1][S11, unofficial].
   4. After all eligible neighbors are processed:
      - Append `currentCell` to the `output_list` [S5].
      - Set `currentCell.cycle_detection = false` [S1][S11, unofficial].

   **Alternative Kahn's Algorithm Implementation:**
   1. Initialize `queue` with all cells having `incount == 0` [S5].
   2. While `queue` is not empty:
      - Dequeue cell $C$.
      - Append $C$ to `output_list`.
      - For each neighbor $B$ such that there is an edge $C \to B$ (meaning $C <_{vp} B$):
        - Decrement $B.\text{incount}$.
        - If $B.\text{incount} == 0$, enqueue $B$ [S5].
   3. If `output_list` size < total cells, a visibility cycle exists [S2][S5][S9, book].

**Pseudocode (DFS-based):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mpvo_topological_sort(cells, adjacency_graph):
    # adjacency_graph: dict mapping cell_id -> list of neighbor_ids (edges N -> currentCell)
    incount = {c: 0 for c in cells}
    for c in cells:
        for neighbor in adjacency_graph[c]:
            incount[neighbor] += 1

    queue = [c for c in cells if incount[c] == 0]
    output_list = []
    visited = {c: False for c in cells}
    cycle_detection = {c: False for c in cells}

    def recursive_dfs(current_cell):
        visited[current_cell] = True
        cycle_detection[current_cell] = True
        for neighbor in adjacency_graph[current_cell]:
            if not visited[neighbor]:
                recursive_dfs(neighbor)
            elif cycle_detection[neighbor]:
                raise ValueError("Visibility cycle detected")
        output_list.append(current_cell)
        cycle_detection[current_cell] = False

    while queue:
        cell = queue.pop(0)
        recursive_dfs(cell)

    if len(output_list) != len(cells):
        raise ValueError("Visibility cycle detected")
    return output_list
```

**Parameters:**
- **Convexity:** The mesh volume and all individual cells must be convex. This is a strict requirement for the correctness of the partial ordering derived from shared faces [S1][S5].
- **Acyclicity:** The visibility graph must be acyclic. If cycles exist, the sort fails [S1][S5].

**Edge Cases and Pitfalls:**
- **Visibility Cycles:** If a cycle exists, no total ordering is possible [S11, unofficial]. The algorithm must detect this and report an error [S1][S11, unofficial]. Resolution requires subdividing offending cells [S1][S5][S9, book].
- **Non-Convex Meshes:** MPVO is not correct for non-convex grids or disconnected meshes because viewing rays may exit and re-enter the volume through external faces (gaps), creating occlusion relations not captured by shared faces [S2][S5][S10, unofficial].
- **Geometric Degeneracies:** If the viewpoint lies on the plane of a shared face, the "behind" relation is undefined [S6, unofficial][S7, unofficial]. Robust implementations must handle this carefully [S6, unofficial][S7, unofficial].

## Subtopics

### [Exact Visibility Ordering for Cell Projection Volume Rendering (SXMPVO)](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md)
SXMPVO extends MPVO to non-convex meshes by replacing object-space ray shooting with image-space scan conversion. It rasterizes exterior faces into an A-Buffer to determine occlusion relations (Pseudoneighbor or PN relations) between cells across gaps, achieving image-precision correctness without exact object-space arithmetic.

### [A-buffer visibility sort for non-convex grids](1057-a-buffer-visibility-sort-for-non-convex-grids.md)
This method extends MPVO to non-convex grids by rasterizing exterior faces into a software A-buffer to extract occlusion relations for viewing rays that exit and re-enter the grid volume. It ensures correct hardware rendering order without requiring a true global visibility sort, differing from SXMPVO by using pixel-level fragment lists.

### [Power Distance Sort](1060-power-distance-sort.md)
Power Distance Sort is a visibility sorting method for Delaunay tetrahedralizations that orders cells using the power of the viewpoint with respect to each cell's circumsphere. It avoids constructing an adjacency graph or handling visibility cycles, relying instead on geometric properties of Delaunay meshes, unlike MPVO's topological approach.

### [Per-Pixel Sorting (General Variant)](1061-per-pixel-sorting-general-variant.md)
Per-Pixel Sorting is an image-space method that sorts all cell faces projecting onto a specific pixel at render time. Unlike MPVO's global object-space ordering, it handles visibility cycles gracefully per pixel, ensuring a valid sort exists for each pixel center even if no global sort exists.

### [Newell-based Visibility Sorting](1123-newell-based-visibility-sorting.md)
Newell-based Visibility Sorting is an $O(n^2)$ algorithm for ordering convex polyhedra back-to-front. It generalizes the Newell polygon sorting algorithm to 3-D volume elements, using iterative list-reordering and geometric tests rather than topological adjacency, making it applicable when grid topology is unavailable.

### XMPVO
XMPVO extends MPVO to handle general acyclic meshes that are not strictly convex [S3]. It uses object-precision ray shooting queries to discover exterior face relations, improving upon the $O(n^2)$ complexity of earlier methods but introducing robustness challenges compared to image-space methods like SXMPVO [S1][S2][S3][S4, unofficial].

### MPVONC
MPVONC is a heuristic sorting algorithm for non-convex polyhedral cells [S1]. It sorts exterior front-facing cells by centroid distance and performs a depth-first search [S1]. It is not guaranteed to produce a correct visibility ordering but is significantly faster and considered "accurate enough" for most applications [S1][S3][S4, unofficial][S4, unofficial].

### [Convex Grid Topological Visibility Sorting](2370-convex-grid-topological-visibility-sorting.md)
This is the specific application of MPVO to convex grids of convex cells. It relies exclusively on local face-sharing topology to construct a directed adjacency graph and perform a topological sort, providing an $O(n)$ solution provided the grid volume is convex.

### Approximate MPVONC Sort
A faster, approximate sorting algorithm for real-time rendering [S8, unofficial]. It starts with an $O(n \log n)$ sort on cells with exterior faces, keyed by the distance to the viewpoint of the cells' centers of gravity [S9, book]. It is used for fast rendering instead of slower correct sorts like topological sort [S9, book].

### Boundary Cell Handling (BSP)
A method to handle non-convex grids by adding extra relations between boundary cells (cells with external faces) [S2]. It involves performing pairwise occlusion tests between all $O(b^2)$ pairs of boundary cells or combining a BSP-tree sort of external faces with brute force comparison [S2]. The cost is $O(n + b^2)$ or $O(n + bp)$ when BSP trees are balanced, with significant preprocessing overhead for the BSP approach [S5].

## Operating characteristics
- **Time Complexity:** $O(n)$, where $n$ is the number of cells [S5]. Each cell is treated a constant number of times (twice during initialization, once in the loop), and each edge is treated once [S5]. The maximum number of faces per cell is finite (e.g., 6 for tetrahedra) [S2][S5].
- **Space Complexity:** $O(n)$ for storing the adjacency graph, in-degree counts, and output list [S1][S11, unofficial].
- **Measured Performance:** Described as "very fast" and suitable for real-time rendering of unstructured grids [S3]. It has low computational overhead compared to $O(n^2)$ methods like Newell sort or ray-shooting methods like XMPVO [S1][S8, unofficial].
- **Strengths:** Linear time complexity; exact correctness for convex meshes; simple data structures; reusable preprocessing for static meshes [S1][S6, unofficial][S7, unofficial].
- **Limitations:** Strictly limited to convex meshes of convex cells; fails for non-convex grids, disconnected meshes, or meshes with cycles; geometric degeneracies require careful implementation [S1][S2][S5][S6, unofficial][S7, unofficial].
- **When to Use:** When rendering convex unstructured grids (e.g., finite element meshes) where performance is critical and the mesh topology is well-behaved [S3][S8, unofficial].
- **When Not to Use:** For non-convex grids, disconnected meshes, or meshes with visibility cycles, unless combined with extensions like SXMPVO or MPVONC [S1][S2][S5].

## Background
MPVO was developed by Peter L. Williams in the early 1990s [S3][S9, book]. It was published in "A visibility-ordering of meshed polyhedra" (ACM Transactions on Graphics, 1992) [S8, unofficial]. The algorithm exploits the intrinsic connectivity of unstructured grids to provide a very fast visibility-ordering algorithm suitable for real-time rendering [S3]. It has been cited as the basis for several subsequent algorithms, including XMPVO and SXMPVO, which extend its applicability to non-convex meshes [S1][S3]. The method is widely used in scientific visualization, particularly for direct volume rendering of finite element data [S8, unofficial].

## Sources
[S1] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://doi.org/10.1109/tvcg.2004.45, fetched 2026-10-25
[S2] Volume rendering for curvilinear and unstructured grids, https://doi.org/10.1109/cgi.2003.1214468, fetched 2026-10-24
[S3] A Hardware-Assisted Visibility-Ordering Algorithm With Applications To Volume Rendering, https://doi.org/10.2312/vissym/vissym01/235-242, fetched 2026-10-24
[S4] kit: ray traversal, graph analysis, bin packing, hex A* — round 7, https://github.com/shizukutanaka/IZANAGI/pull/23, fetched 2026-10-25 (unofficial)
[S5] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
[S6] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S7] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S8] (PDF) Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S9] Cell projection of meshes with non-planar faces, https://digital.library.unt.edu/ark:/67531/metadc1408947/?q=projected tetrahedra, fetched 2026-10-28 (book)
[S10] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S11] PDF 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
