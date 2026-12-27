# Isosurface Propagation from Seed Cells

Also called: Continuation Method, Seed Set / Surface Propagation, Seed Set Propagation for Contour Extraction, Seed-based extraction, Surface Propagation, Wyvill method, seed-based propagation

## Overview
Isosurface Propagation from Seed Cells is a geometric decomposition technique that extracts isosurfaces by starting from a pre-computed set of seed cells and propagating to neighbors, rather than visiting every cell in the volume [S1, S2]. It solves the problem of output sensitivity in isosurface extraction by avoiding unnecessary cell visits, making it efficient for sparse isosurfaces or specific contour tracking [S2]. Unlike [Canonical Enumeration](1779-canonical-enumeration.md), which sequentially visits all cells, this method relies on a seed set $S$ defined such that any isosurface component intersects at least one cell in $S$ [S1, S2]. It differs from span space techniques like [NOISE](1780-noise.md) by establishing volume structure explicitly via adjacency, whereas span space methods map cells to 2D parameter spaces [S1].

## How it works
The method consists of seed set construction and surface propagation [S1, S2]. The propagation mechanism consistently traverses neighboring cells using adjacency and intersection information, while the seed set construction method varies by author [S1].

### Inputs and Outputs
*   **Input:** A volume defined on a simplicial mesh (typically tetrahedra) with a piecewise linear scalar function $f$, a seed set $S$, and an isovalue $v$ [S2, S3].
*   **Output:** The set of active cells $S_e$ intersecting the isosurface or contour [S2, S3].

### Data Structures
*   **Cell Adjacency:** A graph or array mapping each cell to its neighbors [G]. For tetrahedra, each cell has 4 faces, each shared with exactly one neighbor [S2].
*   **Visited Set:** A boolean flag or hash set associated with cells to prevent re-processing [G].
*   **Queue:** A FIFO structure for breadth-first propagation [G].

### Numbered Steps
1.  Initialize the extracted set $S_e = \emptyset$ and a visited set.
2.  Select a seed cell $c$ from the seed set $S$ that intersects the target isosurface or contour edge $e$ [S2, S3].
3.  Enqueue $c$ and mark it as visited [S3].
4.  While the queue is not empty:
    a. Dequeue cell $s$.
    b. Add $s$ to $S_e$.
    c. For each face $t_i$ of $s$ ($i=1 \dots 4$):
        i. Compute $min(t_i)$ and $max(t_i)$, the minimum and maximum function values on the face [S3].
        ii. Check if the face overlaps the contour class of edge $e$: $min(t_i) < f(v_2)$ and $max(t_i) > f(v_1)$, where $e=(v_1, v_2)$ and $f(v_1) \le f(v_2)$ [S3].
        iii. If true, identify the tetrahedron $c'$ sharing face $t_i$ with $s$.
        iv. If $c'$ is not visited, mark it as visited and enqueue it [S3].

### Formulas
The intersection condition for a face $t_i$ relative to contour edge $e=(v_1, v_2)$ is:
$$min(t_i) < f(v_2) \quad \land \quad max(t_i) > f(v_1)$$
where $f(v_1) \le f(v_2)$ [S3].

### Parameters
*   $v_1, v_2$: Endpoints of an edge $e$ in the Contour Tree, with $f(v_1) \le f(v_2)$ [S3].
*   $|S_e|$: The number of simplices in the extracted set [S3].

### Seed Set Construction
The difficulty lies in locating $S$. Itoh et al. find local extremum points, connect them with a graph in the spatial domain, include cells containing extremum points, cells intersected by graph arcs, and boundary cells if holes exist, then apply a thinning algorithm to generate a skeleton with fewer cells [S1]. van Kreveld et al. use a graph of local extremum points and add saddle points to create a contour tree [S1]. Bajaj et al. use set theory to find seed cells and a segment tree to organize and traverse them [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def propagate_contour(seed_cell, contour_edge, adjacency, scalar_values, face_extrema):
    """
    Extracts cells intersecting a contour defined by contour_edge in the Contour Tree.
    adjacency: dict mapping cell -> {face_index: neighbor_cell}
    scalar_values: dict mapping vertex -> float
    face_extrema: dict mapping face -> {'min': float, 'max': float}
    """
    v1, v2 = contour_edge
    if scalar_values[v1] > scalar_values[v2]:
        v1, v2 = v2, v1
    f_v1 = scalar_values[v1]
    f_v2 = scalar_values[v2]

    queue = [seed_cell]
    visited = {seed_cell}
    extracted_cells = []

    while queue:
        s = queue.pop(0)
        extracted_cells.append(s)
        for face_idx, neighbor in adjacency[s].items():
            min_val = face_extrema[face_idx]['min']
            max_val = face_extrema[face_idx]['max']
            if min_val < f_v2 and max_val > f_v1:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
    return extracted_cells
```

### Edge Cases and Pitfalls
*   **Simplicial Mesh Assumption:** The algorithm assumes a simplicial mesh and PL function, ensuring at most one piece of an isosurface exists in a cell [S3].
*   **Branch Prediction:** The propagation code contains a large number of branches that are hard for the processor to predict, leading to poor performance on modern CPUs [S1].
*   **Noise:** In noisy data, the seed set construction may produce large numbers of seed cells, increasing preprocessing time [S1].

## Subtopics

### Spatio-Temporal Coherency Seeding
A strategy to find contour seed points for a new frame in animation by examining cells that contained contours in the previously drawn frame [S4]. It exploits the fact that contours usually intersect contours of that surface from other viewpoints [S4].
*   **When to choose:** Interactive visualization of time-varying volume data with continuous viewpoint or isovalue changes [S4].
*   **Performance:** Adds $O(m)$ time to the extraction algorithm (where $m$ is the number of contour cells), leaving overall running time as $O(m)$ [S4].
*   **Accuracy:** In animations with continuous change, it extracts an average of 85% of contours (minimum 70%) [S4].
*   **Pitfalls:** Short segments are more likely to be missed than long ones, but this is not objectionable as short segments are less perceptually important [S4]. Missing segments are more likely during quick motion, which is also less perceptually critical [S4].

## Operating characteristics
*   **Time Complexity:** The propagation step for a set of simplices $S_e$ is $O(|S_e|)$, where $|S_e|$ is the number of simplices in the set [S3]. The total time depends heavily on the seed set construction [S1].
*   **Memory Complexity:** The seed set method has nearly as much memory overhead as the NOISE algorithm because an extrema data structure is used [S1].
*   **Performance:** On the Rage256 data set, the surface propagation algorithm performed poorly compared to Branch-on-Need Octree (BONO) and span space methods like NOISE and ISSUE [S1]. This is attributed to the large number of unpredictable branches in the propagation code [S1].
*   **Strengths:** Efficient for sparse isosurfaces; avoids visiting unnecessary cells; capable of segmenting single connected components [S2].
*   **Limitations:** Poor branch prediction performance on CPUs; sensitive to noise in seed generation; requires explicit adjacency information [S1, S2].

## Background
The method combines aspects of geometric decomposition and span space algorithms [S1]. It was notably implemented by Itoh et al., who used local extrema and graph connections; van Kreveld et al., who used contour trees; and Bajaj et al., who used segment trees [S1]. The propagation logic is used for interactive contour tracking in time-varying data, leveraging the Contour Tree to isolate specific topological features [S3].

## Sources
[S1] A Case Study of Isosurface Extraction Algorithm Performance, https://doi.org/10.1007/978-3-7091-6783-0_26, fetched 2026-10-26
[S2] Path Seeds and Flexible Isosurfaces Using Topology for Exploratory Visualization, https://doi.org/10.2312/vissym/vissym03/049-058, fetched 2026-10-30
[S3] Time-varying contour topology, https://doi.org/10.1109/tvcg.2006.16, fetched 2026-11-08
[S4] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
