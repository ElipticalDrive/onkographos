# Span Space Tree


## Overview
The Span Space Tree is a spatial data structure designed to accelerate isosurface extraction (specifically Marching Cubes) by mapping volumetric data into a 2D "span space" where queries for active cells can be performed efficiently [S2]. It reduces the search for active geometry from 3D spatial coordinates to 2D value-range intervals, enabling interactive visualization of large volumes [S1, unofficial]. The concept was refined by Livnat et al. as an extension of the interval tree to manage scene complexity for larger volume data [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A volumetric dataset $V$. For each cell $i$, the scalar values at its vertices are known [S2].
*   **Output:** A tree structure allowing $O(\log n + p)$ query time (Interval Tree) or $O(\sqrt{n} + p)$ query time (K-D Tree), where $n$ is the total number of cells and $p$ is the number of active cells (cells intersecting the isovalue) [S2].

### Data Structures
The core concept maps 3D cells to 2D span space [S2].
1.  **Span Space Coordinate:** For a cell $i$, let $min_i$ and $max_i$ be the minimum and maximum scalar values among its vertices [S2]. The cell is mapped to the interval $[min_i, max_i]$ or point $(min_i, max_i)$ in 2D span space [S2].
2.  **Tree Node Layout:**
    *   **Interval Tree Variant:** Each node stores a median value $m$ of the endpoints of all intervals in its subtree, and a list of intervals that contain $m$ [S2]. The left child contains intervals completely below $m$; the right child contains intervals completely above $m$ [S2].
    *   **K-D Tree Variant:** Each non-leaf node represents a splitting hyperplane dividing the 2D span space [S2]. Every node stores a point in span space [S2].
    *   **Quadtree Variant:** The span space is a $2^l \times 2^l$ grid, where $l$ is the bit-depth of the scalar values (values range $0$ to $2^l - 1$) [S2]. Each node stores a pointer to a list of cells mapped to that specific 2D point [S2].

### Pseudocode (Interval Tree Variant)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_interval_tree(intervals):
    if not intervals:
        return None
    # Collect all endpoints from intervals
    endpoints = [val for iv in intervals for val in (iv.min, iv.max)]
    m = median(endpoints)
    # Intervals overlapping the median
    overlap = [iv for iv in intervals if iv.min <= m <= iv.max]
    # Intervals completely below or above the median
    left_intervals = [iv for iv in intervals if iv.max < m]
    right_intervals = [iv for iv in intervals if iv.min > m]
    return Node(m=m, overlap=overlap, 
                left=build_interval_tree(left_intervals), 
                right=build_interval_tree(right_intervals))

def query_interval_tree(node, h):
    active = []
    if node is None:
        return active
    # Check stored intervals that contain the query point h
    for iv in node.overlap:
        if iv.min <= h <= iv.max:
            active.append(iv)
    # Traverse only the relevant subtree
    if h < node.m:
        active.extend(query_interval_tree(node.left, h))
    elif h > node.m:
        active.extend(query_interval_tree(node.right, h))
    return active
```

### Formulas
*   **Span Space Coordinates:** $S_i = (min_i, max_i)$, where $min_i$ and $max_i$ are the scalar bounds of cell $i$ [S2].
*   **Search Complexity (Interval Tree):** $T_{search} = O(\log n + p)$ [S2].
*   **Search Complexity (K-D Tree):** $T_{search} = O(\sqrt{n} + p)$ [S2].
*   **Construction Complexity:** $T_{build} = O(n \log n)$ for Interval Tree and K-D Tree variants [S2].
*   **Storage Complexity:** $S_{storage} = O(n)$ for all variants [S2].

### Parameters
*   $n$: Total number of cells in the volume.
*   $p$: Number of active cells (cells intersecting the isovalue).
*   $l$: Number of bits used to store scalar values (determines span space resolution for Quadtree) [S2].

### Edge Cases and Pitfalls
*   **Precision:** Span space resolution is limited by the bit-depth of the scalar data. Multiple cells with identical min/max values map to the same point or interval [S2].
*   **Degenerate Input:** If $min_i = max_i$, the cell maps to a single point on the diagonal $y=x$ [S2]. This is valid but requires correct handling during tree insertion and query traversal [S2].
*   **Memory Overhead:** The Interval Tree variant demands higher memory space than the K-D tree due to storing interval lists at each node [S2].

## Subtopics

### Interval Tree for Marching Cubes
An ordered tree storing 1D value intervals to efficiently find overlaps with a query point [S2]. It sets itself apart from the K-D tree by offering faster $O(\log n + p)$ query times at the cost of higher memory overhead [S2]. Choose it when minimizing query latency for isovalue extraction is critical [S2].

### K-D Tree for Span-Space
A binary search tree organizing points in 2D span-space to accelerate active cell queries [S2]. It sets itself apart from the Interval tree by using lower memory space, though query time is slower at $O(\sqrt{n} + p)$ [S2]. Choose it when memory is constrained and moderate query speed is acceptable [S2].

### Quadtree for Marching Cubes
A tree partitioning 2D span-space into four equal quadrants per node [S2]. It sets itself apart from the binary variants by using a fixed $2^l \times 2^l$ grid resolution and handling collisions via cell lists [S2]. Choose it when the scalar bit-depth is known and fixed, allowing direct spatial indexing in span space [S2].

## Operating characteristics
*   **Time Complexity:** Construction is $O(n \log n)$ for the Interval Tree and K-D Tree variants [S2]. The construction time for the Quadtree variant is not given in the sources [S2]. Query time is $O(\log n + p)$ for Interval Trees, $O(\sqrt{n} + p)$ for K-D Trees, and variable for Quadtrees depending on sparsity [S2].
*   **Memory Complexity:** $O(n)$ for all variants [S2]. The Interval Tree variant has a higher constant factor due to storing interval lists [S2].
*   **Strengths:** Significantly reduces the number of cells visited during isosurface extraction compared to brute-force traversal [S2]. The Interval Tree offers the best theoretical query performance for point queries in span space [S2].
*   **Limitations:** The structure is optimized for isosurface extraction (Marching Cubes) rather than general volume rendering or ray tracing [S2]. It does not inherently handle spatial coherence for ray marching as well as hierarchical spatial structures like Octrees [G]. The Quadtree suffers from potential collisions (multiple cells per node) and fixed resolution limits [S2].
*   **When to use:** When performing interactive isosurface extraction on large volumes where the isovalue is known or changes frequently, and the bottleneck is finding active cells [S2].
*   **When not to use:** For general volume rendering (ray casting) where spatial traversal order is critical, or for dynamic data where frequent rebuilds are prohibitive [S2].

## Background
The Span Space Tree concept was refined by Livnat et al. as a refinement of the interval tree concept to manage scene complexity for larger volume data [S1, unofficial]. It builds on the min-max hierarchy proposed by Wilhelms and Van Gelder, which embedded min-max values in a branch-on-need octree to ignore empty regions [S1, unofficial]. Livnat and Hansen extended this with view-dependent frustum culling using a shearing transformation visibility test [S1, unofficial]. The specific application of span space trees to Marching Cubes acceleration, comparing Interval Trees, K-D Trees, and Quadtrees, was detailed in studies on GPU-accelerated marching cubes [S2].

## Sources
[S1] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S2] Marching cubes technique for volumetric visualization accelerated with graphics processing units, https://doi.org/10.1007/s13173-012-0097-z, fetched 2026-10-26
