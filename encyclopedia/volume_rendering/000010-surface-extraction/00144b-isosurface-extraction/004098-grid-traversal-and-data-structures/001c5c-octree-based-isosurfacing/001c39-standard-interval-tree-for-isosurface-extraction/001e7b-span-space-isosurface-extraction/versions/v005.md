# Span Space Isosurface Extraction

Also called: ISSUE, Isosurface Extraction using Span Space, Livat, Shen, and Johnson method, NOISE Algorithm, Near Optimal IsoSurface Extraction, Near Optimal Isosurface Extraction Algorithm using the Span Space, Span Space Algorithm

## Overview
Span Space Isosurface Extraction (often referred to as the NOISE or ISSUE algorithm) is a method for rapidly identifying volumetric cells intersecting an isosurface by mapping cell value ranges into a two-dimensional "span space" [S5, book][S8, unofficial]. It solves the problem of efficiently locating active cells in large datasets by avoiding the inspection of empty cells, achieving a worst-case search complexity of $O(\sqrt{n} + k)$ where $n$ is the dataset size and $k$ is the number of active cells [S5, book][S8, unofficial]. Unlike its sibling [Standard Interval Tree for Isosurface Extraction](1230-standard-interval-tree-for-isosurface-extraction.md) which guarantees $O(\log n + k)$ query time, Span Space methods trade slight worst-case complexity degradation for simpler construction and better parallelizability [S2][S5, book].

## How it works
**Inputs:** A volumetric dataset consisting of $n$ cells. For each cell $i$, the minimum vertex value $a_i$ and maximum vertex value $b_i$ are precomputed. An isovalue $v$.
**Outputs:** A list of cells where $a_i \le v \le b_i$ (active cells).

**Data Structures:**
The core structure is a **kd-tree** built over the span space points $P = \{(a_i, b_i)\}$ [S5, book].
*   **Span Point:** Each cell maps to a point $(a_i, b_i)$ where $a_i = \min_{j \in \text{vertices}} \{val_j\}$ and $b_i = \max_{j \in \text{vertices}} \{val_j\}$ [S3][S5, book].
*   **Constraint:** Since $a_i \le b_i$ always, all points lie on or above the line $y=x$ in span space [S5, book].
*   **Node Layout:** Each node in the kd-tree stores:
    *   `min_val`: The minimum value coordinate of the span point stored at this node.
    *   `max_val`: The maximum value coordinate of the span point stored at this node.
    *   `cell_ptr`: A pointer/reference to the original cell data [S8, unofficial].
    *   `left`, `right`: Pointers to child nodes (or indices in a pointerless array) [S5, book].
*   **Pointerless Representation:** To save memory, the kd-tree can be stored in a 1D array. The root is at index `mid`. For a subtree of size $m$, the left child occupies the first $m/2$ elements and the right child the remaining $(m-1)/2$ elements [S5, book]. This reduces overhead to 2 real numbers + 1 pointer per cell [S5, book][S8, unofficial].

**Algorithm Steps:**

1.  **Construction Phase:**
    1.  Compute $(a_i, b_i)$ for all $n$ cells [S5, book].
    2.  Recursively build a balanced kd-tree:
        *   At each level, alternate splitting dimension (min or max) [S5, book].
        *   Select the median value of the current dimension among the remaining points [S5, book].
        *   Partition points into left subtree (values $\le$ median) and right subtree (values $>$ median) [S5, book].
        *   Store the median point at the current node [S5, book].
        *   *Median Selection:* Use a Quicksort-based selection algorithm for average $O(n)$ performance per level, resulting in $O(n \log n)$ total construction time [S5, book].

2.  **Query Phase (Search):**
    Given isovalue $v$, find all points $(a_i, b_i)$ such that $a_i < v$ and $b_i > v$ [S5, book]. (Note: Strict inequality is used for non-degenerate cells; see Pitfalls for degenerate cases) [S5, book].
    
    The search uses two recursive routines, `SearchMinMax` and `SearchMaxMin`, which alternate based on the depth of the tree (or the dimension being checked) [S5, book].

    **Pseudocode:**

    ```python
    def search_minmax(isovalue, node):
        """
        Called when the current node splits on the 'min' dimension (x-axis).
        We check if node.min < isovalue.
        """
        if node.min < isovalue:
            # The min condition is satisfied for this node and potentially its left subtree.
            # Check if max condition is also satisfied for this specific node.
            if node.max > isovalue:
                process_cell(node.cell_ptr)
            
            # Since min < isovalue, the left subtree (all points with min <= node.min)
            # also satisfies the min condition. We need to check their max values.
            # The next level splits on 'max', so we call search_maxmin on the left child.
            if node.left is not None:
                search_maxmin(isovalue, node.left)
            
            # The right subtree has min > node.min. We don't know if min < isovalue.
            # We must check the right subtree using minmax logic.
            if node.right is not None:
                search_minmax(isovalue, node.right)
        else:
            # node.min >= isovalue.
            # The min condition (min < isovalue) is NOT satisfied for this node.
            # It is also NOT satisfied for the right subtree (min > node.min >= isovalue).
            # We only need to check the left subtree, where min <= node.min.
            if node.left is not None:
                search_maxmin(isovalue, node.left)

    def search_maxmin(isovalue, node):
        """
        Called when the current node splits on the 'max' dimension (y-axis).
        We check if node.max > isovalue.
        """
        if node.max > isovalue:
            # The max condition is satisfied for this node and potentially its right subtree.
            # Check if min condition is also satisfied for this specific node.
            if node.min < isovalue:
                process_cell(node.cell_ptr)
            
            # Since max > isovalue, the right subtree (all points with max >= node.max)
            # also satisfies the max condition. We need to check their min values.
            # The next level splits on 'min', so we call search_minmax on the right child.
            if node.right is not None:
                search_minmax(isovalue, node.right)
            
            # The left subtree has max < node.max. We don't know if max > isovalue.
            # We must check the left subtree using maxmin logic.
            if node.left is not None:
                search_maxmin(isovalue, node.left)
        else:
            # node.max <= isovalue.
            # The max condition (max > isovalue) is NOT satisfied for this node.
            # It is also NOT satisfied for the left subtree (max < node.max <= isovalue).
            # We only need to check the right subtree, where max >= node.max.
            if node.right is not None:
                search_minmax(isovalue, node.right)
    ```

    *   **Optimization:** If the region covered by a node is entirely to the upper-left of $(v,v)$, all cells in that subtree are active and can be reported without recursion. If the region is disjoint, they are skipped [S8, unofficial].

**Parameters:**
*   $n$: Total number of cells.
*   $k$: Number of active cells.
*   Typical values: Not specified in sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Cells:** Cells where multiple vertices share the min or max value. If $v$ equals the extremum, the surface touches but does not strictly intersect. Ignoring these can cause holes if the touch is a face [S5, book].
    *   *Solution 1:* Perturb $v$ by a small epsilon [S5, book].
    *   *Solution 2:* Check both sides of the kd-tree for equality (costly) [S5, book].
*   **Precision:** Floating point comparisons should handle equality carefully if strict intersection is required [S5, book].

## Subtopics

### [Span Space Decomposition](6891-span-space-decomposition.md)
A variant that partitions span space into a lattice to optimize search structures, specifically handling Region 5 (diagonal) elements with kd-trees and others with sorted arrays. It sets itself apart by enabling easier parallelization and reducing memory overhead compared to a single global kd-tree, at the cost of increased implementation complexity. Choose it when parallel execution is prioritized.

## Operating characteristics
*   **Time Complexity:**
    *   Construction: $O(n \log n)$ [S5, book].
    *   Search (Worst-case): $O(\sqrt{n} + k)$ [S5, book][S8, unofficial].
    *   Search (Average-case): $O(k)$ for typical datasets where $k \sim n^{2/3}$ [S5, book].
*   **Memory Complexity:** $O(n)$ [S5, book].
    *   With pointerless kd-tree: ~8 bytes per cell (2 bytes min, 2 bytes max, 4 bytes pointer) plus tree structure overhead [S8, unofficial].
    *   Total memory overhead is approximately 5 times the original data size in some implementations [S2].
*   **Strengths:** Near-optimal complexity for large datasets; easily parallelizable (especially the lattice variant); avoids processing empty cells [S2][S5, book].
*   **Limitations:** Higher memory usage than spatial octrees; worst-case search time is worse than Interval Trees ($O(\sqrt{n})$ vs $O(\log n)$) [S2][S5, book].
*   **When to use:** Large static volumetric datasets where interactive isovalue changing is required and memory is sufficient to hold the index [S5, book].
*   **When not to use:** Memory-constrained environments where $O(n)$ index is prohibitive; or when strict $O(\log n + k)$ worst-case query time is required (use [Standard Interval Tree for Isosurface Extraction](1230-standard-interval-tree-for-isosurface-extraction.md) instead) [S2].

## Background
The Span Space method was introduced by Livnat, Shen, and Johnson in the NOISE (Near Optimal IsoSurface Extraction) algorithm [S5, book][S8, unofficial]. It was later improved by Shen and Johnson in the ISSUE (Isosurface Extraction using Span Space) algorithm, which introduced lattice decomposition for parallelization [S2][S5, book]. The method is based on the observation that an isosurface intersects a cell if and only if the isovalue lies between the cell's minimum and maximum values [S7, book]. It is widely used in medical imaging and scientific visualization for large-scale datasets [S5, book].

## Sources
[S1] Fast time-dependent isosurface extraction and rendering, https://doi.org/10.1145/1037210.1037217, fetched 2026-10-30
[S2] A Case Study of Isosurface Extraction Algorithm Performance, https://doi.org/10.1007/978-3-7091-6783-0_26, fetched 2026-10-26
[S3] Marching cubes technique for volumetric visualization accelerated with graphics processing units, https://doi.org/10.1007/s13173-012-0097-z, fetched 2026-10-26
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] Fast Isosurface Extraction Methods for Large Image Data sets, https://publications.sci.utah.edu/publications/livnat08/Large-scale-isosurface08.pdf, fetched 2026-10-28 (book)
[S6] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S7] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S8] Optimal hybrid memory constrained isosurface extraction, http://nbn-resolving.de/urn:nbn:de:bsz:352-130091, fetched 2026-10-30 (unofficial)
