# Standard Interval Tree for Isosurface Extraction

Also called: Cignoni et al. Interval Tree, Interval Tree Indexing (Cignoni et al.)

## Overview
The Standard Interval Tree is a spatial indexing method for isosurface extraction that accelerates the identification of active cells (cells intersected by the isosurface) by mapping cell value ranges into a balanced binary tree [S1, S5]. It solves the problem of inefficiently scanning large volumetric datasets by guaranteeing an output-sensitive query time of $O(\log n + k)$, where $n$ is the total number of cells and $k$ is the number of active cells [S2, unofficial][S5]. Unlike [Span Space Isosurface Extraction](1750-span-space-isosurface-extraction.md), which maps cells to 2D span space and trades worst-case complexity for parallelizability, the Standard Interval Tree operates in 1D value space and provides a strict logarithmic bound on query time, though it suffers from higher memory overhead [S2, unofficial][S5].

## How it works
**Inputs:** A set of $m$ cells, where each cell $i$ is defined by an interval $[a_i, b_i]$ representing its minimum and maximum scalar values [S1][S7, unofficial].
**Outputs:** A balanced binary tree data structure (the Interval Tree) and a list of active cells for a given isovalue query [S1].

**Data Structures:**
The tree is a balanced binary tree where each node corresponds to a distinct extreme value from the input intervals [S1].
*   **Node Layout:** Each node stores two sorted lists of pointers to cells:
    1.  `AL` (Ascending List): Intervals containing the node's threshold value, sorted by $a_i$ in ascending order.
    2.  `DR` (Descending List): Intervals containing the node's threshold value, sorted by $b_i$ in descending order.
*   **Cell Storage:** Each cell reference in the lists requires 2 values ($a_i, b_i$) and 2 pointers [S7, unofficial]. For 2-byte values and 4-byte pointers, this consumes 12 bytes per cell [S7, unofficial].
*   **Memory Complexity:** The general representation uses $3h + 2m$ words, where $h$ is the number of distinct extremes and $m$ is the number of cells [S6, book]. In 8-bit volumes, the pointer overhead is $8(\Delta x-1)(\Delta y-1)(\Delta z-1)$ bytes, resulting in a total space usage of approximately nine times the volume data size [S2, unofficial].

**Construction Algorithm:**
1.  **Collect Extremes:** Given the set of intervals $I = \{[a_i, b_i]\}$, create a sorted sequence of all distinct extreme values $X = (x_1, \dots, x_h)$ [S1].
2.  **Build Tree:** Create a balanced binary tree where nodes correspond to values in $X$ [S1].
3.  **Assign Root Threshold:** Assign the "halfway" value $\delta_r = x_{h/2}$ to the root node [S1].
4.  **Partition Intervals:** Partition $I$ into three subsets:
    *   $I_l = \{I_i \in I \mid b_i < \delta_r\}$ (intervals entirely to the left) [S1]
    *   $I_r = \{I_i \in I \mid a_i > \delta_r\}$ (intervals entirely to the right) [S1]
    *   $I_{\delta_r} = \{I_i \in I \mid a_i \le \delta_r \le b_i\}$ (intervals containing or overlapping $\delta_r$) [S1].
5.  **Store at Root:** Store intervals in $I_{\delta_r}$ at the root node in two lists:
    *   `AL`: Sorted by $a_i$ ascending.
    *   `DR`: Sorted by $b_i$ descending [S1].
6.  **Recurse:** Recursively define the left subtree using $I_l$ and the remaining extremes, and the right subtree using $I_r$ and the remaining extremes [S1].

**Query Algorithm:**
To find all cells containing an isovalue $V$:
1.  Start at the root node with threshold $\delta_r$ [S1].
2.  **Case $V < \delta_r$:**
    *   Scan `AL` from the beginning.
    *   Return all intervals $I_i$ where $a_i \le V$ [S1].
    *   Stop scanning when an interval is found with $a_i > V$ (all subsequent intervals in `AL` also have $a_i > V$) [S1].
    *   Recursively traverse the left subtree [S1].
3.  **Case $V > \delta_r$:**
    *   Scan `DR` from the beginning.
    *   Return all intervals $I_i$ where $b_i \ge V$ [S1].
    *   Stop scanning when an interval is found with $b_i < V$ [S1].
    *   Recursively traverse the right subtree [S1].
4.  **Case $V = \delta_r$:**
    *   Return all intervals in `AL` (or `DR`, as they contain the same set) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_interval_tree(intervals, extremes):
    """
    intervals: list of tuples (min_val, max_val, cell_id)
    extremes: sorted list of unique min/max values from intervals
    """
    if not intervals:
        return None
    
    mid = len(extremes) // 2
    threshold = extremes[mid]
    node = {'threshold': threshold, 'al': [], 'dr': [], 'left': None, 'right': None}
    
    left_intervals = []
    right_intervals = []
    root_intervals = []
    
    for min_val, max_val, cell_id in intervals:
        if max_val < threshold:
            left_intervals.append((min_val, max_val, cell_id))
        elif min_val > threshold:
            right_intervals.append((min_val, max_val, cell_id))
        else:
            root_intervals.append((min_val, max_val, cell_id))
            
    root_intervals.sort(key=lambda x: x[0])
    node['al'] = root_intervals
    root_intervals.sort(key=lambda x: x[1], reverse=True)
    node['dr'] = root_intervals
    
    node['left'] = build_interval_tree(left_intervals, extremes[:mid])
    node['right'] = build_interval_tree(right_intervals, extremes[mid+1:])
    return node

def query_interval_tree(node, isovalue):
    """
    Returns a list of cell_ids that contain the isovalue.
    """
    if node is None:
        return []
    active_cells = []
    
    if isovalue < node['threshold']:
        for min_val, max_val, cell_id in node['al']:
            if min_val <= isovalue:
                active_cells.append(cell_id)
            else:
                break
        active_cells.extend(query_interval_tree(node['left'], isovalue))
        
    elif isovalue > node['threshold']:
        for min_val, max_val, cell_id in node['dr']:
            if max_val >= isovalue:
                active_cells.append(cell_id)
            else:
                break
        active_cells.extend(query_interval_tree(node['right'], isovalue))
        
    else:
        for min_val, max_val, cell_id in node['al']:
            active_cells.append(cell_id)
            
    return active_cells
```

**Parameters:**
*   **Pointer Size:** Typically 4 bytes [S2, unofficial].
*   **Value Type:** Commonly 2-byte (16-bit) integers, though the method works with floating-point data [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Overhead:** The method requires significant memory, approximately 5-9 times the size of the original volume data, which can be prohibitive for large datasets [S2, unofficial][S3].
*   **Cache Performance:** On large datasets (e.g., Rage256), the tree traversal pattern can cause poor cache and TLB behavior, leading to performance degradation compared to simpler methods like Marching Cubes [S3].
*   **False Positives:** The interval tree guarantees zero false negatives (all returned cells contain the isovalue) [S1]. Related hierarchical methods using conservative range analysis bounds may produce false positives, but the interval tree query itself is exact [S4].

## Subtopics

### [Fixed-Sized Buckets for Isosurface Extraction](1252-fixed-sized-buckets-for-isosurface-extraction.md)
Fixed-Sized Buckets is an output-optimal algorithm for accelerated isosurface extraction from volumetric data sets, designed to identify active cells (cells intersected by the isosurface) with work proportional to the output size $K$ rather than the input size $N$. Unlike [Interval Table for Isosurface Extraction](4357-interval-table-for-isosurface-extraction.md) which may require quantized values, this method works equally well for floating-point data and offers a simple implementation with a small memory footprint.

### [Interval Tree with Cell Grouping](1342-interval-tree-with-cell-grouping.md)
The Interval Tree with Cell Grouping is a memory-optimized variant of the Standard Interval Tree for Isosurface Extraction. It reduces the memory overhead of the auxiliary lists by having each pointer reference a group of eight adjacent cells rather than a single cell, resulting in a tree size approximately 1/8th that of a regular interval tree. This reduction comes at the cost of increased query time, as intersecting groups require checking all eight constituent cells individually.

### [Span Space Isosurface Extraction](1750-span-space-isosurface-extraction.md)
Span Space Isosurface Extraction (often referred to as the NOISE or ISSUE algorithm) is a method for rapidly identifying volumetric cells intersecting an isosurface by mapping cell value ranges into a two-dimensional "span space". It solves the problem of efficiently locating active cells in large datasets by avoiding the inspection of empty cells, achieving a worst-case search complexity of $O(\sqrt{n} + k)$ where $n$ is the dataset size and $k$ is the number of active cells. Unlike its sibling [Standard Interval Tree for Isosurface Extraction](1230-standard-interval-tree-for-isosurface-extraction.md) which guarantees $O(\log n + k)$ query time, Span Space methods trade slight worst-case complexity degradation for simpler construction and better parallelizability.

### [Out-of-core Interval Tree Extraction](2146-out-of-core-interval-tree-extraction.md)
Out-of-core Interval Tree Extraction is a parallel, I/O-optimal method for isosurface extraction that stores the auxiliary interval tree index structure on disk to handle datasets larger than main memory. It solves the problem of memory bottlenecks in standard interval tree methods by partitioning the tree into disk blocks, allowing efficient "stabbing queries" (finding blocks intersecting a specific isovalue) with optimal I/O complexity. It distinguishes itself from its sibling [Standard Interval Tree for Isosurface Extraction](1230-standard-interval-tree-for-isosurface-extraction.md) by moving the index structure from RAM to disk, and from [Fixed-Sized Buckets for Isosurface Extraction](1252-fixed-sized-buckets-for-isosurface-extraction.md) by using a hierarchical tree structure rather than flat buckets for query resolution.

### [Interval Table for Isosurface Extraction](4357-interval-table-for-isosurface-extraction.md)
The Interval Table is a pre-processing data structure that maps scalar value intervals to tetrahedron IDs, enabling the extraction algorithm to skip tetrahedra whose function span does not contain the target isovalue. It replaces exhaustive mesh traversal with a direct lookup based on scalar ranges, drastically reducing the number of visited tetrahedra per extraction.

### [Search Data Structure Based Isosurface Extraction](6738-search-data-structure-based-isosurface-extraction.md)
Search Data Structure Based Isosurface Extraction accelerates the identification of active cells for multiple isosurface queries by constructing an external index that allows the algorithm to disregard regions containing only non-active cells. It sets itself apart from its siblings by classifying methods into range-based (using kd-trees or interval trees on cell value ranges) and domain-based (using octrees for hierarchical spatial partitioning) approaches, whereas alternatives like [Standard Interval Tree for Isosurface Extraction](1230-standard-interval-tree-for-isosurface-extraction.md) focus on specific interval tree implementations and [Span Space Isosurface Extraction](1750-span-space-isosurface-extraction.md) focuses on span-space pruning.

### [Interval Tree](22126-interval-tree.md)
The Interval Tree is a dynamic data structure used to store a collection of intervals on the real line, supporting efficient insertion, deletion, and intersection queries. It is distinguished from static interval structures by its support for dynamic updates while maintaining logarithmic time complexity for operations.

### Matryoshka Layer Insertion
Matryoshka Layer Insertion is a data structure construction technique where cells are inserted into layers defined by six planes (X=x0, X=x1, Y=y0, Y=y1, Z=z0, Z=z1) based on coordinate minima, allowing O(1) insertion and O(k) total construction time for k cells [S2, unofficial]. It calculates `min*1` as the minimum of the cell's coordinate minima and `min*2` as the minimum of the distances to the opposite boundaries, using the smaller of the two to determine the layer index [S2, unofficial]. Inside the layer, the cell is inserted into the appropriate plane list based on its coordinates [S2, unofficial]. This method avoids a second processing round by merging insertion into the query process [S2, unofficial].

### Edge-Covering Space Reduction
Edge-Covering Space Reduction is a space reduction technique for interval/kd-trees by restricting the data structure to a subset of cells that covers all edges, reducing storage by a factor of 4 [S7, unofficial]. It selects a subset of cells such that every edge in the volume grid is covered by at least one selected cell (since an edge is shared by four cells, only one out of four neighboring cells needs to be considered) [S7, unofficial]. After extraction from the data structure, the isosurface is propagated from the reported active cells onto neighboring cells that were not covered in the data structure [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Query time is $O(\log n + k)$, where $n$ is the total number of cells and $k$ is the number of active cells [S2, unofficial][S5]. For scalar data volumes, $k$ typically dominates $\log n$ [S2, unofficial]. Search complexity is also cited as $O(k + \log h)$, where $h$ is the number of nodes in the tree [S7, unofficial].
*   **Memory Complexity:** $O(n)$, with a space overhead of approximately 5-9 times the volume data size [S2, unofficial][S3]. The pointer overhead is $8(\Delta x-1)(\Delta y-1)(\Delta z-1)$ bytes for 4-byte pointers [S2, unofficial].
*   **Performance:** While theoretically optimal, practical performance on large datasets (e.g., Rage256) can be slower than Marching Cubes due to poor cache and TLB behavior [S3].
*   **Strengths:** Guarantees optimal worst-case query time and zero false negatives [S1][S5].
*   **Limitations:** High memory overhead; cache-unfriendly traversal patterns on large datasets [S2, unofficial][S3].
*   **When to Use:** When query time is critical and memory is sufficient; for multiple isosurface queries on the same dataset [S2, unofficial][S5].
*   **When Not to Use:** When memory is constrained; for very large datasets where cache performance is critical and simpler methods might be faster despite higher $k$ [S2, unofficial][S3].

## Background
The Standard Interval Tree for Isosurface Extraction was proposed by Cignoni et al. in 1997, building on the interval tree data structure originally introduced by Edelsbrunner in 1980 [S1, S5]. It was designed to provide an asymptotically optimal worst-case efficiency for isosurface extraction by grouping cells based on their extreme value intervals in a balanced binary tree [S3]. The method has been used in various visualization applications [S5].

## Sources
[S1] Fast time-dependent isosurface extraction and rendering, https://doi.org/10.1145/1037210.1037217, fetched 2026-10-30
[S2] Speeding Up Isosurfacing: The Matryoshka Algorithm, https://doi.org/10.2312/localchapterevents/tpcg/tpcg07/097-105, fetched 2026-10-26 (unofficial)
[S3] A Case Study of Isosurface Extraction Algorithm Performance, https://doi.org/10.1007/978-3-7091-6783-0_26, fetched 2026-10-26
[S4] Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation, https://doi.org/10.1109/tvcg.2024.3365089, fetched 2026-10-26
[S5] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S6] marching cubes algorithm, https://www.sciencedirect.com/topics/computer-science/marching-cube-algorithm, fetched 2026-10-30 (book)
[S7] Optimal hybrid memory constrained isosurface extraction, http://nbn-resolving.de/urn:nbn:de:bsz:352-130091, fetched 2026-10-30 (unofficial)
