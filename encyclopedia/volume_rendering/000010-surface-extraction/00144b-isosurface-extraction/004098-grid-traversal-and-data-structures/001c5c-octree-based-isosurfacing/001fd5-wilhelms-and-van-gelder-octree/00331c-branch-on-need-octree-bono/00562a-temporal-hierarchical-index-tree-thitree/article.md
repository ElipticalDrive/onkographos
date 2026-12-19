# Temporal Hierarchical Index Tree (THITree)
Also called: THIT, THITree, Time Tree

## Overview
The Temporal Hierarchical Index Tree (THITree) is a data structure for fast isosurface extraction from time-dependent volumetric data sets [S1][S2, unofficial]. It solves the problem that extracting and rendering isosurfaces separately for each time step is too slow for interactive exploration of large time-varying data [S1]. Unlike the Temporal Branch-on-Need Tree (TBON), which does not exploit temporal coherence, THITree stores cells that remain constant throughout a time span only once for that entire span, achieving significant data reduction [S1]. Unlike the TSP Tree, which suffers from huge storage overhead by maintaining a full binary tree per octree node, THITree uses a Span Space and Interval Tree approach for efficiency [S1].

## How it works
The THITree consists of three elements: a Binary Time Tree representing time, a Span Space data structure for efficient interval search, and an Interval Tree for diagonal elements [S1][S2, unofficial].

### Inputs and Outputs
*   **Input:** A time-varying scalar field with $T$ time steps; an isovalue $V_{iso}$; a target time step $t$.
*   **Output:** A list of cells intersected by the isosurface at time step $t$.

### Data Structures
**Binary Time Tree**
A binary tree where nodes represent time spans [S1]. The top node represents the entire time range; leaf nodes represent single time steps at the highest temporal resolution [S1]. Temporal resolution doubles with each level [S1]. Cells that remain constant throughout a time interval are stored only in the node representing that interval, not in any descendant nodes [S1].

**Span Space**
A 2D space where each cell is represented as a point $(min, max)$, where $min$ and $max$ are the extreme scalar values of the cell [S1][S2, unofficial].
*   **Lattice Subdivision:** The Span Space is subdivided into an $L \times L$ grid of non-uniformly spaced rectangles called lattice elements [S2, unofficial].
    1.  Collect all distinct extreme values (min/max) of all cells in the time interval [S1][S2, unofficial].
    2.  Sort them in ascending order.
    3.  Find $L+1$ scalar values $\{d_0, d_1, ..., d_L\}$ that evenly separate the list into $L$ sublists of equal length [S2, unofficial].
    4.  Use these values to draw $L+1$ vertical and $L+1$ horizontal lines [S2, unofficial].
*   **Row Lists:** For each row $R$ in the Span Space, two lists of points are maintained: one sorted by minimum value in ascending order, and one sorted by maximum value in descending order [S1][S2, unofficial]. Points on the diagonal element are excluded from these lists [S1].
*   **Diagonal Interval Trees:** For lattice elements on the diagonal line, a separate Interval Tree is created for each element to store cell intervals [S1][S2, unofficial].

**Cell Representation**
*   **Non-leaf nodes:** Cells are represented by their temporal extreme values $(min_i^j, max_i^j)$ over the node's time span $[i, j]$ [S2, unofficial].
*   **Leaf nodes:** Cells are represented by their time-specific extreme values $(min_t, max_t)$ [S2, unofficial].

### Parameters
*   **$L$:** The resolution of the lattice subdivision ($L \times L$). Controls the trade-off between storage space and extraction time [S2, unofficial]. Higher $L$ reduces false positives but increases index size [S2, unofficial].
*   **MaxVariation:** The maximum allowed variation of a "constant" cell, defined as the number of grid elements a single cell may occupy in Span Space while still being called constant [S1]. Typically $2 \times 2$ elements [S1][S2, unofficial]. Increasing this parameter increases false positives but reduces memory size [S1].

### Construction Algorithm
1.  **Classify Cells:** For each cell, plot points in Span Space (one per time step) [S1]. Quantify temporal variation by the number of grid elements these points occupy [S1].
2.  **Recursive Tree Construction:**
    *   For a time interval $[i, j]$, consider node $N_i^j$ [S2, unofficial].
    *   Check if a cell has low temporal variation: if all its $j-i+1$ corresponding points in Span Space are located within an area of $MaxVariation \times MaxVariation$ lattice elements (typically $2 \times 2$) [S2, unofficial].
    *   If yes: Store the cell in $N_i^j$ using its temporal extreme values $(min_i^j, max_i^j)$ [S2, unofficial]. Do not store it in descendants [S1][S2, unofficial].
    *   If no: Split the interval $[i, j]$ into two halves: $[i, i + (j - i + 1)/2 - 1]$ and $[i + (j - i + 1)/2, j]$ [S2, unofficial]. Recursively classify the cell into the subtrees [S2, unofficial].
3.  **Build Search Index:** For each node $N_i^j$:
    *   Create the Span Space lattice for the cells in this node [S1].
    *   Sort cells in each row (excluding diagonal) into the two lists (min ascending, max descending) [S2, unofficial].
    *   Create Interval Trees for diagonal lattice elements [S2, unofficial].

### Query Algorithm
To query an isosurface at time step $t$ with isovalue $V_{iso}$:

1.  **Traverse Tree:** Recursively traverse from root $N_i^j$ to child $N_a^b$ such that $a \le t \le b$, until the leaf node $N_t^t$ is reached [S2, unofficial].
2.  **Search at Each Node:** For each node on the path:
    *   Locate the lattice element $[l, l]$ containing the point $(V_{iso}, V_{iso})$ in the Span Space [S2, unofficial].
    *   Candidate isosurface cells are in the upper-left corner defined by vertical line $x = V_{iso}$ and horizontal line $y = V_{iso}$ [S2, unofficial].
    *   Collect candidates from three categories:
        1.  **Rows $R$ where $l < R \le L-1$:** In the list sorted by minimum values, collect cells from the start until the first cell has $min > V_{iso}$ [S2, unofficial].
        2.  **Row $l$:** In the list sorted by maximum values, collect cells from the start until the first cell has $max < V_{iso}$ [S2, unofficial].
        3.  **Diagonal $[l, l]$:** Collect cells from the Interval Tree at lattice element $[l, l]$ [S2, unofficial].
3.  **Triangulation:** Use the cells' actual data at time step $t$ to perform triangulation [S2, unofficial]. Cells found in non-leaf nodes are represented by temporal extremes [S2, unofficial]. If the temporal extremes contain $V_{iso}$ but the time-specific extremes do not, these are false positives [S2, unofficial]. Triangulation detects this and creates no triangles [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_thitree(cells, time_steps, L, max_variation):
    # cells: list of objects with time-specific (min_t, max_t)
    # time_steps: list of integers [0, 1, ..., T-1]
    # Returns root node of Binary Time Tree
    return _build_node(cells, time_steps, L, max_variation)

def _build_node(cells, time_range, L, max_variation):
    # time_range: tuple (start, end) inclusive
    # 1. Compute temporal extremes for each cell over time_range
    node_cells = []
    for cell in cells:
        min_val = min(cell.min_t for t in time_range)
        max_val = max(cell.max_t for t in time_range)
        node_cells.append({'min': min_val, 'max': max_val, 'id': cell.id})

    # 2. Check temporal variation criterion
    if is_low_variation(node_cells, time_range, L, max_variation):
        # Store in current node, build index, return
        node.span_space = build_span_space(node_cells, L)
        return Node(time_range, node_cells, node.span_space, children=None)
    else:
        # Split time range
        mid = time_range[0] + (time_range[1] - time_range[0] + 1) // 2
        left_range = (time_range[0], mid - 1)
        right_range = (mid, time_range[1])
        left_cells, right_cells = partition_cells(cells, left_range, right_range)
        return Node(time_range, node_cells, None, children=[
            _build_node(left_cells, left_range, L, max_variation),
            _build_node(right_cells, right_range, L, max_variation)
        ])

def query_thitree(root, time_step, isovalue, L):
    candidates = []
    _traverse_and_query(root, time_step, isovalue, L, candidates)
    return candidates

def _traverse_and_query(node, time_step, isovalue, L, candidates):
    if node is None: return
    # 1. Traverse to correct child
    if time_step <= node.time_range[1]:
        _traverse_and_query(node.children[0], time_step, isovalue, L, candidates)
    if time_step > node.time_range[0]:
        _traverse_and_query(node.children[1], time_step, isovalue, L, candidates)

    # 2. Search Span Space at this node
    if node.span_space is not None:
        l = get_lattice_element(isovalue, isovalue, L)
        # Category 1: Rows R where l < R <= L-1 (min lists)
        for R in range(l + 1, L):
            for cell in node.span_space.row_min_lists[R]:
                if cell.min > isovalue: break
                candidates.append(cell)
        # Category 2: Row l (max list)
        for cell in node.span_space.row_max_lists[l]:
            if cell.max < isovalue: break
            candidates.append(cell)
        # Category 3: Diagonal [l, l] (interval tree)
        candidates.extend(node.span_space.diagonal_interval_trees[l].search(isovalue))
```

### Memory Management
Nodes are output to a file [S2, unofficial]. On query, nodes on the traversal path are brought into main memory [S2, unofficial].
*   **Replacement Policy:** Assign priority based on node depth [S2, unofficial]. Smaller depth = higher priority (root has highest priority) [S2, unofficial].
*   **Eviction:** If memory is exceeded, replace the node with the lowest priority [S2, unofficial]. If tied, use Least Recently Used (LRU) [S2, unofficial].

### Edge Cases and Pitfalls
*   **False Positives:** Non-leaf nodes may contain cells that are not actual isosurface cells because their temporal extreme values $(min_i^j, max_i^j)$ contain the isovalue, but their time-specific extreme values $(min_t, max_t)$ do not [S2, unofficial]. This causes performance overhead but not incorrect geometry, as triangulation detects this and creates no triangles [S2, unofficial].
*   **Precision:** The lattice subdivision relies on sorting extreme values; floating-point precision in extreme value computation may affect lattice boundaries [G].
*   **Degenerate Input:** If all cells have identical extreme values across time, the tree collapses to a single root node [G].

## Subtopics

### Incremental Search
An optimization for searching consecutive time steps in the THITree by reusing results from previous searches, leveraging the binary tree structure where parent nodes cover time spans of child nodes [S1]. It uses a result vector and an integer vector $V[d]$ for space overhead [S1]. Offers a performance gain of factor 3 when searching 50 consecutive time steps compared to 50 full searches [S1].

### Persistent Octree (POT)
A compact 3D or 4D octree that stores active cells for all isosurfaces, treating time as a spatial dimension [S3]. It extracts all cells that contain the isovalue and intersect a temporal hyperplane [S3]. It exhibits slightly quicker rendering times than BONO but has significant memory overhead [S3].

### Video Metaphor with Modified THIT
A technique using the video metaphor and a modified THIT to efficiently encode the difference between time steps, enabling quick random access through key frames [S3]. It places key frames appropriately to enable quick random access into the dataset [S3].

### Out-of-core THIT
An out-of-core variation of THIT used to quickly render approximate isosurfaces, addressing the bottleneck of accessing field values from disk [S3]. It develops a point splatting algorithm that uses only the min-max range of a cell to render approximate isosurfaces [S3].

## Operating characteristics
*   **Complexity:** The interval tree method for diagonal elements has optimal efficiency of $O(\log N)$, where $N$ is the number of cells [S2, unofficial]. Collection from categories 1 and 2 requires no search [S2, unofficial].
*   **False Positives:** Rates range from ~0.1% (largest tree size) to 5% (smallest tree size) [S1]. Default settings yield approximately 0.5% false positives [S1].
*   **Trade-offs:** Increasing $L$ reduces false positives but increases memory usage [S1]. Increasing MaxVariation reduces memory size but increases false positives [S1].
*   **Strengths:** Fast retrieval for time-dependent data; data reduction via temporal coherence; supports incremental search [S1].
*   **Limitations:** Non-leaf nodes may yield false positives (performance overhead, not incorrect geometry) [S2, unofficial]. High memory requirement for the full tree, requiring node fetching/replacement [S2, unofficial].

## Background
The THITree was introduced by Shen in 1998 [S1]. It was extended and implemented by the authors of [S1] for fast time-dependent isosurface extraction [S1]. It builds on the concept of Span Space [Livnat et al. 1996] and Interval Trees [Cignoni et al. 1997] [S1]. The extracted cells are typically passed to rendering pipelines such as ShellSplatting for hardware-accelerated direct volume rendering [S1].

## Sources
[S1] Fast time-dependent isosurface extraction and rendering, https://doi.org/10.1145/1037210.1037217, fetched 2026-10-30
[S2] NASA Technical Reports Server (NTRS) 20020073378: Isosurface Extraction in Time-Varying Fields Using a Temporal Hierarchical Index Tree, https://archive.org/details/NASA_NTRS_Archive_20020073378, fetched 2026-10-26 (unofficial)
[S3] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
