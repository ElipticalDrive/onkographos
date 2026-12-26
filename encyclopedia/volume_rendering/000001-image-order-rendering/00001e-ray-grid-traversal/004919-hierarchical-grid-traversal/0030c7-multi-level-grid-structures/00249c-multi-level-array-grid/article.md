# Multi-Level Array Grid

Also called: Classic multi-level array grid

## Overview
The Multi-Level Array Grid is a hierarchical acceleration structure for ray tracing that recursively subdivides space into uniform grids based on primitive density [S1, S2, unofficial]. It reduces memory requirements by representing empty leaf cells as null pointers in the inner node cell array [S1, S2, unofficial]. Unlike sibling methods that use independent grids or hashing, this method uses fixed-size array pointers for inner nodes, serving primarily as a baseline for comparison against optimized variants like the Multi-Level Hashed Grid [S1, S2, unofficial].

## How it works
**Inputs:** A set of scene primitives and their bounding box [S1, S2, unofficial].
**Outputs:** A root `GridNode` representing the hierarchical grid structure [S1, S2, unofficial].

**Data Structures:**
The structure consists of two main node types, defined in C-like syntax [S1, S2, unofficial]:

1.  `InnerNode`: Represents a non-leaf grid cell [S1, S2, unofficial].
    ```c
    struct InnerNode {
        float min[3];   // Bounding box minimum [S1, S2, unofficial]
        float max[3];   // Bounding box maximum [S1, S2, unofficial]
        int dim[3];     // Grid dimensions (Mi for x, y, z) [S1, S2, unofficial]
        float delta[3]; // Cell size (redundant, cached for performance) [S1, S2, unofficial]
        GridNode** cells; // Array of pointers to child GridNodes [S1, S2, unofficial]
    };
    ```
    The `cells` array has size $\prod M_i$ [S1, S2, unofficial]. Empty cells contain a `null` pointer [S1, S2, unofficial].

2.  `GridNode`: A union distinguishing between leaf and inner nodes [S1, S2, unofficial].
    ```c
    struct GridNode {
        int index; // High bits: item count (for leaves); Low bit: type flag [S1, S2, unofficial]
        union {
            struct { int* items; } leaf;   // Pointer to array of primitive indices [S1, S2, unofficial]
            struct { InnerNode* interior; } inner; // Pointer to child InnerNode [S1, S2, unofficial]
        };
    };
    ```
    The `index` field encodes the node type in the least significant bit (1 for inner, 0 for leaf) and stores the number of primitives in the high bits for leaf nodes [S1, S2, unofficial].

**Construction Algorithm:**
1.  Compute the scene's global bounding box [S1, S2, unofficial].
2.  Initialize the root as a `GridNode` with `index` indicating a leaf, and `leaf.items` pointing to an array containing all scene primitives [S1, S2, unofficial].
3.  Recursively process each node [S1, S2, unofficial]:
    a.  Check termination conditions: if the number of items in the leaf is less than 8, or the current grid depth exceeds 2, stop recursion [S1, S2, unofficial]. The node remains a leaf [S1, S2, unofficial].
    b.  If recursion continues, allocate an `InnerNode` [S1, S2, unofficial].
    c.  Calculate grid dimensions $M_i$ for each axis $i \in \{x, y, z\}$ using the heuristic:
        $$M_i = \frac{S_i}{\max\{S_j\}} \sqrt[3]{\rho N}$$
        Where:
        *   $S_i$ is the size of the current node's bounding box in dimension $i$ [S2, unofficial].
        *   $\max\{S_j\}$ is the maximum dimension size of the current node's bounding box [S2, unofficial].
        *   $\rho$ is a density factor, typically 4 [S1, S2, unofficial].
        *   $N$ is the number of primitives in the current node [S2, unofficial].
    d.  Compute `delta` (cell size) for each axis: $\delta_i = S_i / M_i$ [S1, S2, unofficial].
    e.  Allocate `cells` array of size $\prod M_i$ [S1, S2, unofficial].
    f.  For each cell in the grid:
        i.  Determine which primitives fall within the cell's bounds [S1, S2, unofficial].
        ii. If the list of primitives is empty, set the corresponding `cells` entry to `null` [S1, S2, unofficial].
        iii. If the list is not empty, create a new `GridNode` with `index` indicating a leaf, and `leaf.items` pointing to the array of primitives in that cell [S1, S2, unofficial].
    g.  Recurse on each non-null child `GridNode` [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class InnerNode:
    def __init__(self, min, max, dim, delta, cells):
        self.min = min
        self.max = max
        self.dim = dim
        self.delta = delta
        self.cells = cells

class GridNode:
    def __init__(self, index, leaf_items=None, interior=None):
        self.index = index
        self.leaf_items = leaf_items
        self.interior = interior

def compute_bounding_box(primitives):
    # Standard AABB computation [G]
    min_val = [float('inf')] * 3
    max_val = [float('-inf')] * 3
    for p in primitives:
        for d in range(3):
            if p.min[d] < min_val[d]: min_val[d] = p.min[d]
            if p.max[d] > max_val[d]: max_val[d] = p.max[d]
    return min_val, max_val

def intersects(primitive, cell_min, cell_max):
    # Standard AABB overlap test [G]
    for d in range(3):
        if primitive.max[d] < cell_min[d] or primitive.min[d] > cell_max[d]:
            return False
    return True

def build_mlag(primitives, depth=0):
    # Termination conditions [S1, S2, unofficial]
    if len(primitives) < 8 or depth > 2:
        index = len(primitives) << 1
        return GridNode(index=index, leaf_items=primitives)

    # Compute bounding box of primitives [S1, S2, unofficial]
    bbox_min, bbox_max = compute_bounding_box(primitives)
    S = [bbox_max[i] - bbox_min[i] for i in range(3)]
    max_S = max(S)
    
    # Calculate dimensions using heuristic [S2, unofficial]
    rho = 4
    N = len(primitives)
    dims = [int((S[i] / max_S) * (rho * N) ** (1/3)) for i in range(3)]
    
    # Calculate delta [S1, S2, unofficial]
    delta = [S[i] / dims[i] for i in range(3)]
    
    # Allocate inner node cells array [S1, S2, unofficial]
    cells = [None] * (dims[0] * dims[1] * dims[2])
    
    # Populate cells [S1, S2, unofficial]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                cell_min = [bbox_min[d] + i * delta[d] for d in range(3)]
                cell_max = [bbox_min[d] + (i + 1) * delta[d] for d in range(3)]
                cell_primitives = [p for p in primitives if intersects(p, cell_min, cell_max)]
                if cell_primitives:
                    child = build_mlag(cell_primitives, depth + 1)
                    idx = i * dims[1] * dims[2] + j * dims[2] + k
                    cells[idx] = child
                # Empty cells remain null [S1, S2, unofficial]
                
    # Return inner node wrapped in GridNode [S1, S2, unofficial]
    index = 1
    return GridNode(index=index, interior=InnerNode(bbox_min, bbox_max, dims, delta, cells))
```

**Parameters:**
*   **Leaf Threshold:** 8 primitives. Nodes with fewer items remain leaves [S1, S2, unofficial].
*   **Max Depth:** 2. Recursion stops if depth exceeds 2 [S1, S2, unofficial].
*   **Density Factor ($\rho$):** 4. Used in the dimension calculation heuristic [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The cell size `delta` is cached in `InnerNode` to avoid recomputation, but it is redundant information derived from `min`, `max`, and `dim` [S1, unofficial]. Floating-point inaccuracies in bounding box calculations may cause primitives to be missed or double-counted if not handled carefully during assignment [G].
*   **Empty Space:** Represented by `null` pointers to reduce memory requirements [S1, S2, unofficial].
*   **One-Level Simulation:** Setting the max depth to 1 simulates a single-level grid [S1, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** High memory overhead due to pointer arrays for inner nodes, even for empty cells [S1, unofficial]. The number of leaf nodes is typically much larger than the number of inner nodes [S1, unofficial].
*   **Performance:** Grid traversal dominates render time, and one-level grids spend twice the time doing ray-triangle intersections than multi-level grids [S2, unofficial].
*   **Strengths:** Simple implementation, predictable memory layout for inner nodes, effective empty space skipping via null pointers [S1, S2, unofficial].
*   **Limitations:** High memory usage for sparse scenes, pointer chasing overhead, fixed depth limit may not adapt well to all scene complexities [S1, S2, unofficial].
*   **When to Use:** As a baseline for comparison, or in scenes with moderate density where simplicity is preferred over maximum performance [S1, S2, unofficial].

## Background
The Multi-Level Array Grid was introduced as a classic implementation for performance comparison in multi-level grid strategies for ray tracing [S1, S2, unofficial]. It is attributed to the work of Woo (1992) for the dimension calculation heuristic [S1, S2, unofficial]. The method is part of the broader family of hierarchical grid structures, building on the principles of hierarchical subdivision and uniform voxelization [G]. It is used primarily in academic comparisons to highlight the benefits of hashed or sparse variants [S1, S2, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2010/28153/, fetched 2026-10-24 (unofficial)
[S2] PDF Multi-level Grid Strategies for Ray Tracing, https://pdfs.semanticscholar.org/f922/40132d0d7340ff97ac4074b0a6906fb44c44.pdf, fetched 2026-10-25 (unofficial)
