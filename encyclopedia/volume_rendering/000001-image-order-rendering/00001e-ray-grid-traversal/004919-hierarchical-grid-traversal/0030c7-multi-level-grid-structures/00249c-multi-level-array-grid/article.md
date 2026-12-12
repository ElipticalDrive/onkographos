# Multi-Level Array Grid

Also called: Classic multi-level array grid

## Overview
The Multi-Level Array Grid is a hierarchical acceleration structure for ray tracing that recursively subdivides space into uniform grids based on primitive density [S1, S2, unofficial]. It solves the problem of efficient spatial traversal by replacing large empty regions with null pointers, thereby skipping empty space during ray traversal [S1, S2, unofficial]. Unlike its sibling [Multi-Grid Ray Traversal](4142-multi-grid-ray-traversal.md) which uses independent grids, or [Sparse Multi-Scale Grid](21086-sparse-multi-scale-grid.md) which uses hashing, this method uses fixed-size array pointers for inner nodes, making it a dense, pointer-chasing structure [S1, S2, unofficial]. It serves primarily as a baseline for comparison against more optimized variants like the Multi-Level Hashed Grid [S1, S2, unofficial].

## How it works
**Inputs:** A set of scene primitives (e.g., triangles) and their bounding box.
**Outputs:** A root `GridNode` representing the hierarchical grid structure.

**Data Structures:**
The structure consists of two main node types, defined in C-like syntax [S1, S2, unofficial]:

1.  `InnerNode`: Represents a non-leaf grid cell.
    ```c
    struct InnerNode {
        float min[3];   // Bounding box minimum
        float max[3];   // Bounding box maximum
        int dim[3];     // Grid dimensions (Mi for x, y, z)
        float delta[3]; // Cell size (redundant, cached for performance)
        GridNode** cells; // Array of pointers to child GridNodes
    };
    ```
    The `cells` array has size $M_x \times M_y \times M_z$. Empty cells contain a `null` pointer [S1, S2, unofficial].

2.  `GridNode`: A union distinguishing between leaf and inner nodes.
    ```c
    struct GridNode {
        int index; // High bits: item count (for leaves); Low bit: type flag
        union {
            struct { int* items; } leaf;   // Pointer to array of primitive indices
            struct { InnerNode* interior; } inner; // Pointer to child InnerNode
        };
    };
    ```
    The `index` field encodes the node type in the least significant bit (1 for inner, 0 for leaf) and stores the number of primitives in the high bits for leaf nodes [S1, S2, unofficial].

**Construction Algorithm:**
1.  Compute the scene's global bounding box.
2.  Initialize the root as a `GridNode` with `index` indicating a leaf, and `leaf.items` pointing to an array containing all scene primitives.
3.  Recursively process each node:
    a.  Check termination conditions: if the number of items in the leaf is less than 8, or the current grid depth exceeds 2, stop recursion. The node remains a leaf [S1, S2, unofficial].
    b.  If recursion continues, allocate an `InnerNode`.
    c.  Calculate grid dimensions $M_i$ for each axis $i \in \{x, y, z\}$ using the heuristic:
        $$M_i = \frac{S_i}{\max\{S_j\}} \sqrt[3]{\rho N}$$
        Where:
        *   $S_i$ is the size of the current node's bounding box in dimension $i$.
        *   $\max\{S_j\}$ is the maximum dimension size of the current node's bounding box.
        *   $\rho$ is a density factor, typically 4 [S1, S2, unofficial].
        *   $N$ is the number of primitives in the current node.
    d.  Compute `delta` (cell size) for each axis: $\delta_i = S_i / M_i$.
    e.  Allocate `cells` array of size $\prod M_i$.
    f.  For each cell in the grid:
        i.  Determine which primitives fall within the cell's bounds.
        ii. If the list of primitives is empty, set the corresponding `cells` entry to `null`.
        iii. If the list is not empty, create a new `GridNode` with `index` indicating a leaf, and `leaf.items` pointing to the array of primitives in that cell.
    g.  Recurse on each non-null child `GridNode`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_mlag(primitives, depth=0):
    # primitives: list of primitive indices
    # depth: current recursion depth
    
    # Termination conditions
    if len(primitives) < 8 or depth > 2:
        # Return leaf node
        index = len(primitives) << 1 # High bits: count, low bit: 0 (leaf)
        return GridNode(index=index, leaf_items=primitives)
    
    # Compute bounding box of primitives
    bbox_min, bbox_max = compute_bounding_box(primitives)
    S = [bbox_max[i] - bbox_min[i] for i in range(3)]
    max_S = max(S)
    
    # Calculate dimensions
    rho = 4
    N = len(primitives)
    dims = [int((S[i] / max_S) * (rho * N) ** (1/3)) for i in range(3)]
    
    # Calculate delta
    delta = [S[i] / dims[i] for i in range(3)]
    
    # Allocate inner node
    inner_node = InnerNode(
        min=bbox_min,
        max=bbox_max,
        dim=dims,
        delta=delta,
        cells=[None] * (dims[0] * dims[1] * dims[2])
    )
    
    # Populate cells
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                # Define cell bounds
                cell_min = [bbox_min[d] + i * delta[d] for d in range(3)]
                cell_max = [bbox_min[d] + (i + 1) * delta[d] for d in range(3)]
                
                # Find primitives in this cell
                cell_primitives = [p for p in primitives if intersects(p, cell_min, cell_max)]
                
                if cell_primitives:
                    child_node = build_mlag(cell_primitives, depth + 1)
                    # Store in flat array
                    idx = i * dims[1] * dims[2] + j * dims[2] + k
                    inner_node.cells[idx] = child_node
                else:
                    # Null pointer for empty space
                    pass
                    
    # Return inner node wrapped in GridNode
    index = 1 # Low bit: 1 (inner)
    return GridNode(index=index, inner=inner_node)
```

**Parameters:**
*   **Leaf Threshold:** 8 primitives. Nodes with fewer items remain leaves [S1, S2, unofficial].
*   **Max Depth:** 2. Recursion stops if depth exceeds 2 [S1, S2, unofficial].
*   **Density Factor ($\rho$):** 4. Used in the dimension calculation heuristic [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The cell size `delta` is cached in `InnerNode` to avoid recomputation, but it is redundant information derived from `min`, `max`, and `dim` [S1, unofficial]. Floating-point inaccuracies in bounding box calculations may cause primitives to be missed or double-counted if not handled carefully during assignment [G].
*   **Empty Space:** Represented by `null` pointers. Traversal must check for `null` before dereferencing [S1, S2, unofficial].
*   **One-Level Simulation:** Setting the max depth to 1 simulates a single-level grid [S1, S2, unofficial].

## Subtopics

### Multi-Level Hashed Grid
Uses hash tables instead of arrays for inner nodes to reduce memory usage for sparse grids. Chosen when memory is constrained and grids are very sparse. See [Multi-Level Hashed Grid](link).

## Operating characteristics
*   **Time Complexity:** Construction is $O(N \cdot D)$ where $N$ is the number of primitives and $D$ is the depth, assuming efficient spatial partitioning. Traversal is $O(\log N)$ in balanced cases, but pointer chasing overhead can be significant [S1, S2, unofficial].
*   **Memory Complexity:** High memory overhead due to pointer arrays for inner nodes, even for empty cells (represented as nulls, but the array structure remains). The number of leaf nodes is typically much larger than inner nodes [S1, unofficial].
*   **Performance:** Profiling indicates that grid traversal dominates render time. One-level grids spend twice as much time on ray-triangle intersections compared to multi-level grids, suggesting the hierarchical structure reduces intersection tests [S2, unofficial]. However, the classic array grid is slower than hashed variants due to cache misses from pointer chasing [S1, S2, unofficial].
*   **Strengths:** Simple implementation, predictable memory layout for inner nodes, effective empty space skipping.
*   **Limitations:** High memory usage for sparse scenes, pointer chasing overhead, fixed depth limit may not adapt well to all scene complexities.
*   **When to Use:** As a baseline for comparison, or in scenes with moderate density where simplicity is preferred over maximum performance. Not recommended for highly sparse or extremely large scenes where memory bandwidth is a bottleneck.

## Background
The Multi-Level Array Grid was introduced as a classic implementation for performance comparison in multi-level grid strategies for ray tracing [S1, S2, unofficial]. It is attributed to the work of Woo (1992) for the dimension calculation heuristic [S1, S2, unofficial]. The method is part of the broader family of hierarchical grid structures, building on the principles of hierarchical subdivision and uniform voxelization [G]. It is used primarily in academic comparisons to highlight the benefits of hashed or sparse variants [S1, S2, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2010/28153/, fetched 2026-10-24 (unofficial)
[S2] PDF Multi-level Grid Strategies for Ray Tracing, https://pdfs.semanticscholar.org/f922/40132d0d7340ff97ac4074b0a6906fb44c44.pdf, fetched 2026-10-25 (unofficial)
