# 2^n-Tree Hierarchical Representation

Also called: 2^n-tree splatting, Generalized object space splatting, Hierarchical Multiresolution Splatting, Multiresolution Splatting

## Overview
The 2^n-tree hierarchical representation is a data structure and rendering algorithm designed for the efficient visualization of high-dimensional (n-dimensional) datasets, such as hyper-volumes [S1]. It generalizes the octree-based acceleration of 3D splatting to arbitrary dimensions by organizing data into a hierarchy where groups of $2^n$ adjacent voxels are merged [S1]. It sets itself apart from its siblings by explicitly addressing the storage and computational scaling challenges of $n > 3$ dimensions, leveraging the fact that the relative storage overhead of the full hierarchy decreases exponentially as the dimension $n$ increases [S1].

## How it works
**Inputs:** An n-dimensional scalar field sampled on a regular grid with $k$ samples per dimension, resulting in $M = k^n$ total samples [S1]. A user-specified error bound $\epsilon$ [S1].
**Outputs:** A set of splat primitives rendered to the image, selected based on the error bound [S1].

**Data Structures:**
The hierarchy is stored as a complete array representing the full $2^n$-tree [S1].
*   **Node:** Represents a group of $2^n$ adjacent cells from the previous level [S1].
*   **Attributes:** Each node stores the averaged function value of its children and a precomputed error bound [S1].
*   **Layout:** The hierarchy is built bottom-up. Level 0 contains the original $k^n$ voxels [S1]. Level $i$ contains nodes formed by merging $2^n$ nodes from Level $i-1$ [S1]. The number of nodes at level $i$ is $\frac{k^n}{(2^n)^i}$ [S1].

**Algorithm Steps:**
1.  **Build Hierarchy:**
    *   Start with the leaf level (Level 0) containing the raw grid data [S1].
    *   For each level $i$ from 1 to $h$ (where $k=2^h$):
        *   Group the nodes from Level $i-1$ into sets of $2^n$ adjacent nodes [S1].
        *   Compute the parent node's value as the average of the $2^n$ children's values [S1].
        *   Compute the error bound for the parent node during the merge phase [S1].
        *   Store the parent node in the array structure for Level $i$ [S1].
2.  **Display Stage (Traversal):**
    *   Perform a Depth First Traversal (DFT) starting from the coarsest level (Level $h$, the root) [S1].
    *   For each node visited:
        *   Check if the node's error bound is less than or equal to the user-specified error bound $\epsilon$ [S1].
        *   If $E_{node} \le \epsilon$:
            *   Select this node as a leaf [S1].
            *   Render the node as a single generalized splat primitive using texture-mapped graphics hardware acceleration [S1].
            *   Do not recurse to its children [S1].
        *   If $E_{node} > \epsilon$:
            *   Recursively visit the $2^n$ children of this node [S1].

**Formulas:**
*   **Total Samples:** For a grid with $k$ samples per direction in $n$ dimensions, total samples $M = k^n$ [S1].
*   **Hierarchy Storage:** Let $m = k = 2^h$. The total storage $M^*$ for the complete $2^n$-tree is:
    $$ M^* = \sum_{i=0}^h \frac{(2^h)^n}{(2^n)^i} = \sum_{i=0}^h (2^n)^{h-i} = \sum_{j=0}^h (2^n)^j $$
    [S1]
*   **Relative Storage Overhead:**
    $$ \frac{M^* - M}{M} < \frac{1}{(2^n - 1)} $$
    [S1]

**Parameters:**
*   **Dimension $n$:** The dimension of the embedding space. Typical values for visualization are $n \ge 4$ [S1].
*   **Error Bound $\epsilon$:** A threshold controlling the trade-off between accuracy and speed. Set by the user via a UI slider [S1].

**Edge Cases and Pitfalls:**
*   **Grid Size:** The derivation assumes $m = 2^h$ for some integer $h$. If the grid dimensions are not powers of 2, padding or truncation may be required [S1].
*   **Error Metric:** The specific formula for the error bound is not detailed in the sources, only that it is precomputed and used for comparison [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_hierarchy(grid, n):
    """Builds the 2^n-tree hierarchy from an n-dimensional grid."""
    k = len(grid)
    h = 0
    temp = k
    while temp > 1:
        temp //= 2
        h += 1

    levels = [grid]
    current = grid

    for i in range(1, h + 1):
        new_side = len(current)
        new_level = []
        for coords in _iter_nd_coords(n, new_side):
            children = _get_children_coords(coords, n, len(current))
            values = [current[c] for c in children]
            avg = sum(values) / len(values)
            error = _compute_error(values, avg)
            new_level.append((avg, error))
        levels.append(new_level)
        current = new_level
    return levels

def _iter_nd_coords(dim, side):
    """Yields all n-dimensional coordinate tuples from (0..side-1)^n."""
    if dim == 1:
        for i in range(side):
            yield (i,)
    else:
        for i in range(side):
            for rest in _iter_nd_coords(dim - 1, side):
                yield (i,) + rest

def _get_children_coords(parent, dim, child_side):
    """Returns list of 2^dim child coordinates in child grid."""
    children = []
    for i in range(1 << dim):
        child = []
        temp = i
        for d in range(dim):
            child.append(parent[d] * 2 + (temp & 1))
            temp >>= 1
        children.append(tuple(child))
    return children

def _compute_error(values, avg):
    """[G] Computes error metric; typically variance or max absolute difference."""
    return sum((v - avg) ** 2 for v in values) / len(values)

def render(levels, n, epsilon):
    """Renders the 2^n-tree using depth-first traversal."""
    h = len(levels) - 1
    _render_node(levels, h, (0,) * n, epsilon)

def _render_node(levels, level_idx, coords, epsilon):
    """Recursively render a node."""
    if level_idx == 0:
        value, error = levels[0][coords]
        _draw_splat(coords, value)
        return
    value, error = levels[level_idx][coords]
    if error <= epsilon:
        _draw_splat(coords, value)
    else:
        children = _get_children_coords(coords, n, len(levels[level_idx - 1]))
        for child in children:
            _render_node(levels, level_idx - 1, child, epsilon)

def _draw_splat(coords, value):
    """[G] Standard graphics operation to rasterize a splat primitive at coords with value."""
    pass
```

## Subtopics

### Octree-based Splatting
The 3D special case ($n=3$) of this method, using an octree structure [S1]. It is chosen when the data is strictly 3D and standard octree implementations are preferred [S1]. [Link](8067-octree-based-splatting.md)

### Splatting-Based AMR Volume Rendering
Uses Adaptive Mesh Refinement (AMR) grids rather than a fixed $2^n$-tree [G]. It is chosen when the data has irregular refinement patterns that do not align with a regular hyper-cube hierarchy [G]. [Link](10507-splatting-based-amr-volume-rendering.md)

### Octree Splatting
A general term for octree-based splatting, often implying specific optimizations for 3D [S1]. [Link](13649-octree-splatting.md)

### TopoGS
A method for Gaussian Splatting that uses topological structures [G]. It is chosen for 3D Gaussian Splatting applications where topological consistency is important [G]. [Link](17246-topogs.md)

### LinearMask-GS
A method for Gaussian Splatting using linear masks [G]. It is chosen for efficient 3D Gaussian Splatting rendering [G]. [Link](17755-linearmask-gs.md)

## Operating characteristics
*   **Time Complexity:** The build phase is linear with respect to the number of voxels, $O(M)$, where $M=k^n$, as each voxel is processed a constant number of times during the bottom-up merge [S1]. The rendering phase depends on the error bound $\epsilon$; in the worst case (all leaves selected), it is $O(M)$, but typically much faster due to culling [S1].
*   **Memory Complexity:** The storage overhead is bounded by $\frac{1}{2^n - 1}$ relative to the raw data size [S1]. This overhead decreases exponentially as $n$ increases, making the method highly memory-efficient for high-dimensional data compared to storing the full grid or other hierarchical structures [S1].
*   **Measured Performance:** For a 6-dimensional grid with 64 samples per direction ($64^6 \approx 68$ billion samples), the method enables efficient visualization that would otherwise be infeasible [S1].
*   **Strengths:**
    *   Scalability to high dimensions ($n > 3$) [S1].
    *   Low storage overhead for high $n$ [S1].
    *   User-controlled trade-off between accuracy and speed via $\epsilon$ [S1].
*   **Limitations:**
    *   Requires regular grid data [S1].
    *   Not given in the sources.
    *   Not given in the sources.
*   **When to Use:** When visualizing high-dimensional datasets (e.g., 4D, 6D) on regular grids where memory efficiency and interactive performance are critical [S1].
*   **When Not to Use:** For irregular data, or when $n$ is very small (e.g., $n=2$) where the overhead of the hierarchy might not be justified compared to simpler methods [S1].

## Background
The method was introduced by Laur and Hanrahan, who accelerated 3D splatting by adopting an octree hierarchical representation [S1]. This work generalized that approach to arbitrary $n$ dimensions, showing how the relative storage overhead of the full $2^n$-tree hierarchy decreases as the dimension of the embedding space increases [S1]. It is used in hyper-volume visualization systems to handle large n-dimensional datasets, such as those arising in scientific computing and configuration space analysis [S1].

## Sources
[S1] Hypervolume visualization: a challenge in simplicity, https://doi.org/10.1145/288126.288173, fetched 2026-10-26
