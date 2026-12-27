# VDB Value Accessor Caching

Also called: Bottom-Up/Top-Down Hybrid Tree Traversal, Random Access in VDB

## Overview
VDB Value Accessor Caching is a mechanism for coordinate-based value queries in VDB structures that achieves average constant time complexity by exploiting the fixed four-level tree depth and spatial coherence of access patterns [S1]. It caches the full traversal path from the root to the leaf, enabling efficient reuse for subsequent queries [S1].

## How it works
**Inputs:** A VDB tree with a fixed depth of four levels and a sequence of coordinate-based value queries [S1].
**Outputs:** The sampled value at the queried coordinate [G].

**Data Structures:**
*   **Cache:** A list storing references to the nodes visited during the most recent traversal. The maximum size equals the tree depth of four levels [S1].

**Algorithm:**
1.  **Initial Query:** Perform a standard top-down traversal from the root to the leaf node containing the query coordinate. Cache all visited nodes [S1].
2.  **Subsequent Query:**
    a.  **Bottom-Up Search:** Iterate through the cached nodes in reverse order (from leaf to root) [S1]. For each node, check if the new query coordinate falls within its spatial bounds [G].
    b.  **Identify Start Node:** The first node (starting from the leaf) that contains the new query coordinate becomes the starting point for the next phase [S1].
    c.  **Top-Down Traversal:** Traverse top-down from the identified start node to the leaf for the new coordinate [S1].
    d.  **Update Cache:** Replace the cache with the nodes visited during the top-down traversal [S1].

**Formulas:**
*   **Node Containment:** A coordinate $c$ is contained in a node if $origin_i \le c_i < origin_i + size_i$ for all axes $i \in \{x, y, z\}$ [G].
*   **Child Index Calculation:** $idx_i = \lfloor (c_i - origin_i) / cell\_size_i \rfloor$ for each axis $i$ [G].
*   **Coordinate Bounds:** Queries outside $[grid\_origin_i, grid\_origin_i + grid\_size_i)$ are treated as out-of-bounds [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VDBValueAccessor:
    def __init__(self, root_node, grid_origin, grid_size):
        self.root = root_node
        self.grid_origin = grid_origin
        self.grid_size = grid_size
        self.cache = []

    def get_value(self, coord):
        if not self._in_bounds(coord):
            return self._default_value()
        if not self.cache:
            path = self._traverse(self.root, coord)
            self.cache = path
            return self._sample(path[-1], coord)
        start_node = None
        for node in reversed(self.cache):
            if self._node_contains(node, coord):
                start_node = node
                break
        if start_node is not None:
            path = self._traverse(start_node, coord)
            self.cache = path
            return self._sample(path[-1], coord)
        else:
            path = self._traverse(self.root, coord)
            self.cache = path
            return self._sample(path[-1], coord)

    def _node_contains(self, node, coord):
        return all(node.origin[i] <= coord[i] < node.origin[i] + node.size[i] for i in range(3))

    def _traverse(self, start_node, coord):
        path = [start_node]
        current = start_node
        while not current.is_leaf():
            idx = [int((coord[i] - current.origin[i]) / current.cell_size[i]) for i in range(3)]
            current = current.children[idx[0], idx[1], idx[2]]
            path.append(current)
        return path

    def _sample(self, leaf_node, coord):
        return leaf_node.sample(coord)

    def _in_bounds(self, coord):
        return all(self.grid_origin[i] <= coord[i] < self.grid_origin[i] + self.grid_size[i] for i in range(3))

    def _default_value(self):
        return 0.0
```

**Parameters:**
*   **Tree Depth:** Fixed at 4 levels (Root, Grid, Subgrid, Leaf) [S1].
*   **Cache Size:** Up to 4 node references [S1].

**Edge Cases and Pitfalls:**
*   **Spatially Incoherent Access:** Random noise queries will bypass the cache optimization, degrading to standard top-down traversal performance [S2, unofficial].
*   **Boundary Conditions:** If a query coordinate is outside the VDB grid bounds, the traversal must handle this gracefully, typically returning a default value or raising an error [G].
*   **Coordinate Units:** Node origins and sizes are typically in world space; failing to align query coordinates with node-local origins causes off-by-one or out-of-bounds errors [G].

## Subtopics

### [Node Caching for Random Access](22341-node-caching-for-random-access.md)
Node Caching for Random Access accelerates coordinate-based value queries in VDB structures by buffering recently visited nodes in a small cache list, thereby avoiding full tree traversals for repeated or nearby accesses. It sets itself apart from sibling methods like [Stencil Access](22361-stencil-access.md) by focusing on arbitrary random access patterns rather than local neighborhood evaluation, and from [VDB Value Accessor Caching](8756-vdb-value-accessor-caching.md) by explicitly detailing the inverted traversal mechanism and perfect keying strategy that enables average constant-time performance.

## Operating characteristics
*   **Time Complexity:** Average constant time for random value queries [S1].
*   **Memory Complexity:** O(1) additional memory per accessor, storing the traversal path [S1].
*   **Strengths:** Extremely fast for spatially coherent access patterns, such as finite-difference stencils [S1].
*   **Limitations:** Performance degrades to standard top-down traversal for spatially incoherent access patterns [S2, unofficial].
*   **When to Use:** When access patterns exhibit spatial coherence (e.g., gradient computation, nearby sampling) [G].
*   **When Not to Use:** When access patterns are random or noisy [S2, unofficial].

## Background
The method is described in the context of VDB random access mechanisms [S1]. NanoVDB provides a GPU-compatible C++ and C99 implementation of the VDB tree structure without external library dependencies [S1][S2, unofficial].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
[S2] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
