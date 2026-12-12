# Greedy Approximation for Small Seed Sets

Also called: Approximate Seed Set Computation, Greedy Seed Set Approximation, Greedy sweep seed set, Linear time seed set approximation

## Overview
This method computes a seed set for isosurface traversal in a scalar field represented by a mesh, ensuring that every possible contour passes through at least one seed [S1]. It builds on the [Contour Tree](9312-contour-tree.md) to provide a seed set whose size is guaranteed to be no more than twice the size of the minimum possible seed set [S1]. Unlike exact algorithms which require quadratic time, this greedy approach achieves near-linear time complexity ($O(n \log^2 n)$ in 2D) while maintaining a strict approximation bound [S1]. It is preferred when execution time is critical and a small, provably bounded seed set is required, as opposed to faster but larger seed sets or slower optimal ones [S1].

## How it works
The algorithm constructs a graph from the contour tree and mesh cells, then performs a simultaneous sweep of the mesh and graph to select seeds greedily [S1].

### Inputs and Outputs
- **Input**: A mesh $M$ with $n$ cells representing a scalar function, and its precomputed contour tree $\mathcal{T}$ [S1].
- **Output**: A set $S$ of seeds (cells) such that every isosurface passes through at least one cell in $S$ [S1].

### Data Structures
The algorithm maintains several sets during the sweep [S1]:
1.  **$S$**: The set of currently chosen seeds. Initially empty [S1].
2.  **Active Cells**: Cells containing the current sweep value [S1].
3.  **Active Segments/Seeds**: Segments and seeds associated with currently active cells [S1].
4.  **Active Superarcs**: Superarcs where the higher supernode has been passed, but the lower one has not yet been passed [S1].
5.  **$\hat{S}_a$**: For an active superarc $a$, the set of active seeds contained in the segment corresponding to $a$ [S1].

### Preprocessing
1.  **Graph Construction**: Add a segment to the contour tree $\mathcal{T}$ for each cell of the mesh to form the graph $\mathcal{G}$ [S1].
2.  **Node Numbering**: Perform a left-to-right topological sort to assign a first number to each node, and a right-to-left topological sort to assign a second number [S1]. A node $u$ is an ancestor of $v$ if and only if both numbers of $u$ are smaller than the corresponding numbers of $v$ [S1]. This allows $O(1)$ ancestor/descendant queries [S1].

### Sweep Algorithm
The algorithm sweeps through the mesh and graph $\mathcal{G}$ simultaneously, processing event points corresponding to the nodes of $\mathcal{T}$ [S1].

1.  Initialize $S = \emptyset$ [S1].
2.  Process the nodes of $\mathcal{T}$ as event points in the sweep order [S1].
3.  For each node $u$ in the sweep order:
    a.  Update the set of active cells to reflect the current sweep value at $u$ [S1].
    b.  Identify the arc incident to and below the current node $u$ in $\mathcal{T}$ [S1].
    c.  Test if this arc is covered by at least one segment in $S$ [S1].
    d.  If the arc is **not** covered:
        i.  Select a new seed using the greedy choice: choose the segment (cell) for which the function value of the lower endpoint is minimal among all candidate segments [S1].
        ii. Add the chosen segment to $S$ [S1].
    e.  Update the sets of active segments, seeds, and superarcs [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def greedy_seed_set(mesh, contour_tree):
    # Preprocessing: Number nodes for O(1) ancestor queries
    first_num = topological_sort_numbers(contour_tree, direction='left_to_right')
    second_num = topological_sort_numbers(contour_tree, direction='right_to_left')

    # Graph Construction: Add a segment to T for each mesh cell to form G
    graph_G = {cell.id: Segment(cell, contour_tree) for cell in mesh.cells}

    # Initialize data structures
    S = set()
    active_cells = set()
    active_seeds = set()
    active_superarcs = set()

    # Sweep order: process nodes of T as event points
    sweep_order = get_topological_order(contour_tree)

    for node in sweep_order:
        # Update active cells containing current sweep value
        active_cells = {c for c in mesh.cells if c.min_val <= node.value <= c.max_val}

        # Identify arc incident to and below current node in T
        arc = get_arc_below_node(node, contour_tree)

        # Test if arc is covered by at least one segment in S
        if not is_arc_covered(arc, S, graph_G):
            # Greedy choice: segment with minimal function value at lower endpoint
            candidates = [graph_G[c.id] for c in active_cells if c.id in graph_G]
            best_segment = min(candidates, key=lambda seg: seg.lower_endpoint_value)

            # Add new seed
            S.add(best_segment)

            # Update active structures
            active_seeds.add(best_segment)
            update_active_superarcs(active_superarcs, node, contour_tree)

    return S

def topological_sort_numbers(tree, direction):
    """Assigns sequential integers to nodes via topological sort."""
    numbers = {}
    in_degree = {n: len(n.parents) for n in tree.nodes}
    queue = [n for n in tree.nodes if in_degree[n] == 0]
    idx = 0
    while queue:
        node = queue.pop(0) if direction == 'left_to_right' else queue.pop()
        numbers[node] = idx
        idx += 1
        for child in node.children:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)
    return numbers

def get_topological_order(tree):
    """Returns nodes in topological order for sweep processing."""
    order = []
    visited = set()
    stack = [n for n in tree.nodes if not n.parents]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            for child in node.children:
                stack.append(child)
    return order

def get_arc_below_node(node, tree):
    """Returns the tree edge connecting node to its parent."""
    return (node, node.parent) if node.parent else None

def is_arc_covered(arc, S, graph_G):
    """Checks if the arc is covered by at least one seed in S."""
    if arc is None:
        return True
    _, parent = arc
    for seed in S:
        if seed.upper_node == parent or seed.lower_node == parent:
            return True
    return False

def update_active_superarcs(active_superarcs, node, tree):
    """Updates superarcs based on passed supernodes."""
    # Standard sweep-line update: add/remove superarcs as nodes are passed
    # Implementation follows standard topological sweep rules [G]
    pass
```

### Parameters and Characteristics
- **Approximation Ratio**: The size of the resulting seed set is at most 2 times the size of the minimum seed set [S1].
- **Storage**: Linear storage $O(n)$ is required after the contour tree is constructed [S1].
- **Lower Bound**: The seed set must have at least as many seeds as there are sinks in the mesh [S1]. The number of bifurcations is exactly one smaller than the number of sinks [S1].

### Edge Cases and Pitfalls
- **Critical Points**: The algorithm assumes each critical vertex is either a minimum, maximum, junction, or bifurcation [S1].
- **Dimensionality**: The time complexity is $O(n \log^2 n)$ for 2D functions and $O(n^2)$ for higher-dimensional domains [S1].
- **Precision**: The greedy choice relies on comparing function values at lower endpoints; precision issues in scalar field values may affect the specific choice of seed, though the approximation bound holds regardless [S1].

## Operating characteristics
- **Time Complexity**: $O(n \log^2 n)$ for 2D meshes and $O(n^2)$ for higher-dimensional domains, after the contour tree is constructed [S1]. This is significantly faster than the optimal algorithm which takes $O(n^2 \log n)$ [S1].
- **Memory Complexity**: Linear storage $O(n)$ [S1].
- **Performance**: Empirical results show the method improves seed set size by a factor of 2 to 6 compared to previous efficient methods (e.g., [4] in [S1]), though those methods may be faster in execution time [S1].
- **Strengths**: Provides a provably small seed set (within factor 2 of optimal) with near-linear time complexity in 2D.
- **Limitations**: Higher dimensional domains suffer from $O(n^2)$ time complexity. Storage demands are sublinear in practice but higher than some faster, less efficient methods [S1].

## Background
The method was introduced by Chandrajit Bajaj, Marc van Kreveld, René van Oostrum, Valerio Pascucci, and Daniel R. Schikore in 1998 [S1]. It addresses the problem of efficiently computing small seed sets for isosurface traversal, which is crucial for visualizing contours in 2D and 3D scalar fields [S1]. The contour tree, also known as the topographic change tree, is related to the Reeb graph used in Morse Theory [S1]. The algorithm was developed to overcome the excessive time requirements of optimal seed set algorithms, which were quadratic in practice [S1].

## Sources
[S1] Contour trees and small seed sets for isosurface traversal, https://doi.org/10.1145/262839.269238, fetched 2026-10-27
