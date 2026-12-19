# Implicit Octree Traversal

Also called: ImplicitOctree

## Overview
Implicit Octree Traversal is a method for extracting isosurfaces from sparse distance field data by building a sparse octree using Morton coordinates and traversing leaf nodes to invoke a callback for each 2x2x2 cube of neighboring leaf vertices [S1, unofficial].

## How it works
**Inputs:** A distance field (scalar or vector-valued) and a maximum tree depth $N$ [S1, unofficial].
**Outputs:** A set of primal vertices and a traversal callback mechanism for 2x2x2 leaf cubes [S1, unofficial].

**Data Structures:**
1.  **ImplicitOctree:** Contains `max_depth` (usize) and uses a `LinearHashedOctree` internally for sparse storage [S1, unofficial].
2.  **primal_vertices:** A `HashMap<Morton, usize>` mapping Morton coordinates to their tree level [S1, unofficial].
3.  **Morton Code:** Integer representation of 3D coordinates using bit interleaving, where `Morton::new()` represents the null/empty node [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ImplicitOctree:
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.octree = LinearHashedOctree()  # Internal sparse storage
        self.primal_vertices: dict[Morton, int] = {}

    def collect_primal_vertices(self):
        for key, level in self.octree.walk_leaves():
            for i in range(8):
                vertex = key.primal_vertex(level, i)
                if vertex != Morton.with_key(0):
                    if vertex in self.primal_vertices:
                        if level > self.primal_vertices[vertex]:
                            self.primal_vertices[vertex] = level
                    else:
                        self.primal_vertices[vertex] = level

    def traverse_primal_vertices(self, callback):
        REMAP_CUBE = [...]  # Predefined constant array mapping corner indices to dual vertex indices
        for (key, level), _ in self.primal_vertices.items():
            keys = [None] * 8
            corners = [None] * 8
            values = [None] * 8
            for i in range(8):
                m = key.dual_vertex(level, REMAP_CUBE[i])
                while m > Morton.new():
                    node_data = self.octree.get_node(m)
                    if node_data is not None:
                        keys[i] = m
                        corners[i] = m.center()
                        values[i] = node_data.distance
                        break
                    m = m.parent()
            callback(keys, corners, values)
```

**Formulas:**
*   **Crossing Point (Signed Distance):**
    $$ t = \begin{cases} 0.5 & \text{if } \delta = 0 \\ -\frac{a}{\delta} & \text{otherwise} \end{cases} $$
    $$ P_{cross} = P_a (1 - t) + P_b t $$
    Where $a, b$ are distance values at $P_a, P_b$, and $\delta = b - a$ [S1, unofficial].

*   **Crossing Point (Directed Distance):**
    For directed distance fields (vector-valued), the crossing is computed along the dominant axis:
    $$ \text{axis} = \operatorname{argmax}_k |P_a - P_b|_k $$
    $$ \delta = b_{\text{axis}} - a_{\text{axis}} $$
    $$ t = \begin{cases} 0.5 & \text{if } \delta = 0 \\ -\frac{a_{\text{axis}}}{\delta} & \text{otherwise} \end{cases} $$
    $$ P_{cross} = P_a (1 - t) + P_b t $$
    [S1, unofficial].

**Parameters:**
*   `max_depth` ($N$): Determines the finest resolution, defining a cubic grid of dimensions $2^N \times 2^N \times 2^N$ [S1, unofficial]. Typical values depend on scene scale and required detail. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Directed Distance Fields:** Constructing an octree over a directed distance field is not yet implemented in the reference code [S1, unofficial].
*   **Zero Delta:** When $\delta = 0$, $t$ defaults to $0.5$ to avoid division by zero [S1, unofficial].
*   **Null Nodes:** The traversal stops when `m` equals `Morton::new()`, indicating no data is found up to the root [S1, unofficial].

## Subtopics

### [Cell Reconstruction via Octree Hashing](1595-cell-reconstruction-via-octree-hashing.md)
A method for locating leaf nodes and their adjacent neighbors using bitwise arithmetic on integer coordinates, enabling $O(\log N)$ point location and neighbor finding without explicit parent pointers.

### [Pointerless Octree for Seed Placement](5280-pointerless-octree-for-seed-placement.md)
A memory-efficient runtime mechanism for selecting seed points for volume hatching, using a hierarchical pyramid structure to dynamically determine seed density based on local geometric properties.

## Operating characteristics
Not given in the sources.

## Background
Implicit Octree Traversal is part of the `isosurface` crate by Tristam MacDonald, licensed under Apache 2.0 [S1, unofficial]. It is designed to support dual contouring of Hermite data, building on principles of sparse voxel octrees and Morton coordinate mapping [S1, unofficial].

## Sources
[S1] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
