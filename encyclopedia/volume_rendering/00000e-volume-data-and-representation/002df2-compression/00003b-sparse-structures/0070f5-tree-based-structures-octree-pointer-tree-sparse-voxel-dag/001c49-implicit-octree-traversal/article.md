# Implicit Octree Traversal
Also called: ImplicitOctree
## Overview
Implicit Octree Traversal is a method for extracting isosurfaces from sparse volumetric data by building a sparse octree using Morton coordinates to represent nodes [S1, unofficial]. It samples the distance field to find surface crossings, places vertices at leaf centers, and traverses leaf nodes to invoke a callback for each 2x2x2 cube of neighboring leaf vertices [S1, unofficial].
## How it works
**Inputs:** A distance field (signed or directed) and a maximum octree depth $N$ [S1, unofficial].
**Outputs:** A mapping of primal vertices to their tree levels, and for each vertex, the corresponding dual vertex data (key, center, distance) [S1, unofficial].

**Data Structures:**
1.  **ImplicitOctree:** Contains `max_depth` (usize) and uses a `LinearHashedOctree` internally to store node data (e.g., distance values) [S1, unofficial].
2.  **primal_vertices:** A `HashMap<Morton, usize>` mapping Morton coordinates of vertices to their tree level [S1, unofficial].
3.  **Morton:** An integer key representing 3D coordinates via Z-order curve encoding [G].

**Steps:**

1.  **Initialization:** Create an `ImplicitOctree` with `max_depth` $N$, which defines a cubic grid with dimensions $2^N$ along each axis [S1, unofficial].

2.  **Collect Primal Vertices:** Walk the leaves of the octree [S1, unofficial]. For each leaf key, iterate $i$ from 0 to 7 to compute the vertex coordinate $v = \text{key.primal\_vertex}(\text{level}, i)$ [S1, unofficial]. If $v \neq \text{Morton::with\_key}(0)$, check if $v$ exists in `primal_vertices` [S1, unofficial]. If it exists and the current `level` is greater than the stored `existing_level`, update the entry to the current `level` [S1, unofficial]. Otherwise, insert $(v, \text{level})$ into `primal_vertices` [S1, unofficial].

3.  **Traverse Primal Vertices:** For each $(key, level)$ in `primal_vertices`, iterate $i$ from 0 to 7 [S1, unofficial]. Compute the dual vertex key $m = \text{key.dual\_vertex}(level, \text{REMAP\_CUBE}[i])$ [S1, unofficial]. While $m > \text{Morton::new()}$, query the octree with `result = octree.get_node(&m)` [S1, unofficial]. If `result` returns `Some(distance)`, set $keys[i]=m$, $corners[i]=m.center()$, $values[i]=distance$, and break [S1, unofficial]. If `result` returns `None`, set $m = m.parent()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def collect_primal_vertices(octree):
    primal_vertices = {}
    for key, level in octree.walk_leaves():
        for i in range(8):
            v = key.primal_vertex(level, i)
            if v != Morton.with_key(0):
                if v in primal_vertices and level > primal_vertices[v]:
                    primal_vertices[v] = level
                elif v not in primal_vertices:
                    primal_vertices[v] = level
    return primal_vertices

def traverse_primal_vertices(octree, primal_vertices):
    keys = [None] * 8
    corners = [None] * 8
    values = [None] * 8
    # REMAP_CUBE is a standard remapping array for dual vertices [G]
    for key, level in primal_vertices.items():
        for i in range(8):
            m = key.dual_vertex(level, REMAP_CUBE[i])
            while m > Morton.new():
                result = octree.get_node(m)
                if result is not None:
                    distance = result
                    keys[i] = m
                    corners[i] = m.center()
                    values[i] = distance
                    break
                else:
                    m = m.parent()
    return keys, corners, values
```

**Formulas:**
*   **Linear Interpolation for Crossing Point:** Given two points $p_a, p_b$ with distance values $a, b$:
    $$ \delta = b - a $$
    $$ t = \begin{cases} 0.5 & \text{if } \delta = 0.0 \\ -a / \delta & \text{otherwise} \end{cases} $$
    $$ p_{cross} = p_a (1 - t) + p_b t $$
*   **Directed Distance Field Interpolation:** For directed fields, interpolation is performed only along the dominant axis $axis$ of the vector $p_a - p_b$ [S1, unofficial]:
    $$ axis = \text{argmax}(|p_a - p_b|) $$
    $$ \delta = b_{axis} - a_{axis} $$
    $$ t = \begin{cases} 0.5 & \text{if } \delta = 0.0 \\ -a_{axis} / \delta & \text{otherwise} \end{cases} $$
    $$ p_{cross} = p_a (1 - t) + p_b t $$ [S1, unofficial]

**Parameters:**
*   `max_depth` ($N$): Determines the root grid resolution as $2^N \times 2^N \times 2^N$ [S1, unofficial]. Typical values: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Directed Distance Fields:** The reference implementation contains a TODO comment indicating that constructing an octree over a directed distance field is not yet fully implemented [S1, unofficial].
*   **Zero Key:** The vertex $v = \text{Morton::with\_key}(0)$ is explicitly skipped during collection [S1, unofficial].
*   **Precision:** Floating-point interpolation is used for finding crossing points. Degenerate cases where $\delta = 0.0$ default to $t=0.5$ [S1, unofficial].

## Subtopics

### [Cell Reconstruction via Octree Hashing](1595-cell-reconstruction-via-octree-hashing.md)
A method for locating leaf nodes and their adjacent neighbors in a sparse octree volume representation using bitwise arithmetic on integer coordinates. It enables efficient point location from the root in $O(\log N)$ time and neighbor finding without storing explicit parent pointers. It differs from [Pointerless Octree for Seed Placement](5280-pointerless-octree-for-seed-placement.md) by focusing on the general point-location and neighbor-finding mechanism rather than specific seed placement logic, and from [Cell Retrieval via Neighbor-Finding](1822-cell-retrieval-via-neighbor-finding.md) by providing the underlying hashing primitives that the latter uses for forward-neighbor retrieval.

### [Pointerless Octree for Seed Placement](5280-pointerless-octree-for-seed-placement.md)
This method provides a memory-efficient, runtime mechanism for selecting seed points for volume hatching strokes, avoiding the pre-generation and storage of all potential seeds. It builds on [Implicit Octree Traversal](1220-implicit-octree-traversal.md) by using a hierarchical pyramid structure to dynamically determine where and how densely to place seeds based on local geometric properties (curvature and gradient). Unlike sibling methods that may reconstruct cells via hashing, this approach explicitly uses a pointerless octree to prune empty or planar regions early in the traversal.

## Operating characteristics
**Time Complexity:** Not given in the sources [S1, unofficial].
**Memory Complexity:** Depends on the sparsity of the volume, as the `ImplicitOctree` uses a `LinearHashedOctree` and a `HashMap` for primal vertices, storing only non-empty nodes and their associated vertex data [S1, unofficial].
**Strengths:** Efficient handling of sparse data via implicit hashing [S1, unofficial].
**Limitations:** Directed distance field support is incomplete in the reference implementation [S1, unofficial].
**When to use:** Not given in the sources [S1, unofficial].
**When not to use:** Not given in the sources [S1, unofficial].

## Background
The method is described in the context of an isosurface extraction library, specifically within the `isosurface` crate by Tristam MacDonald [S1, unofficial]. It is part of a broader effort to implement efficient dual contouring and marching cubes algorithms on sparse data structures [S1, unofficial]. The approach builds on the principles of implicit octree traversal and Morton coding [S1, unofficial].

## Sources
[S1] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
