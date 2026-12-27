# Unbalanced Octree Construction

Also called: Bottom-up recursive construction of an unbalanced octree

## Overview
This method constructs an unbalanced octree for a 3-manifold mesh (the "Solid") by recursively grouping bounding spheres into clusters of up to eight [S1, unofficial]. It is preferred over an unbalanced quadtree for 3-manifolds because the higher average branching factor reduces the number of interior nodes, thereby decreasing memory footprint and traversal time [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** An array of leaf nodes representing bounding spheres, indexed by $i_1$ and $i_2$.
- **Output:** A pointer to the root `SolidNode` of the constructed octree.

**Data Structures:**
- **SolidNode:** Represents a tree node. Fields: `center` (3D vector), `radius` (scalar), `field_values` (3D vector), `boundary_label` (bitmask).
- **Leaf Nodes:** Input array elements containing spatial bounds (`min`, `max`), `center`, `radius`, `field_values`, and `boundary_label` [S1, unofficial].

**Algorithm Steps:**
1. **Base Case:** If the number of leaf nodes in the range $[i_1, i_2)$ is $\le 8$ (i.e., $i_2 - i_1 \le 8$), merge them directly into a single `SolidNode` using `merge_nodes` and return it [S1, unofficial].
2. **Recursive Splitting:** If the range is larger, split it into up to 8 sub-ranges [S1, unofficial].
3. **Split Function:** Computes the axis-aligned bounding box (AABB) of the leaf nodes in $[i_1, i_2)$, identifies the longest edge, and returns the index of the middle leaf node along that axis [S1, unofficial].
4. **Recursive Construction:** For each valid sub-range, recursively call `build_tree` to construct the subtree [S1, unofficial].
5. **Merge:** Combine the resulting child nodes into a new parent `SolidNode` using `merge_nodes` [S1, unofficial].

**Formulas and Functions:**
- **Center:** $\mathbf{c}_{new} = \frac{1}{N} \sum_{j=1}^{N} \mathbf{c}_j$ (simple average of child centers) [S1, unofficial].
- **Field Values:** $\mathbf{v}_{new} = \frac{1}{N} \sum_{j=1}^{N} \mathbf{v}_j$ (simple average of child values) [S1, unofficial].
- **Boundary Label:** $L_{new} = \bigvee_{j=1}^{N} L_j$ (binary OR of all child labels) [S1, unofficial].
- **Radius:** Derived from the bounding sphere of all child spheres (smallest sphere enclosing all children) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_tree(i1, i2, leaf_nodes):
    if i2 - i1 <= 8:
        return merge_nodes(leaf_nodes[i1:i2])
        
    I = [-1] * 9
    I[0] = i1
    I[4] = split(i1, i2, leaf_nodes)
    I[8] = i2
    
    N = 0
    while True:
        if I[4 + N] - I[N] > 8:
            I[2 + N] = split(I[N], I[4 + N], leaf_nodes)
            if I[2 + N] - I[N] > 8:
                I[1 + N] = split(I[N], I[2 + N], leaf_nodes)
            if I[4 + N] - I[2 + N] > 8:
                I[3 + N] = split(I[2 + N], I[4 + N], leaf_nodes)
        N += 4
        if N == 8:
            break
            
    new_nodes = []
    first = I[0]
    for i in range(1, 9):
        if I[i] == -1:
            continue
        new_nodes.append(build_tree(first, I[i], leaf_nodes))
        first = I[i]
        
    return merge_nodes(new_nodes)

def split(i1, i2, leaf_nodes):
    min_pt = [float('inf')] * 3
    max_pt = [float('-inf')] * 3
    for k in range(i1, i2):
        node = leaf_nodes[k]
        for d in range(3):
            if node.min[d] < min_pt[d]: min_pt[d] = node.min[d]
            if node.max[d] > max_pt[d]: max_pt[d] = node.max[d]
    dims = [max_pt[d] - min_pt[d] for d in range(3)]
    axis = dims.index(max(dims))
    slice_nodes = leaf_nodes[i1:i2]
    slice_nodes.sort(key=lambda n: n.center[axis])
    return i1 + len(slice_nodes) // 2

def merge_nodes(nodes):
    n = len(nodes)
    center = [sum(c[d] for c in nodes) / n for d in range(3)]
    field = [sum(f[d] for f in nodes) / n for d in range(3)]
    label = 0
    for node in nodes:
        label |= node.boundary_label
    max_r = 0.0
    for node in nodes:
        dist = sum((center[d] - node.center[d])**2 for d in range(3))**0.5
        max_r = max(max_r, dist + node.radius)
    return SolidNode(center, max_r, field, label)
```

**Edge Cases and Pitfalls:**
- **Precision:** The bounding sphere radius computation requires careful handling of floating-point distances to avoid overestimation [G].
- **Boundaries:** The split function must handle degenerate AABBs where all nodes share identical positions [G].
- **Sorting:** The algorithm assumes spatial locality in the input array; if nodes are unsorted, the `split` function's partition step dominates complexity [G].

## Subtopics

### [Memory Insensitive Octree Construction](23155-memory-insensitive-octree-construction.md)
An algorithm to construct a coarse-to-fine level-of-detail hierarchy $H$ from a simplified mesh (vertex file $V_n$ and triangle file $T$) using external storage. It builds the hierarchy bottom-up by aggregating quadric error metrics and triangle lists from leaf nodes up to the root, avoiding the multiple external sorts required by the original OoCSx algorithm by retaining direct cluster IDs (octcodes).

## Operating characteristics
- **Time Complexity:** $O(N)$ if the input array is pre-sorted by spatial locality; otherwise, the partition step in `split` adds $O(N \log N)$ overhead [G].
- **Memory Complexity:** Proportional to the number of tree nodes; the unbalanced octree structure reduces interior node count compared to quadtrees [S1, unofficial].
- **Strengths:** Compact data structure, fast traversal, optimized for 3-manifold meshes [S1, unofficial].
- **Limitations:** Requires spatially coherent input or incurs partition costs; bounding sphere approximation may slightly overestimate radius [S1, unofficial].

## Background
The method is implemented in the TetSplat system for real-time rendering and volume clipping of large datasets [S1, unofficial]. It extends unbalanced quadtree concepts to 3-manifold meshes (Solids), leveraging the higher branching factor of octrees to improve compression and traversal performance over 2-manifold approaches [S1, unofficial].

## Sources
[S1] PDF TetSplat: Real-time Rendering and Volume Clipping of Large ... - Museth, https://ken.museth.org/Publications_files/Museth-Lombeyda_VIS04.pdf, fetched 2026-10-28 (unofficial)
