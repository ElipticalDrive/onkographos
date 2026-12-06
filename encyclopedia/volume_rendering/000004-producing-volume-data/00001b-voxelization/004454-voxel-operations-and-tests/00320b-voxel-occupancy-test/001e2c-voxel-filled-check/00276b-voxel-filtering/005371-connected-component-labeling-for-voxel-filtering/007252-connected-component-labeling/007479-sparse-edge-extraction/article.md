# Sparse Edge Extraction

Also called: sc.edges

## Overview
Extracts the adjacency graph of a voxel set, returning sorted unique nodes and an edge list of index pairs into the node list [S1, unofficial]. It walks positive packed-key deltas to find neighbors, ensuring each undirected edge is found exactly once [S1, unofficial]. It uses sorted-array membership (`searchsorted`) instead of KD-trees or dense neighbor blocks, making it efficient for sparse data [S1, unofficial].

## How it works
**Inputs:** A set of occupied voxel coordinates, typically represented as packed integer keys or `(N, 3)` integer arrays [S1, unofficial].
**Outputs:** A sorted array of unique nodes (packed keys) and an edge list of shape `(E, 2)` containing index pairs into the node array [S1, unofficial].
**Parameters:** `connectivity`: Integer, 6, 18, or 26. Defines the adjacency graph structure [S1, unofficial].

**Data Structures:**
*   `keys`: Sorted, unique packed integer keys representing voxel positions.
*   `deltas`: Positive half of the symmetric connectivity set (e.g., for 6-connectivity, deltas are `(1,0,0), (0,1,0), (0,0,1)` in packed form) [S1, unofficial].

**Steps:**
1.  Convert voxels to sorted unique keys [S1, unofficial].
2.  For each connectivity delta (positive half of symmetric set), search for neighbors using `searchsorted` on the sorted keys [S1, unofficial].
3.  For each found neighbor, create an edge `(min_index, max_index)` where indices refer to positions in the sorted unique node list [S1, unofficial].
4.  Deduplicate and sort edges [S1, unofficial].
5.  Return nodes and edges [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sparse_edge_extraction(voxels, connectivity=6):
    """
    Extracts adjacency graph from voxel coordinates.
    
    Args:
        voxels: (N, 3) array of integer voxel coordinates.
        connectivity: 6, 18, or 26.
        
    Returns:
        nodes: Sorted unique packed keys.
        edges: (E, 2) array of index pairs into nodes.
    """
    # 1. Pack coordinates to unique sorted keys [G]
    # Standard linear packing for demonstration: key = x + y * X + z * X * Y
    # Using a fixed stride for simplicity [G]
    stride = 1024
    keys = voxels[:, 0] + voxels[:, 1] * stride + voxels[:, 2] * stride * stride
    keys = np.unique(keys)

    # 2. Define positive deltas based on connectivity [G]
    # 6-connectivity: face neighbors
    # 18-connectivity: face + edge neighbors
    # 26-connectivity: face + edge + corner neighbors
    if connectivity == 6:
        deltas = np.array([1, stride, stride * stride])
    elif connectivity == 18:
        deltas = np.array([1, stride, stride * stride,
                           1 + stride, 1 + stride * stride, stride + stride * stride])
    elif connectivity == 26:
        deltas = np.array([1, stride, stride * stride,
                           1 + stride, 1 + stride * stride, stride + stride * stride,
                           1 + stride + stride * stride])
    else:
        raise ValueError("connectivity must be 6, 18, or 26")

    edges = []
    # 3. For each delta, search for neighbors
    for delta in deltas:
        target = keys + delta
        # searchsorted with clipping handles boundaries correctly [S1, unofficial]
        pos = np.clip(np.searchsorted(keys, target), 0, len(keys) - 1)
        found = keys[pos] == target
        i = np.arange(len(keys))
        j = pos
        valid = found
        edge_indices = np.column_stack((np.minimum(i[valid], j[valid]), np.maximum(i[valid], j[valid])))
        edges.append(edge_indices)

    # 4. Deduplicate and sort edges
    if not edges:
        return keys, np.empty((0, 2), dtype=np.int64)
    all_edges = np.vstack(edges)
    unique_edges = np.unique(all_edges, axis=0)

    # 5. Return nodes and edges
    return keys, unique_edges
```

**Edge Cases and Pitfalls:**
*   **Packing Scheme:** The method relies on "packed-key deltas." The exact integer offsets for neighbors depend on the voxel packing scheme (e.g., bit-interleaving vs. linear) [S1, unofficial].
*   **Boundary Conditions:** `searchsorted` results are clipped to `[0, len(keys)-1]` to prevent index out-of-bounds errors, as implemented in the reference `sorted_hit` function [S1, unofficial].
*   **Duplicate Edges:** Since the graph is undirected, each edge is normalized to `(min_index, max_index)` and deduplicated to ensure each edge is found exactly once [S1, unofficial].

## Subtopics

### Edge/Corner Contact Table
Precomputed table of voxel pairs that touch along an edge or at a corner but share no face. Used for specialized adjacency operations [S1, unofficial].
*   **Definition:** Stores tuple `(sum(steps), steps[0], between)` in table. Fixing first axis step to +1 ensures every unordered pair is visited exactly once (6 edges, 4 corners) [S1, unofficial].
*   **Steps:**
    1.  Generate axis steps: `axis = [s * AXIS_STEPS[a] for a in range(3) for s in (1, -1)]` [S1, unofficial]. `AXIS_STEPS` refers to standard basis vectors `[1, 0, 0], [0, 1, 0], [0, 0, 1]` [G].
    2.  Create combinations: +x with +-y, +x with +-z, +y with +-z, and all combinations of +x, +-y, +-z for corners [S1, unofficial].
    3.  For each combination, compute 'between' cells as all proper non-empty subset sums of the axis steps using `itertools.combinations` [S1, unofficial].
    4.  Store tuple `(sum(steps), steps[0], between)` in table [S1, unofficial].
*   **When to choose:** Use when specialized adjacency operations involving edge or corner contacts (but not face contacts) are required [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by sorting the keys and the `searchsorted` operations for each delta. Sorting is $O(N \log N)$. For each of the $D$ deltas, `searchsorted` is $O(N \log N)$ [S1, unofficial]. Total time is $O(D \cdot N \log N)$.
*   **Memory Complexity:** $O(N)$ for storing keys and edges [S1, unofficial].
*   **Performance:** Efficient for sparse data due to the use of sorted-array membership instead of KD-trees or dense neighbor blocks [S1, unofficial].
*   **Strengths:** Simple implementation, efficient for sparse voxel sets, avoids complex data structures like KD-trees [S1, unofficial].
*   **Limitations:** Requires sorted unique keys. Performance degrades if the voxel set is dense (approaching $O(N^2)$ edges) [S1, unofficial]. Relies on a consistent packing scheme [S1, unofficial].

## Background
Originated in the `sparse-cubes` library by BorisTheBrave [S1, unofficial]. The method is part of a suite of voxel operations including `sc.voxelize`, `sc.mesh`, and `sc.dual_contour` [S1, unofficial]. The library provides a sparse representation of voxel data, enabling efficient operations on large, sparse volumes [S1, unofficial].

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
