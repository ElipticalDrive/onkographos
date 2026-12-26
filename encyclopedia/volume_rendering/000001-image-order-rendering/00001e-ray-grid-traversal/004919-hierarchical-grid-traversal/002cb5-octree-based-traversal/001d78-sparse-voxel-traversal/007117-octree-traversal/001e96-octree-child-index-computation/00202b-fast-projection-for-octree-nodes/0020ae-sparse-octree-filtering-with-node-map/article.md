# Sparse Octree Filtering with Node Map

Also called: Light-View 2D Node Map Generation, Light-view Map Node Map, Node Map Heuristic, Node Map MIP-map Filtering, Thread Termination for Sparse Filtering

## Overview
Sparse Octree Filtering with Node Map is a thread-synchronization heuristic used during the hierarchical MIP-mapping pass of a sparse voxel octree [S1, S3]. It solves the problem of redundant computation where multiple threads attempt to update the same 3D octree node [S1, S3]. By deriving a 2D node map from the light-view map, the method identifies common ancestors among threads and terminates all but the upper-left thread, ensuring each node is filtered exactly once [S1, S3].

## How it works
**Inputs and Outputs**
*   **Input:** The light-view map (a MIP-map pyramid of 2D images representing photon locations) and the sparse voxel octree structure [S1, S3].
*   **Output:** A 2D node map (MIP-map pyramid) and filtered octree nodes, with redundant threads terminated [S1, S3].

**Data Structures**
The **Node Map** is a 2D MIP-map pyramid with the same resolution hierarchy as the light-view map [S1, S3].
*   **Level 0 (Lowest/Highest Resolution):** Each pixel stores the index of the 3D leaf node in the octree that contains the corresponding photon from the light-view map [S1, S3].
*   **Higher Levels:** Each pixel stores the index of the lowest common ancestor (LCA) node in the octree for all leaf nodes referenced by the pixels in the previous level that map to this pixel [S1, S3].

**Algorithm Steps**
1.  **Construct Node Map:**
    *   For the lowest level of the node map, iterate through the light-view map pixels and store the index of the 3D leaf node containing the corresponding photon [S1, S3].
    *   For each subsequent higher level $L$ of the node map:
        *   Group the leaf node indices from level $L-1$ that map to the current pixel [S1, S3].
        *   Compute the lowest common ancestor (LCA) of these nodes in the octree [S1, S3].
        *   Store the LCA index in the current node map pixel [S1, S3].

2.  **Launch Threads:**
    *   Launch one thread per pixel of the lowest level of the node map for each MIP-mapping pass [S1][S2, unofficial][S3].

3.  **Thread Execution and Synchronization:**
    *   Each thread $T$ corresponding to a pixel $P$ at the lowest level performs the following for the current MIP-mapping pass:
        *   Traverse up the node map from the lowest level to the current MIP-mapping level $L_{pass}$ to find the node index $N$ associated with pixel $P$ [S1, S3].
        *   Check the current level of the node map for a common ancestor with other threads [S1, S3].
        *   If a common ancestor is detected (i.e., multiple threads map to the same node $N$):
            *   Terminate all threads detecting this common ancestor except the upper-left one, which is then in charge of computing the remaining filtered values [S1, S3].
            *   The upper-left thread is determined by the thread with the smallest pixel coordinates $(x, y)$ in the lowest level of the node map [S1, S3].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading

def build_node_map(light_view_map, octree):
    """
    Constructs the 2D node map from the light-view map.
    light_view_map: 2D array where light_view_map[y][x] is a photon index or None.
    octree: Object with methods find_leaf_node(photon), find_lca(indices), filter_node(idx).
    """
    h, w = len(light_view_map), len(light_view_map[0])
    levels = []
    current_map = [[None] * w for _ in range(h)]

    # Level 0: Store leaf node indices
    for y in range(h):
        for x in range(w):
            photon = light_view_map[y][x]
            if photon is not None:
                current_map[y][x] = octree.find_leaf_node(photon)
            else:
                current_map[y][x] = None
    levels.append(current_map)

    # Higher levels: Store LCA indices
    while h > 1 and w > 1:
        nh, nw = h // 2, w // 2
        next_map = [[None] * nw for _ in range(nh)]
        for y in range(nh):
            for x in range(nw):
                children = [
                    current_map[2*y][2*x], current_map[2*y][2*x+1],
                    current_map[2*y+1][2*x], current_map[2*y+1][2*x+1]
                ]
                valid = [c for c in children if c is not None]
                if valid:
                    next_map[y][x] = octree.find_lca(valid)
                else:
                    next_map[y][x] = None
        levels.append(next_map)
        current_map = next_map
        h, w = nh, nw
    return levels

def filter_octree(node_map_levels, octree, num_passes):
    """
    Performs MIP-mapping filtering with thread termination.
    """
    h, w = len(node_map_levels[0]), len(node_map_levels[0][0])
    claimed = {}  # (pass_idx, node_idx) -> (min_x, min_y)
    lock = threading.Lock()
    threads = []

    def worker(px, py):
        for p in range(num_passes):
            if p >= len(node_map_levels):
                break
            level = node_map_levels[p]
            lx = px // (2 ** p)
            ly = py // (2 ** p)
            if ly >= len(level) or lx >= len(level[0]):
                continue
            node_idx = level[ly][lx]
            if node_idx is None:
                continue

            key = (p, node_idx)
            with lock:
                # Upper-left tie-breaking: smaller (x, y) wins
                if key not in claimed or claimed[key] > (px, py):
                    claimed[key] = (px, py)
                    octree.filter_node(node_idx)

    for y in range(h):
        for x in range(w):
            t = threading.Thread(target=worker, args=(x, y))
            threads.append(t)
            t.start()
    for t in threads:
        t.join()
```

**Parameters**
*   **Thread Termination Heuristic:** The "upper-left" rule is the standard tie-breaker [S1, S3].
*   **Speedup:** The strategy yields a speedup of > 2x compared to not using the heuristic [S1, S3].

**Edge Cases and Pitfalls**
*   **Empty Pixels:** Pixels in the light-view map or node map may be empty (no photon) and must be marked with a sentinel value (e.g., `None` or `-1`) to be skipped during LCA computation and thread execution [S1, S3].
*   **Boundary Conditions:** When mapping pixels from the lowest level to higher levels, integer division must be used to determine the correct pixel coordinates in the downsampled node map levels [S1, S3].

## Subtopics

### [Anisotropic Voxel Filtering for Mipmap Generation](2996-anisotropic-voxel-filtering-for-mipmap-generation.md)
Filters lighting data at leaf nodes anisotropically along positive and negative XYZ directions to preserve directional information for cone tracing. Choose when directional accuracy is critical for cone tracing.

### [Distribution over Levels (MIP-mapping)](3045-distribution-over-levels-mip-mapping.md)
Propagates radiance from leaf nodes to higher levels using a three-pass strategy to prevent shared voxels from being computed up to eight times. Choose when aliasing and memory bandwidth are concerns, relying on this node map method for boundary synchronization.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method yields a speedup of > 2x compared to not using the heuristic [S1, S3].
*   **Strengths:** Significantly reduces redundant computation in sparse octrees where many threads map to the same high-level nodes [S1, S3].
*   **Limitations:** The "upper-left" tie-breaking may lead to slight load imbalance if the distribution of photons is highly skewed [G].
*   **When to Use:** Use when performing hierarchical MIP-mapping on sparse voxel octrees for indirect illumination, particularly when the number of threads exceeds the number of unique nodes to be updated [G].
*   **When Not to Use:** Not needed for dense grids where each thread maps to a unique node, or for methods that do not use hierarchical MIP-mapping [G].

## Background
The method was introduced in the context of Interactive Indirect Illumination Using Voxel Cone Tracing [S1, S3]. It addresses the inefficiency of launching one thread per pixel in the light-view map when many threads converge on the same octree node during MIP-mapping [S1, S3]. The node map is derived from the light-view map, which is itself a MIP-map pyramid [S1, S3]. The technique is part of the broader voxel cone tracing pipeline, which uses sparse voxel octrees to represent the scene for efficient indirect illumination [S2, unofficial][S3].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S2] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
[S3] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
