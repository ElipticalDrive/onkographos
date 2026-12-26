# Octree Empty Block Culling

Also called: Empty Octant Pruning, Octree Leaf Culling, Recursive Status Check

## Overview
Octree Empty Block Culling is an acceleration technique that recursively traverses an octree to determine if a node contains any non-empty data blocks, returning a status of EMPTY or NONEMPTY to enable early ray termination or skipping of empty regions [S2, unofficial]. In neural scene representations, it removes octants identified as likely empty during training to improve speed and performance [S1]. Unlike its siblings, which may rely on bounding volume hierarchies or view-dependent working sets, this method explicitly prunes structural capacity by eliminating sampling from regions of empty space, thereby freeing up model capacity for complex regions [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An octree node, the maximum tree depth (`max_depth`), and the node's linear index (`index`).
*   **Output:** The node's `status` field is updated to `EMPTY` or `NONEMPTY`, and the function returns a boolean indicating occupancy [S2, unofficial].

**Data Structures:**
Each octree node contains:
*   `depth`: Integer representing the current depth in the tree.
*   `status`: Boolean flag (`EMPTY` or `NONEMPTY`).
*   `children`: Array of 8 child node references (for internal nodes).
*   `block`: Pointer or handle to the underlying data block (for leaf nodes) [S2, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set the current node's `status` to `EMPTY` [S2, unofficial].
2.  **Leaf Check:** If the current node is a leaf (`node->depth == max_depth`), attempt to load the associated data block [S2, unofficial]. If the block is `nullptr` or indicates no data, the node remains `EMPTY` and the function returns false [S2, unofficial]. If the block contains valid data, set `node->status = NONEMPTY` and return true [S2, unofficial].
3.  **Internal Node Check:** If the node is internal, recursively evaluate all 8 children using linear indexing [S2, unofficial]. For each child `k` ($k \in [0, 7]$), call the status check function on child `k` [S2, unofficial]. If the child returns true (or its status updates to `NONEMPTY`), set `node->status = NONEMPTY` and terminate the loop early (short-circuit evaluation) [S2, unofficial].
4.  **Finalization:** After checking all children (or terminating early), the node's `status` reflects whether it contains any non-empty data [S2, unofficial]. Return `node->status == NONEMPTY` [S2, unofficial].
5.  **Pruning:** During rendering or training, any node marked `EMPTY` is skipped, eliminating sampling from these regions [S1].

**Formulas:**
*   Child linear indexing: $I_{child} = (I_{parent} \ll 3) + i + 1$, where $I$ denotes the linear index and $i \in [0, 7]$ is the child offset [S2, unofficial].

**Parameters:**
*   `max_depth`: The maximum depth of the octree, defining the leaf level [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Tree Depth:** The `max_depth` parameter must be correctly set during initialization [S2, unofficial]. If the tree depth is not set correctly, `node->depth` comparisons will misclassify nodes as leaves or internal, causing incorrect culling [S2, unofficial].
*   **Degenerate Input:** If a node has no children (invalid tree structure), it should be treated as a leaf or handled as an error [G].
*   **Precision:** In neural scene representations, "empty" is probabilistic. The occupancy prediction task samples points with a 50/50 split (near-surface vs. uniform volume) and minimizes binary cross-entropy loss to predict occupancy values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
EMPTY = False
NONEMPTY = True

def check_node_status(node, max_depth, index=0):
    """
    Recursively determines if an octree node contains non-empty data.
    
    Args:
        node: The current octree node object.
        max_depth: The maximum depth of the octree (leaf depth).
        index: Linear index of the current node (default 0 for root).
        
    Returns:
        bool: True if the node is NONEMPTY, False if EMPTY.
    """
    # 1. Initialization
    node.status = EMPTY
    
    # 2. Leaf Check
    if node.depth == max_depth:
        # Load block; returns None if empty [G]
        block = node.block
        if block is None:
            return False
        node.status = NONEMPTY
        return True
        
    # 3. Internal Node Check
    for i in range(8):
        child_index = (index << 3) + i + 1
        child = node.children[i]
        if child is not None:
            if check_node_status(child, max_depth, child_index):
                node.status = NONEMPTY
                return True  # Short-circuit: found non-empty data
                
    # 4. Finalization
    return node.status == NONEMPTY
```

## Subtopics

### [View-Dependent Visibility Culling](11833-view-dependent-visibility-culling.md)
View-dependent visibility culling orders the traversal of an octree based on the camera position to cull nodes occluded by previously traversed, closer nodes. It extends standard empty-space skipping by ensuring that only visible surface nodes are processed, thereby accelerating both extraction and rasterization. Unlike parent methods that only skip empty space, this method explicitly handles occlusion between non-empty nodes.

### Octree Range Culling
In this variant, shells' ranges over a node are computed once per pass for up to 4 tiles of 64 functions (each lane owns a function of every tile) instead of once per tile, only for shells reaching the node [S3, unofficial]. A dropped shell has every AO (Absorption Coefficient) below $10^{-10}$ over the node [S3, unofficial]. A term `fn_tail` ($2 \times 10^{-10}$ times the column sum of $|C|$) is added to every function's bound for them [S3, unofficial].

### Octree Node Collision Test
This method tests whether an octree node collides with obstacles to classify it as Empty or Mixed, avoiding explicit Blocked detection [S4, unofficial]. It runs a collision test using the node's size; if no collision is detected, it returns Empty [S4, unofficial]. If a collision is detected, it returns Mixed [S4, unofficial]. A pitfall is that a single-pass size test may miss internal full occlusion; this is resolved by recursive subdivision in `BuildNodeRecursive` [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ in the worst case where all nodes are non-empty, but typically much faster ($O(K)$ where $K \ll N$) due to early termination when empty subtrees are found [S2, unofficial].
*   **Memory Complexity:** Requires storing the `status` field for each node [G].
*   **Strengths:** Significantly reduces the number of samples or rays processed in empty regions. Frees up model capacity for complex areas [S1].
*   **Limitations:** Requires correct initialization of tree depth to avoid misclassification [S2, unofficial].
*   **When to Use:** Ideal for sparse volumes or neural scene representations where large portions of the space are empty [S1].

## Background
The specific application of "Octree Empty Block Culling" in the context of neural scene representations is highlighted in the ACORN paper, which uses occupancy prediction to prune empty octants during training [S1]. Implementation details for parallel volume rendering servers also demonstrate recursive status checks for empty block culling [S2, unofficial]. Variants like range culling and collision testing are found in specialized GPU isosurface extraction and pathfinding contexts [S3, unofficial][S4, unofficial].

## Sources
[S1] ACORN: Adaptive Coordinate Networks for Neural Scene Representation, https://doi.org/10.48550/arxiv.2105.02788, fetched 2026-10-26
[S2] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S3] md_gto_iso_gpu: optimized GPU isosurface extraction (non-blocking jobs, flood, one measured path), https://github.com/scanberg/mdlib/pull/15, fetched 2026-10-28 (unofficial)
[S4] UE5 Tutorial | Simple SVO Pathfinder for 3D Pathfinding, https://www.youtube.com/watch?v=QmDbX_gZSLA, fetched 2026-10-27 (unofficial)
