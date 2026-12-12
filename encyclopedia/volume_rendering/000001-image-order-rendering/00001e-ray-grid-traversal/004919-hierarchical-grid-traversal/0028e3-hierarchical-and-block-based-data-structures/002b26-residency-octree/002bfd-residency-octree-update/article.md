# Residency Octree Update

Also called: Incremental Construction

## Overview
Residency Octree Update is a fully GPU-parallel, incremental method for maintaining the spatial residency state of volumetric data bricks within a hierarchical octree [S1, unofficial]. It solves the consistency problem between a dynamic brick cache and the octree during data loading and cache eviction, ensuring the tree accurately reflects which data is resident in the GPU cache [S1, unofficial]. Unlike static octree construction, this technique updates nodes only when bricks are added or removed, enabling efficient culling of non-resident volume regions during rendering [S1, unofficial]. It sets itself apart from siblings like [Octree-based memory virtualization](5140-octree-based-memory-virtualization.md) by being event-driven and fully GPU-resident, avoiding CPU readback in the hot loop [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of added brick IDs, a list of removed brick IDs, and the current state of the residency octree (bitmasks and culling metadata) [S1, unofficial].
*   **Output:** An updated residency octree where leaf nodes reflect current brick residency, and internal nodes reflect aggregated residency and culling metadata [S1, unofficial].

**Data Structures:**
*   **Residency Octree Node:**
    *   `bitmask`: A bitmask representing partially mapped resolution levels and channels. If any brick of a specific resolution/channel is resident, the corresponding bit is set [S2].
    *   `min_value`, `max_value`: Culling metadata (scalar value bounds) for the node's spatial extent [S1, unofficial].
    *   `parent_ptr`: Pointer to the parent node.
*   **Update-Candidate Buffer:** A dynamic buffer storing indices of nodes that require recomputation in the next tree level [S1, unofficial].

**Parameters:**
*   **Leaf Node Size:** Determines the granularity of the spatial subdivision. The octree may resemble a quadtree or binary tree in some levels depending on volume dimensions and leaf size [S1, unofficial].
*   **Atomic Operations:** `atomicMin` and `atomicMax` are used for concurrent updates to culling metadata [S1, unofficial].

**Steps:**
1.  **Initialization:** The application starts residency-octree updates directly after the frame's brick-cache update is completed [S1, unofficial].
2.  **Process Removed Bricks:** For each brick in the removal list, determine the corresponding leaf nodes in the residency octree [S1, unofficial]. For each leaf node, check if it is still partially resident in the removed brick's resolution level by verifying if any other brick in that resolution level remains resident in the cache [S2]. If the node is no longer partially resident, update its `bitmask` (clear the corresponding bit) and mark its parent node as an update candidate in the `update-candidate buffer` [S1, unofficial].
3.  **Compute Culling Metadata for New Bricks:** For each scalar value in each newly added brick, determine the corresponding leaf node [S1, unofficial]. If the value is lower than the node's current `min_value` or greater than `max_value`, update the node's culling metadata using `atomicMin` and `atomicMax` respectively, because multiple threads may update the same node concurrently [S1, unofficial]. Mark the parent node as an update candidate in the `update-candidate buffer` [S1, unofficial].
4.  **Process Added Bricks:** For each brick in the addition list, determine all corresponding leaf nodes whose spatial extent overlaps the brick's spatial extent [S2]. Mark these leaf nodes as partially mapped in the brick's resolution level and channel by setting the corresponding bits in their `bitmask` [S2]. If a node's `bitmask` changes due to this operation, mark its parent node as an update candidate in the `update-candidate buffer` [S1, unofficial].
5.  **Compile Candidates:** Process the `update-candidate buffer` to compile a list of all nodes marked as candidates for the next step [S1, unofficial]. Clear the `update-candidate buffer` for subsequent iterations [S1, unofficial]. Use the number of update candidates to control the number of workgroups dispatched for the next indirect compute pass [S1, unofficial]. If no candidates remain, terminate the update process [S1, unofficial].
6.  **Process Update Candidates:** For each candidate node, recompute its `bitmask` and culling metadata from its child nodes [S1, unofficial]. The `bitmask` is updated via bitwise OR of child node bitmasks: $B_{parent} = B_{child1} \lor B_{child2} \lor ... \lor B_{child8}$, where $B$ is the bitmask [S2]. Culling metadata (`min_value`, `max_value`) is recomputed as the min/max of children's values [S1, unofficial]. If at least one of the node's values (bitmask or culling metadata) changes, mark the node's parent as an update candidate in the `update-candidate buffer` [S1, unofficial].
7.  **Repeat:** Repeat Steps 5 and 6 until the root node is reached or no update candidate remains [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def residency_octree_update(added_bricks, removed_bricks, octree_root, candidate_buffer):
    # Helper: traverse from root to find leaf nodes overlapping a brick's spatial extent
    def find_leaf_nodes_for_brick(brick_id, node):
        if node.is_leaf:
            return [node]
        leaves = []
        for child in node.children:
            if child.spatial_extent_overlaps(brick_id):
                leaves.extend(find_leaf_nodes_for_brick(brick_id, child))
        return leaves

    # Step 2: Process Removed Bricks
    for brick_id in removed_bricks:
        leaf_nodes = find_leaf_nodes_for_brick(brick_id, octree_root)
        for leaf in leaf_nodes:
            # Check if any other brick in the same resolution/channel is resident
            bit_mask = 1 << (brick_id.resolution * 8 + brick_id.channel)
            if not (leaf.bitmask & bit_mask):
                # Clear the bit and mark parent as candidate
                leaf.bitmask &= ~bit_mask
                if leaf.parent is not None:
                    candidate_buffer.add(leaf.parent)

    # Step 3: Compute Culling Metadata for New Bricks
    for brick_id in added_bricks:
        leaf_nodes = find_leaf_nodes_for_brick(brick_id, octree_root)
        for leaf in leaf_nodes:
            # Update min/max using atomic operations (mapped to min/max in pseudocode)
            leaf.min_value = min(leaf.min_value, brick_id.min_scalar_value)
            leaf.max_value = max(leaf.max_value, brick_id.max_scalar_value)
            if leaf.parent is not None:
                candidate_buffer.add(leaf.parent)

    # Step 4: Process Added Bricks
    for brick_id in added_bricks:
        leaf_nodes = find_leaf_nodes_for_brick(brick_id, octree_root)
        for leaf in leaf_nodes:
            old_bitmask = leaf.bitmask
            # Set the bit for the brick's resolution/channel
            leaf.bitmask |= (1 << (brick_id.resolution * 8 + brick_id.channel))
            if leaf.bitmask != old_bitmask:
                if leaf.parent is not None:
                    candidate_buffer.add(leaf.parent)

    # Step 5: Compile Candidates
    candidates = candidate_buffer.compile_and_clear()
    if not candidates:
        return

    # Step 6: Process Update Candidates (Iterative until root or no candidates)
    while candidates:
        next_candidates = []
        for node in candidates:
            if node is None:
                continue

            # Recompute bitmask from children
            old_bitmask = node.bitmask
            new_bitmask = 0
            for child in node.children:
                new_bitmask |= child.bitmask
            node.bitmask = new_bitmask

            # Recompute culling metadata from children
            old_min = node.min_value
            old_max = node.max_value
            node.min_value = min(child.min_value for child in node.children)
            node.max_value = max(child.max_value for child in node.children)

            # If any value changed, mark parent as candidate
            if (node.bitmask != old_bitmask or
                node.min_value != old_min or
                node.max_value != old_max):
                if node.parent is not None:
                    next_candidates.append(node.parent)

        candidates = next_candidates
```

**Edge Cases and Pitfalls:**
*   **Early Termination:** Upwards propagation terminates early if a node's bitmask remains unchanged by the OR operation [S2]. This is a critical optimization to avoid unnecessary work [S2].
*   **Concurrent Updates:** Culling metadata updates must use atomic operations (`atomicMin`, `atomicMax`) because multiple threads may update the same node concurrently [S1, unofficial].
*   **Boundary Conditions:** The traversal order is from leaf-node level up to root in a breadth-first manner [S1, unofficial]. Indirect compute passes are used to determine early termination [S1, unofficial].

## Subtopics

### [Decoupling Resolution Levels from Spatial Subdivision](5250-decoupling-resolution-levels-from-spatial-subdivision.md)
This method decouples the spatial subdivision granularity (leaf-node size) of the residency octree from the resolution levels of the bricked volume hierarchy. It solves the limitation where empty-space skipping efficiency is constrained by the coarse bricking granularity, allowing for finer traversal granularity to achieve higher frame rates. Unlike coupled approaches where tree depth and data resolution are linked, this technique allows independent optimization of rendering quality and memory scalability.

### [Residency-Octree Updates](5552-residency-octree-updates.md)
Residency-Octree Updates maintains the spatial residency state of volumetric data bricks within a hierarchical octree, ensuring the tree accurately reflects which data is resident in the GPU cache. It solves the consistency problem between the dynamic brick cache and the octree during data loading and cache eviction, enabling efficient culling of non-resident volume regions during rendering. It differs from static octree construction by being fully GPU-parallel and event-driven, updating nodes only when bricks are added or removed from the cache.

### GPU-Resident Octree Editing
An approach where the octree is edited by a compute pass on the GPU, rather than on the CPU with deltas uploaded every frame [S3, unofficial]. This is required to satisfy the constraint of no CPU readback per frame in the hot loop [S3, unofficial]. The constraint is zero readback holds per frame in the hot loop; discrete events (player digs, meteor lands, explosion) may synchronise, but terrain streaming, LOD selection, or acceleration structure refits doing readback per frame remain forbidden [S3, unofficial]. An octree edited on the CPU and re-uploaded every frame violates the constraint of no CPU readback per frame in the hot loop [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Requires storage for the octree nodes (bitmasks, culling metadata) and the update-candidate buffer [S1, unofficial].
*   **Performance:** Fully GPU-parallel implementation allows for efficient updates without CPU-GPU synchronization bottlenecks [S1, unofficial].
*   **Strengths:** Efficient culling of non-resident regions, scalable to large datasets, decoupled from CPU updates [S1, unofficial].
*   **Limitations:** Requires careful management of atomic operations for concurrent updates [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The Residency Octree Update method implements fully GPU-parallel incremental construction of the multi-channel residency octree [S1, unofficial]. It addresses the challenges of out-of-core rendering by decoupling data residency from spatial subdivision [S1, unofficial]. The method builds on the Residency Octree data structure [4950-residency-octree.md], which provides a hybrid approach for managing multi-resolution data [4950-residency-octree.md]. The GPU-resident editing aspect is discussed in the context of GPU-driven voxel rendering frameworks for open-world games [S3, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
[S3] research(render,world): LOD strategy for terraformable planet terrain, https://github.com/lobinuxsoft/kooch/issues/614, fetched 2026-10-26 (unofficial)
