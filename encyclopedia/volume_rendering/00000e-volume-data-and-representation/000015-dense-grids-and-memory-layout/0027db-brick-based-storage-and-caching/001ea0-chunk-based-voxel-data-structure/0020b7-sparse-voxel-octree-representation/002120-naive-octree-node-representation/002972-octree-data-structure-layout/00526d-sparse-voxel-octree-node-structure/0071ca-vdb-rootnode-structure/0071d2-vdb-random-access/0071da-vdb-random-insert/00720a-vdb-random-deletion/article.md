# VDB Random Deletion


## Overview
VDB Random Deletion is an algorithm for removing values from a VDB sparse voxel octree, designed for efficiency with dynamic data [S1, unofficial]. It unsets bits in `mChildMask` and `mValueMask` and prunes empty nodes bottom-up [S1, unofficial]. It differs from [VDB Random Insert](22375-vdb-random-insert.md) by clearing masks and performing a bottom-up cleanup phase rather than setting them [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: A VDB tree root node, and a 3D coordinate or addressing key identifying the voxel to delete.
- Output: The modified VDB tree with the specified voxel removed and empty subtrees pruned.

**Data structures:**
The VDB node structure includes:
- `mChildMask`: A bitmask indicating which of the 8 children exist.
- `mValueMask`: A bitmask indicating which voxels within a leaf node contain active data.
- `mChild`: A pointer to an array of child nodes (if `mChildMask` is non-zero).

**Steps:**
1. **Traverse:** Traverse the octree from the root to the target leaf node, similarly to random insert [S1, unofficial].
2. **Unset Masks:** Unset bits in `mChildMask` and `mValueMask` at the target location [S1, unofficial].
3. **Prune Bottom-Up:** Return to the parent and check if the node is now empty. A node is empty if it has no children (`mChildMask == 0`) AND no active voxels (`mValueMask == 0`) [S1, unofficial]. If empty, unset the bit in the parent's `mChildMask` that pointed to this node [S1, unofficial]. Recursively repeat this check up the tree until a non-empty node is reached or the root is processed [S1, unofficial].
4. **Efficient Pruning:** Implement pruning by checking multiple bits in `mChildMask` and `mValueMask` simultaneously using 64-bit arithmetic to check 64 entries at once [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vdb_random_delete(root, key, max_depth):
    # Traverse to find leaf and record path with child indices [G]
    path = []
    current = root
    for depth in range(max_depth):
        # Standard octree child index calculation [G]
        child_idx = ((key.x >> (max_depth - depth - 1)) & 1) | \
                    (((key.y >> (max_depth - depth - 1)) & 1) << 1) | \
                    (((key.z >> (max_depth - depth - 1)) & 1) << 2)
        path.append((current, child_idx))
        if current.is_leaf():
            break
        if not (current.mChildMask & (1 << child_idx)):
            return False
        current = current.mChild[child_idx]
    path.append((current, None))

    # Unset value bit in leaf [S1, unofficial]
    # Standard leaf voxel index calculation [G]
    voxel_idx = ((key.x & 0x7) << 2) | ((key.y & 0x7) << 1) | (key.z & 0x7)
    if not (current.mValueMask & (1 << voxel_idx)):
        return False
    current.mValueMask &= ~(1 << voxel_idx)

    # Prune bottom-up [S1, unofficial]
    for i in range(len(path) - 1, -1, -1):
        node, _ = path[i]
        if node.mValueMask == 0 and node.mChildMask == 0:
            if i > 0:
                parent, parent_child_idx = path[i - 1]
                parent.mChildMask &= ~(1 << parent_child_idx)
        else:
            break
    return True
```

**Parameters:**
- `max_depth`: Maximum octree depth. Not given in the sources.

**Edge cases:**
- Deleting a non-existent node: The traversal will fail to find the child bit set, and the function should return false [S1, unofficial].
- Pruning degenerate subtrees: Handled efficiently by evaluating 64-bit masks simultaneously rather than iterating individually [S1, unofficial].

## Subtopics

### Sparse Voxel Octree Node Deletion
This variant deletes a node given an addressing key or a 3D point [S2]. It always deletes at the lowest level unless a specific `depth` parameter is provided [S2]. If pruning is involved, inner nodes are expanded as needed, and pruned nodes at the specified `depth` are deleted as a whole [S2].

## Operating characteristics
**Time and memory complexity:**
- Time: Average constant-time complexity, amortized over multiple coherent operations [S1, unofficial].
- Memory: Nodes are deallocated during pruning [S1, unofficial].

**Measured performance:**
- Not given in the sources.

**Scaling:**
- Independent of the topology or resolution of the underlying dataset on average [S1, unofficial].

**Strengths and limitations:**
- Strengths: Efficient for dynamic data, constant-time access [S1, unofficial].
- Limitations: Slower than random lookup due to dynamic allocation overhead, though amortized [S1, unofficial].

**When to use:**
- Use for dynamic data where nodes are frequently added and removed [S1, unofficial].

## Background
The algorithm is part of the VDB library, which supports high-resolution sparse volumes with dynamic topology [S1, unofficial]. It enables constant-time random access operations like lookup, insertion, and deletion, independent of dataset topology or resolution on average [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
[S2] octomap: octomap::OcTree Class Reference, https://octomap.github.io/octomap/doc/classoctomap_1_1OcTree.html, fetched 2026-10-24
