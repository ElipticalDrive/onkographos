# VDB Random Access

Also called: Random Lookup

## Overview
VDB Random Access is the algorithm for accessing arbitrary voxels in a VDB sparse voxel octree by traversing the tree from the `RootNode` [S1, unofficial]. It solves the problem of retrieving voxel values or tile values from an unbounded, dynamically resizable sparse grid without requiring sequential or stencil-based access patterns [S1, unofficial].

## How it works
**Inputs:**
- Target voxel coordinates $(x, y, z)$ [S1, unofficial].
- The `RootNode` structure, which contains `mRootMap` (a map of child nodes) and `mBackground` (the default value for empty space) [S1, unofficial].
- A sequence of child node sizes (logarithmic widths) for each tree level, as VDB trees have increasing branching factors from the bottom up [S1, unofficial].

**Outputs:**
- The value associated with the voxel at $(x, y, z)$, or `mBackground` if the path terminates in an empty tile [S1, unofficial].

**Data Structures:**
- `mRootMap`: A map storing `RootData` (pointers to child nodes or tile values) [S1, unofficial]. It can be implemented as `std::map` (lexicographic order) or `google::dense_hash_map` (hash-based) [S1, unofficial].
- `rootKey`: An array of three integers representing the masked origin of the child node containing the target coordinates [S1, unofficial].

**Steps:**
1. **Compute Root Key:** Calculate the `rootKey` for the target coordinates $(x, y, z)$ by masking out the lower bits that correspond to the index space within the current child node level [S1, unofficial]. Formula: `rootKey[i] = x & ~((1 << Child::sLog2X) - 1)` for each axis [S1, unofficial].
2. **Root Map Lookup:** Perform a lookup into `mRootMap` using the `rootKey` [S1, unofficial]. If using `std::map`, the lookup uses the `rootKey` directly in lexicographic order [S1, unofficial]. If using `google::dense_hash_map`, compute a hash value from the `rootKey` using the Teschner et al. hash function to generate uniformly distributed indices [S1, unofficial].
   $$ \text{rootHash} = ((1 \ll \text{Log2N}) - 1) \ \& \ (\text{rootKey}[0] \times 73856093 \oplus \text{rootKey}[1] \times 19349663 \oplus \text{rootKey}[2] \times 83492791) $$
   Where $\oplus$ is the bitwise XOR operator, $\&$ is bitwise AND, $\ll$ is bitwise left shift, and `Log2N` is a static constant estimating $\log_2$ of the size of `mRootMap` [S1, unofficial].
3. **Termination Check:** If no entry is found in `mRootMap`, return `mBackground` [S1, unofficial]. If an entry is found and it represents a tile value (a value stored at a higher level of the octree), return that tile value immediately [S1, unofficial]. In either case, terminate traversal [S1, unofficial].
4. **Traversal:** If an entry is found and it represents a child node, retrieve the child node pointer [S1, unofficial]. Compute the local offset within the child node by subtracting the `rootKey` from the current coordinates [S1, unofficial]. Continue traversal down the tree with the updated coordinates and the next level's child size constants until a tile value is encountered or a `LeafNode` is reached [S1, unofficial]. `InternalNodes` and `LeafNodes` employ direct access tables, providing $O(1)$ worst-case random access time [S1, unofficial].

**Parameters:**
- `Log2N`: Estimated base-2 logarithm of the number of entries in `mRootMap`, used for hash map sizing [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The algorithm relies on bitwise operations on signed integers [S1, unofficial]. Modern hardware two's complement representation is assumed, and negative coordinates are handled correctly by the masking operation [S1, unofficial].
- **Hash Collisions:** When using `google::dense_hash_map`, hash collisions are possible [S1, unofficial]. The hash function combines the perfect key with Teschner's hash to minimize collisions, but worst-case complexity degrades to $O(n)$ if many keys collide [S1, unofficial].
- **Empty Domains:** If the target coordinate is outside the allocated domain, the traversal will eventually hit a missing child or tile, returning `mBackground` [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vdb_random_access(root_node, x, y, z, child_log_sizes, log2n):
    # child_log_sizes: list of [log2_x, log2_y, log2_z] for each level from RootNode down
    current_x, current_y, current_z = x, y, z
    for log2_child_x, log2_child_y, log2_child_z in child_log_sizes:
        # Step 1: Compute rootKey by masking out lower bits for the current level
        mask_x = ~((1 << log2_child_x) - 1)
        mask_y = ~((1 << log2_child_y) - 1)
        mask_z = ~((1 << log2_child_z) - 1)
        root_key = [current_x & mask_x, current_y & mask_y, current_z & mask_z]

        # Step 2: Root Map Lookup
        if root_node.is_hash_map:
            hash_val = ((1 << log2n) - 1) & (
                (root_key[0] * 73856093) ^
                (root_key[1] * 19349663) ^
                (root_key[2] * 83492791)
            )
            entry = root_node.mRootMap.get_by_hash(root_key, hash_val)
        else:
            entry = root_node.mRootMap.get_by_key(root_key)

        # Step 3: Termination Check
        if entry is None:
            return root_node.mBackground
        if entry.is_tile_value:
            return entry.value
        if entry.is_leaf:
            # LeafNode access uses direct indexing into its value array [G]
            local_x = current_x - root_key[0]
            local_y = current_y - root_key[1]
            local_z = current_z - root_key[2]
            return entry.leaf_node.values[local_x, local_y, local_z]

        # Step 4: Traversal
        root_node = entry.child_node
        current_x = current_x - root_key[0]
        current_y = current_y - root_key[1]
        current_z = current_z - root_key[2]
    return root_node.mBackground
```

## Subtopics

### VDB Random Access Complexity
- **Definition:** Analysis of the worst-case time complexity for random lookups in VDB, considering the `RootNode` implementation (`std::map` vs. hash map) and node types (`InternalNode` vs. `LeafNode`) [S1, unofficial].
- **Complexity:** If `InternalNode` is used at the top level, the worst-case random lookup complexity is $O(1)$ [S1, unofficial]. If `RootNode` uses `std::map`, the complexity is $\log(n)$, where $n$ is the number of entries in `mRootMap` [S1, unofficial]. If `RootNode` uses an optimized hash map, the average complexity is $O(1)$, but the worst-case time is $O(n)$ due to potential hash collisions [S1, unofficial].
- **Comparison:** VDB supports constant-time random access (lookup, insertion, deletion) on average, independent of topology or resolution [S1, unofficial]. In contrast, DT-Grid and H-RLE do not support random insertion/deletion and have logarithmic random lookup complexity relative to the local topology of the dataset [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Average $O(1)$ for hash-based `RootNode`, $O(\log n)$ for `std::map`-based `RootNode`, and $O(1)$ for `InternalNode`-based `RootNode` [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Supports extreme resolutions, hierarchical and adaptive data structures, and fast random access independent of dataset topology [S1, unofficial].
- **Limitations:** Truly uniform random access should be avoided in practice due to spatial coherence in grid operations; sequential or stencil-based access is more efficient [S1, unofficial]. Worst-case hash map performance can degrade to $O(n)$ [S1, unofficial].
- **When to Use:** When dynamic topology changes are required, or when random access to arbitrary voxels is needed in a sparse, high-resolution volume [S1, unofficial].
- **When Not to Use:** When access patterns are highly sequential or truly uniform random, as spatial coherence makes specialized structures or linear scans more efficient [S1, unofficial].

## Background
The VDB structure was introduced in the paper "VDB: High-Resolution Sparse Volumes with Dynamic Topology" [S1, unofficial]. The algorithm for random access is a fundamental operation within this structure, designed to support extreme resolutions while maintaining efficient access times [S1, unofficial]. The use of perfect keys for the root map and the combination with Teschner et al.'s hash function for hash-based implementations are key innovations described in the original work [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
