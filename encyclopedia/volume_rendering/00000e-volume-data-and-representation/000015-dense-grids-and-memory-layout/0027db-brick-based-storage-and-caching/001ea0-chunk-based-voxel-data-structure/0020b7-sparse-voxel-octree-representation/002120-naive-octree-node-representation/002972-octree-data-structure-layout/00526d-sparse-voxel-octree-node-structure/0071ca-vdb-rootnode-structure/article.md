# VDB RootNode Structure

Also called: RootNode, Teschner hash function modification, VDB Hash Map Root Node, VDB RootNode, google::dense_hash_map VDB root, mRootMap

## Overview
The VDB RootNode is the topmost, sparse, and dynamically resizable node in a Sparse Voxel Octree (VDB) structure, serving as the entry point for all tree operations [S1, unofficial]. It solves the problem of supporting unbounded grid domains with minimal memory overhead by using a hash map to store child pointers or tile values, distinguishing it from fixed-domain internal nodes [S1, unofficial]. Unlike sibling [Sparse Voxel Octree Neighbor Construction](21317-sparse-voxel-neighbor-construction.md) which focuses on connectivity, or [VDB LeafNode Structure](22348-vdb-leafnode-structure.md) which stores dense data, the RootNode provides the top-level sparse index for unbounded domains [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Global voxel coordinates $(x, y, z)$ for access; insertion requests for new tiles or children.
*   **Output:** A pointer to a child node, a tile value, or the background value if no data exists at the coordinate [S1, unofficial].

**Data Structures:**
The `RootNode` is defined by the template `class RootNode<Value, Child>` [S1, unofficial]. It contains the following fields:

1.  **`mRootMap`**: A hash map of type `hash_map<RootKey, RootData, HashFunc>` [S1, unofficial].
    *   `RootKey`: A tuple or struct representing the coarse global coordinate key (typically the top-level block index) [S1, unofficial].
    *   `RootData`: A struct defined as:
        ```cpp
        struct RootData {
            Child* node; // Pointer to child node. NULL if this entry represents a tile.
            pair<Value, bool> tile; // Stores the tile value and an active/inactive boolean flag. [S1, unofficial]
        };
        ```
    *   The hash map implementation is typically `google::dense_hash_map` [S1, unofficial].
2.  **`mAccessors`**: A `Registry<Accessor>` that caches node pointers to amortize the cost of repeated bottom-up traversals for spatially coherent access patterns [S1, unofficial].
3.  **`mBackground`**: A value of type `Value` representing the default return value for any coordinate not resolved to a tile or voxel [S1, unofficial].

**Hash Function:**
To replace the slower `std::map` lookup, a custom hash function is used [S1, unofficial]. The hash value `rootHash` is computed from the `rootKey` components $(k_0, k_1, k_2)$ as follows [S1, unofficial]:

$$
\text{rootHash} = ((1 \ll \text{Log2N}) - 1) \ \& \ (k_0 \times 73856093 \ \oplus \ k_1 \times 19349663 \ \oplus \ k_2 \times 83492791)
$$

Where:
*   `rootHash`: The resulting hash index.
*   `Log2N`: A static constant estimating $\log_2$ of the expected size of `mRootMap`.
*   `rootKey`: The coordinate key components $(k_0, k_1, k_2)$.
*   `*`: Integer multiplication.
*   $\oplus$ (or `~` in source): Binary XOR.
*   `&`: Bitwise AND.
*   `<<`: Bitwise left shift.
*   Constants: `73856093`, `19349663`, `83492791` are large prime numbers.

This formula replaces the original Teschner hash function's expensive modulus operation with a bitwise AND, improving performance by $>2\times$, supporting negative coordinates, and reducing 32-bit integer overflow risk [S1, unofficial].

**Algorithm Steps (Random Access):**
1.  Compute the `rootKey` from the global $(x, y, z)$ coordinates. [S1, unofficial]
2.  Compute `rootHash` using the formula above. [S1, unofficial]
3.  Look up `rootHash` in `mRootMap`.
4.  If the entry is not found:
    *   Return `mBackground` [S1, unofficial].
5.  If the entry is found:
    *   Let `data` be the `RootData` associated with the key. [S1, unofficial]
    *   If `data.node` is `NULL`:
        *   If `data.tile.second` (the boolean flag) is true (active):
            *   Return `data.tile.first` (the value) [S1, unofficial].
        *   Else (inactive):
            *   Return `mBackground` [S1, unofficial].
    *   If `data.node` is not `NULL`:
        *   Traverse to the child node `data.node` using the remaining coordinate levels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def root_node_access(root_node, x, y, z, child_log2):
    # Convert coordinates to integers to prevent bitwise operation errors
    ix, iy, iz = int(x), int(y), int(z)
    
    # Compute top-level block key by shifting coordinates
    k0 = ix >> child_log2
    k1 = iy >> child_log2
    k2 = iz >> child_log2
    
    # Compute hash using modified Teschner function
    hash_val = ((1 << root_node.Log2N) - 1) & (
        (k0 * 73856093) ^ (k1 * 19349663) ^ (k2 * 83492791)
    )
    
    # Lookup in hash map
    if hash_val not in root_node.mRootMap:
        return root_node.mBackground
    
    data = root_node.mRootMap[hash_val]
    
    # Check if tile or child node
    if data.node is None:
        # Tile entry
        if data.tile[1]:  # [G] Boolean flag indicating active state
            return data.tile[0]
        else:
            return root_node.mBackground
    else:
        # Child node entry
        # [G] Compute local coordinates within the child block
        local_x = ix & ((1 << child_log2) - 1)
        local_y = iy & ((1 << child_log2) - 1)
        local_z = iz & ((1 << child_log2) - 1)
        return data.node.access(local_x, local_y, local_z)
```

**Edge Cases and Pitfalls:**
*   **Hash Collision:** While the hash function is designed for uniformity, collisions can occur. The hash map implementation handles this via chaining or open addressing [S1, unofficial].
*   **Negative Coordinates:** The modified hash function correctly handles negative integers, unlike the original Teschner hash which might require offsetting [S1, unofficial].
*   **Overflow:** The use of bitwise AND instead of modulus reduces the risk of 32-bit integer overflow during multiplication [S1, unofficial].
*   **Small Map Performance:** If `mRootMap` is very small, the overhead of hash computation may make `std::map` competitive or faster, as the $O(1)$ average case advantage is negligible compared to constant factors [S1, unofficial].

## Subtopics

### [VDB Random Access](22363-vdb-random-access.md)
VDB Random Access is the algorithm for accessing arbitrary voxels in a Sparse Voxel Octree by traversing the tree from the `RootNode`. It solves the problem of retrieving voxel values or tile values from an unbounded, dynamically resizable sparse grid without requiring sequential or stencil-based access patterns. It differs from [VDB Random Insert](22375-vdb-random-insert.md) by strictly traversing existing structures rather than dynamically allocating child nodes during the operation, ensuring that the memory footprint remains low for sparse data while avoiding the overhead of allocation.

### VDB InternalNode Structure
Internal nodes reside at intermediate levels between root and leaf, defining the B+tree depth and shape [S1, unofficial]. They encode both values and tree topology (pointers to children) [S1, unofficial]. `mInternalDAT` is a union storing either a pointer to a child node or a tile value [S1, unofficial]. `mChildMask` encodes node topology (which children exist) [S1, unofficial]. `mValueMask` indicates if a tile value is active [S1, unofficial]. Template parameters: `Value`, `Child`, `Log2X`, `Log2Y=Log2X`, `Log2Z=Log2Y` [S1, unofficial]. Fields: `static const int sLog2X=Log2X+Child::sLog2X`, `sLog2Y=Log2Y+Child::sLog2Y`, `sLog2Z=Log2Z+Child::sLog2Z`, `sSize=1<<Log2X+Log2Y+Log2Z`; union `InternalData { Child* child; Value value; } mInternalDAT`; `BitMask<sSize> mValueMask`; `BitMask<sSize> mChildMask`; `int32_t mX, mY, mZ` [S1, unofficial]. Pitfall: Internal nodes at different tree levels can have different branching factors (`Log2w`), affecting memory footprint and performance [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** With an optimized hash map, average random lookup complexity is $O(1)$, while worst-case is $O(n)$ where $n$ is the number of entries in `mRootMap` [S1, unofficial]. Perfect hashing would allow worst-case $O(1)$ but is not theoretically possible for unbounded domains [S1, unofficial].
*   **Memory Complexity:** The root node is sparse, storing only entries for occupied blocks [S1, unofficial]. Memory usage scales with the number of distinct top-level entries in `mRootMap`, which remains small due to the large index domains of child nodes and tiles [S1, unofficial].
*   **Performance:** Random access into `mRootMap` is slower than lookup into fixed dense direct access tables like `mInternalDAT` [S1, unofficial]. The `rootHash` computation is more expensive than the corresponding `rootKey` computation for `std::map` [S1, unofficial]. However, since `mRootMap` is expected to be very small, the overall speed advantage over `std::map` is not obvious without benchmarking [S1, unofficial].
*   **Strengths:** Supports unbounded grid domains; small memory footprint for sparse data; efficient for random access if the hash map is well-sized [S1, unofficial].
*   **Limitations:** Hash map overhead for very small maps; worst-case $O(n)$ performance; not suitable for dense, fully populated grids where fixed-size arrays would be more efficient [S1, unofficial].

## Background
The VDB RootNode structure was introduced in the VDB framework, specifically detailed in "VDB: High-Resolution Sparse Volumes with Dynamic Topology" by Ken Museth (2013) [S1, unofficial]. It was designed to overcome the limitations of fixed-domain internal nodes, which require large branching factors for extreme resolutions, leading to memory overheads [S1, unofficial]. The use of `google::dense_hash_map` and the modified Teschner hash function were adopted to provide efficient, unbounded spatial indexing for high-resolution volume rendering and simulation [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
