# VDB Random Insert


## Overview
VDB Random Insert is the algorithm for inserting values into a VDB sparse voxel octree, primarily used for grid initialization or dynamic data updates such as rebuilding a narrow band of a level set [S1, unofficial]. It differs from [VDB Random Access](22363-vdb-random-access.md) by dynamically allocating child nodes when traversing to a target voxel, whereas random access only traverses existing structures [S1, unofficial]. This dynamic allocation ensures a low memory footprint for sparse data but introduces overhead compared to lookup, which is amortized over coherent insert operations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A VDB tree (starting from `RootNode`), a target voxel position (defined by coordinates or a perfect key), and a value to insert [G].
*   **Output:** The VDB tree with the updated node structure and value set [G].

**Data Structures:**
*   **RootNode:** Contains a map of perfect keys to child nodes [G].
*   **Internal Nodes:** Contain `mChildMask` (bitmask indicating presence of children) and `mValueMask` (bitmask indicating presence of active values) [S1, unofficial].
*   **LeafNode:** Contains the actual voxel data buffer and `mValueMask` [S1, unofficial].

**Steps:**
1.  **Traverse:** Start at the `RootNode`. Use fast bit operations to determine the path to the target voxel [S1, unofficial].
2.  **Check Child Mask:** For each level, check if the corresponding bit in `mChildMask` is set [S1, unofficial].
3.  **Allocate if Missing:** If the bit in `mChildMask` is off, allocate a new child node and insert it into the parent's structure [S1, unofficial].
4.  **Descend:** Move to the child node corresponding to the target bit [S1, unofficial].
5.  **Terminate:** Stop when a `LeafNode` is reached (which may have been newly constructed in step 3) [S1, unofficial].
6.  **Set Value:** Set the voxel value in the desired temporal buffer of the `LeafNode` [S1, unofficial].
7.  **Update Mask:** Set the corresponding bit in the `LeafNode`'s `mValueMask` to mark the voxel as active [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VDBNode:
    def __init__(self):
        self.mChildMask = 0
        self.mValueMask = 0
        self.children = [None] * 8
        self.temporal_buffer = [0.0] * 512  # Standard leaf buffer size [G]

def vdb_random_insert(root_node, x, y, z, value):
    node = root_node
    for level in range(root_node.max_depth, 0, -1):
        shift = (level - 1) * 3
        idx = ((x >> shift) & 7) | ((y >> shift) & 7) << 3 | ((z >> shift) & 7) << 6
        if not (node.mChildMask & (1 << idx)):
            node.mChildMask |= (1 << idx)
            node.children[idx] = VDBNode()
        node = node.children[idx]
    local_idx = ((x & 7) | (y & 7) << 3 | (z & 7) << 6)
    node.temporal_buffer[local_idx] = value
    node.mValueMask |= (1 << local_idx)
```

**Parameters:**
*   **Temporal Buffer:** The specific buffer within the `LeafNode` where the value is stored [S1, unofficial]. Size not given in the sources [G].
*   **Bit Operations:** Standard bitwise AND, OR, and shift operations [G].

**Edge Cases and Pitfalls:**
*   **Dynamic Allocation Overhead:** Random insert is slower than random lookup due to dynamic node allocation [S1, unofficial].
*   **Amortization:** The overhead is amortized over multiple coherent insert operations, resulting in average constant-time complexity [S1, unofficial].
*   **Memory Footprint:** Nodes below the `RootNode` are allocated only on insert, keeping memory footprint low for sparse data [S1, unofficial].

## Subtopics

### [VDB Random Deletion](22410-vdb-random-deletion.md)
VDB Random Deletion is an algorithm for removing values from a VDB sparse voxel octree, designed for efficiency with dynamic data. It unsets bits in child and value masks and prunes empty nodes bottom-up. It differs from [VDB Random Insert](22375-vdb-random-insert.md) by traversing to locate the target and then clearing masks rather than setting them, followed by a bottom-up cleanup phase that [VDB Random Insert] does not perform.

## Operating characteristics
*   **Time Complexity:** Average time complexity is $O(1)$ due to amortization over coherent insert operations [S1, unofficial].
*   **Memory Complexity:** Low memory footprint for sparse volumetric data because nodes below the `RootNode` are allocated only on insert [S1, unofficial].
*   **Performance:** Slower than random lookup due to dynamic allocation overhead, but efficient for batch coherent inserts [S1, unofficial].
*   **Strengths:** Efficient for dynamic data updates and initialization; low memory usage for sparse data [S1, unofficial].
*   **Limitations:** Slower than lookup for single insertions; requires dynamic memory allocation [S1, unofficial].

## Background
VDB supports constant-time random access operations like lookup, insertion, and deletion [S1, unofficial]. The random insert operation is a core component of VDB's ability to handle dynamic topology changes, such as narrow band rebuilding for level sets [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
