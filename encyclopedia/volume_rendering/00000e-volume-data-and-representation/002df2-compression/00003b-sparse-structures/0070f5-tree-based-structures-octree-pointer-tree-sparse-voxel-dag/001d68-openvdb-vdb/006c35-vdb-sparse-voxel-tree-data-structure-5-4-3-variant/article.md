# VDB Sparse Voxel Tree Data Structure (5-4-3 Variant)

Also called: VDB 5-4-3 Tree, VDB 5-4-3 Tree Data Structure, VDB 5-4-3 Tree Structure, VDB 5-4-3 Variant, VDB sparse volume tree

## Overview
The VDB 5-4-3 variant is a hierarchical sparse voxel tree structure used to store volumetric data efficiently by omitting inactive regions [S1, unofficial]. It differs from dense grids by using a multi-level tree where only nodes containing active data are allocated, and from other sparse structures by its fixed 5-4-3 node dimension hierarchy which enables compact bitmask-based topology tracking [S1, unofficial]. It serves as the primary data structure for the OpenVDB library, balancing fast random access for modification with low memory overhead for sparse scenes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D position `p` (integer coordinates) and a voxel value `v` (typically 16-bit float) [S1, unofficial].
*   **Output:** The internal tree state updated to include the voxel at `p` with value `v` [S1, unofficial].

**Data Structures:**
The structure is rooted in a `VDB` struct containing a single field: `node_5` of type `Node_5` [S1, unofficial].

1.  **Node_5 (Top-Level Node):**
    *   `mask`: An array of 512 `u64` values (64-bit integers) [S1, unofficial]. Each bit corresponds to a potential `Node_4` child [S1, unofficial]. Total bits = $512 \times 64 = 32,768$ [S1, unofficial].
    *   `nodes_4`: A map from `u32` (bit index) to `Node_4` pointers [S1, unofficial].

2.  **Node_4 (Intermediate Node):**
    *   `mask`: An array of 64 `u64` values [S1, unofficial]. Each bit corresponds to a potential `Node_3` child [S1, unofficial]. Total bits = $64 \times 64 = 4,096$ [S1, unofficial].
    *   `nodes_3`: A map from `u32` (bit index) to `Node_3` pointers [S1, unofficial].

3.  **Node_3 (Leaf Node):**
    *   `mask`: An array of 8 `u64` values [S1, unofficial]. Each bit corresponds to a potential voxel (0-node) child [S1, unofficial]. Total bits = $8 \times 64 = 512$ [S1, unofficial].
    *   `data`: An array of 512 `f16` values (16-bit floats) [S1, unofficial]. Stores the actual voxel values [S1, unofficial].

**Node Dimensions and Coverage:**
*   **5-node:** `log2dim` = 5 [S1, unofficial]. Spans $4096 \times 4096 \times 4096$ voxels (68,719,476,736 voxels) [S1, unofficial].
*   **4-node:** `log2dim` = 4 [S1, unofficial]. Spans $128 \times 128 \times 128$ voxels (2,097,152 voxels) [S1, unofficial].
*   **3-node:** `log2dim` = 3 [S1, unofficial]. Spans $8 \times 8 \times 8$ voxels (512 voxels) [S1, unofficial].
*   **Voxel (0-node):** Spans $1 \times 1 \times 1$ voxel [S1, unofficial].
*   Dimension formula: $\text{dim} = 1 \ll \text{log2dim}$ [S1, unofficial].

**Bit Index Formulas:**
To locate a child node or voxel within a parent, a 3D coordinate relative to the parent's origin is converted into a linear bit index [S1, unofficial]. The relative coordinates are derived by masking the global position `p` and shifting [S1, unofficial].

1.  **4-node child of a 5-node:**
    *   Relative position: `p_rel = p & (4096 - 1)` [S1, unofficial].
    *   3D index: `idx_3d.x = p_rel.x >> 7`, `idx_3d.y = p_rel.y >> 7`, `idx_3d.z = p_rel.z >> 7` [S1, unofficial].
    *   Bit Index: `idx = idx_3d.z | (idx_3d.y << 5) | (idx_3d.x << 10)` [S1, unofficial].

2.  **3-node child of a 4-node:**
    *   Relative position: `p_rel = p & (128 - 1)` [S1, unofficial].
    *   3D index: `idx_3d.x = p_rel.x >> 3`, `idx_3d.y = p_rel.y >> 3`, `idx_3d.z = p_rel.z >> 3` [S1, unofficial].
    *   Bit Index: `idx = idx_3d.z | (idx_3d.y << 4) | (idx_3d.x << 8)` [S1, unofficial].

3.  **Voxel (0-node) child of a 3-node:**
    *   Relative position: `p_rel = p & (8 - 1)` [S1, unofficial].
    *   3D index: `idx_3d.x = p_rel.x >> 0`, `idx_3d.y = p_rel.y >> 0`, `idx_3d.z = p_rel.z >> 0` [S1, unofficial].
    *   Bit Index: `idx = idx_3d.z | (idx_3d.y << 3) | (idx_3d.x << 6)` [S1, unofficial].

**Algorithm: Set Voxel**
To set a voxel at position `p` with value `v`: [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def count_trailing_zeros(n):
    """Returns the number of trailing zero bits in n."""
    if n == 0:
        return 0
    return (n & -n).bit_length() - 1

def get_bit_index_4(p):
    p_rel = (p[0] & 4095, p[1] & 4095, p[2] & 4095)
    x, y, z = p_rel[0] >> 7, p_rel[1] >> 7, p_rel[2] >> 7
    return z | (y << 5) | (x << 10)

def get_bit_index_3(p):
    p_rel = (p[0] & 127, p[1] & 127, p[2] & 127)
    x, y, z = p_rel[0] >> 3, p_rel[1] >> 3, p_rel[2] >> 3
    return z | (y << 4) | (x << 8)

def get_bit_index_0(p):
    p_rel = (p[0] & 7, p[1] & 7, p[2] & 7)
    x, y, z = p_rel[0], p_rel[1], p_rel[2]
    return z | (y << 3) | (x << 6)

def set_voxel(vdb, p, v):
    bit_index_4 = get_bit_index_4(p)
    bit_index_3 = get_bit_index_3(p)
    bit_index_0 = get_bit_index_0(p)
    node_5 = vdb.node_5
    if bit_index_4 not in node_5.nodes_4:
        node_5.nodes_4[bit_index_4] = Node_4()
    node_4 = node_5.nodes_4[bit_index_4]
    if bit_index_3 not in node_4.nodes_3:
        node_4.nodes_3[bit_index_3] = Node_3()
    node_3 = node_4.nodes_3[bit_index_3]
    node_5.mask[bit_index_4 >> 6] |= (1 << (bit_index_4 & 63))
    node_4.mask[bit_index_3 >> 6] |= (1 << (bit_index_3 & 63))
    node_3.mask[bit_index_0 >> 6] |= (1 << (bit_index_0 & 63))
    node_3.data[bit_index_0] = v
```

**Algorithm: Iterate Tree**
To traverse the tree depth-first, iterate through the mask words of each node [S1, unofficial]. For each set bit, retrieve the child from the map and recurse [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterate_node_5(node_5):
    for word_index, word in enumerate(node_5.mask):
        temp_word = word
        while temp_word != 0:
            bit_offset = count_trailing_zeros(temp_word)
            bit_index = (word_index * 64) + bit_offset
            node_4 = node_5.nodes_4[bit_index]
            assert node_4 is not None, "Mask bit set but child missing in map"
            iterate_node_4(node_4)
            temp_word &= (temp_word - 1)

def iterate_node_4(node_4):
    for word_index, word in enumerate(node_4.mask):
        temp_word = word
        while temp_word != 0:
            bit_offset = count_trailing_zeros(temp_word)
            bit_index = (word_index * 64) + bit_offset
            node_3 = node_4.nodes_3[bit_index]
            assert node_3 is not None, "Mask bit set but child missing in map"
            process_node_3(node_3)
            temp_word &= (temp_word - 1)

def process_node_3(node_3):
    for word_index, word in enumerate(node_3.mask):
        temp_word = word
        while temp_word != 0:
            bit_offset = count_trailing_zeros(temp_word)
            bit_index = (word_index * 64) + bit_offset
            value = node_3.data[bit_index]
            # Process value...
            temp_word &= (temp_word - 1)
```

**Parameters:**
*   **Variant:** 5-4-3 [S1, unofficial]. Defines the hierarchy levels [S1, unofficial].
*   **Voxel Data Type:** Typically 16-bit floating point numbers (half precision), though the structure supports arbitrary types [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Node Overlap:** Top-level nodes (5-nodes) must be non-overlapping [S1, unofficial]. Overlapping behavior is undefined and undesirable [S1, unofficial].
*   **Mask-Map Consistency:** The mask bits must strictly correspond to the keys present in the child map [S1, unofficial]. If a mask bit is set, the corresponding child node must exist in the map [S1, unofficial]. Iteration code should assert this consistency [S1, unofficial].
*   **Precision:** Bit shifting operations assume integer coordinates [G]. Floating point positions must be converted to integer grid coordinates before indexing [G].

## Subtopics

### [VDB Child Mask Encoding](21042-vdb-child-mask-encoding.md)
A bit-vector mechanism used within the OpenVDB sparse voxel tree to indicate the existence of child nodes. It solves the problem of sparse storage by allowing a parent node to omit children that contain no data, storing only a bitmask to define the tree topology and the sorted order of the remaining children. It is distinct from the Value Mask, which encodes data uniformity (tiles) rather than structural presence.

## Operating characteristics
*   **Time Complexity:** Access and modification are $O(1)$ relative to tree depth, which is fixed at three levels (5-node → 4-node → 3-node) [S1, unofficial]. Iteration visits only active nodes and voxels, skipping inactive regions via the mask [S1, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of active nodes, and inactive regions consume no memory beyond the root structure [S1, unofficial]. Fixed overhead per node: 5-node uses $512 \times 8$ bytes for the mask, 4-node uses $64 \times 8$ bytes for the mask, and 3-node uses $8 \times 8$ bytes for the mask plus $512 \times 2$ bytes for data [S1, unofficial].
*   **Strengths:** Fast random access for modifications, compact storage for sparse data, and fixed depth simplifies traversal logic [S1, unofficial].
*   **Limitations:** Map overhead increases for nodes with few children, the structure is not suitable for dense volumes without significant overhead, and the fixed hierarchy limits flexibility in node sizes [S1, unofficial].

## Background
The VDB format is a hierarchical tree structure for storing sparse volumetric data, where space is divided into axis-aligned, regularly spaced cubic regions [S1, unofficial]. The 5-4-3 variant is the most commonly used configuration in practice, despite the underlying C++ template system allowing for customization [S1, unofficial]. The structure allows users to insert, modify, and remove voxels from three-dimensional grids and write them to a file or a more generic stream abstraction [S1, unofficial].

## Sources
[S1] JangaFX - Insight: VDB, a deep dive, https://jangafx.com/insights/vdb-a-deep-dive, fetched 2026-10-27 (unofficial)
