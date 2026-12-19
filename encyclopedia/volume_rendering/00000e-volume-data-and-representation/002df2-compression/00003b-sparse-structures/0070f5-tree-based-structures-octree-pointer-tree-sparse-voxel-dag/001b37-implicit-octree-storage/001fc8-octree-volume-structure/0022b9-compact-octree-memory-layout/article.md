# Compact Octree Memory Layout

Also called: CNode Layout, Compact Voxel Storage

## Overview
Compact Octree Memory Layout is a memory-efficient storage format for sparse voxel octrees that packs node validity and leaf status into a compact 16-bit header while using relative pointers to minimize address space overhead [S1, unofficial]. It solves the problem of storing large, sparse 3D volumes without the memory bloat of full pointer arrays or the fragmentation of flat grids [S1, unofficial]. It differs from standard pointer-based trees by using relative offsets and from flat grids by dynamically allocating space only for non-empty branches [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A logical octree structure where nodes may have 0 to 8 children.
*   **Output:** A linear memory buffer containing `CNode` structures.

**Data Structures:**
The core unit is the `CNode` structure [S1, unofficial]. It consists of two 8-bit fields (total 2 bytes) for topology, followed by child pointer data [S1, unofficial].
1.  **`valid_mask` (8-bit):** A bitmask where bit $i$ (0–7) corresponds to child $i$ [S1, unofficial]. If bit $i$ is 1, the child exists (is not empty) [S1, unofficial]. If 0, the child is empty.
2.  **`leaf_mask` (8-bit):** A bitmask where bit $i$ corresponds to child $i$ [S1, unofficial]. If bit $i$ is 1, the child is a leaf node (has no further children) [S1, unofficial]. If 0, the child is an interior node.
3.  **`child_ptr` (16-bit relative offset):** Stored for each existing child (where `valid_mask` bit $i$ is 1) [S1, unofficial]. This is a signed or unsigned relative offset from the current node's position to the child node [S1, unofficial].
    *   **Far Pointer Indirection:** If bit 15 of `child_ptr` is set, it indicates a "far pointer" [S1, unofficial]. The remaining 15 bits (masked value) serve as an index or offset to a separate "far entry" structure [S1, unofficial].
    *   **Far Entry:** A separate `CNode` entry (or specific structure) containing a 32-bit `far_ptr` [S1, unofficial]. This `far_ptr` holds the actual absolute or large relative offset to the target child node [S1, unofficial].

**Parameters:**
*   `_shortPtrTop`: $1 \ll 15$ (32768). Threshold for `child_ptr` to indicate a far pointer [S1, unofficial].
*   `_longPtrTop`: $1 \ll 32$. Threshold for `far_ptr` size [S1, unofficial].

**Algorithm: Node Construction and Pointer Resolution**
The following pseudocode demonstrates how to construct the layout and resolve pointers [S1, unofficial]. It assumes a recursive build process where nodes are appended to a linear buffer [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
SHORT_PTR_TOP = 1 << 15
FAR_PTR_MASK = 0x7FFF

class CNode:
    def __init__(self):
        self.valid_mask = 0
        self.leaf_mask = 0
        self.child_ptrs = []

class FarEntry:
    def __init__(self, far_ptr):
        self.far_ptr = far_ptr

def build_octree(children, buffer, far_entries, index_map):
    """
    Recursively builds the compact octree layout.
    children: List of 8 child node references (None if empty).
    buffer: List of CNode objects representing the linear memory.
    far_entries: List of FarEntry objects for far pointers.
    index_map: Dict mapping logical node references to their buffer index.
    """
    current_index = len(buffer)
    index_map[id(children)] = current_index
    current_node = CNode()

    # 1. Populate masks and pointers
    for i in range(8):
        child = children[i]

        if child is not None:
            current_node.valid_mask |= (1 << i)

            if child.is_leaf:
                current_node.leaf_mask |= (1 << i)

            # Resolve child index from build order
            child_index = index_map.get(id(child), current_index + 1)
            relative_offset = child_index - current_index

            is_far = False
            ptr_value = 0

            if abs(relative_offset) >= SHORT_PTR_TOP:
                is_far = True
                far_entry_idx = len(far_entries)
                far_entries.append(FarEntry(relative_offset))
                ptr_value = far_entry_idx & FAR_PTR_MASK
            else:
                ptr_value = relative_offset & 0xFFFF

            if is_far:
                ptr_value |= SHORT_PTR_TOP

            current_node.child_ptrs.append(ptr_value)

    buffer.append(current_node)

    # 2. Recurse for interior nodes
    for i in range(8):
        if (current_node.valid_mask >> i) & 1:
            child = children[i]
            if not ((current_node.leaf_mask >> i) & 1):
                build_octree(child.children, buffer, far_entries, index_map)

def resolve_child(node, child_index, buffer, far_entries, current_node_idx):
    """
    Resolves a child node from the compact layout.
    """
    ptr = node.child_ptrs[child_index]
    is_far = (ptr & SHORT_PTR_TOP) != 0

    if is_far:
        far_entry_idx = ptr & FAR_PTR_MASK
        far_ptr = far_entries[far_entry_idx].far_ptr
        target_index = current_node_idx + far_ptr
        return buffer[target_index]
    else:
        target_index = current_node_idx + ptr
        return buffer[target_index]
```

**Edge Cases and Pitfalls:**
*   **Precision:** Relative offsets must fit within 15 bits for direct pointers [S1, unofficial]. Large trees require far pointers, increasing indirection overhead [S1, unofficial].
*   **Boundaries:** Empty children (bit 0 in `valid_mask`) do not consume `child_ptr` entries, saving space but requiring careful iteration to map bit index to pointer index [S1, unofficial].
*   **Degenerate Input:** Nodes with no children (leaves) have empty `child_ptrs` lists [S1, unofficial].

## Subtopics

### Residency Octree Data Layout
Implemented as a full, pointerless octree where each node consists of $m$ unsigned 32-bit integers, with $m$ being the number of channels [S2]. For each channel within a node, 16 bits track partially mapped resolutions, and 8 bits each store the minimum and maximum scalar values for the region [S2]. This layout is designed for GPU residency and mixed-resolution multi-volume rendering [S2].

### Octree Node Grouping & Serialization
Groups up to 8 child nodes into a single parent node record, storing a base offset (`m_ChildrenBase`) to the first child and relative offsets (`m_ChildrenOffset[8]`) for subsequent children [S3, unofficial]. Null children are marked with offset -1 [S3, unofficial]. The serialization iterates through children 0–7: if a child is not null, it sets the base offset for the first non-null child and writes relative offsets for others; null children get -1 [S3, unofficial]. The node record fields include `m_Data`, `m_ChildrenBase`, and `m_ChildrenOffset[8]` [S3, unofficial].

### Tree-Carried Dependencies (Shared Slab)
A compression technique exploiting hierarchical dependencies where child node representations depend on parent node state [S4]. Specifically, the AABB shared slab optimization stores only the split axis and two split plane positions (`slo`, `shi`) in interior nodes [S4]. Children inherit the four unchanged bounding planes by carrying parent bounds through traversal, updating only the split axis plane positions [S4]. The BVHt layout stores `slo`, `shi`, primitive offset `o`, axis, leaf flag, and primitive count `nprims` [S4]. This reduces redundant storage by avoiding explicit storage of all six bounding planes per child [S4].

### Implicit Indexing with Bit Stealing
A BVH layout technique where child pointers are stored implicitly using offsets relative to the current node index, stealing bits from padding or unused fields [S4]. For interior nodes, the right child offset is calculated as $c_{offset} = right_{index} - current_{index}$, while the left child is always $current_{index} + 1$ [S4]. For leaf nodes, the primitive array offset is $p_{offset} = append(data, nprims)$ [S4]. The BVH node layout includes `bounds_q` (quantized bounds), `nprims` (primitive count), and either `c_offset` (u28) for interior nodes or `p_offset` (u28) for leaf nodes [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Traversal is $O(N)$ where $N$ is the number of nodes visited, but pointer resolution may involve an extra indirection for far pointers [G].
*   **Memory Complexity:** Not given in the sources. Significantly reduced compared to full pointer trees. Each node uses 2 bytes for topology plus variable bytes for pointers. Far pointers add overhead for large address spaces [S1, unofficial].
*   **Performance:** Efficient for sparse volumes where many nodes are empty. The compact layout improves cache locality [G].
*   **Strengths:** Low memory footprint, supports large address spaces via far pointers, simple topology encoding [S1, unofficial].
*   **Limitations:** Far pointer indirection adds complexity and potential cache misses. Relative pointers require careful management of node positions in memory [G].
*   **When to Use:** Sparse voxel octrees with large empty regions, GPU-friendly storage (Residency Octree variant) [S1, unofficial][S2].
*   **When Not to Use:** Dense volumes where flat grids are more efficient, or when random access to arbitrary nodes is frequent without traversal [G].

## Background
The Compact Octree Memory Layout, also known as CNode Layout, originates from the `svo-workbench` project [S1, unofficial]. It is designed to efficiently store sparse voxel octrees for volume rendering and ray tracing [S1, unofficial]. The layout uses relative pointers and bitmask topology to minimize address space overhead [S1, unofficial].

## Sources
[S1] skyfex/svo-workbench, https://github.com/skyfex/svo-workbench, fetched 2026-10-26 (unofficial)
[S2] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
[S3] GilesPenfold/MasterThesisSVO, https://github.com/GilesPenfold/MasterThesisSVO, fetched 2026-10-26 (unofficial)
[S4] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
