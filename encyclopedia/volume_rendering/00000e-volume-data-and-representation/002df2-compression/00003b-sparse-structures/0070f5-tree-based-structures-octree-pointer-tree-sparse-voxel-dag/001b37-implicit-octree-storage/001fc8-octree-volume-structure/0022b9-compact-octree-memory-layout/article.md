# Compact Octree Memory Layout

Also called: CNode Layout, Compact Voxel Storage

## Overview
Compact Octree Memory Layout is a memory layout for voxel octree nodes that packs validity and leaf status into bitmasks and uses relative pointers, with support for far pointers via a separate indirection entry to handle large address spaces [S1, unofficial]. It differs from standard pointer-based trees by using relative offsets and from flat grids by dynamically allocating space only for non-empty branches [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A logical octree structure where nodes may have 0 to 8 children [S1, unofficial].
*   **Output:** A linear memory buffer containing `CNode` structures [S1, unofficial].

**Data Structures:**
The core unit is the `CNode` structure [S1, unofficial]. It consists of three header fields totaling 32 bits (4 bytes): an 8-bit `valid_mask`, an 8-bit `leaf_mask`, and a 16-bit `child_ptr` per existing child [S1, unofficial].
1.  **`valid_mask` (8-bit):** A bitmask where bit $i$ (0–7) corresponds to child $i$ [S1, unofficial]. If bit $i$ is 1, the child exists (is not empty) [S1, unofficial]. If 0, the child is empty [S1, unofficial].
2.  **`leaf_mask` (8-bit):** A bitmask where bit $i$ corresponds to child $i$ [S1, unofficial]. If bit $i$ is 1, the child is a leaf node (has no further children) [S1, unofficial]. If 0, the child is an interior node [S1, unofficial].
3.  **`child_ptr` (16-bit relative offset):** Stored for each existing child (where `valid_mask` bit $i$ is 1) [S1, unofficial]. This is a relative offset from the current node's position to the child node [S1, unofficial].
    *   **Far Pointer Indirection:** If bit 15 of `child_ptr` is set, it indicates a "far pointer" [S1, unofficial]. The remaining 15 bits (masked value) serve as an index or offset to a separate "far entry" structure [S1, unofficial].
    *   **Far Entry:** A separate `CNode` entry containing a 32-bit `far_ptr` [S1, unofficial]. This `far_ptr` holds the actual absolute or relative offset to the target child node [S1, unofficial].

**Numbered Steps:**
1.  Initialize `valid_mask` and `leaf_mask` bitmasks based on child existence and leaf status [S1, unofficial].
2.  For each valid child, compute the 16-bit relative offset to the child node [S1, unofficial].
3.  If the relative offset exceeds 15 bits, set bit 15 of `child_ptr` and store the lower 15 bits as an index to a `FarEntry` [S1, unofficial].
4.  Populate the `FarEntry` with the 32-bit `far_ptr` containing the full target offset [S1, unofficial].
5.  Store the `CNode` and associated `FarEntry` structures sequentially in the linear buffer [S1, unofficial].

**Formulas:**
*   Far pointer threshold: $\text{SHORT\_PTR\_TOP} = 1 \ll 15$ [S1, unofficial].
*   Far pointer mask: $\text{FAR\_PTR\_MASK} = 0\text{x}7\text{FFF}$ [S1, unofficial].
*   Far pointer size threshold: $\text{LONG\_PTR\_TOP} = 1 \ll 32$ [S1, unofficial].

**Parameters:**
*   `_shortPtrTop`: $1 \ll 15$ (32768). Threshold for `child_ptr` to indicate a far pointer [S1, unofficial].
*   `_longPtrTop`: $1 \ll 32$. Threshold for `far_ptr` size [S1, unofficial].

**Pseudocode:**
The following pseudocode defines the layout and resolves child pointers [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
SHORT_PTR_TOP = 1 << 15
FAR_PTR_MASK = 0x7FFF

class CNode:
    valid_mask: int  # 8-bit bitmask
    leaf_mask: int   # 8-bit bitmask
    child_ptrs: list[int]  # 16-bit relative offsets, one per valid child

class FarEntry:
    far_ptr: int  # 32-bit actual offset

def resolve_child(node: CNode, child_bit: int, far_entries: list[FarEntry], current_idx: int) -> int:
    """Returns the buffer index of the child node."""
    if not (node.valid_mask >> child_bit) & 1:
        return -1  # Child does not exist
    ptr = node.child_ptrs[child_bit]
    if ptr & SHORT_PTR_TOP:
        far_idx = ptr & FAR_PTR_MASK
        target_offset = far_entries[far_idx].far_ptr
    else:
        target_offset = ptr
    # The evidence states far_ptr may be absolute or relative; relative addition is used here
    return current_idx + target_offset

# The build process is not specified in the sources.
```

**Edge Cases and Pitfalls:**
*   **Precision:** Relative offsets must fit within 15 bits for direct pointers [S1, unofficial]. Large trees require far pointers, increasing indirection overhead [S1, unofficial].
*   **Boundaries:** Empty children (bit 0 in `valid_mask`) do not consume `child_ptr` entries, saving space [S1, unofficial].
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
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Low memory footprint, supports large address spaces via far pointers, simple topology encoding [S1, unofficial].
*   **Limitations:** Far pointer indirection adds complexity and potential cache misses. Relative pointers require careful management of node positions in memory [G].
*   **When to Use:** Sparse voxel octrees with large empty regions, GPU-friendly storage (Residency Octree variant) [S1, unofficial][S2].
*   **When Not to Use:** Dense volumes where flat grids are more efficient, or when random access to arbitrary nodes is frequent without traversal [G].

## Background
The origin of the Compact Octree Memory Layout is not given in the sources [S1, unofficial]. It is designed to efficiently store sparse voxel octrees for volume rendering and ray tracing [S1, unofficial]. The layout uses relative pointers and bitmask topology to minimize address space overhead [S1, unofficial].

## Sources
[S1] skyfex/svo-workbench, https://github.com/skyfex/svo-workbench, fetched 2026-10-26 (unofficial)
[S2] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
[S3] GilesPenfold/MasterThesisSVO, https://github.com/GilesPenfold/MasterThesisSVO, fetched 2026-10-26 (unofficial)
[S4] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
