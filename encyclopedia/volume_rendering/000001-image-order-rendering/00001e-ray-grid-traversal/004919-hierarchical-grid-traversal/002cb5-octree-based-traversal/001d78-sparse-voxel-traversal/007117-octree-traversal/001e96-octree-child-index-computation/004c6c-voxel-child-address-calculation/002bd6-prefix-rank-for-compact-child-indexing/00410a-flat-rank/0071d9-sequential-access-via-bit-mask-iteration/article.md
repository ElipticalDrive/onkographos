# Sequential Access via Bit Mask Iteration

Also called: Bit Mask Iterator, Compact Mask Traversal

## Overview
Sequential Access via Bit Mask Iteration is an access pattern that iterates over active voxels or nodes by scanning the compact `mChildMask` and `mValueMask` bitmasks embedded in each node, outperforming random access for algorithms invariant to voxel sequence [S1, unofficial]. It solves the problem of high computational overhead in random access by exploiting the physical memory layout of sparse volume data, providing O(1) constant-time complexity for sequential lookups, inserts, and deletes [S1, unofficial]. It sets itself apart from [Flat Rank](10397-flat-rank.md) by operating directly on the node-level bitmasks of a hierarchical tree structure rather than on a flat rank vector, and from [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md) by not requiring an explicit inverse map or block-based thread launching, instead relying on direct mask traversal within the tree hierarchy [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pointer to a node (internal or leaf) containing embedded bitmasks (`mChildMask`, `mValueMask`), and a starting bit `offset` within the current mask [S1, unofficial].
*   **Output:** The linear bit offset of the next set bit (active child or value) in the mask, or an indication that no more bits are set [S1, unofficial].

**Data Structures:**
*   **Bitmasks (`mChildMask`, `mValueMask`):** Compact bit vectors embedded in each node. Each bit corresponds to one of the 8 children (for internal nodes) or one of the leaf voxels (for leaf nodes). The masks are stored as arrays of 32-bit integers (`uint32_t`) [S1, unofficial].
*   **DeBruijn Table (`DeBruijn`):** A static lookup table with 32 entries, mapping the unique upper five bits of a power-of-two result to its bit position [S1, unofficial].

**Algorithm Steps:**
1.  **Locate Mask:** Identify the appropriate bitmask (`mChildMask` for children, `mValueMask` for values) based on the traversal goal [S1, unofficial].
2.  **Initialize Index:** Calculate the 32-bit word index `n` and the bit offset `m` within that word from the global `offset` [S1, unofficial].
    *   $n = \text{offset} \gg 5$
    *   $m = \text{offset} \ \& \ 31$
3.  **Check Current Word:** Load the word `b = mMask[n]` [S1, unofficial].
4.  **Trivial Case:** If the bit at position `m` is set (`b & (1 << m)`), return `offset` immediately [S1, unofficial].
5.  **Mask Lower Bits:** Clear all bits below `m` in `b` to ignore previously visited positions: `b = b & (0xFFFFFFFF << m)` [S1, unofficial].
6.  **Find Next Non-Zero Word:** If `b` is zero, increment `n` and load the next word (`b = mMask[++n]`) until a non-zero word is found [S1, unofficial].
7.  **Isolate Lowest Set Bit:** For the found word `b`, isolate the lowest set bit using `b & -b` [S1, unofficial].
8.  **DeBruijn Lookup:** Multiply the isolated bit by the de Bruijn constant `0x077CB531` [S1, unofficial]. Shift the result right by 27 bits to extract the unique 5-bit index [S1, unofficial]. Use this index to look up the bit position in the `DeBruijn` table [S1, unofficial].
9.  **Compute Final Offset:** The final linear offset is `(n << 5) + DeBruijn[(b & -b) * 0x077CB531 >> 27]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Predefined constant and table
DEBRUIJN_CONSTANT = 0x077CB531
# Full 32-entry DeBruijn table for 0x077CB531
DEBRUIJN_TABLE = [0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4, 8, 
                  31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9]

def next_set_bit(mMask: list, offset: int) -> int:
    """
    Finds the linear offset of the next set bit in mMask starting from offset.
    mMask is a list of 32-bit integers representing the bit vector.
    Returns the new offset. Assumes a valid set bit exists within bounds.
    """
    n = offset >> 5       # Word index: offset // 32
    m = offset & 31       # Bit index within word: offset % 32
    
    b = mMask[n]
    
    # Trivial case: the current bit is set
    if b & (1 << m):
        return offset
    
    # Mask out lower bits (bits < m)
    b &= 0xFFFFFFFF << m
    
    # Find the next non-zero 32-bit word
    while b == 0:
        n += 1
        b = mMask[n]
        
    # Isolate lowest set bit: b & -b
    # Multiply by de Bruijn constant to map to unique 5-bit index
    # Shift right by 27 to get the index into the DeBruijn table
    bit_pos = DEBRUIJN_TABLE[(b & -b) * DEBRUIJN_CONSTANT >> 27]
    
    return (n << 5) + bit_pos
```

**Parameters:**
*   **DeBruijn Constant:** `0x077CB531` (hexadecimal representation of the 32-bit de Bruijn sequence) [S1, unofficial].
*   **DeBruijn Table:** Static table with 32 entries [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Branchless Execution:** The DeBruijn lookup computes the lowest bit position without branching (conditionals), which is critical for performance on modern CPUs and GPUs [S1, unofficial].
*   **Boundary Checks:** The implementation assumes that a set bit exists within the valid bounds of the mask. In practice, bounds checking must be added before accessing `mMask[n]` to prevent out-of-bounds memory access if the mask is exhausted [G].
*   **Precision:** The method relies on 32-bit integer arithmetic. The de Bruijn multiplication must be performed using unsigned 32-bit integers to ensure correct bit wrapping [S1, unofficial].

## Subtopics

### Direct Access Bit Masks
Direct Access Bit Masks are the underlying mechanism used by Sequential Access via Bit Mask Iteration. They are bit masks embedded in nodes providing fast, compact direct access to binary topology [S1, unofficial]. They are used for: (1) hierarchical topology encoding, (2) fast sequential iterators, (3) lossless compression, (4) boolean operations, and (5) topology dilation [S1, unofficial]. They set themselves apart from general bit vectors by being explicitly embedded in the node structure to enable cache-friendly sequential iteration and compact storage, rather than being separate data structures [S1, unofficial]. Choose this when implementing sparse volume structures that require both random and sequential access with minimal memory overhead [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Sequential Access:** O(1) constant-time complexity for lookup, insertion, and deletion [S1, unofficial].
*   **Random Access:** O(1) constant-time complexity [S1, unofficial].
*   **Comparison:** VDB achieves O(1) for both random and sequential access. In contrast, DT-Grid/H-RLE achieve O(1) for sequential access but O(log[topology]) for random lookup [S1, unofficial].

**Measured Performance:**
*   The compactness of the bitmasks makes them cache-friendly, as there is no need to load and search the much bigger direct access tables (`mInternalDAT` and `mLeafDAT`) [S1, unofficial].
*   Multiple entries (bits) can be processed simultaneously, further improving throughput [S1, unofficial].
*   Specific hardware benchmarks, resolution, and scene metrics are Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Extremely low computational overhead for sequential access; cache-friendly due to compact mask size; branchless bit position calculation; supports multiple levels of tree traversal by combining iterators [S1, unofficial].
*   **Limitations:** Requires the data to be invariant to the specific sequence of access (e.g., most time-dependent simulations like level set propagation or fluid advection) [S1, unofficial]. Not suitable for algorithms that require strict spatial locality or specific traversal orders not defined by the bit mask layout [S1, unofficial].

**When to Use:**
*   Use for dynamic sparse data structures applied to fluids, narrow-band level sets, and volumetric modeling where sequential iteration over active voxels/nodes is frequent [S1, unofficial].
*   Use when constant-time random and sequential access are both required [S1, unofficial].

**When Not to Use:**
*   Do not use if the algorithm requires strict lexicographic ordering of global coordinates $(x, y, z)$ that cannot be mapped to the bit mask layout [S1, unofficial].
*   Do not use if random access performance is significantly more critical than sequential access and the overhead of maintaining bitmasks is prohibitive [S1, unofficial].

## Background
**Origin:**
*   The method was introduced in the VDB (Voxel-Based Dynamic) framework, specifically in the paper "VDB: High-Resolution Sparse Volumes with Dynamic Topology" by Ken Museth [S1, unofficial].
*   The de Bruijn sequence technique for bit position calculation is attributed to Leiserson et al. [1998] [S1, unofficial].

**History and Development:**
*   VDB was developed to address the challenges of dynamic sparse data structures for fluids, narrow-band level sets, and volumetric modeling [S1, unofficial].
*   The explicit deployment of bit masks was a novel contribution, allowing for simultaneous support of hierarchical topology encoding, fast sequential iterators, lossless compression, boolean operations, and topology dilation [S1, unofficial].
*   The method was designed to outperform random access by exploiting the physical memory layout of the data, which is particularly beneficial for cache performance [S1, unofficial].

**Applications:**
*   Used in dynamic sparse data structures for fluids, narrow-band level sets, and volumetric modeling [S1, unofficial].
*   Essential for algorithms like topology dilation and boolean operations on sparse volumes [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
