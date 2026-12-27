# IndexGrid

Also called: Dynamic GPU sparse grids, Index-grid topology, IndexGrid VDB, Per-voxel index allocation, Sparse IndexGrid, VDB index grid

## Overview
IndexGrid is a sparse data structure derived from NanoVDB [S1][S2, unofficial] that separates topology (sparsity pattern) from values (features) to aggressively accelerate stencil-centric operations like convolution while serving as an effective acceleration structure for ray marching [S1]. Unlike standard VDB implementations where data and topology are mixed, IndexGrid stores an integer index into an auxiliary linear storage ("sidecar") for each active voxel, allowing a single topology grid to be reused with multiple data types and reducing memory footprint by excluding inactive background values from leaf nodes [S1][S2, unofficial]. It sets itself apart from hash-table-based sparse grids by preserving spatial coherence for efficient sampling and ray tracing, and from block-hash allocators (like nvblox) by allocating exactly the observed active voxels rather than fixed blocks, avoiding fixed per-block overhead [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D integer coordinates $(i, j, k)$ of a voxel.
*   **Output:** An integer index into an external linear array (sidecar). If the voxel is inactive (background), the output is a unique background index (typically 0) [S1].

**Data Structures:**
The core unit is the `LeafNode`, which encodes the occupancy of a dense $8^3 = 512$ voxel block. The layout is fixed and compact:
*   `uint64_t mOffset`: The starting offset in the external value array for the first active voxel in this leaf [S1].
*   `uint64_t mPrefixSum`: A packed prefix sum of active voxel counts from preceding 64-bit words in the bitmask [S1].
*   `uint64_t mBitMask[8]`: An array of 8 64-bit words representing the occupancy of the 512 dense leaf voxels. Total size: 80 bytes [S1].

**Algorithm:**
To compute the index for coordinates $(i, j, k)$:

1.  **Calculate Linear Index:** Compute the linear index $m$ inside the leaf node from coordinates. The leaf node uses a local coordinate system where $i, j, k \in \{0, \dots, 7\}$.
    $$ m = (i \ \& \ 7) \ll 6 \ | \ (j \ \& \ 7) \ll 3 \ | \ (k \ \& \ 7) $$
    This maps the 3D coordinate to a value in $\{0, \dots, 511\}$ [S1].

2.  **Determine Word Index:** Determine which 64-bit word $n$ in `mBitMask` contains the bit for $m$.
    $$ n = m \gg 6 $$
    Here, $n \in \{0, \dots, 7\}$ [S1].

3.  **Create Mask:** Create a mask for the specific bit position within the word.
    $$ \text{mask} = 1 \ll (m \ \& \ 63) $$

4.  **Check Activity:** If the bit is not set in the word, the voxel is inactive.
    ```python
    w = mBitMask[n]
    if (w & mask) == 0:
        return 0  # Background index
    ```
    [S1]

5.  **Compute Prefix Sum:** If active, extract the prefix sum of active values from preceding words. The `mPrefixSum` field stores the cumulative count of active bits in the first 7 words (excluding the last word, which is handled separately). The extraction involves shifting and masking:
    $$ \text{sum} = (n > 0) ? (mPrefixSum \gg (9 \times n)) \ \& \ 511 : 0 $$
    This retrieves the count of active voxels in words $0$ to $n-1$ [S1].

6.  **Count Preceding Bits:** Count the number of active bits preceding the current bit within the current word $w$. This is done using a population count (`countOn`) on the bits lower than the current mask.
    $$ \text{count} = \text{countOn}(w \ \& \ (\text{mask} - 1)) $$
    [S1]

7.  **Return Final Index:** Combine the offset, prefix sum, and local count.
    $$ \text{index} = \text{sum} + mOffset + \text{count} $$
    [S1]

**Node Offsets:**
For traversal in upper and lower nodes, offsets are computed as follows [S1]:
*   **Lower Node (Leaf Node Level):** Computes offset for $8^3$ leaf nodes within a parent block.
    ```python
    def lower_off(i, j, k):
        # i, j, k are global coordinates
        # Map to 0-15 range for the 16x16x16 leaf grid
        a = lambda n: (n & 127) >> 3
        return (a(i) << 8) | (a(j) << 4) | a(k)
    ```
    Result range: $0$ to $16^3 - 1$ [S1].
*   **Upper Node:** Computes offset for $128^3$ upper nodes.
    ```python
    def upper_off(i, j, k):
        # Map to 0-31 range for the 32x32x32 upper grid
        a = lambda n: (n & 4095) >> 7
        return (a(i) << 10) | (a(j) << 5) | a(k)
    ```
    Result range: $0$ to $32^3 - 1$ [S1].

**Parameters:**
*   **Leaf Node Size:** $8^3 = 512$ voxels [S1].
*   **Bitmask Size:** 8 64-bit words [S1].
*   **Typical Occupancy:** For grids with ~50% leaf-level occupancy, storage footprint is typically less than 2 bits/voxel [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Read-Only:** In the fVDB framework, IndexGrids remain a read-only structure after initialization [S2, unofficial]. Dynamic topology updates require external operators or newer implementations not fully detailed in the base IndexGrid definition [S2, unofficial].
*   **Background Index:** Inactive voxels always return 0 (or a defined background index), which must be handled by the sidecar access logic to avoid out-of-bounds or incorrect data retrieval [S1].

## Subtopics

### GridBatch
A class in fVDB representing a set of NanoVDB index grids (one per item in a batch), stored as a contiguous block of IndexGrids with metadata for quick access [S1]. Internally, it is a contiguous block of NanoVDB IndexGrids stored one after the other with metadata to quickly access any grid in the batch [S1]. It is used to represent a minibatch of sparse voxel grids in fVDB, enabling operations on jagged arrays of data where grids may have different numbers of voxels [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time Complexity:** Scales linearly with the count of voxels actually stored in the truncation shell, rather than a fixed per-frame block overhead [S2, unofficial]. Access is $O(1)$ amortized due to the fixed-depth, shallow VDB tree [S1].
*   **Memory Complexity:** Scales with the active voxel count, avoiding fixed per-block overhead [S2, unofficial]. Peak memory usage equals steady-state memory usage because it allocates exactly the observed/active voxels using a per-voxel index, avoiding fixed block padding and doubling rebuilds [S2, unofficial].

**Measured Performance:**
*   **Memory Efficiency:** IndexGrid leaf node is 80 bytes vs >4KB in standard NanoVDB LeafNode (50x reduction) [S1].
*   **KITTI Occupancy 1.5 cm:** 10.6 GB vs nvblox 36.9 GB (3.5× smaller) [S2, unofficial].
*   **KITTI Occupancy 1 cm:** nvblox OOM, IndexGrid 19.8 GB [S2, unofficial].
*   **Mai City 1 cm:** 45.9 GB GPU memory (nvblox OOM at 5 cm) [S2, unofficial].
*   **KITTI seq 05 5 cm:** 33.3 GB / 726 M voxels [S2, unofficial].
*   **KITTI seq 02 3 cm:** 27.7 GB / 1.20 B active voxels [S2, unofficial].
*   **KITTI seq 00 2 cm:** 38.6 GB / 1.67 B active voxels [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Preserves spatial coherence for efficient sampling/ray tracing unlike hash tables [S1]. Enables $O(1)$ amortized reads/writes unlike deep octrees [S1]. Reuses topology for multiple data types, reducing memory footprint [S1]. Allocates exactly active voxels, avoiding waste in sparse regions [S2, unofficial].
*   **Limitations:** Read-only after initialization in fVDB [S2, unofficial]. Per-voxel index has a larger footprint than block-hash allocators when blocks are nearly full (dense occupancy) [S2, unofficial].

**When to Use:**
Use for sparse 3D tensors in deep learning tasks (convolution, pooling, attention, ray-tracing, meshing) where spatial coherence is needed and memory efficiency for sparse data is critical [S1]. Avoid when frequent dynamic topology updates are required without rebuilding, or when occupancy is extremely dense (near 100%) where block-hash allocators might amortize overhead better [S2, unofficial].

## Background
IndexGrid was introduced by Williams et al. in 2024 as part of the fVDB framework [S1][S2, unofficial]. It is derived from NanoVDB [Museth 2021] and designed to address the limitations of hash tables and octrees in sparse 3D learning frameworks [S1]. Hash tables lack spatial coherence, making them inefficient for ray tracing and sampling, while octrees suffer from $O(\log n)$ access times and can grow deep at high resolutions [S1]. Standard VDB mixes data and topology, complicating code for arbitrary ML features and wasting memory when topology is shared [S1]. IndexGrid solves this by separating topology from values, using a fixed-depth shallow VDB tree for $O(1)$ access and a sidecar for data storage [S1]. It is used as the core data structure in fVDB for processing sparse 3D tensors [S1].

## Sources
[S1] fVDB: A Deep-Learning Framework for Sparse, Large-Scale, and High-Performance Spatial Intelligence, https://research.nvidia.com/labs/prl/publication/williams2024fvdb/, fetched 2026-10-30
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
