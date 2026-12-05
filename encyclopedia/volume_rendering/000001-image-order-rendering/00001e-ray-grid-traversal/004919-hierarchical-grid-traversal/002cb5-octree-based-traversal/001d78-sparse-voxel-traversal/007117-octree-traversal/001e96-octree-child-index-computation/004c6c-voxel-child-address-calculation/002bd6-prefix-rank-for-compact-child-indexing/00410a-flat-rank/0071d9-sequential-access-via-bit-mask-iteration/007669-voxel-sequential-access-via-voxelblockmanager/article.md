# Voxel-Sequential Access via VoxelBlockManager

Also called: Voxel Block Manager, Voxel-Sequential Access Paradigm, Voxel-sequential Processing, VoxelBlockManager (VBM) Access

## Overview
Voxel-Sequential Access via VoxelBlockManager (VBM) is a data traversal paradigm optimized for stencil and streaming operations on GPUs, which streams active voxels as a flat linear sequence to minimize or eliminate tree traversal overhead [S1, unofficial]. It solves the problem of thread divergence and load imbalance inherent in assigning thread blocks to leaf nodes when many voxels are inactive, and the cache miss overhead of Accessor objects [S1, unofficial]. It sets itself apart from [Sequential Access via Bit Mask Iteration](22343-sequential-access-via-bit-mask-iteration.md) by providing an explicit inverse map from sequential active-voxel index to tree position, allowing kernels to launch one thread block per VBM block rather than per leaf, thereby maintaining performance regardless of leaf occupancy [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A NanoVDB Index-Grid defining the forward map from Cartesian coordinates to sequential active-voxel indices; a block width parameter $B \ge 64$ (typically a multiple of 64, e.g., 128 or 256) [S1, unofficial].
*   **Output:** Two shared memory arrays per thread block: `leafIndex[]` (index of the leaf containing each thread's active voxel) and `voxelOffset[]` (local Cartesian offset within the leaf, encoded as `uint16_t` in octal form, three bits per axis) [S1, unofficial].

**Data Structures:**
The VoxelBlockManager (VBM) partitions the sequence of active voxels into aligned intervals of size $B$, called VBM blocks [S1, unofficial]. For each block, the VBM stores:
1.  `firstLeafID`: A `uint32_t` storing the index of the leaf node containing the block's first active voxel [S1, unofficial].
2.  `jumpMap`: An array of `uint64_t` words, with $B/64$ words per block. It contains one bit per active voxel. Bit $i$ ($i > 0$) is set if the active voxel at intra-block position $i$ is the first active voxel of a new leaf node [S1, unofficial].

The storage footprint is at most 1.5 bits per active voxel, independent of grid size, payload type, or leaf occupancy [S1, unofficial].

**Invariants:**
The VBM mandates two invariants, de facto enforced by NanoVDB tools generating Index-Grids:
1.  No leaf nodes have zero active voxels [S1, unofficial].
2.  Active voxel indexing is contiguous across leaf nodes: if $i$ is the index of the last active voxel in leaf node $j$, the first active voxel in leaf node $j+1$ has index $i+1$ [S1, unofficial].

**Initialization:**
The `firstLeafID` and `jumpMap` arrays are computed in parallel [S1, unofficial]:
1.  For each leaf, identify all overlapping VBM blocks [S1, unofficial].
2.  For blocks overlapping a strict prefix of the leaf's voxel interval, mark the leaf's starting position in their `jumpMap` via `atomicOr` [S1, unofficial].
3.  For blocks beginning inside the leaf, set `firstLeafID` to the leaf's index [S1, unofficial].
Construction cost is typically sub-millisecond for Index-Grids with up to $10^7$ active voxels [S1, unofficial].

**Kernel Launch and Decoding:**
A kernel using the VBM is launched with one $B$-thread CUDA block per VBM block [S1, unofficial]. The decoding process operates as follows [S1, unofficial]:

1.  **Metadata Load:** Each thread block loads its `firstLeafID` and `jumpMap` row [S1, unofficial].
2.  **Leaf Count:** Calculate the number of leaf nodes overlapping the current block as the bit population count (`popcnt`) of the `jumpMap` plus one [S1, unofficial].
3.  **Voxel Probing:** For each such leaf, visit all 512 ($8^3$) voxels in parallel [S1, unofficial]. Probe if each voxel is active and get its linear index using `popcnt` instructions on the underlying bitmasks [S1, unofficial].
4.  **Shared Memory Update:** Active voxels update the corresponding entries of `leafIndex` and `voxelOffset` in shared memory [S1, unofficial]. The `voxelOffset` is encoded as a `uint16_t` in octal form (three bits per axis) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vbm_decode_block(jump_map, first_leaf_id, leaf_active_masks, leaf_origins):
    """
    Simulates the VBM decoding step executed by a single thread block.
    jump_map: list of uint64_t integers representing the block's jump map.
    first_leaf_id: index of the leaf containing the block's first active voxel.
    leaf_active_masks: list of 512-bit integers, one per overlapping leaf.
    leaf_origins: list of (x, y, z) tuples for each overlapping leaf.
    Returns: leaf_index list, voxel_offset list.
    """
    # 1. Metadata Load & 2. Leaf Count
    # Combine jump_map words into a single integer for population count
    jump_bits = sum(w << (64 * i) for i, w in enumerate(jump_map))
    num_leaves = jump_bits.bit_count() + 1

    leaf_index = []
    voxel_offset = []

    # 3. Voxel Probing & 4. Shared Memory Update
    # Iterate over each overlapping leaf (simulates parallel leaf processing)
    for leaf_offset in range(num_leaves):
        leaf_bm = leaf_active_masks[leaf_offset]
        origin = leaf_origins[leaf_offset]

        # Visit all 512 (8^3) voxels in parallel
        for local_idx in range(512):
            # Probe if active
            if (leaf_bm >> local_idx) & 1:
                # Get linear index using popcnt instructions on the underlying bitmasks
                linear_rank = leaf_bm.bit_count()

                # Compute local Cartesian offset within leaf
                x = local_idx % 8
                y = (local_idx // 8) % 8
                z = local_idx // 64

                # Encode local_offset as uint16_t in octal form (three bits per axis)
                encoded_offset = (z << 6) | (y << 3) | x

                leaf_index.append(first_leaf_id + leaf_offset)
                voxel_offset.append(encoded_offset)

    return leaf_index, voxel_offset
```

**Parameters:**
*   Block width $B \ge 64$, taken to be a multiple of 64. Typically $B=128$ or $B=256$ on GPU to match thread block size [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Extreme Sparsity:** For extreme leaf-level sparsity (>95% inactive voxels per leaf node), the cost of decoding may exceed that of accessing sidecar values [S1, unofficial].
*   **Invariant Violations:** If leaf nodes have zero active voxels or active voxel indexing is not contiguous across leaf nodes, the VBM decoding logic will fail. These must be enforced as invariants [S1, unofficial].

## Subtopics

### [Voxel-sequential VBM dispatch](23501-voxel-sequential-vbm-dispatch.md)
Voxel-sequential VBM dispatch is a GPU parallelism strategy where each active voxel is mapped to a single thread, independent of leaf occupancy. It solves the problem of efficiently processing sparse voxel data with low occupancy, such as Euclidean Signed Distance Field (ESDF) sweeps, by leveraging the linear iteration order defined by the VoxelBlockManager. It sets itself apart from per-leaf-slot dispatch by maintaining performance regardless of how many active voxels reside in a leaf node, making it superior for stencil-based operations where occupancy is sparse.

## Operating characteristics
**Time and Memory Complexity:**
*   **Storage Footprint:** At most 1.5 bits per active voxel, independent of grid size, payload type, or leaf occupancy [S1, unofficial].
*   **Construction Cost:** Sub-millisecond for Index-Grids with up to $10^7$ active voxels [S1, unofficial].
*   **Kernel Overhead:** For all but the most extreme leaf-level sparsity (>95% inactive voxels per leaf node), the cost of decoding is substantially lower than that of accessing the sidecar values themselves [S1, unofficial].

**Measured Performance:**
*   The VBM eliminates tree traversal entirely for sequential access, absorbing the cost via enhanced regularity and warp-synchronous operation [S1, unofficial].
*   It outperforms Accessor objects (standard VDB paradigm) which act as software caches hiding tree traversal cost but suffer from thread divergence on cache misses [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Optimized for stencil and streaming operations; minimizes thread divergence and load imbalance; low storage footprint; no global memory traffic during decoding [S1, unofficial].
*   **Limitations:** Performance degrades with extreme leaf-level sparsity (>95% inactive voxels); requires strict invariants regarding leaf occupancy and index contiguity [S1, unofficial].

**When to Use:**
*   Use for stencil-based operations and streaming on GPUs where active voxels are sparse but not extremely so (<95% inactive per leaf) [S1, unofficial].
*   Use when thread divergence and cache miss overhead of Accessor objects are bottlenecks [S1, unofficial].

**When Not to Use:**
*   Do not use for random access tasks like ray-tracing or collision detection, where Accessor objects or NanoVDB's linearized memory layout are more appropriate [S1, unofficial].
*   Do not use if leaf-level sparsity exceeds 95%, as decoding cost may outweigh benefits [S1, unofficial].

## Background
The VoxelBlockManager (VBM) was introduced as part of the NanoVDB ecosystem to facilitate the transition of VDB grids to GPU [S1, unofficial]. Originally, the VDB ecosystem (e.g., OpenVDB) was conceived for the CPU, relying on fine-grained heap allocation and pointer-heavy nodes, accelerated by ValueAccessor objects [S1, unofficial]. This design is not a natural fit for the massively parallel, throughput-oriented architecture of the GPU [S1, unofficial]. NanoVDB [Museth 2021] was introduced to facilitate this transition, adopting a linearized memory layout with relative addressing [S1, unofficial]. The VBM was specifically designed to support voxel-sequential access, addressing the limitations of random access paradigms on GPU architectures [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
