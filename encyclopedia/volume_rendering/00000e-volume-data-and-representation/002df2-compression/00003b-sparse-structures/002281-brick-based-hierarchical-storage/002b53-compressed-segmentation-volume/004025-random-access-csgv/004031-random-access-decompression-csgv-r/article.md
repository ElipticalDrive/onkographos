# Random Access Decompression (CSGV-R)

Also called: no cache, voxel cache

## Overview
Random Access Decompression (CSGV-R) is a rendering mode for Compressed Segmentation Volumes that leverages the true random access capabilities of the CSGV-R compression format to decode voxel labels on demand without decoding entire bricks serially [S1]. It solves the memory overhead and latency issues inherent in the standard CSGV brick cache approach, allowing for immediate, artifact-free rendering in the first frame [S1]. Unlike sibling methods that rely on pre-decoded brick caches, CSGV-R offers three distinct access strategies: direct "no cache" access, a "voxel cache" using hash-based storage, and an optimized "voxel cache (es)" that incorporates an empty space bit vector to skip invisible labels [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A CSGV-R compressed volume dataset, a camera ray, and a target voxel coordinate $(x, y, z)$ [S1].
*   **Output:** The segmentation label (palette index) for the specified voxel [S1].

**Data Structures**
1.  **CSGV-R Structure:** The compressed volume data, including the wavelet matrix and operation list, stored in GPU memory [S1].
2.  **Voxel Hash Table:** A custom hash table using Cuckoo hashing to store recently decoded voxel labels [S1].
3.  **Empty Space Bit Vector:** An optional bit vector tracking which palette indices are currently visible or accessed, filled on-the-fly during rendering [S1].

**Algorithm Steps**
The decompression process for a single voxel access follows these steps [S1]:
1.  **Cache Check:** If a "voxel cache" or "voxel cache (es)" mode is active, check if the target voxel $(x, y, z)$ exists in the voxel hash table [S1]. If found, return the cached label to avoid re-decompression traversals [S1].
2.  **Empty Space Check (Optional):** If "voxel cache (es)" is active, check the empty space bit vector for the decoded label to skip invisible labels [S1].
3.  **Operation Chase:** Traverse the CSGV-R operation list sequentially from the start until a **palette operation** is encountered [S1].
4.  **Wavelet Traversal:** For the identified segment, traverse the wavelet matrix for the access [S1].
5.  **Palette Index Rank Query:** Perform the final palette index rank query to resolve the segmentation label [S1].
6.  **Cache Update:** If caching is enabled, insert the decoded label and its coordinates into the voxel hash table using the custom Cuckoo hashing scheme [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompress_voxel_csgv_r(volume_data, x, y, z, cache, empty_space_vector, cache_mode='no_cache'):
    """
    Decompress a single voxel from a CSGV-R compressed volume.
    """
    # Step 1: Check Voxel Cache
    if cache_mode in ('voxel_cache', 'voxel_cache_es'):
        if (x, y, z) in cache:
            return cache[(x, y, z)]

    # Step 2: Check Empty Space Vector (Optional)
    if cache_mode == 'voxel_cache_es' and empty_space_vector is not None:
        # Check if the decoded label is marked as invisible in the empty space bit vector [S1]
        if empty_space_vector.test(label_index):
            return 0  # BACKGROUND_LABEL

    # Step 3: Chase Operations to Palette Operation
    # Traverse the CSGV-R operation list sequentially until a palette operation is found [S1]
    palette_op = None
    for op in volume_data.operations:
        if op.type == 'PALETTE':
            palette_op = op
            break

    # Step 4: Traverse Wavelet Matrix
    # Traverse the wavelet matrix for the access [S1]
    # Standard wavelet matrix traversal logic [G]
    coeff = volume_data.wavelet_matrix.traverse(x, y, z)

    # Step 5: Palette Index Rank Query
    # Perform the final palette index rank query to resolve the segmentation label [S1]
    # Standard rank query implementation [G]
    label = palette_op.rank_query(coeff)

    # Step 6: Update Voxel Cache
    if cache_mode in ('voxel_cache', 'voxel_cache_es'):
        cache[(x, y, z)] = label
        if cache_mode == 'voxel_cache_es':
            # Mark label in empty space bit vector on-the-fly [S1]
            empty_space_vector.set(label, True)

    return label
```

**Parameters and Typical Values**
*   **Cache Size:** The voxel cache size can be chosen freely and does not need to fit all visible areas, unlike the fixed brick cache [S1].
*   **Empty Space Bit Vector:** Filled on-the-fly during rendering [S1].

**Edge Cases and Pitfalls**
*   **Performance Cost:** Direct "no cache" access incurs high performance costs due to multiple traversals of the operation list and wavelet matrix for each voxel [S1].
*   **Empty Space Vector Overhead:** For large datasets like H01, the empty space bit vector causes significant performance degradation due to many distant memory reads in the longer bit vector and the high cost of querying $2^3$ voxels in the finest and most expensive LOD, while common accesses are to coarser and faster accessible LODs [S1].
*   **Small Label Regions:** For datasets with small label regions and few stop bits (e.g., CELLS), frame times can almost double in "no cache" mode compared to cached modes [S1].

## Subtopics

### [Cooperative Decoding (CSGV-R)](10190-cooperative-decoding-csgv-r.md)
A GPU shader stage where a single wavefront cooperatively decompresses one brick, eliminating thread divergence and leveraging shared memory for the wavelet tree.

## Operating characteristics
**Time and Memory Complexity**
*   **Time Complexity:** Direct "no cache" access has high latency due to per-voxel traversal of operations and wavelet matrices [S1]. Caching reduces this significantly, with performance improvements up to a factor of 5 [S1].
*   **Memory Complexity:** "No cache" avoids the memory overhead of a brick cache, relying solely on the compressed volume and traversal state [S1]. "Voxel cache" uses memory proportional to the number of cached voxels [S1]. "Voxel cache (es)" adds memory for the empty space bit vector [S1].

**Measured Performance**
Performance is measured in milliseconds per frame (ms) for local shading on different datasets [S1]:

| Mode | CELLS | FIBER | H01 | AZBA |
| :--- | :--- | :--- | :--- | :--- |
| **No Cache** | 44.9 | 12.8 | 6.5 | 28.6 |
| **Voxel Cache** | 9.7 | 6.3 | 1.2 | 8.8 |
| **Voxel Cache (es)** | 6.1 | 7.1 | 75.8 | 8.1 |

*   **Scaling:** The voxel cache does not need to fit all visible areas, allowing for flexible scaling based on available memory [S1].
*   **Strengths:** Produces artifact-free images in the first frame, unlike CSGV which has latency [S1].
*   **Limitations:** "No cache" mode is slow [S1]. "Voxel cache (es)" can be significantly slower on large datasets like H01 due to memory access patterns [S1].

**When to Use**
*   Use "no cache" for direct access without memory overhead, accepting higher per-voxel latency [S1].
*   Use "voxel cache" for general cases to balance performance and memory, especially when label regions are small [S1].
*   Use "voxel cache (es)" for datasets with many invisible labels and moderate dimensions, but avoid for very large datasets like H01 where the bit vector overhead dominates [S1].

## Background
Random Access Decompression (CSGV-R) was introduced as part of the Compressed Segmentation Volume Random Access (CSGV-R) compression method, which allows random access to voxel labels without decoding the entire brick serially [S1]. It addresses the limitations of the original CSGV brick cache, which suffered from memory overhead and one-frame latency [S1]. The method was developed to enable interactive volume rendering of segmentation volumes with minimal preprocessing and immediate visual feedback [S1].

## Sources
[S1] Random Access Segmentation Volume Compression for Interactive Volume Rendering, https://doi.org/10.1111/cgf.70116, fetched 2026-10-28
