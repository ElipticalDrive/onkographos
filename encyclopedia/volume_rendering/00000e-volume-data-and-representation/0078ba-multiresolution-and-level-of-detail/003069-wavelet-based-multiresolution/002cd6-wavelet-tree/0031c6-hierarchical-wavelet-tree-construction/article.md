# Hierarchical Wavelet Tree Construction

Also called: Bottom-up Blockwise Wavelet Transform and Compression, Bottom-up blockwise wavelet transform, Multiresolution wavelet tree construction, Wavelet Tree Construction

## Overview
Hierarchical Wavelet Tree Construction is a bottom-up blockwise wavelet transform and compression scheme used to construct a multiresolution wavelet tree for 3D volume data [S1, S2]. It solves the problem of managing large volumetric datasets by enabling parallel rendering of selected data blocks at various levels of detail [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset [S1, S2].
*   **Output:** A hierarchical wavelet tree structure where each node contains a low-pass filtered subblock, compressed wavelet coefficients, and an associated error metric [S1, S2].

**Data Structures:**
Each node $S$ in the tree stores:
1.  **Low-pass subblock:** A 3D array of size $n/8$ voxels [S1, S2].
2.  **Wavelet coefficients:** A 3D array of size $7n/8$ voxels [S1, S2].
3.  **Compression stream:** A bit stream containing the compressed wavelet coefficients [S1, S2].
4.  **Error metric:** A scalar value representing the Mean Square Error (MSE) between the low-resolution data block $B$ and the corresponding raw data in subvolume $V$ [S1].

**Parameters:**
*   $n$: The number of voxels in a raw volume block. Assumed to be $n = 2^i \times 2^j \times 2^k$ for integers $i, j, k > 0$ [S1, S2].
*   Threshold: A user-provided scalar value used to prune insignificant wavelet coefficients [S1, S2].

**Steps:**
1.  **Block Subdivision:** Subdivide the original 3D data into raw volume blocks [S1, S2]. Each block contains $n$ voxels [S1, S2]. These blocks form the leaf nodes of the wavelet tree [S1, S2].
2.  **Leaf Transform:** Perform a 3D wavelet transform on each leaf block [S1, S2]. This produces a low-pass filtered subblock of size $n/8$ and wavelet coefficients of size $7n/8$ [S1, S2].
3.  **Parent Aggregation:** Collect the low-pass filtered subblocks from eight adjacent leaf nodes in the wavelet tree [S1, S2]. Group these eight subblocks into a single block of $n$ voxels [S1, S2]. This new block becomes the low-resolution data block associated with the parent node in the next level of the wavelet hierarchy [S1, S2].
4.  **Recursive Construction:** Recursively apply steps 2 and 3 (3D wavelet transform on the aggregated block, then aggregation of its low-pass subblocks) until the root is reached [S1, S2]. At the root, a single block of size $n$ represents the entire volume [S1, S2]. No 3D wavelet transform is performed at the root because it has no parent [S1, S2].
5.  **Uniformity Check (Optimization):** Before performing the 3D wavelet transform on any data block, check if the block is uniform [S1, S2]. If the data block is uniform, skip the 3D wavelet transform computation, set the low-pass filtered subblock to that uniform value, and set all corresponding wavelet coefficients to zero [S1, S2].
6.  **Thresholding:** Compare the wavelet coefficients associated with a tree node against the user-provided threshold [S1, S2]. Set coefficients smaller than the threshold to zero to reduce storage size [S1, S2].
7.  **Compression:** Compress the thresholded wavelet coefficients using run-length encoding combined with a fixed Huffman encoder [S1, S2]. Save the compressed bit stream into an individual file [S1, S2].
8.  **Error Calculation:** Calculate an error value at every tree node based on the Mean Square Error (MSE) [S1]. Let $S$ be the current wavelet tree node, $S_i$ ($i \in [0, 7]$) be its child nodes, and $B$ be the data block of $n$ voxels associated with $S$ that approximates the original subvolume $V$ [S1]. The error metric is computed as the MSE between the low-resolution data block $B$ and the corresponding raw data in the subvolume [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_uniform(block):
    """Check if all voxels in a block have the same value [G]."""
    if not block: return True
    first = block[0]
    return all(v == first for v in block)

def group_subblocks(subblocks):
    """Concatenate eight n/8 subblocks into a single n-voxel block [G]."""
    return [voxel for sub in subblocks for voxel in sub]

def compress_coefficients(coefficients, threshold):
    """Threshold, run-length encode, and apply fixed Huffman coding [S1, S2]."""
    thresholded = [0 if abs(c) < threshold else c for c in coefficients]
    rle_data = []
    if not thresholded: return rle_data
    count = 1
    for i in range(1, len(thresholded)):
        if thresholded[i] == thresholded[i-1]:
            count += 1
        else:
            rle_data.append((thresholded[i-1], count))
            count = 1
    rle_data.append((thresholded[-1], count))
    # Apply fixed Huffman encoding to RLE data [G]
    return rle_data

def calculate_mse(block_b, raw_subvolume_v):
    """Compute Mean Square Error between low-res block B and raw subvolume V [G]."""
    if not block_b: return 0.0
    return sum((b - v) ** 2 for b, v in zip(block_b, raw_subvolume_v)) / len(block_b)

def construct_wavelet_tree(volume_data, block_dims, threshold, raw_subvolumes):
    n = block_dims[0] * block_dims[1] * block_dims[2]
    leaf_blocks = []
    # Subdivide volume into raw blocks [S1, S2]
    for i in range(0, volume_data.shape[0], block_dims[0]):
        for j in range(0, volume_data.shape[1], block_dims[1]):
            for k in range(0, volume_data.shape[2], block_dims[2]):
                leaf_blocks.append(volume_data[i:i+block_dims[0], j:j+block_dims[1], k:k+block_dims[2]])
    current_level = []
    for idx, block in enumerate(leaf_blocks):
        raw_v = raw_subvolumes[idx]
        if is_uniform(block):
            val = block[0]
            lp = [val] * (n // 8)
            coeffs = [0] * (7 * n // 8)
            error = calculate_mse(lp, raw_v)
        else:
            # Apply standard 3D discrete wavelet transform [G]
            lp, coeffs = standard_dwt_3d(block)
            error = calculate_mse(lp, raw_v)
        compressed = compress_coefficients(coeffs, threshold)
        current_level.append({'lp': lp, 'coeffs': coeffs, 'compressed': compressed, 'error': error})
    while len(current_level) > 1:
        next_level = []
        for i in range(0, len(current_level), 8):
            children = current_level[i:i+8]
            parent_block = group_subblocks([c['lp'] for c in children])
            # Aggregate corresponding raw subvolumes for error calculation [G]
            raw_v = aggregate_raw_data(children)
            if is_uniform(parent_block):
                val = parent_block[0]
                lp = [val] * (n // 8)
                coeffs = [0] * (7 * n // 8)
                error = calculate_mse(lp, raw_v)
            else:
                # Apply standard 3D discrete wavelet transform [G]
                lp, coeffs = standard_dwt_3d(parent_block)
                error = calculate_mse(lp, raw_v)
            compressed = compress_coefficients(coeffs, threshold)
            next_level.append({'lp': lp, 'coeffs': coeffs, 'compressed': compressed, 'error': error})
        current_level = next_level
    return current_level[0]
```

**Reconstruction (Runtime):**
1.  Retrieve the low-pass filtered subblock of size $n/8$ from the parent node [S1, S2]. This may entail recursive requests of low-resolution data blocks from ancestor nodes [S1, S2].
2.  Obtain the wavelet coefficients of size $7n/8$ by decoding the corresponding bit stream [S1, S2].
3.  Group the low-pass filtered subblock and the wavelet coefficients [S1, S2].
4.  Apply an inverse 3D wavelet transform to reconstruct the data block [S1, S2].

## Subtopics

### [Trilinear B-spline Wavelet Encoding](7390-trilinear-b-spline-wavelet-encoding.md)
Trilinear B-spline Wavelet Encoding is a multiresolution data representation technique for 3D volume data that combines $i/2$ subdivision with trilinear B-spline wavelets to improve approximation quality on coarser levels of detail compared to standard subdivision without wavelets. It sets itself apart from its siblings by using narrow lifting masks that allow for view-dependent, adaptive multiresolution visualization while reorganizing data without requiring additional memory.

## Operating characteristics
*   **Memory Complexity:** The wavelet tree structure stores coefficients and low-pass subblocks that together sum to the original data size $N$ before compression [S1, S2]. Compression reduces the storage size significantly, especially for smooth volumes where many coefficients are zeroed out [S1, S2].
*   **Performance:** The method exhibits good compression ratios when many consecutive zero subsequences are present in the wavelet coefficient sequence, and it is very fast to decompress due to the bit-level run-length encoding scheme [S1, S2].
*   **Strengths:** Enables parallel rendering of selected data blocks at various levels of detail [S1]. Avoids unnecessary computation for uniform data blocks [S1, S2].
*   **Limitations:** Requires the volume to be divisible into blocks of size $n = 2^i \times 2^j \times 2^k$ [S1, S2]. The error metric calculation requires comparing the reconstructed block to the original data, which may be costly if done during construction for every node [S1, S2].

## Background
The hierarchical wavelet tree construction algorithm is similar to methods described in [9,26] (referenced in [S1]) and [GWGS02, WS04] (referenced in [S2]), which use a bottom-up blockwise wavelet transform and compression scheme [S1, S2]. It is used for efficient storage and retrieval of volumetric data at multiple resolutions, facilitating interactive rendering of large datasets [S1, S2].

## Sources
[S1] A Parallel Multiresolution Volume Rendering Algorithm for Large Data ..., https://academicweb.nd.edu/~cwang11/papers/pc05-pmvr.pdf, fetched 2026-10-26
[S2] Parallel Multiresolution Volume Rendering of Large Data ..., https://academicweb.nd.edu/~cwang11/papers/pgv04-pmvr.pdf, fetched 2026-10-26
