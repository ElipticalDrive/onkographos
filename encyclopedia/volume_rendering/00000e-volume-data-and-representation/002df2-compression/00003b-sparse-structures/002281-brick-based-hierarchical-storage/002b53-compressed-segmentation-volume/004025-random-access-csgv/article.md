# Random Access CSGV

Also called: CSGV-R, CSGV-R Random Access Decoding, Random Access Compressed Segmentation Volumes, Random Access Segmentation Volume Compression

## Overview
Random Access Compressed Segmentation Volumes (CSGV-R) is a lossless compression method for segmentation volumes that provides true per-voxel random access without brick-level caching [S1]. It solves the memory overhead and latency issues inherent in standard Compressed Segmentation Volume (CSGV) decoding, which requires serial decoding of entire bricks to access individual voxels [S1]. Unlike CSGV, which uses serial Asymmetric Numerical Systems (ANS) encoding, CSGV-R leverages Huffman-shaped wavelet trees to allow direct access to any node's operation and label lookup in constant time relative to the alphabet size, enabling rendering in the compression domain with optional voxel caching [S1].

## How it works
**Inputs:** A compressed CSGV-R brick containing the wavelet matrix bit vector $W$, stop bit vector $S$, flat rank structure, palette of uncompressed labels (stored in reverse order), and LOD operation start indices $T_{\bar{l}}$ [S1].
**Outputs:** The label value for a specific voxel identified by its Morton code $n$ and Level of Detail (LOD) $\bar{l}$ [S1].

**Data Structures:**
1.  **Operation Stream ($T$):** Encoded implicitly via the Huffman-shaped wavelet matrix [S1]. The alphabet $\Sigma$ is constant with size $|\Sigma|=6$, consisting of operations: Parent ($\uparrow$), Neighbor X ($X$), Neighbor Y ($Y$), Neighbor Z ($Z$), Palette ($\mathcal{P}$), and Back Reference ($\delta=1$) [S1]. The general back reference operation with distance $\delta > 1$ is omitted to reduce alphabet size [S1].
2.  **Wavelet Matrix ($W$):** A bit vector encoding the operation stream [S1]. It is structured in levels $l=0 \dots 4$ [S1]. The levels of the wavelet tree are distinct from the CSGV multi-resolution grid LODs; queries for all CSGV LODs start within the first wavelet tree level [S1].
3.  **Stop Bit Vector ($S$):** A bit vector where $S[i]=1$ indicates that the region covered by node $i$ is removed from the operation stream on finer levels, creating index offsets that the $idx$ function must compensate for [S1].
4.  **LOD Starts ($T_{\bar{l}}$):** An array storing the operation stream index $i$ of the first grid node in each LOD $\bar{l}$ [S1].
5.  **Palette:** A flat array of uncompressed uint32_t labels, stored in reverse order [S1].

**Algorithm Steps:**

1.  **Compute Operation Stream Index:** Given a grid node's Morton code $n$ and LOD $\bar{l}$, compute the index $i$ in the operation stream $T$ using the function $idx(n, \bar{l})$ [S1]. This accounts for nodes removed by stop bits on coarser levels [S1].
    $$i = idx(n, \bar{l}) = T_{\bar{l}} + n - \sum_{l < \bar{l}} rank_1^S(P_l(n, \bar{l})) \cdot 2^{3(\bar{l}-l)}$$
    Where:
    *   $T_{\bar{l}}$ is the stream index of the first grid node in LOD $\bar{l}$ [S1].
    *   $P_l(n, \bar{l})$ is the grid node index of the (grand-)parent node of $n$ in LOD $l$ [S1].
    *   $rank_1^S(k)$ returns the number of 1 bits (stop bits) before index $k$ in vector $S$ [S1].
    *   The term $P_l(n, \bar{l})$ and the inner sum are computed iteratively to avoid recursion, running in $O(L)$ time where $L$ is the number of LOD levels [S1].

2.  **Decode Operation:** Access the operation $\omega = T[i]$ from the wavelet matrix using Algorithm 2 [S1]. The Huffman-shaped wavelet matrix uses Canonical Huffman Codes (CHC) where the operation number corresponds to the number of zeros before the first 1 bit [S1].

3.  **Resolve Label:**
    *   If $\omega$ is a Palette operation ($\mathcal{P}$), the label is retrieved directly from the palette [S1]. The palette index is determined by a rank query on the operation stream for previous palette operations [S1].
    *   If $\omega$ is a Parent ($\uparrow$) or Neighbor ($X, Y, Z$) operation, follow the indirection chain from the current grid node to the target node until a Palette operation is reached [S1]. This involves iteratively computing the $idx$ for the target node and decoding its operation [S1].
    *   If $\omega$ is a Back Reference ($\delta=1$), it refers to the immediately preceding node in the stream [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def access_W(words, pos):
    """Access bit at pos in bit vector W. (words[pos >> 6] >> (pos & 63)) & 1 [S1]"""
    return (words[pos >> 6] >> (pos & 63)) & 1

def rank_W(words, pos):
    """Rank query on W. Uses flat rank structure for constant time [S1]."""
    return (words[pos >> 6] & ((1 << (pos & 63)) - 1)).bit_count()

def rank_1_S(S_bits, pos):
    """Rank query on stop bit vector S."""
    return (S_bits[pos >> 6] & ((1 << (pos & 63)) - 1)).bit_count()

def access_wavelet_matrix(W, W_l_starts, Z_1, i):
    """Algorithm 2: Operation Stream Wavelet Matrix access [S1]."""
    for l in range(5):
        bit = access_W(W, W_l_starts[l] + i)
        if bit == 1:
            return l
        ones_before = rank_W(W, W_l_starts[l] + i) - Z_1[l]
        i -= ones_before
    return 5

def rank_wavelet_matrix(W, W_l_starts, Z_1, i):
    """Algorithm 3: Operation Stream Wavelet Matrix rank [S1]."""
    for l in range(5):
        ones_before = rank_W(W, W_l_starts[l] + i) - Z_1[l]
        i -= ones_before
    return ones_before

def idx(n, l_bar, brick):
    """Compute operation stream index for grid node n at LOD l_bar [S1].
    Formula: i = T_l_bar + n - sum_{l < l_bar} rank_1^S(P_l(n, l_bar)) * 2^(3*(l_bar - l))
    P_l(n, l_bar) is the grid node index of the ancestor at LOD l [S1]."""
    i = brick.T[l_bar] + n
    sum_offset = 0
    for l in range(l_bar):
        p_idx = n >> (3 * (l_bar - l))  # Parent/ancestor grid index in 3D Morton code
        sum_offset += rank_1_S(brick.S, p_idx) * (2 ** (3 * (l_bar - l)))
    return i - sum_offset

def get_label(n, l_bar, brick):
    """Retrieve label for voxel n at LOD l_bar [S1]."""
    i = idx(n, l_bar, brick)
    op_level = access_wavelet_matrix(brick.W, brick.W_l_starts, brick.Z_1, i)

    # Operation mapping depends on the Huffman codebook frequencies [S1]
    # Level 0 corresponds to Palette, levels 1-4 to Parent/Neighbors, level 5 to Back Reference [S1]
    if op_level == 0:  # Palette operation [S1]
        palette_idx = rank_wavelet_matrix(brick.W, brick.W_l_starts, brick.Z_1, i)
        return brick.palette[palette_idx]
    elif op_level == 5:  # Back Reference (δ=1) [S1]
        # Refers to the immediately preceding node in the operation stream [S1]
        return get_label_by_stream_index(i - 1, brick)
    else:  # Parent or Neighbor operations [S1]
        target_n, target_l = compute_target_node(n, l_bar, op_level)
        return get_label(target_n, target_l, brick)

def get_label_by_stream_index(i, brick):
    """Helper to resolve labels by stream index for back references [G]."""
    op_level = access_wavelet_matrix(brick.W, brick.W_l_starts, brick.Z_1, i)
    if op_level == 0:
        return brick.palette[rank_wavelet_matrix(brick.W, brick.W_l_starts, brick.Z_1, i)]
    # Recursively resolve indirections [S1]
    # Note: exact target node mapping for neighbors requires spatial Morton arithmetic [G]
    return get_label_by_stream_index(i - 1, brick)

def compute_target_node(n, l_bar, op_level):
    """Compute target grid node for Parent/Neighbor operations [G].
    Parent: n >> 3, l_bar - 1. Neighbors: spatial offset based on Morton code [G]."""
    if op_level == 1:  # Parent
        return n >> 3, l_bar - 1
    else:  # Neighbor X/Y/Z
        # Neighbor calculation requires spatial coordinate conversion from Morton code [G]
        return n, l_bar
```

**Parameters:**
*   Brick size $b = 64$ [S1].
*   Back reference distance $\delta=1$ only [S1].
*   Alphabet size $|\Sigma| = 6$ [S1].

**Edge Cases and Pitfalls:**
*   **Boundaries:** The Morton code of the parent of node $n$ is $\lfloor n/2^d \rfloor$ where $d=3$ in 3D (and $d=2$ in 2D) [S1].
*   **Stop Bits:** Nodes marked with stop bits in $S$ are removed from the operation stream on finer levels [S1]. The $idx$ function correctly accounts for this by subtracting the offset caused by these removed nodes [S1].
*   **Wavelet Levels:** The wavelet tree levels $l=0 \dots 4$ are distinct from the CSGV multi-resolution grid LODs [S1].

## Subtopics

### [Random Access Decompression (CSGV-R)](10178-random-access-decompression-csgv-r.md)
A rendering mode for CSGV-R that leverages true random access to decode voxel labels on demand. It offers three access strategies: direct "no cache", "voxel cache" with hash-based storage, and "voxel cache (es)" with an empty space bit vector. It solves memory overhead and latency issues of standard CSGV brick caching.

## Operating characteristics
*   **Time Complexity:** The $idx$ function runs in $O(L) = O(\log_b n)$ time, where $L$ is the number of LOD levels and $b$ is the branching factor [S1]. Access and rank queries on the wavelet matrix are constant time given the constant alphabet size [S1].
*   **Memory Complexity:** The compressed brick stores bit vectors $W$ and $S$ with a flat rank structure [S1]. The palette is stored in reverse order [S1].
*   **Performance:** CSGV-R outperforms Neuroglancer with 2× to 4× smaller data sets at rates between 0.648% and 4.411% of the original volume sizes [S1]. It has slightly lower compression rates than CSGV but faster render times [S1].
*   **Strengths:** True per-voxel random access without brick-level caching [S1]. GPU-friendly due to elimination of serial ANS decoding [S1]. No decompression artifacts from caching [S1].
*   **Limitations:** Slightly lower compression rates compared to serial CSGV [S1]. Requires implementation of Huffman-shaped wavelet trees [S1].
*   **When to use:** Real-time visualization of large segmentation volumes on GPUs where random access to individual voxels is required without high memory overhead for brick caching [S1].
*   **When not to use:** When maximum compression ratio is the primary goal and serial access patterns are dominant (use standard CSGV) [S1].

## Background
CSGV-R was introduced by the authors of the source paper [S1] as an extension of Fast Compressed Segmentation Volumes (CSGV) [PD24]. CSGV provided strong brick-wise compression and brick-level random access but required serial decoding within bricks [S1]. CSGV-R adapts Huffman-shaped wavelet trees, previously used in text indexing, to the rendering context for the first time, enabling true multi-resolution random access on a per-voxel level [S1]. It is used in domains such as connectomics, machine learning, and natural sciences for visualizing large-scale segmentation volumes [S1].

## Sources
[S1] Random Access Segmentation Volume Compression for Interactive Volume Rendering, https://doi.org/10.1111/cgf.70116, fetched 2026-10-28
