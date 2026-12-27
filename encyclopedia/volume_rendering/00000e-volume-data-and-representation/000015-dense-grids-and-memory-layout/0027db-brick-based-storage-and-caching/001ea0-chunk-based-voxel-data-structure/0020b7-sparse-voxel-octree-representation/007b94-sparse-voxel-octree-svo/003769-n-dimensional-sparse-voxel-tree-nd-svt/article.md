# n-Dimensional Sparse Voxel Tree (nD SVT)
Also called: nD SVT

## Overview
The n-Dimensional Sparse Voxel Tree (nD SVT) is a hierarchical data structure that generalizes Sparse Voxel Octrees (SVOs) to $n$-dimensional grids, where $n > 3$, to achieve a more compact binary representation of voxelized scenes [S1]. It solves the problem of storage efficiency in 3D volume rendering by upscaling the dimensionality of the scene from 3D to $m$D ($m > 3$), reducing the total number of nodes and pointers required to represent the geometry [S1]. Unlike its sibling [Morton-coded Sparse Voxel Tree](5212-morton-coded-sparse-voxel-tree.md) which remains strictly 3D, or [Hashed-Octree](7486-hashed-octree.md) which uses hashing for flat storage, the nD SVT trades increased per-node complexity (larger child masks) for a significantly reduced tree depth and node count [S1].

## How it works
### Inputs and Outputs
**Input:** A voxelized 3D scene defined on a regular grid of size $N \times N \times N$ voxels, where $N = 2^k$ for $k \ge 1$ [S1]. Each voxel has coordinates $(X, Y, Z)$ where $X, Y, Z \in [0, 2^k - 1]$ [S1].
**Output:** An nD SVT data structure representing the scene in $D$ dimensions, where $D > 3$ [S1]. The structure is linearized using Space Filling Curves (SFCs) such as Morton or Hilbert curves [S1].

### Data Structures and Layout
The nD SVT is defined by the following Backus-Naur Form (BNF) [S1]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```bnf
SVT ::= (n) <NODE>
NODE ::= <INODE> | <LNODE>
INODE ::= <CHNM>(p) <BIT><PTS>
LNODE ::= <CHNM>(q) <BIT>
CHNM ::= (2^D)<HT>
PTS ::= (1)*(2^D)<PT>
PT ::= (r)<BIT>
HT ::= <BIT>
BIT ::= "0" | "1"
```

Where:
*   $D$ is the dimensionality of the SVT [S1].
*   $n$ is the number of internal nodes [S1].
*   $m$ is the number of leaf nodes [S1].
*   **CHNM** (Child Node Mask): A bitfield of size $2^D$ bits indicating which of the $2^D$ possible children in the $D$-dimensional hypercube are present [S1].
*   **PTS** (Pointer Table): A variable-length array of pointers to child nodes. The number of pointers ranges from 1 to $2^D$, corresponding to the number of set bits in CHNM [S1].
*   **PT** (Pointer): A pointer to a child node, size $r$ bits [S1].
*   **HT** (Hash/Type): A bit indicating node type or hash information [S1].

**Binary Representation Size:**
The total size of the data structure in bits is given by [S1]:

$$
\text{Size}_{nD\ SVT} = (n + m) \times \text{CHNM}_{\text{size}} + (n + m - 1) \times \text{PTS}_{\text{size}}
$$

Where:
*   $\text{CHNM}_{\text{size}} = 2^D$ bits [S1].
*   $\text{PTS}_{\text{size}}$ is the total size of all child node pointers in bits [S1].

### Coordinate Transformation
To map $n$-dimensional coordinates to a 1D linear space for traversal and storage, the method uses bit interleaving (Morton code) [S1].

**1. Upscaling (3D to $D$-dimensional):**
To transform 3D coordinates $(X, Y, Z)$ into a $D$-dimensional coordinate system, the scene is conceptually mapped to a higher-dimensional grid [S1]. The specific geometric mapping of the 3D scene into $D$ dimensions is not detailed in the sources, but the linearization relies on the resulting $D$ coordinates [S1].

**2. Linearization (nD to 1D Morton Coordinate):**
To transform coordinates from $D$ dimensions to a 1D Morton coordinate $M$: Interleave bits of the $D$ coordinates [S1]. To transform from 1D Morton coordinate $M$ to $D$-dimensional coordinates: De-interleave bits of $M$ into $D$ coordinates [S1].
*   If each coordinate has $k$ bits, $M$ will have $D \times k$ bits [S1].
*   $M \in [0, 2^{D \cdot k} - 1]$ [S1].

### Parameters
*   **$D$ (Dimensionality):** The number of dimensions of the SVT. Typical values tested are 3, 4, 5, 6, 7, and 8 [S1].
    *   CHNM size for 3D SVT: $2^3 = 8$ bits [S1].
    *   CHNM size for 4D SVT: $2^4 = 16$ bits [S1].
    *   CHNM size for 8D SVT: $2^8 = 256$ bits [S1].
*   **$n$:** Number of internal nodes [S1].
*   **$m$:** Number of leaf nodes [S1].

### Algorithm: Traversal
Traversal is performed in parallel on GPU hardware from the root to leaf nodes for all active voxels [S1]. The number of operations required to process a single node remains constant regardless of SVT dimensionality [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_nD_SVT(root_node, target_coords, D, levels):
    # Interleave bits of D coordinates to form Morton code M [G]
    M = 0
    for bit_pos in range(levels):
        for dim in range(D):
            bit = (target_coords[dim] >> bit_pos) & 1
            M |= (bit << (bit_pos * D + dim))
    
    current_node = root_node
    for level in range(levels):
        # Extract D bits for the current level from M
        child_idx = 0
        for dim in range(D):
            bit = (M >> (level * D + dim)) & 1
            child_idx |= (bit << dim)
        
        # Check CHNM mask for existence of child
        if not (current_node.CHNM >> child_idx) & 1:
            return None  # Path invalid or voxel empty
        
        # Calculate rank of child_idx among set bits in CHNM
        pointer_offset = bin(current_node.CHNM & ((1 << child_idx) - 1)).count('1')
        current_node = current_node.PTS[pointer_offset]
        
    return current_node  # Leaf node (LNODE) reached
```

### Edge Cases and Pitfalls
*   **Alignment:** Node components must be aligned to 32 bits for GPU-friendliness [S1].
    *   In 3D and 4D SVTs, reserved bits are required for alignment, increasing the binary size [S1].
    *   From 5D SVT onwards, components are naturally aligned to 32 bits. This reduces the binary representation size by 24 bits compared to 3D SVTs and 16 bits compared to 4D SVTs for each node [S1].
*   **Cache Misses:** As dimensionality increases, the CHNM size grows exponentially. In 7D and 8D, the CHNM length exceeds 64 bits, leading to a higher probability of cache misses and negatively impacting traversal speed [S1].
*   **Optimal Dimensionality:** There is no single optimal $D$ for all scenes. The optimal dimensionality balances the sharp increase in CHNM size against the reduction in the total number of nodes and pointers [S1]. For unaligned nodes, compression ratios ranged from 2.02 (6D SVT, Skull model, $4096^3$ resolution) to 2.77 (7D SVT, Porsche model, $128^3$ resolution) [S1]. For aligned nodes, compression ratios ranged from 3.23 to 4.44 compared to the classical 3D SVO [S1].

## Operating characteristics
### Time and Memory Complexity
*   **Time Complexity:** Traversing an nD SVT has linear time complexity $O(n)$, where $n$ is the number of nodes to be traversed [S1].
*   **Memory Complexity:** The memory footprint is determined by the binary size formula. The CHNM size doubles for every increase in dimensionality by 1 [S1].

### Measured Performance
Tests were conducted on an NVIDIA GeForce RTX 3060 with scenes voxelized at $1024^3$ resolution [S1].

**Traversal Times (µs):**

| Model | 3D SVT | 4D SVT | 5D SVT | 6D SVT | 7D SVT | 8D SVT |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Angel Lucy | 99.4 | 89.1 | 75.8 | 73.7 | 158.8 | 244.7 |
| Porsche | 257.0 | 225.3 | 198.7 | 190.5 | 428.0 | 654.3 |
| Skull | 313.4 | 275.5 | 240.7 | 231.4 | 486.4 | 777.2 |

The 6D SVT proved to be the most efficient in traversal speed, offering a speedup ratio of 1.35 compared to 3D SVT for all tested models [S1]. Performance degrades significantly in 7D and 8D due to CHNM sizes exceeding 64 bits [S1].

**Compression Ratio (Binary Size):**
The ratio of the binary representation size of the nD SVT to the 3D SVT (without 32-bit alignment optimization) ranged from 2.02 (6D SVT, Skull model, $4096^3$ resolution) to 2.77 (7D SVT, Porsche model, $128^3$ resolution) [S1].

When node components are aligned to 32 bits (optimal for GPU), the nD SVT achieves a 3.23 to 4.44 times more compact binary representation compared to the classical 3D SVO [S1].

### Strengths and Limitations
*   **Strengths:** Significantly reduced binary size (2x to 4.4x smaller than 3D SVO); reduced tree depth; optimal performance at 6D dimensionality for traversal speed [S1].
*   **Limitations:** Increased per-node complexity; poor performance in 7D/8D due to cache misses from large CHNM (>64 bits); requires dimensionality upscaling logic [S1].

## Background
The n-Dimensional Sparse Voxel Tree was introduced by B. Madoš et al. in the paper "n-Dimensional Sparse Voxel Trees for Compact Representation of Dimensionally Upscaled Voxelized Three-Dimensional Scenes," published in *Acta Polytechnica Hungarica*, Vol. 22, No. 9, 2025 [S1]. The work explores the concept of dimensionality upscaling, transforming 3D voxelized scenes into higher-dimensional representations to leverage the sparsity of the data in higher-dimensional space, thereby reducing the overall storage footprint [S1].

## Sources
[S1] n-Dimensional Sparse Voxel Trees for Compact Representation of Dimensionally Upscaled Voxelized Three-Dimensional Scenes, https://doi.org/10.12700/aph.22.9.2025.9.1, fetched 2026-10-27
