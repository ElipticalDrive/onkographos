# Hashed-Octree

Also called: Hash-Tables, Linear World Octree with 53-bit Hash Key, Octree Representation with Hash Tables, Sparse Linear Octree

## Overview
The Hashed-Octree is a sparse voxel representation that combines octrees with hash tables to provide constant-time data access complexity for huge 3D environments, addressing the $O(d)$ access time of standard Sparse Voxel Octrees (SVOs) [S1, unofficial][S3]. It eliminates the need for explicit pointers by encoding spatial hierarchy into unique locational keys, allowing intermediate octants to be omitted and reconstructed on demand [S2]. Unlike standard SVOs which traverse pointers, this method uses a hash map to store root nodes of small internal octrees, reducing access complexity to $O(d_b)$ where $d_b$ is typically 1 [S1, unofficial].

## How it works
The method maps 3D voxel coordinates to a hash table index using a composite key derived from Z-order curves or bitwise coordinate packing [S2][S3]. Access is $O(1)$ for the top level, with internal octrees kept shallow to minimize traversal depth [S1, unofficial].

### Inputs and Outputs
*   **Input:** 3D voxel coordinates $(x, y, z)$, Level of Detail (LOD) $l$, and the octree structure $O$ (a set of index-value pairs) [S2][S3].
*   **Output:** The signal value $v$ associated with the voxel at $(x, y, z)$ and level $l$, or $\emptyset$ if the cell is empty or undefined [S3].

### Data Structures
1.  **Hash Table:** A dense hash map (e.g., `google::dense_hash_map`) storing root nodes of the octree [S1, unofficial].
2.  **Key:** A unique integer identifier for an octant [S2].
    *   **Standard Implementation (S1):** Uses a hash of the root coordinates aligned to a grid defined by compile-time constants `Log2x`, `Log2y`, `Log2z` [S1, unofficial].
    *   **JavaScript/World Octree Implementation (S2):** A 53-bit key packing X, Y, Z coordinates [S2].
        *   **Bit Allocation:** 40% for X, 20% for Y, 40% for Z [S2].
        *   **LOD Handling:** LOD is not part of the key; it selects a distinct octant grid [S2].
        *   **Intermediate Nodes:** Store an 8-bit mask indicating the existence of their 8 immediate children in the next lower LOD grid [S2].
3.  **Octree Representation:** An octree $O$ is a set of index-value pairs $O = \{(m, v)\}$, where $m$ is the Z-order index and $v$ is the signal value [S3].

### Numbered Steps
1.  **Coordinate Alignment:** For the standard variant, align input coordinates to a grid using bitwise AND with a precomputed mask [S1, unofficial]. For the World Octree variant, translate the input 3D position to the origin $(0,0,0)$ to obtain zero-based unsigned coordinates [S2].
2.  **Key/Hash Generation:** Compute the hash index using prime number multipliers and XOR for the standard variant [S1, unofficial]. For the World Octree variant, divide the zero-based coordinates by the cell size $s_0 \times 2^l$, truncate fractional parts, and pack the integers into a 53-bit key [S2].
3.  **LOD Translation:** To translate key coordinates from current LOD $l_{curr}$ to target LOD $l_{tgt}$, right shift by $l_{tgt} - l_{curr}$ bits if targeting a higher LOD, or left shift by $l_{curr} - l_{tgt}$ bits if targeting a lower LOD [S2].
4.  **Child Index Calculation:** Extract the least significant bits of the key to determine the child offset index [S2].
5.  **Query:** Look up the generated key in the hash table and apply the query function to retrieve the signal value or determine if the cell is subdivided [S3].

### Formulas
*   **Root Key Alignment (S1):** $\text{rootKey}[i] = \text{coord}_i \ \& \ \sim((1 \ll \text{Log2}_i) - 1)$, where $i \in \{x, y, z\}$, $\&$ is bitwise AND, $\sim$ is bitwise NOT, and $\ll$ is left shift [S1, unofficial].
*   **Hash Index Calculation (S1):** $\text{rootHash} = (1 \ll (\text{Log2N} - 1)) \ \& \ (\text{rootKey}[0] \times 73856093 \oplus \text{rootKey}[1] \times 19349663 \oplus \text{rootKey}[2] \times 83492791)$, where $\oplus$ is XOR, $\&$ is bitwise AND, and $N$ is the constant hash length [S1, unofficial].
*   **Z-Order Index (S3):** $m = \mathcal{Z}(\mathbf{x}, l)$, a computationally cheap transformation implemented using bit shifts [S3].
*   **Child Index Calculation (S2):** $rx = i \ \& \ 1$, $ry = (i \gg 1) \ \& \ 1$, $rz = (i \gg 2) \ \& \ 1$, $\text{index} = (rx \ll 2) + (ry \ll 1) + rz$, where $i$ is the parent key and $\gg$ is right shift [S2].
*   **Query Function (S3):** $f(m, O) = v$ if $\exists k \leq l : (\mathcal{Z}(\mathbf{x}, k), v) \in O$, else $\emptyset$, where $\emptyset$ denotes an unavailable value [S3].

### Parameters
*   `Log2x`, `Log2y`, `Log2z`: Compile-time constants defining grid alignment for root key calculation [S1, unofficial].
*   `N`: Constant length of the generated hash [S1, unofficial].
*   Base cell size $s_0$: Typically 20 meters in the World Octree implementation [S2].
*   Key size: 53 bits, constrained by IEEE 754 binary64 safe integer limits in JavaScript [S2].

### Edge Cases and Pitfalls
*   **JavaScript Bitwise Limits:** JavaScript bitwise operations apply to 32-bit signed integers (DWords). Keys must be split into high and low parts for coordinate retrieval [S2].
*   **Sign Bit Preservation:** JavaScript preserves the sign bit during right shifts. A zero-fill right shift (`>>>`) must follow operations to prevent sign extension. Example: `((2^32 - 1) | 0) >>> 0` yields `4294967295`, whereas `>>` yields `-1` [S2].
*   **Top-Level Modifications:** Creating or deleting nodes at the top of hashed octrees is costly because the locational code of all nodes below gets 3 bits longer and the hash map must be updated [S2].
*   **Undefined Values:** If a cell is subdivided in $O$ (i.e., stored at a level $k > l$), the signal value is undefined ($\emptyset$) [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def query_hashed_octree(octree_hash_map, x, y, z, lod, base_cell_size, origin_offset=(0, 0, 0)):
    """
    Query value from Hashed-Octree (World Octree variant).
    octree_hash_map: Dictionary mapping 53-bit keys to node data.
    x, y, z: World coordinates.
    lod: Level of Detail.
    base_cell_size: s_0 (e.g., 20.0).
    origin_offset: Translation to origin (0,0,0) for negative coordinates [S2].
    """
    # 1. Translate to zero-based unsigned coordinates relative to origin [S2]
    ux = x - origin_offset[0]
    uy = y - origin_offset[1]
    uz = z - origin_offset[2]

    # 2. Calculate cell size at current LOD and truncate to integers [S2]
    cell_size = base_cell_size * (2 ** lod)
    ix = int(ux // cell_size)
    iy = int(uy // cell_size)
    iz = int(uz // cell_size)

    # 3. Pack into 53-bit key (40% X, 20% Y, 40% Z -> 21, 11, 21 bits) [S2]
    # S2 specifies 2^21 for X/Z and 2^11 for Y.
    key = (ix << 32) | (iy << 11) | iz

    # 4. Lookup in hash map [S3]
    if key in octree_hash_map:
        return octree_hash_map[key]
    else:
        return None
```

## Subtopics

### Octree Hashing
A traversal optimization introduced by Frisken et al. [11] and used by Knoll et al. [24] for lossless compression and CPU volume rendering [S4, unofficial]. It stores three locational codes (one for x, y, z) at each node, referring to the minimal corner vertex [S4, unofficial]. Lookup determines the child index by comparing bit-by-bit the binary locational codes of the lookup position with the node's codes, achieving a speed-up over traditional boundary checks [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(d_b)$ where $d_b$ is the depth of internal octrees [S1, unofficial]. Typically $d_b=1$, providing a speedup factor of 16 compared to standard octrees with depth $d=16$ [S1, unofficial].
*   **Memory Complexity:** Reduced compared to pointer-based octrees as intermediate nodes are omitted and pointers are replaced by hash keys [S2].
*   **Performance:** Access time of 0.45μs compared to 2.55μs for standard Octree (d=16), both supporting max resolution of $32768^3$ (327m³ @1cm) [S1, unofficial].
*   **Strengths:** Provides constant-time data access complexity for huge 3D environments [S1, unofficial]. Lossless memory reduction compared to regular voxel grids [S3].
*   **Limitations:** Creating or deleting nodes at the top of hashed octrees is costly because the locational code of all nodes below gets longer and the hash map must be updated [S2]. JavaScript implementation is limited to 53-bit integers due to IEEE 754 constraints [S2].
*   **When to use:** Large-scale 3D modeling, dynamic environments, and sparse voxel data where fast access is critical [S1, unofficial][S4, unofficial].

## Background
The concept of linear octrees stems from linear quadtrees [26] [S2]. The Hashed-Octree combines this with hash tables for constant-time access [S1, unofficial][S2]. The Octree Generating Networks (OGN) framework uses octrees as output for convolutional 3D architectures [S3]. Frisken et al. introduced the hashing scheme for octree traversal performance [11], and Knoll et al. applied it to lossless compression and CPU-based volume rendering of large, time-varying data [24] [S4, unofficial]. The specific 53-bit key design was inspired by the Voxel Farm engine [28] and adapted for JavaScript [S2].

## Sources
[S1] Sparse Volumes for Large Scale 3D Modelling, https://elib.dlr.de/96355/1/HRSST_SIFO_Funk.pdf, fetched 2026-10-26 (unofficial)
[S2] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S3] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
[S4] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
