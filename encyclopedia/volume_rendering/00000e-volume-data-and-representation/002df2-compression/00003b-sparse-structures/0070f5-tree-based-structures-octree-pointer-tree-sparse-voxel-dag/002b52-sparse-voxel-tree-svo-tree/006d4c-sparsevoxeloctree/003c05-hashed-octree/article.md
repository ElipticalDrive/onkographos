# Hashed-Octree

Also called: Hash-Tables, Linear World Octree with 53-bit Hash Key, Octree Representation with Hash Tables, Sparse Linear Octree

## Overview
The Hashed-Octree is a sparse voxel representation that combines octrees with hash tables to provide constant-time data access complexity for huge 3D environments, addressing the $O(d)$ access time of standard Sparse Voxel Octrees (SVOs) [S1, unofficial][S3]. It eliminates the need for explicit pointers by encoding spatial hierarchy into unique locational keys, allowing intermediate octants to be omitted and reconstructed on demand [S2]. Unlike standard SVOs which traverse pointers, this method uses a hash map to store root nodes of small internal octrees, reducing access complexity to $O(d_b)$ where $d_b$ is typically 1 [S1, unofficial].

## How it works
The method maps 3D voxel coordinates to a hash table index using a composite key derived from Z-order curves or bitwise coordinate packing. Access is $O(1)$ for the top level, with internal octrees kept shallow to minimize traversal depth [S1, unofficial].

### Inputs and Outputs
*   **Input:** 3D voxel coordinates $(x, y, z)$, Level of Detail (LOD) $l$, and the octree structure $O$ (a set of index-value pairs).
*   **Output:** The signal value $v$ associated with the voxel at $(x, y, z)$ and level $l$, or $\emptyset$ if the cell is empty or undefined [S3].

### Data Structures
1.  **Hash Table:** A dense hash map (e.g., `google::dense_hash_map`) storing root nodes of the octree [S1, unofficial].
2.  **Key:** A unique integer identifier for an octant.
    *   **Standard Implementation (S1):** Uses a hash of the root coordinates aligned to a grid defined by compile-time constants `Log2x`, `Log2y`, `Log2z` [S1, unofficial].
    *   **JavaScript/World Octree Implementation (S2):** A 53-bit key packing X, Y, Z coordinates.
        *   **Bit Allocation:** 40% for X, 20% for Y, 40% for Z [S2].
        *   **LOD Handling:** LOD is not part of the key; it selects a distinct octant grid. Keys are unique within a specific LOD [S2].
        *   **Intermediate Nodes:** Store an 8-bit mask indicating the existence of their 8 immediate children in the next lower LOD grid [S2].
3.  **Octree Representation:** An octree $O$ is a set of index-value pairs $O = \{(m, v)\}$, where $m$ is the Z-order index and $v$ is the signal value [S3].

### Key Generation and Hashing
The process differs slightly between the general SVO approach [S1, unofficial] and the specific World Octree implementation [S2].

#### 1. Coordinate Alignment and Root Key (S1)
For a voxel at $(x, y, z)$, compute a signed `rootKey` aligned to a grid:
$$
\text{rootKey}[i] = \text{coord}_i \ \& \ \sim((1 \ll \text{Log2}_i) - 1)
$$
where $i \in \{x, y, z\}$, $\&$ is bitwise AND, $\sim$ is bitwise NOT, and $\ll$ is left shift. `Log2x`, `Log2y`, `Log2z` are compile-time constants [S1, unofficial].

#### 2. Hash Value Calculation (S1)
Compute the hash index using prime number multipliers and XOR:
$$
\text{rootHash} = (1 \ll (\text{Log2N} - 1)) \ \& \ (\text{rootKey}[0] \times 73856093 \oplus \text{rootKey}[1] \times 19349663 \oplus \text{rootKey}[2] \times 83492791)
$$
where $\oplus$ is XOR, $\&$ is bitwise AND, and $N$ is the constant length of the hash [S1, unofficial].

#### 3. Zero-Based Key Packing (S2)
For the World Octree variant:
1.  Translate input 3D position to origin $(0,0,0)$ to get zero-based unsigned coordinates.
2.  Divide by the cell size $s_0 \times 2^l$, where $s_0$ is the base cell size and $l$ is the LOD.
3.  Truncate fractional parts to get integer coordinates.
4.  Pack into a 53-bit key. Note: JavaScript bitwise operations are limited to 32-bit signed integers (DWords). Keys must be split into high and low parts for coordinate retrieval [S2].

#### 4. LOD Translation (S2)
To translate key coordinates from current LOD $l_{curr}$ to target LOD $l_{tgt}$:
*   If $l_{tgt} > l_{curr}$: Right shift by $l_{tgt} - l_{curr}$ bits.
*   If $l_{tgt} < l_{curr}$: Left shift by $l_{curr} - l_{tgt}$ bits.
*   **Pitfall:** In JavaScript, use zero-fill right shift (`>>>`) to prevent sign bit preservation. Example: `((2^32 - 1) | 0) >>> 0` yields `4294967295`, whereas `>>` yields `-1` [S2].

#### 5. Child Index Calculation (S2)
To find the child index $i$ (0-7) of a parent key $k$:
$$
rx = k \ \& \ 1
$$
$$
ry = (k \gg 1) \ \& \ 1
$$
$$
rz = (k \gg 2) \ \& \ 1
$$
$$
i = (rx \ll 2) + (ry \ll 1) + rz
$$
This determines the position within the 8-child block [S2].

### Query Algorithm
To query the signal value $v$ for a cell with Z-order index $m = \mathcal{Z}(\mathbf{x}, l)$ from octree $O$:
$$
f(m, O) = \begin{cases} 
v, & \text{if } \exists k \leq l : (\mathcal{Z}(\mathbf{x}, k), v) \in O \\
\emptyset, & \text{otherwise}
\end{cases}
$$
If a value is stored at a level $k \leq l$, it is returned. If the cell is subdivided in $O$ (i.e., stored at a level $k > l$), the value is undefined ($\emptyset$) [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def query_hashed_octree(octree_hash_map, x, y, z, lod, base_cell_size):
    """
    Query value from Hashed-Octree.
    octree_hash_map: Dictionary mapping hash keys to node data.
    x, y, z: World coordinates.
    lod: Level of Detail.
    base_cell_size: s_0.
    """
    # 1. Calculate cell size at current LOD
    cell_size = base_cell_size * (2 ** lod)
    
    # 2. Translate to zero-based unsigned coordinates relative to origin
    # Note: Origin translation logic depends on specific implementation bounds.
    # Assuming origin is at (0,0,0) for simplicity as per S2 description.
    ux = x
    uy = y
    uz = z
    
    # 3. Divide by cell size and truncate
    ix = int(ux / cell_size)
    iy = int(uy / cell_size)
    iz = int(uz / cell_size)
    
    # 4. Pack into key (Simplified 53-bit packing for illustration)
    # In JS implementation, this requires splitting into high/low 32-bit parts.
    # Here we assume a generic integer key generation.
    key = pack_key(ix, iy, iz, lod)
    
    # 5. Hash the key (if using S1 style hashing for root nodes)
    # Or use key directly if the hash map uses the locational code as key (S2/S3)
    # S1 uses a hash of rootKey. S2/S3 use the locational code/index directly in the hash map.
    # We assume the hash map stores (m, v) where m is the Z-order index or packed key.
    
    # 6. Lookup
    if key in octree_hash_map:
        return octree_hash_map[key]
    else:
        return None

def pack_key(ix, iy, iz, lod):
    """
    Packs coordinates into a unique key.
    S2: 40% X, 20% Y, 40% Z. LOD selects grid.
    """
    # Placeholder for specific bit-packing logic.
    # S2 details: 2^21 for X/Z, 2^11 for Y.
    # Key = (ix << shift_y) | (iy << shift_z) | iz
    # This is a conceptual representation.
    return (ix << 32) | (iy << 16) | iz
```

## Subtopics

### Octree Hashing
A traversal optimization introduced by Frisken et al. [11] and used by Knoll et al. [24] for lossless compression and CPU volume rendering. It stores three locational codes (one for x, y, z) at each node, referring to the minimal corner vertex. Lookup determines the child index by comparing bit-by-bit the binary locational codes of the lookup position with the node's codes, achieving a speed-up over traditional boundary checks [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(d_b)$ where $d_b$ is the depth of internal octrees. Typically $d_b=1$, providing a speedup factor of 16 compared to standard octrees with depth $d=16$ [S1, unofficial].
*   **Memory Complexity:** Reduced compared to pointer-based octrees as intermediate nodes are omitted and pointers are replaced by hash keys [S2].
*   **Performance:** Access time of 0.45μs compared to 2.55μs for standard Octree (d=16), both supporting max resolution of $32768^3$ (327m³ @1cm) [S1, unofficial].
*   **Strengths:** Constant-time access for root nodes; efficient for huge 3D environments; lossless memory reduction [S1, unofficial][S3].
*   **Limitations:** Creating/deleting nodes at the top of hashed octrees is costly because the locational code of all nodes below gets longer and the hash map must be updated [S2]. JavaScript implementation is limited to 53-bit integers due to IEEE 754 constraints [S2].
*   **When to use:** Large-scale 3D modeling, dynamic environments, sparse voxel data where fast access is critical [S1, S4, unofficial].
*   **When not to use:** When frequent top-level insertions/deletions occur, or when pointer-based hierarchy traversal is preferred for cache locality in dense structures [S2].

## Background
The concept of linear octrees stems from linear quadtrees [26]. The Hashed-Octree combines this with hash tables for constant-time access [S1, unofficial][S2]. The Octree Generating Networks (OGN) framework utilizes this structure for efficient convolutional architectures in 3D outputs [S3]. Frisken et al. introduced hashing for traversal performance [11], and Knoll et al. applied it to volume rendering [24]. The specific 53-bit key design was inspired by the Voxel Farm engine [28] and adapted for JavaScript [S2].

## Sources
[S1] Sparse Volumes for Large Scale 3D Modelling, https://elib.dlr.de/96355/1/HRSST_SIFO_Funk.pdf, fetched 2026-10-26 (unofficial)
[S2] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S3] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
[S4] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
