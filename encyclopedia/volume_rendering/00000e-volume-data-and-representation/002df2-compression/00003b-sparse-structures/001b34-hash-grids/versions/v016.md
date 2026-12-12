# Hash Grids

Also called: Coordinate Hashing, Hash Encoding (HE), Vertex Hashing for Voxel Grid

## Overview
Hash Grids are a sparse data structure method that maps 3D spatial coordinates to a compact hash table to store volumetric or neural features, eliminating the need to store empty cells [S1][S2, unofficial]. Unlike dense voxel grids, which waste memory on empty space, Hash Grids use a perfect hash function (typically via row displacement compression) to achieve constant-time $O(1)$ lookup for non-empty regions [S1]. This method sets itself apart from [SparseGrid](904-sparsegrid.md) and [Octree](18524-octree.md) by avoiding tree traversal overhead and pointer indirection, offering higher memory density and faster access for static or semi-static scenes [S1, S10].

## How it works
Hash Grids operate in two primary modes: **Perfect Hashing** (for static, known geometry) and **Probabilistic Hashing** (for dynamic or neural feature encoding) [G].

### Inputs and Outputs
*   **Inputs:**
    *   Sparse 3D data (e.g., voxel occupancy, feature vectors, or scene geometry) [G].
    *   Scene bounding box (for coordinate normalization) [S2, unofficial].
    *   Grid dimensions $(M_x, M_y, M_z)$ or hash table size $T$ [S2, S6, unofficial].
*   **Outputs:**
    *   A compressed hash table $H$ allowing $O(1)$ retrieval of data associated with 3D coordinates $(x, y, z)$ [S1][S2, unofficial].

### Data Structures

#### 1. Perfect Hashing (Row Displacement Compression)
Used for static sparse matrices where no collisions are permitted [S1][S2, unofficial].
*   **Array L:** 1D array of machine words containing indexes of all cell items [S2, unofficial].
*   **Array H (Hash Table):** Linearized and hashed 3D array of machine word indexes into L. Item list size for cell $i$ is $H[i] - H[i+1]$ [S2, unofficial].
*   **Array O (Offset Table):** Linearized 2D array of machine word indexes into H, size $M_y \times M_z$ [S2, unofficial].
*   **Array D (Domain Bits):** Bit array of size $N = M_x \times M_y \times M_z$. $D[d(x,y,z)] = 1$ if the cell is non-empty, $0$ otherwise [S2, S3, unofficial].

#### 2. Probabilistic Hashing (Neural/Feature Encoding)
Used for continuous feature fields (e.g., NeRF) where collisions are managed via training or averaging [S4][S6, unofficial].
*   **Hash Table:** A 1D array of feature vectors (embeddings) of size $T = 2^{\text{log2\_hashmap\_size}}$ [S6, unofficial].
*   **Coordinate Mapping:** 3D coordinates are normalized and quantized to integer indices [S4].

### Algorithm: Perfect Hash Construction (Row Displacement)
This algorithm constructs a collision-free hash table for a static sparse 3D matrix [S1][S2, unofficial].

1.  **Compute Bounding Box:** Determine the scene's bounding box [S2, unofficial].
2.  **Determine Grid Dimensions:** Calculate grid dimensions $M_x, M_y, M_z$ using a grid heuristic to balance memory and density [S2, S3, unofficial].
3.  **Allocate Domain Bits (D):** Allocate array $D$ of size $N = M_x \times M_y \times M_z$. Initialize all bits to zero [S2, S3, unofficial].
4.  **Mark Occupied Cells:** For each item in the sparse data, determine which grid cells its bounding box intersects [S3, unofficial]. For each intersected cell $i$, set $D[i] = 1$ [S3, unofficial].
    *   The 1D index for a 3D coordinate $(x, y, z)$ is:
        $$d(x, y, z) = ((M_y \times z) + y) \times M_x + x$$
5.  **Allocate Offset Table (O):** Allocate array $O$ of size $M_y \times M_z$ [S2, unofficial].
6.  **Compute Offsets (Row Displacement):**
    *   Allocate a temporary bit array $b_H$ of size $2 \times (\text{number of non-empty cells})$, initialized to zero [S2, unofficial].
    *   For each grid row $(y, z)$ in $O$:
        *   Find the smallest offset $O[y, z]$ starting from the previous row's offset [S2, unofficial].
        *   Check for collisions in the hash table $H$ using the bits in $b_H$ [S2, unofficial].
        *   If a collision occurs (i.e., the target slot in $H$ is already occupied by a non-zero element from a previous row), increment the offset and re-check [S2, unofficial].
        *   Once a collision-free offset is found, mark the corresponding slots in $b_H$ as occupied [S2, unofficial].
7.  **Populate Hash Table (H):** Copy non-zero elements from the sparse matrix $C$ into $H$ at positions $H[O[i] + j]$ [S1].
8.  **Encode Non-Zero Elements:** Use domain bits (array $D$) or position tags (stored in $H$) to identify valid entries [S1].

### Algorithm: Probabilistic Hashing (Feature Encoding)
Used for encoding position information in neural rendering [S4][S6, unofficial].

1.  **Normalize Coordinates:** Compress scene space into a cube using the L-infinity norm ($L_\infty$) [S4].
2.  **Quantize:** Convert normalized continuous coordinates to integer grid indices [S4].
3.  **Hash Function:** Map coordinates to a bucket index in the hash table [S4]. A common implementation uses a multiplicative hash with prime constants [S5, S6, unofficial]:
    ```python
    def hash(coords, log2_hashmap_size):
        """
        coords: Input coordinates (up to 7 dimensions).
        log2_hashmap_size: Logarithm of hash table size T with respect to 2.
        """
        primes = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]
        x, y, z = coords[0], coords[1], coords[2]
        h = (x * primes[1]) ^ (y * primes[2]) ^ (z * primes[3])
        if len(coords) > 3:
            for i, dim in enumerate(coords[3:]):
                h ^= (dim * primes[4 + i])
        return h % (1 << log2_hashmap_size)
    ```
4.  **Lookup and Interpolation:** Retrieve values from the hash table at the computed indices [S4]. Perform cubic interpolation using the 8 surrounding vertices (defined by `BOX_OFFSETS`) to obtain smooth feature values [S4][S6, unofficial].
5.  **MLP Input:** Pass the interpolated features into a Multi-Layer Perceptron (MLP) [S4].

### Parameters
*   **Grid Dimensions ($M_x, M_y, M_z$):** Determined by scene size and desired resolution [S2, unofficial].
*   **Hash Table Size ($T$):** Typically $T = 2^{\text{log2\_hashmap\_size}}$ [S6, unofficial].
*   **Norm Type:** $L_\infty$ is used to normalize space into a cube [S4].

### Edge Cases and Pitfalls
*   **Collisions (Probabilistic):** In probabilistic hashing, different coordinates may map to the same bucket. This causes "aliasing," where features from different spatial locations interfere [G]. This is mitigated by using large hash tables or multiple hash levels [S1][S6, unofficial].
*   **Collision Handling (Perfect Hash):** The row displacement algorithm has a worst-case time complexity of $O(M^{3/2})$ [S1]. If the scene is too dense, the algorithm may fail to find a valid offset without resizing [S2, unofficial].
*   **Memory Leaks:** In implementations using chaining (e.g., Integer Hash Map with Chaining), failure to call the destructor leads to memory leaks [S7, unofficial].
*   **Inverse Mapping:** Standard hash functions are unidirectional ($n \to \theta$) [S9]. Retrieving original voxel indices from embeddings requires storing a reverse map, which can consume significant GPU memory (e.g., 5 GB) [S9].

## Subtopics

### [Dual Point Map Insertion with Linear Probing](3043-dual-point-map-insertion-with-linear-probing.md)
Stores dual points in a hash table using linear probing to handle collisions, mapping unique point identifiers to their 3D positions via a combined 64-bit key-value pair. It builds on the hashing strategy of [Hash Grids](936-hash-grids.md) by hashing vertex positions to bucket indices [G].

### [Multi-Level Hashed Grid Construction](3402-multi-level-hashed-grid-construction.md)
Combines the memory efficiency of row displacement compressed hash grids with the traversal speed of multi-level macrocells. It solves the problem of high memory consumption in classic multi-level array grids and the poor render performance of one-level hashed grids on large, sparse scanned scenes. It sets itself apart from [Hash Grids](936-hash-grids.md) by adding a macrocell hierarchy to skip empty regions, and from [Multi-Grid Merging](7905-multi-grid-merging.md) by focusing on single-grid construction rather than combining multiple grids [G].

### [Universal Hash Optimization](3456-universal-hash-optimization.md)
Reduces hash collisions in sparse voxel octrees by distributing nodes uniformly across hash table buckets, which decreases the number of equality checks required during searches. It replaces the parent method's standard multiplicative hash with a universal hash function that maps node data to bucket indices.

### [SpatialHash3D](5113-spatialhash3d.md)
A spatial index structure using a uniform 3D hash grid to enable efficient nearest-neighbor and radius-based queries for static datasets, providing $O(1)$ cell lookup. It partitions space into uniform cells to avoid scanning all samples for every voxel in large static datasets. Unlike KD-trees or octrees, it offers a straightforward implementation with predictable performance for static data.

### [3D Coordinate Packing](5755-3d-coordinate-packing.md)
Converts three 3D voxel coordinates $(x, y, z)$ into a unique single integer key for hash map indexing. It is designed for sparse voxel grids where dimensions fit within specific bit limits, providing a compact key for direct addressing.

### [Hash Grid with Multiple Hash Functions](7678-hash-grid-with-multiple-hash-functions.md)
Alleviates hash collisions in neural radiance field (NeRF) training by using distinct hash functions for different spatial regions (leaf nodes). Unlike the standard Hash Grid which uses a single global hash function for all vertices, this method conditions the hash parameters on the leaf node index, ensuring that points mapped to the same warp-space coordinates from different leaf nodes do not collide in the hash table.

### Integer Hash Map with Chaining
A hash table implementation for integer keys using open addressing via chaining [S7, unofficial]. Supports hashing 2 or 4 integer keys into a single index, with separate structures for storing associated integer or float data [S7, unofficial]. Key generation masks and shifts keys (e.g., 2 keys masked to 10 bits, ORed to 20 bits) [S7, unofficial]. Lookup traverses the chain at `table[ind]` comparing keys [S7, unofficial]. Pitfall: Memory leaks if the destructor is not called [S7, unofficial].

### Hash Fusion with Occupancy Grid
Addresses hash collision in feature estimation by weighting probabilities based on the Area of Effect (AOE) [S9]. For a feature vector $\theta_i$ corresponding to $K$ vertices $\{n_k^i\}$, it calculates weights $w_k^i = AOE_k^i / \sum_j(AOE_j^i)$ and computes the final probability $p_i = \sum_k(w_k^i \times p_k^i)$ [S9]. If AOE is 0, the vertex is invalid [S9].

### Inverse Hash Mapping
A mechanism to retrieve original voxel indices from feature embeddings, needed for training but not provided by standard hash functions [S9]. It traverses all voxels during initialization to store corresponding embeddings, requiring significant GPU memory (e.g., 5 GB) [S9].

### Hash Table Address Translation
Uses hash tables for address translation on GPUs instead of tree structures [S10]. Implementation complexity is driven by collision handling strategies [S10]. Used in real-time simulations (Hastings et al. [HMG05]) and 3D reconstruction (Nießner et al. [NZIS13]) [S10].

### Quotienting Hashing
Stores sparse tables using almost information-theoretic minimal space [S11]. Maps indices from a sparse table of length $p$ to a hash table of length $r$ using a permutation $\phi$ and modulo operation [S11]. Stores only the quotient $\phi(i) \div r$ to identify the original index, saving $\lceil \log_2(p/r) \rceil$ bits [S11].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ on average for probabilistic hashing [S6, unofficial]. Construction for perfect hashing is $O(M^{3/2})$ in the worst case [S1].
*   **Memory Complexity:** Proportional to the number of non-empty cells plus overhead for the hash table. Significantly more memory-efficient than dense grids for sparse data [S1][S2, unofficial].
*   **Performance:** Offers faster access than tree-based structures (like Octrees) due to the absence of traversal overhead [S10]. However, it lacks the hierarchical LOD capabilities of tree structures [S10].
*   **Strengths:** High memory density, simple implementation, fast lookup, suitable for static scenes [S1, S10].
*   **Limitations:** Poor support for dynamic updates (rehashing is expensive), collision management in probabilistic hashing can degrade quality, and inverse mapping is non-trivial [S9, S10].
*   **When to Use:** Static or semi-static sparse volumes [S1], neural rendering feature encoding [S4], and real-time collision detection [S10].
*   **When Not to Use:** Not given in the sources.

## Background
Hash Grids for sparse data compression were originally introduced in 1977 by Aho and Ullman as a compaction scheme for deterministic finite automata transition diagrams [S1]. The specific application of row displacement compression for perfect hashing in 3D graphics was later adapted by Lagae and Dutre (2008) for ray tracing [S1][S2, unofficial]. In recent years, Hash Grids have become a cornerstone of neural rendering, particularly in Instant NGP, where they enable efficient training and inference of neural radiance fields [S4][S6, unofficial].

## Sources
[S1] Compact, Fast and Robust Grids for Ray Tracing, https://doi.org/10.1111/j.1467-8659.2008.01262.x, fetched 2026-10-24
[S2] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2010/28153/, fetched 2026-10-24 (unofficial)
[S3] PDF Multi-level Grid Strategies for Ray Tracing, https://pdfs.semanticscholar.org/f922/40132d0d7340ff97ac4074b0a6906fb44c44.pdf, fetched 2026-10-25 (unofficial)
[S4] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S5] mesh voxelizer library, https://github.com/karimnaaji/voxelizer, fetched 2026-10-26 (unofficial)
[S6] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S7] aewallin/dualcontouring, https://github.com/aewallin/dualcontouring, fetched 2026-10-26 (unofficial)
[S8] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S9] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
[S10] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S11] Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing, https://doi.org/10.7146/brics.v8i34.21694, fetched 2026-10-26
