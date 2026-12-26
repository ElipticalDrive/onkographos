# Hash Grids

Also called: Coordinate Hashing, Hash Encoding (HE), Vertex Hashing for Voxel Grid

## Overview
Hash Grids are a sparse data structure method that maps 3D spatial coordinates to a compact hash table to store volumetric or geometric data, eliminating the need to store empty cells [S1][S2, S3, unofficial]. In neural rendering, it specifically refers to Hash Encoding (HE), a position encoding technique that normalizes scene space, quantizes coordinates, and uses a hash table with cubic interpolation to feed position information into an MLP [S4]. It sets itself apart from [SparseGrid](904-sparsegrid.md) by using a perfect hash function (row displacement) to guarantee no collisions for static data, whereas SparseGrid typically uses open addressing or chaining [G].

## How it works
**Inputs:** A set of 3D coordinates (vertices or voxel centers) and their associated data (values, normals, or feature vectors) [S2, S3, unofficial][S4].
**Outputs:** A compressed hash table structure allowing constant-time retrieval of data for any given coordinate [S2, S3, unofficial].

**Data Structures:**
The implementation depends on the variant:
1.  **Perfect Hash (Static Sparse Matrix/Grid):** Consists of four static arrays [S2, S3, unofficial]:
    *   `L`: 1D array of machine words containing indexes of all cell items.
    *   `H`: Linearized and hashed 3D array of machine word indexes into `L`. The item list size for cell $i$ is $H[i] - H[i+1]$ [S2, S3, unofficial].
    *   `O`: Offset table, a linearized 2D array of machine word indexes into `H`, size $M_y \times M_z$.
    *   `D`: Domain bits array, size $N = M_x \times M_y \times M_z$. One bit per cell; $D[i]=1$ if the cell is not empty [S2, S3, unofficial].
2.  **Hash Encoding (Neural/HE):**
    *   `Hash Table`: A 1D array of learnable feature vectors (embeddings) [S4].
    *   `Grid Size`: A tensor defining the resolution of the hash grid at each level [S8, unofficial].

**Algorithm: Perfect Hash Construction (Row Displacement Compression) [S1]**
This method computes a perfect hash function with no collisions for static sparse 3D matrices [S1][S2, S3, unofficial].

1.  **Bounding Box & Dimensions:** Compute the scene's bounding box [S2, S3, unofficial]. Determine grid dimensions $M_x, M_y, M_z$ using a grid heuristic [S2, S3, unofficial].
2.  **Domain Bits Initialization:** Allocate array `D` of size $N = M_x \times M_y \times M_z$ [S2, S3, unofficial]. Initialize all bits to zero [S2, S3, unofficial].
3.  **Mark Occupied Cells:** For each item (e.g., triangle or voxel) whose bounding box intersects cell $i$, set $D[i] = 1$ [S3, unofficial]. Cells are indexed in 1D as:
    $$d(x, y, z) = ((M_y \times z) + y) \times M_x + x$$
4.  **Offset Table Allocation:** Allocate offset table `O` of size $M_y \times M_z$ [S2, S3, unofficial]. Allocate a temporary bit array `bH` of size $2 \times (\text{number of non-empty cells})$, initialized to zero [S2, S3, unofficial].
5.  **Row Displacement:** For each grid row $(y, z)$ in `O`:
    *   Find the smallest offset starting from the previous row's offset [S2, S3, unofficial].
    *   Check for collisions in the row's bits $D[d(0, y, z) \dots d(M_x-1, y, z)]$ against `bH` [S2, S3, unofficial].
    *   If a collision occurs, increment the offset and re-check [S2, S3, unofficial].
    *   Once a collision-free offset is found, record it in `O[y, z]` and mark the used positions in `bH` [S2, S3, unofficial].
6.  **Hash Table Population:** Copy non-zero elements from the sparse matrix `C` to hash table `H` at position $H[O[i] + j]$ [S1]. The hash function is $h(i, j) = O[i] + j$ [S1].
7.  **Encoding:** Encode non-zero elements using either domain bits (matrix `D`) or position tags (storing a tag in `H` identifying the position in `C`) [S1].

**Algorithm: Hash Encoding (HE) for Neural Rendering [S4]**
This method encodes position information for neural networks [S4].

1.  **Normalization:** Normalize scene space using the L-infinity norm ($L_\infty$) to compress the scene into a unit cube [S4].
2.  **Quantization:** Quantify coordinates for each vertex based on the grid resolution [S4].
3.  **Hashing:** Compute the hash index for a coordinate [S4]. A common implementation uses a multiplicative hash with prime constants [S5, S6, unofficial]:
    ```python
    def hash(coords, log2_hashmap_size):
        """
        coords: tensor of shape (..., D) where D <= 7
        log2_hashmap_size: logarithm of T w.r.t 2
        """
        primes = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]
        idx = 0
        for i, c in enumerate(coords):
            idx ^= c * primes[i]
        return idx % (1 << log2_hashmap_size)
    ```
4.  **Lookup & Interpolation:** For a given input, determine associated small vertices (neighbors in the grid), locate indices in the Hash Table, retrieve values, and perform cubic interpolation [S4].
5.  **Network Input:** Link interpolations together and pass into an MLP network [S4].

**Parameters:**
*   `log2_hashmap_size`: Logarithm of hash table size $T$ with respect to 2 [S6, unofficial].
*   `Norm type`: $L_\infty$ is used to compress space into a cube [S4].

**Edge Cases and Pitfalls:**
*   **Collisions:** In standard hash tables, collisions require resolution (chaining, probing), which complicates implementation [S10]. Perfect hashing avoids this for static data but requires $O(M^{3/2})$ worst-case construction time [S1].
*   **Memory Leaks:** In implementations using chaining (e.g., Integer Hash Map), memory leaks occur if the destructor is not called to traverse and delete all chain nodes [S7, unofficial].
*   **Inverse Mapping:** Standard hash functions map $n \to \theta$ but not $\theta \to n$ [S9]. Inverse mapping requires storing all voxel indices and their embeddings during initialization, consuming significant GPU memory (e.g., 5 GB) [S9].

## Subtopics

### [Dual Point Map Insertion with Linear Probing](3043-dual-point-map-insertion-with-linear-probing.md)
Stores dual points in a hash table using linear probing to handle collisions, mapping unique point identifiers to 3D positions via a combined 64-bit key-value pair. It builds on the hashing strategy of [Hash Grids](936-hash-grids.md) by hashing vertex positions to bucket indices [G].

### [Multi-Level Hashed Grid Construction](3402-multi-level-hashed-grid-construction.md)
An acceleration structure for volume rendering and ray tracing that combines the memory efficiency of row displacement compressed hash grids with the traversal speed of multi-level macrocells. It solves the problem of high memory consumption in classic multi-level array grids and the poor render performance of one-level hashed grids on large, sparse scanned scenes. It sets itself apart from [Hash Grids](936-hash-grids.md) by adding a macrocell hierarchy to skip empty regions, and from [Multi-Grid Merging](7905-multi-grid-merging.md) by focusing on single-grid construction rather than combining multiple grids [G].

### [Universal Hash Optimization](3456-universal-hash-optimization.md)
Reduces hash collisions in sparse voxel octrees by distributing nodes uniformly across hash table buckets, which decreases the number of equality checks required during searches. It adapts a universal hash function to the octree structure to map node data directly to bucket indices.

### [SpatialHash3D](5113-spatialhash3d.md)
A spatial index structure using a uniform 3D hash grid to enable efficient nearest-neighbor and radius-based queries for static datasets, providing $O(1)$ cell lookup. It partitions space into uniform cells to avoid scanning all samples for every voxel in large static datasets. Unlike KD-trees or octrees, it offers a straightforward implementation with predictable performance for static data.

### [3D Coordinate Packing](5755-3d-coordinate-packing.md)
Converts three 3D voxel coordinates $(x, y, z)$ into a unique single integer key for hash map indexing. It is designed for sparse voxel grids where dimensions fit within specific bit limits, providing a compact key for direct addressing.

### [Hash Grid with Multiple Hash Functions](7678-hash-grid-with-multiple-hash-functions.md)
Alleviates hash collisions in neural radiance field (NeRF) training by using distinct hash functions for different spatial regions (leaf nodes). Unlike the standard Hash Grid which uses a single global hash function for all vertices, this method conditions the hash parameters on the leaf node index, ensuring that points mapped to the same warp-space coordinates from different leaf nodes do not collide in the hash table.

### Integer Hash Map with Chaining
A hash table implementation for integer keys using open addressing via chaining [S7, unofficial]. Supports hashing 2 or 4 integer keys into a single index, with separate structures for storing associated integer or float data [S7, unofficial]. Key generation masks and shifts keys (e.g., 2 keys: 10 bits each; 4 keys: 5 bits each) to form a 20-bit index [S7, unofficial]. Pitfall: Memory leaks if the destructor is not called to traverse and delete all chain nodes [S7, unofficial].

### Hash Fusion with Occupancy Grid
A method to address hash collisions by estimating individual probabilities for vertices corresponding to a feature vector and weighting them by their Area of Effect (AOE) with occupied cells [S9]. The final probability is $p_i = \sum_{k=1}^{K} w_i^k \times p_i^k$, where $w_i^k = AOE_i^k / \sum_{j=1}^{K} AOE_i^j$ [S9].

### Inverse Hash Mapping
A mechanism to retrieve original voxel indices from feature embeddings, needed for training but not provided by the standard hash function [S9]. It requires traversing all voxels during initialization to store corresponding embeddings, consuming significant GPU memory (e.g., 5 GB) [S9].

### Hash Table Address Translation
Using hash tables for address translation on GPUs instead of tree structures [S10]. Implementation complexity is driven by collision handling strategies [S10]. Used in real-time simulations (Hastings et al. [HMG05]) and 3D reconstruction of iso-surfaces (Nießner et al. [NZIS13]) [S10].

### Quotienting Hashing
A technique for storing sparse tables using almost information-theoretic minimal space by mapping indices from a sparse table of length $p$ to a hash table of length $r$ using a permutation and modulo operation, storing only the quotient to identify the original index [S11]. Uses $\lceil \log_2(p/r) \rceil$ bits to store the quotient, saving about $\log_2(r)$ bits compared to storing the key itself [S11].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ on average for standard hash tables [G]. Construction of perfect hash tables using row displacement compression has a worst-case time complexity of $O(M^{3/2})$ [S1].
*   **Memory Complexity:** Highly memory efficient for sparse data as it only stores non-empty cells [S1][S2, unofficial]. Perfect hashing minimizes unused entries in the hash table [S1].
*   **Performance:** Provides adequate render times without severe impact on time-to-image for sparse scenes [S3, unofficial]. Timings vary by scene density; for example, the "Buddha" scene (1.09M triangles) required 18.67 MB memory [S2, unofficial].
*   **Strengths:** Constant-time access, low memory overhead for sparse data, simple implementation for static data [S1, S10].
*   **Limitations:** Collision handling is complex for dynamic data [S10]. Perfect hashing is static and requires full data knowledge for construction [S1]. Inverse mapping is expensive in memory [S9].
*   **When to use:** Static sparse volumes, neural rendering position encoding, real-time collision detection [S10].
*   **When not to use:** When strict constant-time lookup is required without acceptable collision overhead, or when inverse mapping is needed without significant memory overhead [S9].

## Background
Hash Grids were introduced in 1977 by Aho and Ullman as a compaction scheme for transition diagrams of deterministic finite automata [S1]. The row displacement compression algorithm, a key technique for perfect hashing in this context, was later adapted for sparse matrix compression [S1][S2, unofficial]. In neural rendering, Hash Encoding (HE) normalizes scene space using an L-infinity norm, quantizes coordinates, and uses a hash table with cubic interpolation to feed position information into an MLP [S4].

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
