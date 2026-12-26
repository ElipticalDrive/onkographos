# Morton Code Encoding/Decoding

Also called: Morton Code Ordering, Morton Order (Z-order curve), Morton Order Indexing, Morton/Z-order indexing, Z-order curve, Z-order curve encoding, Z-order encoding, Z-order indexing

## Overview
Morton Code Encoding/Decoding is a method to rearrange pixels or voxels from an $n$-dimensional regular grid into a linear 1D form using the Morton Space Filling Curve (MSFC), also known as the Z-order curve [S1]. It converts multi-dimensional integer coordinates into a single 1D Morton index by interleaving their binary representations, thereby preserving spatial locality such that geometrically adjacent points have close linear indices [S1][S14, unofficial]. This ordering reduces the number of disk seek operations required to access subsets of data with similar properties, as indices are sorted by value and similar data points are placed contiguously in memory or on disk [S7, unofficial]. It builds on the parent principle of space-filling curves to optimize cache performance [G].

## How it works
**Inputs and Outputs:**
*   **Encoding:** Input is an $n$-dimensional coordinate vector $(c_0, c_1, \dots, c_{n-1})$ of non-negative integers. Output is a single linear index $M$ (Morton code), typically stored as an unsigned integer or `int32` depending on the implementation [S7, unofficial][S9].
*   **Decoding:** Input is a Morton code $M$. Output is the $n$-dimensional coordinate vector $(c_0, c_1, \dots, c_{n-1})$ [S7, unofficial][S9].

**Data Structures:**
*   **Naive Implementation:** No auxiliary structures. Operates directly on integer types (e.g., `uint64_t` for 3D) [S14, unofficial].
*   **Lookup Table Implementation (for performance):**
    *   `Table`: A flat array of size `dimensions * tableSize`. `Table[dim * tableSize + val]` stores the precomputed interleaved bits for coordinate value `val` in dimension `dim` [S7, unofficial].
    *   `Magic`: An array of `uint64` constants used to isolate and shift bits during decoding without loops [S7, unofficial].

**Numbered Steps:**

1.  **Encoding (Naive Bit Interleaving):**
    For each bit index $i$ from 0 to $B-1$ (where $B$ is the number of bits per coordinate, e.g., 21 for 3D `uint64`):
    *   Extract the $i$-th bit of each coordinate component $c_k$ [S14, unofficial].
    *   Shift the bit to its position in the Morton code [S14, unofficial]. For 3D, the bit from $x$ goes to position $3i$, $y$ to $3i+1$, and $z$ to $3i+2$ [S14, unofficial].
    *   Combine using bitwise OR [S14, unofficial].

2.  **Decoding (Naive Bit Extraction):**
    For each bit index $i$ from 0 to $\lfloor (W/n) - 1 \rfloor$ (where $W$ is the width of the Morton code type in bits, and $n$ is the dimension):
    *   Extract the bit at position $ni + k$ from $M$ for each dimension $k \in [0, n-1]$ [S14, unofficial].
    *   Shift the extracted bit back to position $i$ in the coordinate component $c_k$ [S14, unofficial].
    *   Combine using bitwise OR [S14, unofficial].

3.  **Encoding (Lookup Table Method):**
    *   Initialize result $M = 0$.
    *   For each dimension $k$ from 0 to $n-1$:
        *   Retrieve precomputed value $V = \text{Table}[k \times \text{tableSize} + c_k]$ [S7, unofficial].
        *   Update $M = M \mid V$ [S7, unofficial].

4.  **Decoding (Magic Bits Method):**
    *   For each dimension $k$ from 0 to $n-1$:
        *   Initialize $r = (M \gg k) \& \text{Magic}[0]$ [S7, unofficial].
        *   For $j$ from 0 to $\text{len}(\text{Magic})-2$:
            *   $r = (r \oplus (r \gg ((n-1) \times (1 \ll j)))) \& \text{Magic}[j+1]$ [S7, unofficial].
        *   Set $c_k = \text{uint32}(r)$ [S7, unofficial].

**Formulas:**

*   **Naive 3D Encoding:**
    $$ M = \bigvee_{i=0}^{20} \left( (x \& (1 \ll i)) \ll 3i \right) \lor \left( (y \& (1 \ll i)) \ll (3i+1) \right) \lor \left( (z \& (1 \ll i)) \ll (3i+2) \right) $$
    Where $\lor$ is bitwise OR, $\&$ is bitwise AND, and $\ll$ is left shift [S14, unofficial].

*   **Naive 3D Decoding:**
    $$ x = \bigvee_{i=0}^{20} \left( (M \& (1 \ll (3i))) \gg i \right) $$
    $$ y = \bigvee_{i=0}^{20} \left( (M \& (1 \ll (3i+1))) \gg i \right) $$
    $$ z = \bigvee_{i=0}^{20} \left( (M \& (1 \ll (3i+2))) \gg i \right) $$
    Where the loop limit is $\lfloor 64/3 \rfloor = 21$ (indices 0 to 20) for 64-bit codes [S14, unofficial].

*   **Magic Bits Decoding (General N-D):**
    $$ r_k = \text{IterativeMask}\left( (M \gg k) \& M_0, M_1, \dots, M_{L-1} \right) $$
    Where $M_j$ are the magic constants and the iteration performs parallel bit extraction [S7, unofficial].

**Parameters:**
*   **Dimensions ($n$):** Number of coordinate components. Supported values are typically 2, 3, and 4, limited by the width of the unsigned integer type (e.g., `uint64_t` supports up to 6 dimensions theoretically) [S7, unofficial].
*   **Table Size:** The maximum value for any single coordinate component that can be encoded, determining the lookup table length [S7, unofficial]. For 3D with `uint64`, the max coordinate is $2^{20}-1$ if the table size is $2^{20}$ [S7, unofficial].
*   **Coordinate Range:** Coordinates must be non-negative integers [S7, unofficial]. In specific implementations (e.g., CUDA kernels), coordinates may be constrained to $[0, 128)$ for `int32` tensors [S9].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def morton_encode_naive(x: int, y: int, z: int) -> int:
    """
    Encodes 3D integer coordinates into a 64-bit Morton code using naive bit interleaving.
    Assumes x, y, z are non-negative and fit within 21 bits each.
    """
    answer = 0
    # Iterate through bits. 64 bits / 3 dimensions = 21 bits per coordinate max.
    for i in range(21):
        # Extract i-th bit of x, y, z
        bit_x = (x >> i) & 1
        bit_y = (y >> i) & 1
        bit_z = (z >> i) & 1
        
        # Place bits in Morton code at positions 3i, 3i+1, 3i+2
        answer |= (bit_x << (3 * i))
        answer |= (bit_y << (3 * i + 1))
        answer |= (bit_z << (3 * i + 2))
        
    return answer

def morton_decode_naive(morton: int) -> tuple:
    """
    Decodes a 64-bit Morton code back into 3D integer coordinates.
    """
    x = 0
    y = 0
    z = 0
    
    # Iterate through bits. 64 bits / 3 dimensions = 21 bits per coordinate max.
    for i in range(21):
        # Extract bits from Morton code
        bit_x = (morton >> (3 * i)) & 1
        bit_y = (morton >> (3 * i + 1)) & 1
        bit_z = (morton >> (3 * i + 2)) & 1
        
        # Place bits back into coordinates
        x |= (bit_x << i)
        y |= (bit_y << i)
        z |= (bit_z << i)
        
    return (x, y, z)

def morton_encode_lookup(vector: list, table: list, table_size: int) -> int:
    """
    Encodes N-dimensional coordinates using a precomputed lookup table.
    vector: list of integers representing coordinates [c0, c1, ...]
    table: flat list where table[dim * table_size + val] contains interleaved bits
    table_size: maximum value for any coordinate component
    """
    result = 0
    dimensions = len(vector)
    
    for k, v in enumerate(vector):
        if v >= table_size:
            raise ValueError(f"Coordinate {k} value {v} exceeds table size {table_size}")
        # Retrieve precomputed interleaved bits for this dimension and value
        result |= table[k * table_size + v]
        
    return result

def morton_decode_magic(code: int, magic: list, dimensions: int) -> list:
    """
    Decodes a Morton code using magic bit constants.
    code: the Morton code integer
    magic: list of uint64 magic constants [M0, M1, ...]
    dimensions: number of dimensions (n)
    """
    result = [0] * dimensions
    d = dimensions
    
    for i in range(d):
        # Extract bits for dimension i
        r = (code >> i) & magic[0]
        
        # Iteratively mask to separate interleaved bits
        for j in range(len(magic) - 1):
            # Shift right by (n-1) * 2^j
            shift = (d - 1) * (1 << j)
            r = (r ^ (r >> shift)) & magic[j + 1]
            
        result[i] = r
        
    return result
```

**Edge Cases and Pitfalls:**
*   **Overflow:** The Morton code width is limited by the integer type. For 3D coordinates using `uint64_t`, the maximum coordinate value is $2^{20}-1$ (since $3 \times 21 = 63$ bits used). Exceeding this causes bit collision [S7, unofficial].
*   **Input Validation:** Encoding must validate that input vector length does not exceed dimensions and that coordinate values do not exceed the lookup table size (if using LUT) [S7, unofficial].
*   **Decoding Edge Case:** If dimensions is 0 or magic array is empty, decoding returns nil/empty [S7, unofficial].
*   **Coordinate Sign:** Morton codes are typically unsigned. Coordinates must be non-negative integers before encoding [S7, unofficial].

## Subtopics

### [Morton Index Calculation via Byte-Lookup Table](2384-morton-index-calculation-via-byte-lookup-table.md)
A method to compute the Morton index for a 3D voxel position $(x, y, z)$ by using precomputed lookup tables for each byte of the coordinates, avoiding expensive bitwise interleaving operations. It sets itself apart from naive bitwise interleaving by trading memory access for computational simplicity, and from general Morton encoding by optimizing specifically for chunked voxel data with a hard limit of $256^3$ voxels per chunk. It builds on [Morton Code Encoding/Decoding](1700-morton-code-encoding-decoding.md).

### [Morton Code Generation for Octrees](4673-morton-code-generation-for-octrees.md)
This method generates unique hierarchical spatial keys for octree cells by recursively concatenating binary octant indices to a parent key. It solves the problem of identifying cells both spatially and hierarchically within a dense or sparse octree structure, enabling efficient neighbor and parent lookups. Unlike standard Morton encoding which interleaves global coordinates, this approach builds keys based on the tree's traversal path, where each level adds exactly three bits to the key length.

### [2D Morton Code](4680-2d-morton-code.md)
The 2D Morton Code maps two-dimensional grid coordinates $(x, y)$ into a one-dimensional integer index by interleaving their binary representations, building on [Morton Code Encoding/Decoding](1700-morton-code-encoding-decoding.md). It preserves spatial locality for dense grids and differs from 3D Morton codes by operating on two dimensions and from Hilbert curves by using direct bit interleaving rather than recursive traversal [G].

### [Morton Code Spatial Sorting](4818-morton-code-spatial-sorting.md)
Morton Code Spatial Sorting reorders a set of 3D primitives (such as Gaussian splats or voxel blocks) by their spatial coordinates using a one-dimensional Morton code (Z-order curve) to maximize spatial locality in memory. This ordering ensures that geometrically adjacent primitives are stored contiguously, which significantly improves CPU cache hit rates and reduces memory bandwidth pressure during traversal. It sets itself apart from pure random shuffling (which destroys locality) and pure shuffled Morton orders (which balance locality with hardware load balancing) by prioritizing strict spatial coherence for compression and cache efficiency.

### [Morton Order Indexing for Out-of-Core Rendering](6826-morton-order-indexing-for-out-of-core-rendering.md)
Morton Order Indexing for Out-of-Core Rendering is a data organization scheme that sorts voxel indices based on spatial locality using a recursive Z-shaped curve traversal, reducing disk seek operations by storing similar color/function values contiguously. It differs from standard Morton Code Encoding by integrating the spatial index with a histogram-based look-up table to manage variable-sized voxelsets on disk, enabling efficient out-of-core retrieval.

### [Morton Packing for Texture Atlases](6996-morton-packing-for-texture-atlases.md)
Morton Packing for Texture Atlases is a strategy to pack block-level charts into a 2D atlas using Morton ordering to maximize spatio-temporal coherence. It solves the problem of efficiently encoding high-quality textures alongside compressed geometry in sparse volume data structures where the set of occupied blocks varies per frame. Unlike methods that sacrifice spatial coherence for efficiency or require expensive temporal tracking, this approach preserves 3D spatial structure in the 2D atlas by mapping sorted 3D Morton codes to 2D Morton coordinates.

### Morton Code Encoding/Decoding for Voxel Corners
This variant converts all voxel corners to Morton codes to create a unique list of points to solve, sorts the list, and removes duplicates to identify unique corners [S12, unofficial]. For every encoded unique point, it finds all neighbors and uses a simplification algorithm to solve a linear system, storing the result in an array indexed by the Morton code [S12, unofficial]. During decoding, it iterates over all voxels, finds Morton codes for all corners, and uses binary search in the Morton codes array to find the index for the corner, then looks up the result array to retrieve the calculated distance value [S12, unofficial].

## Operating characteristics
*   **Time Complexity:**
    *   Naive Encoding/Decoding: $O(B)$, where $B$ is the number of bits in the coordinate (e.g., 21 iterations for 3D `uint64`) [S14, unofficial].
    *   Lookup Table Encoding: $O(n)$, where $n$ is the number of dimensions, assuming $O(1)$ table lookup [S7, unofficial].
    *   Magic Bits Decoding: $O(n \cdot \log B)$, where the number of magic bit operations is logarithmic with respect to the bit width [S7, unofficial].
*   **Memory Complexity:**
    *   Naive: $O(1)$ auxiliary space.
    *   Lookup Table: $O(n \cdot S)$, where $S$ is the table size (max coordinate value) [S7, unofficial]. For 3D `uint64` with $S=2^{20}$, this is significant ($3 \times 2^{20} \times 8$ bytes $\approx 48$ MB) [S7, unofficial].
*   **Measured Performance:**
    *   Naive bit interleaving is simple but slow for large datasets due to loop overhead [S7, unofficial].
    *   Lookup tables and magic bits are faster, trading memory for speed [S7, unofficial].
    *   Morton ordering reduces disk seek operations to a worst-case of 8 seeks for accessing any rectangular $n \times n$ subset in a 3D octree, usually fewer [S7, unofficial].
*   **Strengths:**
    *   Preserves spatial locality, improving cache performance for volume rendering and ray tracing [G].
    *   Hierarchical: Morton order for a higher tree level corresponds to the order of the coarser version of the grid [S13].
    *   Simple to implement (naive version) [G].
*   **Limitations:**
    *   Bit interleaving is not a perfect space-filling curve (Hilbert is better for locality but more complex) [G].
    *   Limited by integer width (e.g., 64-bit limits 3D coordinates to 21 bits) [S7, unofficial].
    *   Lookup table method requires significant memory for large coordinate ranges [S7, unofficial].
*   **When to Use:**
    *   When spatial locality is critical for cache performance (e.g., sparse voxel octrees, GPU ray tracing) [G].
    *   When out-of-core rendering requires minimizing disk seeks [G].
*   **When Not to Use:**
    *   When coordinates exceed the bit-width limits of the chosen integer type [G].
    *   When Hilbert curve's superior locality is required and performance cost is acceptable [G].

## Background
Morton order was initially proposed by G. M. Morton in 1966 [S1]. It is a linearization of an $n$-dimensional grid corresponding to the order of leaf nodes encountered during a post-order depth-first traversal of the corresponding $2^n$-tree (quadtree in 2D, octree in 3D) [S13]. The Morton code of a cell is its index in this order, obtained by hierarchically subdividing a Z-shaped space-filling curve [S13]. It is used in computer graphics for spatial indexing, particularly in sparse voxel octrees and out-of-core rendering systems to optimize data access patterns [S1][S7, unofficial].

## Sources
[S1] n-Dimensional Sparse Voxel Trees for Compact Representation of Dimensionally Upscaled Voxelized Three-Dimensional Scenes, https://doi.org/10.12700/aph.22.9.2025.9.1, fetched 2026-10-27
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
[S3] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S4] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S5] Vox-Fusion: Dense Tracking and Mapping with Voxel-based Neural Implicit Representation, https://doi.org/10.1109/ismar55827.2022.00066, fetched 2026-10-26
[S6] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S7] Interactive Visualization of Very Large Datasets Using an Out-of-Core Point-based Approach, https://core.ac.uk/download/484268453.pdf, fetched 2026-10-27 (unofficial)
[S8] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S9] Morton/Z-order indexing — enoki 0.1.0 documentation, https://enoki.readthedocs.io/en/master/morton.html, fetched 2026-10-27
[S10] GitHub - Jsewill/morton: A Morton Order (Z-Order Curve) library ..., https://github.com/Jsewill/morton, fetched 2026-10-27 (unofficial)
[S11] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
[S12] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S13] Out-of-Core Construction of Sparse Voxel Octrees, https://graphics.cs.kuleuven.be/publications/BLD13OCCSVO/BLD13OCCSVO_paper.pdf, fetched 2026-10-27
[S14] Out-Of-Core construction of Sparse Voxel Octrees - Jeroen Baert's Blog, https://www.forceflow.be/2012/07/24/out-of-core-construction-of-sparse-voxel-octrees/, fetched 2026-10-30 (unofficial)
[S15] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
