# Voxel Grid Indexing
Also called: Voxel Grids, Voxel Indexing

## Overview
Voxel Grid Indexing maps multi-dimensional integer voxel coordinates $(i, j, k)$ to a single 1D linear memory offset to enable efficient random access in dense volume representations [S2, S3, S5, S6, unofficial]. It solves the problem of translating spatial queries into contiguous memory addresses using a "ravel" operation (a series of products and sums), which provides the fastest possible query time for dense grids [S9, unofficial]. It sets itself apart from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by allocating memory for the entire bounding volume regardless of occupancy, and from [Morton Code Encoding/Decoding](1700-morton-code-encoding-decoding.md) by using arithmetic strides rather than bitwise interleaving for linearization [S8, S9, unofficial].

## How it works
**Inputs:**
- Grid dimensions: $D = (D_x, D_y, D_z)$ representing the number of voxels along each axis [S3, S5, S6, unofficial].
- Voxel coordinates: $(i, j, k)$ where $0 \le i < D_x$, $0 \le j < D_y$, $0 \le k < D_z$ [S3, S5, unofficial].
- Optional padding: A padding factor $P$ (typically 1) added to dimensions to handle boundary/neighbor checks without wrapping or invalid memory access [S2, S4, unofficial].

**Outputs:**
- Linear index $I$: An integer offset into a 1D array (e.g., `TArray<BlockType>` or contiguous buffer) [S2, S5, unofficial].

**Data Structures:**
- The grid is stored as a 1D array of size $N = D_x \times D_y \times D_z$ [S9, unofficial]. Padded implementations use size $(D_x+P)(D_y+P)(D_z+P)$ [S2, unofficial].
- Memory layout follows a consistent row-major convention, though the fastest-varying axis differs by implementation [S3, S6, unofficial].

**Formulas:**

1.  **Standard Row-Major Indexing (No Padding):**
    The linear index $I$ is computed as [S3, S6, unofficial]:
    $$ I = i \cdot (D_y \cdot D_z) + j \cdot D_z + k $$
    Note: Some implementations vary the fastest-varying axis. For example, S6 uses $I = (k \cdot D_y + j) \cdot D_x + i$, where $x$ is the innermost dimension [S6, unofficial].

2.  **Padded Indexing (Boundary Handling):**
    To allow neighbor lookups at grid boundaries without clamping or branching, a padding of 1 voxel is added to each dimension [S2, S4, unofficial]. Let $P=1$. The padded dimensions are $D'_x = D_x + 1$, $D'_y = D_y + 1$, $D'_z = D_z + 1$ [S4, unofficial]. The index for coordinate $(x, y, z)$ is [S4, unofficial]:
    $$ I = (x + 1) \cdot (D'_y \cdot D'_z) + (y + 1) \cdot D'_z + (z + 1) $$
    Alternatively, with a uniform side size $S = \text{sectionSide} + 1$ [S2, unofficial]:
    $$ I = i \cdot S^2 + j \cdot S + k $$

3.  **Inverse Mapping (Linear to Coordinates):**
    Given $I$ and dimensions $D_x, D_y, D_z$ [S3, unofficial]:
    $$ i = \lfloor I / (D_y \cdot D_z) \rfloor $$
    $$ rem = I \pmod{D_y \cdot D_z} $$
    $$ j = \lfloor rem / D_z \rfloor $$
    $$ k = rem \pmod{D_z} $$
    This is implemented via repeated integer division and modulo [S1, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(i, j, k, dims):
    """
    Computes the 1D linear index for a 3D voxel grid.
    dims: tuple (Dx, Dy, Dz)
    """
    Dx, Dy, Dz = dims
    return i * (Dy * Dz) + j * Dz + k

def compute_linear_index_padded(i, j, k, section_side):
    """
    Computes index with 1-voxel padding for boundary safety.
    section_side: base dimension per chunk (e.g., 16)
    """
    side_size = section_side + 1
    return i * (side_size * side_size) + j * side_size + k

def decode_linear_index(idx, dims):
    """
    Decodes a linear index back to 3D coordinates.
    """
    Dx, Dy, Dz = dims
    i = idx // (Dy * Dz)
    remainder = idx % (Dy * Dz)
    j = remainder // Dz
    k = remainder % Dz
    return (i, j, k)

def decode_linear_index_padded(idx, section_side):
    """
    Decodes linear index with padding.
    """
    side_size = section_side + 1
    i = idx // (side_size * side_size)
    remainder = idx % (side_size * side_size)
    j = remainder // side_size
    k = remainder % side_size
    return (i, j, k)
```

**Edge Cases and Pitfalls:**
- **Boundary Access:** Without padding, accessing neighbors of boundary voxels requires clamping or conditional checks, which breaks coalesced memory access in shaders [S2, unofficial]. Padding adds memory overhead but simplifies logic [S4, unofficial].
- **Dimension Order:** The formula depends on the memory layout convention (which axis is contiguous). S3 and S6 use different fastest-varying axes ($z$ vs $x$). Implementers must verify the stride order against their specific renderer's memory layout [S3, S6, unofficial].

## Subtopics

### [Coordinate Space Conversion](1785-coordinate-space-conversion.md)
Coordinate Space Conversion defines the mappings between continuous world positions, continuous voxel coordinates, discrete integer voxel indices, block coordinates, and linear cell IDs within a voxel grid. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment. It sets itself apart from [Voxel Space Setup](3520-voxel-space-setup.md) by explicitly handling the initialization of the bounding volume and transformation matrices, and from [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md) by defining the spatial extent and padding rather than just the value sampling point.

### [Voxel Grid Initialization](2168-voxel-grid-initialization.md)
Voxel Grid Initialization establishes the foundational data structures and memory layouts required for volume rendering, specifically configuring scene boundaries, grid resolutions, and active voxel states. It solves the problem of transitioning from abstract scene parameters to a concrete, addressable 3D grid representation. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by focusing on memory allocation and state activation rather than coordinate transformation, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by handling the initial population of dense or semi-dense grids before sparsification strategies are applied [G].

### [World to UVW Normalization](2229-world-to-uvw-normalization.md)
World to UVW Normalization maps continuous 3D world coordinates into a normalized discrete grid space, typically $[0, 1]^3$ or $[-1, 1]^3$, to facilitate voxel indexing or texture sampling. It solves the alignment problem between arbitrary geometric extents and the fixed resolution of a volume grid [G]. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by explicitly handling the scaling to grid dimensions rather than just basis changes, and from [Voxel Grid Initialization](2168-voxel-grid-initialization.md) by focusing on the runtime coordinate transformation logic rather than memory allocation [G].

### [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md)
Bitstream Voxel Position Encoding is a method to encode the 3D position of a voxel into a linear bitstream for tree traversal, where each child index is determined by 3 bits. It solves the problem of mapping spatial coordinates to a hierarchical structure (such as an Octree) by creating a deterministic bit sequence that guides navigation from the root to the leaf node representing the voxel.

### [Grid Embedding](4454-grid-embedding.md)
Grid Embedding is a learnable lookup table that maps discrete model identifiers to a dense 3D spatial grid of latent codes, structured as a 4D tensor. It retrieves shape-specific latent codes indexed by model ID during the forward pass. Unlike sibling methods that focus on coordinate-to-feature hashing or sparse storage, Grid Embedding explicitly structures the latent codes as a dense volumetric grid per model.

### [Coarse Geometry Searching](4759-coarse-geometry-searching.md)
Coarse geometry searching is a two-stage optimization process where the first stage efficiently identifies the 3D areas of interest (geometry) using a low-resolution voxel grid with view-invariant color, thereby reducing the number of queried points for the fine detail stage. It distinguishes itself from sibling methods like [Spatial Hashing](5002-spatial-hashing.md) by explicitly optimizing a dense, low-resolution grid to generate an occupancy mask for pruning, rather than relying on static hashing or sparse chunking structures.

### [Spatial Hashing](5002-spatial-hashing.md)
Spatial Hashing maps 3D world positions to hierarchical string-based spatial hashes and vice versa, enabling efficient traversal of a voxel hierarchy without storing explicit grid structures. In general volume rendering, it maps 3D brick coordinates to a 1D hash table index using $x \cdot p_1 \oplus y \cdot p_2 \oplus z \cdot p_3 \mod N$, where $p_1, p_2, p_3$ are large primes and $N$ is the table size. It differs from flat spatial hashing by using a fixed-depth 12-level octal encoding where each character represents a 2×2×2 voxel block, allowing direct conversion between coordinates and region boundaries.

### [Memory Layout and Data Mapping](8133-memory-layout-and-data-mapping.md)
Memory Layout and Data Mapping defines how a 3D voxel grid is serialized into a contiguous 1D memory buffer and how coordinates are converted between logical 3D indices (IJK) and linear array offsets [G]. It solves the problem of efficient random access and cache-friendly iteration for dense volume data [G]. It distinguishes itself from sibling methods by focusing strictly on the arithmetic of index computation and buffer storage, whereas [Coordinate Space Conversion](1785-coordinate-space-conversion.md) handles physical unit transformations, [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) handles non-contiguous sparse structures, and [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) focuses on compressed positional metadata [G].

### [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md)
Sparse Voxel Storage and Chunking is a family of data structures for volumetric data that allocate memory only for non-empty regions, typically organizing voxels into fixed-size blocks to improve cache locality and query performance [G]. It solves the memory inefficiency of dense grids where most voxels are empty [G]. Unlike sibling methods that map individual voxels directly to hash tables or use pure pointer-based octrees, this family groups voxels into structured blocks for bulk operations and hierarchical traversal [G]. See [Sparse Voxel Grid](8021-sparse-voxel-grid.md), [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md), [OpenVDB Volume Grid Storage](14574-openvdb-volume-grid-storage.md), and [Sparse Chunk Storage (HashMap + 3D Array)](20101-sparse-chunk-storage-hashmap-3d-array.md) for specific implementations [G].

### [Index Computation and Mapping](15596-index-computation-and-mapping.md)
Index Computation and Mapping translates continuous 3D geometric coordinates into discrete linear array indices within a voxel grid [G]. It solves spatial lookup in dense volume representations by converting positions into memory offsets [G]. It differs from [Uniform Grid Adjacent Cell Indexing](2992-uniform-grid-adjacent-cell-indexing.md) by targeting single-point primary lookup rather than neighborhood traversal, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by operating on dense, regularly spaced grids [G].

### [Bonxai](16862-bonxai.md)
Bonxai is a header-only C++ sparse voxel grid library designed to represent 3D space, specifically intended to replace simple hash table maps in LiDAR odometry pipelines. It addresses the performance bottlenecks of nearest neighbor searches and point removal operations found in previous implementations like `VoxelHashMap`. Unlike flat hash tables, Bonxai uses a hierarchical structure with dense leaf nodes, which significantly accelerates query operations at the cost of increased memory consumption proportional to data sparsity.

### Data Collection from Indices
Data Collection from Indices extracts data from a tensor given a list of indices, handling both 2D and 3D data tensors [S10, unofficial]. It reshapes data to 2D (flattening the first two dimensions) if it is 3D, or keeps it as 2D if it is 2D, and calculates a combined point index to flatten the indexing for efficient retrieval [S10, unofficial].

## Operating characteristics
- **Time Complexity:** Index computation is $O(1)$ with a constant number of multiplications and additions [S9, unofficial].
- **Memory Complexity:** Cubic with respect to resolution, $O(N^3)$ where $N$ is the grid dimension per axis [S8, S9, unofficial].
- **Measured Performance:** Dense voxel grids provide the fastest query times for occupancy checks because they rely on simple arithmetic ravel operations rather than tree traversal or hash lookups [S9, unofficial].
- **Scaling:** Performance degrades rapidly as resolution increases due to cubic memory growth. High-resolution grids are prohibitive for large scenes unless sparsity is exploited [S9, unofficial].
- **Strengths:** Fastest possible random access [S9, unofficial].
- **Limitations:** Memory inefficient for sparse scenes; cannot easily represent varying resolution; does not exploit natural symmetries in the same way as neural implicit representations [S8, unofficial].
- **When to use:** Small to medium scenes with high occupancy; coarse geometry searching stages; when query speed is critical and memory is sufficient [S9, unofficial].
- **When not to use:** Large open-world scenes with high sparsity; high-resolution details where memory would be exhausted [S8, S9, unofficial].

## Background
Voxel grids are a fundamental representation in computer graphics and volume rendering, originating from the explicit discretization of 3D space into cubes [S8, unofficial]. The naive approach of storing metadata in an array for every voxel has been known to suffer from $O(N^3)$ storage requirements [S8, unofficial]. While Neural Radiance Fields (NeRF) and other implicit representations have gained popularity for exploiting symmetries and handling viewpoint-specific effects, voxel grids remain relevant for their query speed and simplicity, often used in hybrid approaches or for coarse geometry culling [S8, S9, unofficial]. The method of linearizing indices via row-major strides is a standard technique in dense array programming, widely adopted in early volume rendering systems and modern GPU-based voxel engines [S1, S2, S5, unofficial].

## Sources
[S1] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S2] Manolo94/UE5MinecraftClone, https://github.com/Manolo94/UE5MinecraftClone, fetched 2026-10-26 (unofficial)
[S3] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S4] dmadevice/streaming-binary-greedy-meshing, https://github.com/dmadevice/streaming-binary-greedy-meshing, fetched 2026-10-27 (unofficial)
[S5] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S6] wlim33/vox-ocean, https://github.com/wlim33/vox-ocean, fetched 2026-10-27 (unofficial)
[S7] https://github.com/google-research/google-research/blob/master/tf3d/utils/voxel_utils.py, fetched 2026-10-27 (unofficial)
[S8] A Visual Exploration of Neural Radiance Fields, https://djrhails.github.io/post--radiance-fields/, fetched 2026-10-29 (unofficial)
[S9] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S10] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
