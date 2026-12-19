# Voxel Grid Indexing

Also called: Voxel Grids, Voxel Indexing

## Overview
Voxel Grid Indexing maps multi-dimensional integer coordinates $(i, j, k)$ to a single 1D linear memory offset in a dense array, enabling $O(1)$ random access to volumetric data [S2, S5, S9, unofficial]. It solves the problem of storing and retrieving discrete 3D spatial data in contiguous memory, which is critical for cache-efficient ray marching and occupancy queries [S9, unofficial]. Unlike [Morton Code Encoding/Decoding](1700-morton-code-encoding-decoding.md) which reorders indices for spatial locality, or [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) which allocates memory only for non-empty regions, Voxel Grid Indexing assumes a fully dense, regularly spaced grid where the index is a direct arithmetic function of the coordinates [S8, S9, unofficial].

## How it works
**Inputs:**
- Grid dimensions: $D_x, D_y, D_z$ (number of voxels along each axis) [S3, S5, unofficial].
- 3D integer coordinates: $(i, j, k)$ where $0 \le i < D_x$, $0 \le j < D_y$, $0 \le k < D_z$ [S3, S5, unofficial].
- Optional padding: A border of width $p$ (typically $p=1$) added to each dimension to facilitate neighbor lookups without boundary checks [S2, S4, unofficial].

**Outputs:**
- Linear index $I$: An integer offset into a 1D array (e.g., `TArray`, `std::vector`, or flat buffer) [S2, S5, unofficial].

**Data Structures:**
- The grid is stored as a contiguous 1D array of size $D_x \times D_y \times D_z$ (or $(D_x+p)(D_y+p)(D_z+p)$ if padded) [S2, S5, unofficial].
- Memory layout is typically row-major (x-fastest, then y, then z) [S6, S1, unofficial].

**Formulas:**
1. **Standard Row-Major Indexing (x-fastest):**
   $$ I = i + j \cdot D_x + k \cdot (D_x \cdot D_y) $$
   [S1, S5, S6, unofficial].
   *Note: Some implementations use z-fastest order, e.g., $I = x \cdot (D_y \cdot D_z) + y \cdot D_z + z$ [S3, unofficial].*

2. **Padded Indexing (with border $p=1$):**
   To handle boundary conditions for neighbor access, a 1-voxel padding is added. The effective dimension becomes $D' = D + 1$ [S2, unofficial].
   $[S4, unofficial]$ uses: $\text{INDEX}(x, y, z) = (y + 1) + (z + 1) \cdot \text{kPaddedSize} + (x + 1) \cdot \text{kPaddedArea}$ [S4, unofficial].

3. **Inverse Mapping (Linear to 3D):**
   Given $I$ and dimensions $D_x, D_y, D_z$:
   $$ k = I / (D_x \cdot D_y) $$
   $$ \text{rem} = I \pmod{D_x \cdot D_y} $$
   $$ j = \text{rem} / D_x $$
   $$ i = \text{rem} \pmod{D_x} $$
   [S1, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(i, j, k, dims):
    """
    Computes the 1D linear index for a 3D voxel coordinate in a dense grid.
    Assumes row-major memory layout with x as the fastest varying index.
    """
    Dx, Dy, Dz = dims
    return i + j * Dx + k * (Dx * Dy)

def compute_linear_index_padded(i, j, k, dims, padding=1):
    """
    Computes the 1D linear index with boundary padding.
    Effective dimension becomes D' = D + padding [S2, unofficial].
    """
    Dx, Dy, Dz = dims
    Dx_p = Dx + padding
    Dy_p = Dy + padding
    Dz_p = Dz + padding
    
    i_p = i + padding
    j_p = j + padding
    k_p = k + padding
    
    return i_p + j_p * Dx_p + k_p * (Dx_p * Dy_p)

def linear_to_3d(index, dims):
    """
    Converts a linear index back to 3D coordinates.
    """
    Dx, Dy, Dz = dims
    k = index // (Dx * Dy)
    rem = index % (Dx * Dy)
    j = rem // Dx
    i = rem % Dx
    return (i, j, k)
```

**Parameters:**
- `dims`: Grid resolution $(D_x, D_y, D_z)$ [S3, S5, unofficial].
- `padding`: Integer border size, typically 1 for neighbor checks [S2, S4, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Access:** Without padding, accessing neighbors at grid boundaries requires explicit clamping or checks, which breaks uniformity and can cause cache misses or out-of-bounds memory access [S2, unofficial].
- **Dimension Order:** The formula depends on the memory layout (row-major vs. column-major). The provided formulas assume x-fastest (row-major) [S6, S1, unofficial]. If the storage is y-fastest, the strides must be swapped [S5, unofficial].

## Subtopics

### [Coordinate Space Conversion](1785-coordinate-space-conversion.md)
Coordinate Space Conversion defines the mappings between continuous world positions, continuous voxel coordinates, discrete integer voxel indices, and linear cell IDs within a voxel grid. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment. It sets itself apart from [Voxel Space Setup](3520-voxel-space-setup.md) by explicitly handling the initialization of the bounding volume and transformation matrices, and from [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md) by defining the spatial extent and padding rather than just the value sampling point.

### [Voxel Grid Initialization](2168-voxel-grid-initialization.md)
Voxel Grid Initialization establishes the foundational data structures and memory layouts required for volume rendering, specifically configuring scene boundaries, grid resolutions, and active voxel states. It solves the problem of transitioning from abstract scene parameters to a concrete, addressable 3D grid representation. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by focusing on memory allocation and state activation rather than coordinate transformation, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by handling the initial population of dense or semi-dense grids before sparsification strategies are applied [G].

### [World to UVW Normalization](2229-world-to-uvw-normalization.md)
World to UVW Normalization maps continuous 3D world coordinates into a normalized discrete grid space, typically $[0, 1]^3$ or $[-1, 1]^3$, to facilitate voxel indexing or texture sampling. It solves the alignment problem between arbitrary geometric extents and the fixed resolution of a volume grid [G]. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by explicitly handling the scaling to grid dimensions rather than just basis changes, and from [Voxel Grid Initialization](2168-voxel-grid-initialization.md) by focusing on the runtime coordinate transformation logic rather than memory allocation [G].

### [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md)
Bitstream Voxel Position Encoding is a method to encode the 3D position of a voxel into a linear bitstream for tree traversal, where each child index is determined by 3 bits. It solves the problem of mapping spatial coordinates to a hierarchical structure (such as an Octree) by creating a deterministic bit sequence that guides navigation from the root to the leaf node representing the voxel.

### [Grid Embedding](4454-grid-embedding.md)
Grid Embedding is a method that maps discrete model identifiers to a dense 3D spatial grid of learnable latent codes, effectively creating a shape-specific latent space indexed by a 4D tensor. It solves the problem of associating geometric priors or feature embeddings with specific object instances in a batch, allowing the model to retrieve instance-specific spatial information during the forward pass. Unlike sibling methods that focus on coordinate-to-feature hashing or sparse storage, Grid Embedding explicitly structures the latent codes as a dense volumetric grid per model, enabling spatially aware latent manipulation.

### [Coarse Geometry Searching](4759-coarse-geometry-searching.md)
Coarse geometry searching is a two-stage optimization process where the first stage efficiently identifies the 3D areas of interest (geometry) using a low-resolution voxel grid with view-invariant color, thereby reducing the number of queried points for the fine detail stage. It distinguishes itself from sibling methods like [Spatial Hashing](5002-spatial-hashing.md) by explicitly optimizing a dense, low-resolution grid to generate an occupancy mask for pruning, rather than relying on static hashing or sparse chunking structures.

### [Spatial Hashing](5002-spatial-hashing.md)
Spatial Hashing maps 3D world positions to hierarchical string-based spatial hashes (keys) and vice versa, enabling efficient traversal of a voxel hierarchy without storing explicit grid structures. It differs from flat spatial hashing by using a fixed-depth 12-level octal encoding where each character represents a 2x2x2 voxel block, allowing direct conversion between coordinates and region boundaries. Unlike [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) which stores raw bits, this method compresses position into a human-readable string for hierarchical queries.

### [Memory Layout and Data Mapping](8133-memory-layout-and-data-mapping.md)
Memory Layout and Data Mapping defines how a 3D voxel grid is serialized into a contiguous 1D memory buffer and how coordinates are converted between logical 3D indices (IJK) and linear array offsets [G]. It solves the problem of efficient random access and cache-friendly iteration for dense volume data [G]. It distinguishes itself from sibling methods by focusing strictly on the arithmetic of index computation and buffer storage, whereas [Coordinate Space Conversion](1785-coordinate-space-conversion.md) handles physical unit transformations, [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) handles non-contiguous sparse structures, and [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) focuses on compressed positional metadata [G].

### [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md)
Sparse Voxel Storage and Chunking is a family of data structures for volumetric data that allocate memory only for non-empty regions, typically organizing voxels into fixed-size blocks to improve cache locality and query performance [G]. It solves the memory inefficiency of dense grids where most voxels are empty [G]. Unlike sibling methods that map individual voxels directly to hash tables or use pure pointer-based octrees, this family groups voxels into structured blocks for bulk operations and hierarchical traversal [G]. See [Sparse Voxel Grid](8021-sparse-voxel-grid.md), [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md), [OpenVDB Volume Grid Storage](14574-openvdb-volume-grid-storage.md), and [Sparse Chunk Storage (HashMap + 3D Array)](20101-sparse-chunk-storage-hashmap-3d-array.md) for specific implementations [G].

### [Index Computation and Mapping](15596-index-computation-and-mapping.md)
[G] Index Computation and Mapping translates continuous 3D geometric coordinates into discrete linear array indices within a voxel grid. [G] It solves spatial lookup in dense volume representations by converting positions into memory offsets. [G] It differs from [Uniform Grid Adjacent Cell Indexing](2992-uniform-grid-adjacent-cell-indexing.md) by targeting single-point primary lookup rather than neighborhood traversal, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by operating on dense, regularly spaced grids.

### [Bonxai](16862-bonxai.md)
Bonxai is a header-only C++ sparse voxel grid library designed to represent 3D space, specifically intended to replace simple hash table maps in LiDAR odometry pipelines. It addresses the performance bottlenecks of nearest neighbor searches and point removal operations found in previous implementations like `VoxelHashMap`. Unlike flat hash tables, Bonxai uses a hierarchical structure with dense leaf nodes, which significantly accelerates query operations at the cost of increased memory consumption proportional to data sparsity.

### Data Collection from Indices
Data Collection from Indices extracts data from a tensor given a list of indices, handling both 2D and 3D data tensors [S10, unofficial]. It reshapes data to 2D (flattening the first two dimensions) if it is 3D, or keeps it as 2D if it is 2D, and calculates a combined point index to flatten the indexing for efficient retrieval [S10, unofficial].

## Operating characteristics
- **Time Complexity:** Index computation is $O(1)$ arithmetic operations (multiplications and additions) [S9, unofficial].
- **Memory Complexity:** $O(N^3)$ where $N$ is the resolution along one axis, as the entire volume is stored regardless of occupancy [S8, S9, unofficial].
- **Performance:** Provides the fastest possible query time for dense grids due to direct memory access without hashing or tree traversal overhead [S9, unofficial].
- **Strengths:** Simple implementation, cache-friendly for dense data, no pointer chasing, minimal overhead per access [S9, unofficial].
- **Limitations:** Prohibitively expensive memory usage for high-resolution grids, especially when the volume is sparse [S8, S9, unofficial]. Does not exploit spatial coherence or symmetries as effectively as neural implicit representations like NeRF [S8, unofficial].
- **When to Use:** Low-to-medium resolution volumes, dense occupancy, or as a coarse proxy for geometry searching [S1, S9, unofficial].
- **When Not to Use:** High-resolution sparse volumes, where sparse voxel structures or hash-based methods are preferred [S9, unofficial].

## Background
Voxel grids are one of the earliest and most fundamental methods for representing 3D volumes in computer graphics and scientific visualization [S8, unofficial]. The naive approach of explicit discretization into cubes has been widely used in ray casting, collision detection, and early volume rendering [S8, unofficial]. The method's simplicity makes it a baseline for comparison against more complex representations like Neural Radiance Fields (NeRF) [S8, unofficial]. While dense voxel grids suffer from cubic memory complexity, they remain relevant for coarse geometry approximation and as a component in hybrid rendering pipelines [S9, unofficial].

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
