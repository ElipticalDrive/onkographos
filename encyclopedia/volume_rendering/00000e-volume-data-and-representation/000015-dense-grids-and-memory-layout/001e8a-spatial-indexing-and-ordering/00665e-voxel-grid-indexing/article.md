# Voxel Grid Indexing

Also called: Voxel Grids, Voxel Indexing

## Overview
Voxel Grid Indexing maps 3D voxel coordinates $(i, j, k)$ to a 1D linear memory index to facilitate storage in contiguous arrays [S2, S5, unofficial]. It solves the problem of translating logical spatial positions into physical memory offsets for dense grids, which provide the fastest possible query performance via simple arithmetic operations [S9, unofficial].

## How it works
**Inputs:**
- 3D integer coordinates $(i, j, k)$ or a linear index $I$ [S3, S6, unofficial].
- Grid dimensions: $D_x, D_y, D_z$ (number of voxels along each axis) [S3, S5, unofficial].
- Optional padding size $P$ (typically 1) for boundary handling [S2, S4, unofficial].

**Outputs:**
- Linear memory offset $I$ (integer) for forward mapping [S2, S5, unofficial].
- 3D coordinates $(i, j, k)$ for inverse mapping [S3, S6, unofficial].

**Data Structures:**
- A 1D contiguous array (e.g., `TArray<BlockType>` or `float[]`) of size $D_x \times D_y \times D_z$ (or padded size) [S2, S5, unofficial].
- Stride constants derived from dimensions:
  - $S_z = D_z$ [S3, S6, unofficial].
  - $S_{yz} = D_y \times D_z$ [S3, S6, unofficial].
  - If padded: $S_{z,padded} = D_z + 2P$, $S_{yz,padded} = (D_y + 2P) \times (D_z + 2P)$ [S4, unofficial].

**Steps:**

1. **Forward Mapping (3D to 1D):**
   Compute the linear index using row-major order [S1, unofficial]. The fastest-varying dimension is $x$ (or $i$), followed by $y$ (or $j$), then $z$ (or $k$) [S6, unofficial].
   
   Without padding:
   $$ I = i \cdot S_{yz} + j \cdot S_z + k $$
   where $S_{yz} = D_y \cdot D_z$ and $S_z = D_z$ [S3, S6, unofficial].
   
   With padding (e.g., for neighbor access):
   $$ I = (i + P) \cdot S_{yz,padded} + (j + P) \cdot S_{z,padded} + (k + P) $$
   where $S_{z,padded} = D_z + 2P$ and $S_{yz,padded} = (D_y + 2P) \times (D_z + 2P)$ [S4, unofficial].

2. **Inverse Mapping (1D to 3D):**
   Recover coordinates from $I$ using integer division and modulo operations [S3, unofficial].
   
   Without padding:
   $$ i = \lfloor I / S_{yz} \rfloor $$
   $$ j = \lfloor (I \pmod{S_{yz}}) / S_z \rfloor $$
   $$ k = (I \pmod{S_{yz}}) \pmod{S_z} $$
   [S2, S3, unofficial].

3. **Coordinate Space Conversion (Optional Pre-step):**
   If inputs are continuous world coordinates $(x_w, y_w, z_w)$, convert to discrete indices first:
   $$ i = \text{clamp}(\lfloor (x_w - x_{min}) / \Delta x \rfloor, 0, D_x - 1) $$
   $$ j = \text{clamp}(\lfloor (y_w - y_{min}) / \Delta y \rfloor, 0, D_y - 1) $$
   $$ k = \text{clamp}(\lfloor (z_w - z_{min}) / \Delta z \rfloor, 0, D_z - 1) $$
   where $\Delta$ is the voxel size and $(x_{min}, y_{min}, z_{min})$ is the grid origin [S6, S7, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_index_3d_to_1d(i: int, j: int, k: int, dims: tuple) -> int:
    """
    Maps 3D voxel coordinates to a 1D linear index in row-major order.
    dims: (D_x, D_y, D_z)
    """
    D_x, D_y, D_z = dims
    # Strides: x is fastest, then y, then z
    stride_yz = D_y * D_z
    stride_z = D_z
    
    return i * stride_yz + j * stride_z + k

def voxel_index_1d_to_3d(idx: int, dims: tuple) -> tuple:
    """
    Maps a 1D linear index back to 3D voxel coordinates.
    dims: (D_x, D_y, D_z)
    """
    D_x, D_y, D_z = dims
    stride_yz = D_y * D_z
    stride_z = D_z
    
    i = idx // stride_yz
    remainder = idx % stride_yz
    j = remainder // stride_z
    k = remainder % stride_z
    
    return (i, j, k)

def voxel_index_padded(i: int, j: int, k: int, dims: tuple, padding: int = 1) -> int:
    """
    Maps 3D coordinates to a 1D index with padding for boundary safety.
    """
    D_x, D_y, D_z = dims
    P = padding
    D_x_p = D_x + 2 * P
    D_y_p = D_y + 2 * P
    D_z_p = D_z + 2 * P
    
    stride_yz_p = D_y_p * D_z_p
    stride_z_p = D_z_p
    
    # Shift coordinates by padding
    i_p = i + P
    j_p = j + P
    k_p = k + P
    
    return i_p * stride_yz_p + j_p * stride_z_p + k_p
```

**Parameters:**
- `dims`: Grid resolution $(D_x, D_y, D_z)$ [S3, S5, unofficial].
- `padding`: Integer offset added to coordinates before indexing. Typically 1 to allow 6-connected neighbor access without boundary checks [S2, S4, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Access:** Without padding, accessing neighbors of boundary voxels requires explicit clamping or checks to avoid out-of-bounds memory access [S2, unofficial].
- **Memory Layout:** Row-major is standard in C/C++ and most graphics APIs, with memory order $x$ fastest, then $y$, then $z$ [S6, unofficial]. Column-major requires swapping stride calculations [G].

## Subtopics

### [Coordinate Space Conversion](1785-coordinate-space-conversion.md)
[Coordinate Space Conversion](1785-coordinate-space-conversion.md) defines the mappings between continuous world positions, continuous voxel coordinates, discrete integer voxel indices, and linear cell IDs within a voxel grid. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment. It sets itself apart from [Voxel Grid Initialization](2168-voxel-grid-initialization.md) by explicitly handling the initialization of the bounding volume and transformation matrices, and from [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md) by defining the spatial extent and padding rather than just the value sampling point.

### [Voxel Grid Initialization](2168-voxel-grid-initialization.md)
[Voxel Grid Initialization](2168-voxel-grid-initialization.md) establishes the foundational data structures and memory layouts required for volume rendering, specifically configuring scene boundaries, grid resolutions, and active voxel states. It solves the problem of transitioning from abstract scene parameters to a concrete, addressable 3D grid representation. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by focusing on memory allocation and state activation rather than coordinate transformation, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by handling the initial population of dense or semi-dense grids before sparsification strategies are applied [G].

### [World to UVW Normalization](2229-world-to-uvw-normalization.md)
[World to UVW Normalization](2229-world-to-uvw-normalization.md) maps continuous 3D world coordinates into a normalized discrete grid space, typically $[0, 1]^3$ or $[-1, 1]^3$, to facilitate voxel indexing or texture sampling. It solves the alignment problem between arbitrary geometric extents and the fixed resolution of a volume grid [G]. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by explicitly handling the scaling to grid dimensions rather than just basis changes, and from [Voxel Grid Initialization](2168-voxel-grid-initialization.md) by focusing on the runtime coordinate transformation logic rather than memory allocation [G].

### [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md)
[Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) is a method to encode the 3D position of a voxel into a linear bitstream for tree traversal, where each child index is determined by 3 bits. It solves the problem of mapping spatial coordinates to a hierarchical structure (such as an Octree) by creating a deterministic bit sequence that guides navigation from the root to the leaf node representing the voxel.

### [Grid Embedding](4454-grid-embedding.md)
[Grid Embedding](4454-grid-embedding.md) is a method that maps discrete model identifiers to a dense 3D spatial grid of learnable latent codes, effectively creating a shape-specific latent space indexed by a 4D tensor. It solves the problem of associating geometric priors or feature embeddings with specific object instances in a batch, allowing the model to retrieve instance-specific spatial information during the forward pass. Unlike sibling methods that focus on coordinate-to-feature hashing or sparse storage, Grid Embedding explicitly structures the latent codes as a dense volumetric grid per model, enabling spatially aware latent manipulation.

### [Coarse Geometry Searching](4759-coarse-geometry-searching.md)
[Coarse Geometry Searching](4759-coarse-geometry-searching.md) is a two-stage optimization process where the first stage efficiently identifies the 3D areas of interest (geometry) using a low-resolution voxel grid with view-invariant color, thereby reducing the number of queried points for the fine detail stage. It distinguishes itself from sibling methods like [Spatial Hashing](5002-spatial-hashing.md) by explicitly optimizing a dense, low-resolution grid to generate an occupancy mask for pruning, rather than relying on static hashing or sparse chunking structures.

### [Spatial Hashing](5002-spatial-hashing.md)
[Spatial Hashing](5002-spatial-hashing.md) maps 3D world positions to hierarchical string-based spatial hashes (keys) and vice versa, enabling efficient traversal of a voxel hierarchy without storing explicit grid structures. It differs from flat spatial hashing by using a fixed-depth 12-level octal encoding where each character represents a 2x2x2 voxel block, allowing direct conversion between coordinates and region boundaries. Unlike [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) which stores raw bits, this method compresses position into a human-readable string for hierarchical queries.

### [Memory Layout and Data Mapping](8133-memory-layout-and-data-mapping.md)
[Memory Layout and Data Mapping](8133-memory-layout-and-data-mapping.md) defines how a 3D voxel grid is serialized into a contiguous 1D memory buffer and how coordinates are converted between logical 3D indices (IJK) and linear array offsets [G]. It solves the problem of efficient random access and cache-friendly iteration for dense volume data [G]. It distinguishes itself from sibling methods by focusing strictly on the arithmetic of index computation and buffer storage, whereas [Coordinate Space Conversion](1785-coordinate-space-conversion.md) handles physical unit transformations, [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) handles non-contiguous sparse structures, and [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) focuses on compressed positional metadata [G].

### [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md)
[Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) is a family of volume data representations that organize active voxels into fixed-size clusters or tiles to avoid the memory overhead of dense grids. Unlike flat sparse lists, these methods group voxels into structured blocks (e.g., $8^3$ clusters or $8 \times 8 \times 8$ tiles) to enable compact storage, bit-parallel operations, and efficient coordinate-to-buffer mapping.

### [Index Computation and Mapping](15596-index-computation-and-mapping.md)
[Index Computation and Mapping](15596-index-computation-and-mapping.md) translates continuous 3D geometric coordinates into discrete linear array indices within a voxel grid [G]. It solves spatial lookup in dense volume representations by converting positions into memory offsets [G]. It differs from [Uniform Grid Adjacent Cell Indexing](2992-uniform-grid-adjacent-cell-indexing.md) by targeting single-point primary lookup rather than neighborhood traversal, and from [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) by operating on dense, regularly spaced grids [G].

### [Bonxai](16862-bonxai.md)
[Bonxai](16862-bonxai.md) is a header-only C++ sparse voxel grid library designed to represent 3D space, specifically intended to replace simple hash table maps in LiDAR odometry pipelines. It addresses the performance bottlenecks of nearest neighbor searches and point removal operations found in previous implementations like `VoxelHashMap`. Unlike flat hash tables, Bonxai uses a hierarchical structure with dense leaf nodes, which significantly accelerates query operations at the cost of increased memory consumption proportional to data sparsity.

### Data Collection from Indices
[Data Collection from Indices](10) extracts data from a tensor given a list of indices, handling both 2D and 3D data tensors [S10, unofficial]. It reshapes data to 2D (flattening the first two dimensions) if it is 3D, or keeps it as 2D if it is 2D, then calculates a combined point index to flatten the indexing for efficient retrieval [S10, unofficial].

## Operating characteristics
- **Memory Complexity:** $O(N^3)$ where $N$ is the resolution along one axis, as the grid is dense [S8, S9, unofficial].
- **Performance:** Provides the fastest possible query performance for dense grids due to simple arithmetic (products and sums) [S9, unofficial]. However, memory usage grows cubically, making high-resolution grids prohibitive for large scenes [S9, unofficial].
- **Strengths:** Simple implementation, cache-friendly for contiguous access [S9, unofficial].
- **Limitations:** High memory consumption for large volumes; poor spatial locality for non-adjacent slices compared to Space-Filling Curves [G]; does not exploit natural symmetries or viewpoint-specific features as effectively as neural representations like NeRF [S8, unofficial].
- **When to Use:** Small to medium-sized scenes, real-time applications requiring fast random access, or as a coarse geometry proxy [S9, unofficial].
- **When Not to Use:** Large-scale outdoor scenes with high resolution requirements, or when memory is constrained [S9, unofficial].

## Background
Voxel grids apply an explicit discretization of 3D space into cubes, storing metadata in an array [S8, unofficial]. While naive voxel grids suffer from $O(N^3)$ storage requirements, they remain relevant for dense caching and fast lookup [S9, unofficial]. Modern implementations often combine voxel grids with sparse storage or hierarchical structures to mitigate memory issues [S9, unofficial].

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
