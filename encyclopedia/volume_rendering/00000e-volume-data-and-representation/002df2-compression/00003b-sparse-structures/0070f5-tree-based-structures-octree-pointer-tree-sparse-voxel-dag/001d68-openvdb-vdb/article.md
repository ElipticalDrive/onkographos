# OpenVDB (VDB)

Also called: VDB

## Overview
OpenVDB (VDB) is a sparse voxel data structure and library for hierarchical encoding, compression, and efficient random access of volumetric grids [S1][S3, unofficial]. It solves the problem of storing and accessing extremely large, sparse 3D datasets by allocating memory only for non-empty regions, significantly reducing the footprint compared to dense grids [S3, unofficial][S1]. Unlike standard octrees which are tall and narrow, VDB uses a shallow, wide B+tree-like structure with large, variable branching factors to achieve constant-time random access and cache-coherent sequential traversal [S3, unofficial]. It is the de facto industry standard for exchanging volumetric data between simulation tools and renderers [S4, S7, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar or vector field defined on a Cartesian grid, potentially with dynamic topology (active/inactive voxels) [S3, unofficial].
*   **Output:** A hierarchical tree structure in memory or a serialized binary file containing named grids [S1][S4, unofficial].

**Data Structures:**
The VDB structure is a height-balanced, acyclic tree with a fixed depth (typically 3 or 4 levels) [S3, unofficial]. The tree consists of four node types, recursively templated on their child types to avoid virtual function overhead [S3, unofficial]:

1.  **RootNode:**
    *   **Structure:** A hash map mapping spatial keys to child nodes (typically `InternalNode` or `LeafNode`) [S3, unofficial].
    *   **Purpose:** Handles the largest spatial domain; the number of children is variable [S2].
    *   **Bit Mask:** Relies on hash lookup rather than a direct access mask [S3, unofficial].

2.  **InternalNode (Tile):**
    *   **Structure:** Contains a 64-bit direct access bit mask encoding local topology compactly, plus child pointers or tile values [S1][S3, unofficial].
    *   **Bit Mask Layout:** The 64-bit mask encodes child presence and representative tile values for homogeneous sub-volumes [S1][S3, unofficial].
    *   **Branching Factors:** Restricted to powers of two [S3, unofficial]. Typical configurations use increasing branching factors from bottom to top (e.g., $8^3$ leaves, $16^3$ internal, $32^3$ internal) [S3, unofficial].

3.  **LeafNode:**
    *   **Structure:** Contains a 64-bit bit mask and a raw pointer to voxel data [S1].
    *   **Bit Mask Layout:** Bits 0-59 encode the leaf origin (3×20 bits for x, y, z coordinates); bits 60-63 encode additional flags (e.g., compression, quantization) [S1].
    *   **Voxel Data:** A contiguous buffer of values [G]. Default leaf size is $8 \times 8 \times 8$ voxels ($512$ voxels) [S1][S2].
    *   **Active/Inactive State:** Each voxel is either active (stores a non-default value) or inactive (stores a default background value, typically zero) [S3, unofficial].

**Numbered Steps for Construction/Access:**
1.  **Coordinate Encoding:** Convert the input 3D coordinate $(x, y, z)$ into a Morton code (Z-order curve) to determine the path from the root to the leaf [G].
2.  **Root Lookup:** Hash the coordinate or Morton code prefix to find the corresponding `RootNode` entry [S3, unofficial].
3.  **Internal Traversal:** Extract the relevant Morton code bits for the current tree level [G]. Use the 64-bit topology mask of the `InternalNode` to determine child presence or tile values [S1][S3, unofficial].
4.  **Leaf Access:** Decode the leaf origin from the `mLeafMask` [S1]. Calculate the local offset within the leaf grid using the remaining Morton code bits [G]. Check the active mask for the specific voxel; if inactive, return the background value [S3, unofficial]. If active, retrieve the value from the voxel data buffer [S1].

**Formulas:**
*   **Domain Size:** For a standard configuration with leaf size $L=8$, internal branching $I_1=16$, $I_2=32$, each child node of the RootNode spans an index domain of $I_2 \times I_1 \times L = 32 \times 16 \times 8 = 4,096$ voxels per dimension, yielding a $4,096^3$ domain per root child [S3, unofficial].
*   **Alternative Resolution:** Replacing the RootNode with an InternalNode of branching factor $64^3$ results in a fixed available resolution of $262,144^3$ [S3, unofficial].

**Parameters:**
*   **Leaf Size:** Default $8 \times 8 \times 8$ voxels [S1].
*   **Tree Depth:** Configurable at compile time. Standard is 4 levels (Root, Internal, Internal, Leaf) [S3, unofficial].
*   **Branching Factors:** Powers of two. Standard: $32^3$ (Internal), $16^3$ (Internal), $8^3$ (Leaf) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Coordinate Space Limit:** The accessible coordinate space is limited by the bit-precision of the signed coordinates used in the Morton code and leaf mask (typically 64-bit total, with 20 bits per axis for leaf origin) [S3, unofficial].
*   **Dynamic Vertical Growth:** Avoided. Dynamically increasing tree depth complicates insertion/deletion and prevents compile-time optimization of data access patterns [S3, unofficial].
*   **Hash Map Overhead:** Using a hash map for the RootNode can cause cache misses if leaf nodes are small, as many root entries are needed, leading to hash collisions and logarithmic search complexity in the worst case [S3, unofficial].
*   **Tiled Grids:** A flat tree (one internal node connected to many leaves) causes massive memory overhead for high resolutions (e.g., 8GB for the top internal node at $8192^3$ resolution) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for VDB Random Access
# Assumes a standard 4-level tree: Root (hash) -> Internal2 (32^3) -> Internal1 (16^3) -> Leaf (8^3)

def get_value(root_map, coord, default_value):
    """Access a voxel value in the VDB structure."""
    morton_code = encode_morton(coord[0], coord[1], coord[2])
    root_key = morton_code >> 36
    
    if root_key not in root_map:
        return default_value
    
    current_node = root_map[root_key]
    
    # Level 2: InternalNode (32^3 branching, 5 bits per axis)
    child_idx_2 = get_child_index(morton_code, level=2, bits_per_axis=5)
    tile_value_2 = decode_internal_mask(current_node.mask, child_idx_2)
    if tile_value_2 is not None:
        return tile_value_2
    current_node = current_node.children[child_idx_2]
    
    # Level 1: InternalNode (16^3 branching, 4 bits per axis)
    child_idx_1 = get_child_index(morton_code, level=1, bits_per_axis=4)
    tile_value_1 = decode_internal_mask(current_node.mask, child_idx_1)
    if tile_value_1 is not None:
        return tile_value_1
    current_node = current_node.children[child_idx_1]
    
    # Level 0: LeafNode (8^3)
    leaf_origin = decode_leaf_origin(current_node.mask)
    local_offset = get_local_offset(morton_code, leaf_origin, leaf_size=8)
    
    if not is_voxel_active(current_node.active_mask, local_offset):
        return default_value
    
    return current_node.data_buffer[local_offset]

def encode_morton(x, y, z):
    """Interleave 12 bits per axis to form a 36-bit Morton code [G]."""
    def interleave_bits(v):
        v = (v | (v << 16)) & 0x000F00000000FFFF
        v = (v | (v << 8))  & 0x00FF0000FF0000FF
        v = (v | (v << 4))  & 0x0F0000FF0000FF00
        v = (v | (v << 2))  & 0x30000FF0000FF00003
        v = (v | (v << 1))  & 0x1111111111111111
        return v
    return interleave_bits(x) | (interleave_bits(y) << 1) | (interleave_bits(z) << 2)

def get_child_index(morton_code, level, bits_per_axis):
    """Extract bits for the current level from the Morton code."""
    offsets = {2: 31, 1: 26, 0: 23}
    shift = offsets.get(level, 0)
    return (morton_code >> shift) & ((1 << bits_per_axis) - 1)

def decode_internal_mask(mask, child_idx):
    """Decode 64-bit topology mask to find child index or tile value.
    Sources do not specify the exact bit-packing algorithm for internal masks [G]."""
    return None

def is_voxel_active(active_mask, offset):
    """Check if a voxel is active using its bitmask."""
    return (active_mask >> offset) & 1

def decode_leaf_origin(mask):
    """Extract 3x20 bits from the 64-bit leaf mask."""
    x = (mask >> 0) & 0xFFFFF
    y = (mask >> 20) & 0xFFFFF
    z = (mask >> 40) & 0xFFFFF
    return (x, y, z)

def get_local_offset(morton_code, origin, leaf_size):
    """Calculate offset within the leaf using the lowest 3 bits per axis."""
    x = (morton_code >> 0) & 0x7
    y = (morton_code >> 1) & 0x7
    z = (morton_code >> 2) & 0x7
    return x + y * leaf_size + z * leaf_size * leaf_size
```

## Subtopics

### [VDB Volume Rendering with OpenVDB/NanoVDB](804-vdb-volume-rendering-with-openvdb-nanovdb.md)
GPU rendering method using offline compression and on-the-fly decompression.

### [NanoVDB Linear Representation](1527-nanovdb-linear-representation.md)
GPU-optimized linear serialization of VDB, eliminating pointers.

### [VDB 3-4-5 Tree Traversal](4996-vdb-3-4-5-tree-traversal.md)
Traversal method for compressed texture atlases with varying branching factors.

### [OpenVDB File Format Parsing](5173-openvdb-file-format-parsing.md)
Reading binary VDB files with variable-length nodes.

### [Sparse Field Training](8750-sparse-field-training.md)
Optimizing MLPs by restricting training to active VDB voxels.

### [OpenVDB Memory Optimization Strategies](10351-openvdb-memory-optimization-strategies.md)
Techniques to reduce memory overhead of leaf nodes and data layout.

### [OpenVDB Data Structure](11150-openvdb-data-structure.md)
1:1 mapping of VDB tree to rectangular grid for rendering.

### [VDB Sparse Voxel Tree Data Structure (5-4-3 Variant)](21016-vdb-sparse-voxel-tree-data-structure-5-4-3-variant.md)
Hierarchical structure with fixed 5-4-3 node dimensions.

## Operating characteristics
*   **Time Complexity:** Random access is $O(1)$ on average due to fixed tree depth and direct access masks [S2][S3, unofficial]. Sequential access is cache-coherent with amortized complexity independent of tree depth [S3, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of active voxels and nodes [S3, unofficial].
*   **Performance:** The shallow, wide structure reduces I/O operations compared to tall octrees [S3, unofficial]. Hash map root nodes can cause cache misses if leaf nodes are small [S3, unofficial].
*   **Strengths:** Dynamic topology, memory efficiency, virtually infinite coordinate space, adaptive resolution, out-of-core support [S3, unofficial].
*   **Limitations:** Fixed depth limits the maximum coordinate space to bit-precision limits [S3, unofficial]. Hash map roots can suffer from collisions and cache misses [S3, unofficial].
*   **When to Use:** Large, sparse volumetric data with dynamic topology (e.g., fluid simulations, VFX) [S3, S4, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
OpenVDB was originally developed at DreamWorks Animation and open-sourced in 2012 [S4, unofficial][S6][S7, unofficial]. It was honored with an Academy Award for technical achievement [S6][S7, unofficial]. It is now maintained by the Academy Software Foundation [S4, S7, unofficial]. The structure was designed to handle the large, sparse volumetric data generated by fluid simulations, providing a standard format for exchanging data between simulation tools (like Houdini, EmberGen, Cinema 4D) and renderers [S4, S7, unofficial]. It is often compared to the EXR format for 2D HDR images, as it stores voxels sparsely, making empty space cost almost nothing [S4, unofficial][S6][S7, unofficial].

## Sources
[S1] GPU Volume Rendering with Hierarchical Compression Using VDB, https://arxiv.org/pdf/2504.04564, fetched 2026-10-26
[S2] VDB-GPDF: Online Gaussian Process Distance Field With VDB Structure, https://doi.org/10.1109/lra.2024.3505814, fetched 2026-10-26
[S3] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
[S4] What Is Volumetric Rendering? Volume Shaders Explained, from ... - Maxon, https://www.maxon.net/en/article/volumetric-rendering, fetched 2026-10-26 (unofficial)
[S5] Tree Structure | AcademySoftwareFoundation/openvdb | DeepWiki, https://deepwiki.com/AcademySoftwareFoundation/openvdb/2.1-tree-structure, fetched 2026-10-27
[S6] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S7] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
