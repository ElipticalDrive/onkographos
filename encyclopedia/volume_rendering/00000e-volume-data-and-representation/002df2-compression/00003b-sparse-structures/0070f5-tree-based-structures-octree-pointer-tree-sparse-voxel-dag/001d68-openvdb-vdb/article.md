# OpenVDB (VDB)

Also called: VDB

## Overview
OpenVDB (VDB) is a sparse voxel data structure and file format designed for the efficient storage, modification, and rendering of large-scale volumetric data [S3, S4, unofficial]. It solves the problem of memory inefficiency in dense grids by allocating storage only for non-empty regions, utilizing a shallow, wide, height-balanced B+tree structure [S3, unofficial]. Unlike standard octrees which are tall due to small branching factors, VDB uses large, variable branching factors to reduce tree depth and enable constant-time random access [S3, unofficial]. It is the de facto industry standard for volumetric data in visual effects, originally developed at DreamWorks Animation and now maintained by the Academy Software Foundation [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset (e.g., density, temperature, velocity fields) defined over a Cartesian coordinate space [S6][S7, unofficial].
*   **Output:** A hierarchical tree structure in memory or a serialized binary file containing named grids of sparse voxels [S1].

**Data Structures:**
The VDB structure is a hybrid of hash tables and a hierarchical tree [S2]. It consists of four primary node types, recursively templated in C++ to avoid virtual function overhead [S3, unofficial]:

1.  **LeafNode:**
    *   **Layout:** Stores a fixed number of voxels (default $8 \times 8 \times 8 = 512$ voxels) [S1][S3, unofficial].
    *   **Fields:**
        *   `mValueMask`: A 64-bit bitmask indicating which of the 512 voxels are active [S1][S3, unofficial].
        *   `mOriginMask`: A 64-bit bitmask encoding the leaf's origin in index space (3 $\times$ 20 bits) and other metadata (e.g., compression flags) [S1].
        *   `mBuffer`: A raw pointer to an array of voxel values (e.g., `float` or `Vec3f`) [S1].
    *   **Size:** The memory footprint is proportional to the number of active voxels plus the fixed overhead of the mask and pointer [S3, unofficial].

2.  **InternalNode (Tile):**
    *   **Layout:** Represents a block of child nodes. Unlike LeafNodes, it does not store voxel values directly but may store a single "tile value" if all children are identical [S3, unofficial].
    *   **Fields:**
        *   `mChildMask`: A 64-bit bitmask indicating which child nodes exist (are active) [S3, unofficial].
        *   `mValueMask`: A 64-bit bitmask indicating which children have non-default values [S3, unofficial].
        *   `mChildren`: An array of pointers to child nodes (LeafNode or InternalNode) [S3, unofficial].
    *   **Branching Factors:** Restricted to powers of two [S3, unofficial]. Standard configurations use increasing branching factors from bottom to top: $8^3$ (Leaf) $\rightarrow$ $16^3$ (Internal) $\rightarrow$ $32^3$ (Internal) [S3, unofficial].

3.  **RootNode:**
    *   **Layout:** The top-level container. It can be implemented as a dynamic hash-based root for arbitrary coordinate ranges, or as a fixed internal node for a fixed resolution (e.g., $64^3$ branching) [S3, unofficial].
    *   **Fields:**
        *   `mRootMap`: A hash table mapping index-space coordinates to child node pointers (used only in the dynamic hash variant) [S3, unofficial].
        *   `mGridTransform`: A 4x4 matrix defining the grid's position and scale in world space [G].
    *   **Variants:** Dynamic hash-based root or fixed internal node [S3, unofficial].

**Numbered Steps (Access/Traversal):**
1.  **Coordinate Mapping:** Convert the query world coordinate $P$ to grid index $I$ using the inverse of `mGridTransform` [G].
2.  **Root Lookup:**
    *   If using a Hash RootNode: Compute the hash of $I$ to find the corresponding child node in `mRootMap` [S3, unofficial].
    *   If using a Fixed RootNode: Calculate the offset into the fixed child array based on the top bits of $I$ [S3, unofficial].
3.  **Internal Traversal:**
    *   For each level of InternalNodes (typically two levels in the standard configuration):
        *   Extract the relevant bits of $I$ corresponding to the current node's branching factor (e.g., bits 0-4 for $16^3$) [G].
        *   Check `mChildMask` at the bit position corresponding to the child index [S3, unofficial].
        *   If the bit is 0, the region is inactive; return the default background value [S3, unofficial].
        *   Retrieve the pointer to the child node from `mChildren` [S3, unofficial].
4.  **Leaf Access:**
    *   Extract the remaining bits of $I$ to determine the position within the LeafNode [G].
    *   Check `mValueMask` at the bit position corresponding to the voxel index [S3, unofficial].
    *   If inactive, return the default background value (e.g., zero) [S3, unofficial].
    *   If active, retrieve the value from `mBuffer` at the calculated index [S1].

**Formulas:**
*   **Index Space Domain:** For a standard 4-level tree (Root $\rightarrow$ Int2 $\rightarrow$ Int1 $\rightarrow$ Leaf), the total domain size $D$ per root child is:
    $$ D = B_{int2} \times B_{int1} \times B_{leaf} $$
    Where $B$ is the branching factor per dimension [S3, unofficial]. For the standard config ($32^3, 16^3, 8^3$):
    $$ D = 32 \times 16 \times 8 = 4096 \text{ voxels per root child} $$
    Each child node of the RootNode spans an index domain of $4,096^3$ [S3, unofficial].

**Parameters:**
*   **Leaf Size:** Default $8 \times 8 \times 8$ voxels [S1][S3, unofficial].
*   **Tree Depth:** Typically 3 or 4 levels (excluding Root) [S3, unofficial].
*   **Branching Factors:** Powers of two. Standard: $8^3$ (Leaf), $16^3$ (Int1), $32^3$ (Int2) [S3, unofficial].
*   **Coordinate Precision:** Limited by the bit-precision of the signed coordinates used for indexing [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Coordinate Space Limit:** The accessible coordinate space is limited by the bit-precision of the signed coordinates used for indexing [S3, unofficial].
*   **Dynamic Vertical Growth:** VDB avoids dynamic vertical growth (increasing tree depth) to maintain constant-time random access and compile-time optimization [S3, unofficial].
*   **Hash Map Overhead:** Using a Hash RootNode with small LeafNodes can cause cache misses due to frequent lookups in `mRootMap` and hash collisions [S3, unofficial].
*   **Tiled Grids:** A flat tree (one InternalNode connected to many LeafNodes) causes massive memory overhead (e.g., 8GB for $8192^3$ resolution) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_world_to_grid(transform, pos):
    # Standard affine inverse transform to integer grid coordinates [G]
    return ((transform.inverse() @ pos).astype(int))

def vdb_access(root_node, grid_transform, query_world_pos, default_value):
    # 1. Coordinate Mapping
    grid_index = transform_world_to_grid(grid_transform, query_world_pos)
    
    # 2. Root Lookup (Hash variant example)
    root_child = root_node.get_hash_child(grid_index)
    if root_child is None:
        return default_value
        
    # 3. Internal Node Traversal (Level 2: 32^3 branching -> 5 bits)
    level2_index = (grid_index >> 10) & 31 
    if not root_child.get_child_mask().test_bit(level2_index):
        return default_value
    node_level2 = root_child.get_child(level2_index)
    
    # 4. Internal Node Traversal (Level 1: 16^3 branching -> 4 bits)
    level1_index = (grid_index >> 4) & 15
    if not node_level2.get_child_mask().test_bit(level1_index):
        return default_value
    node_level1 = node_level2.get_child(level1_index)
    
    # 5. Leaf Node Access (8^3 branching -> 3 bits)
    leaf_index = grid_index & 7
    if not node_level1.get_value_mask().test_bit(leaf_index):
        return default_value
        
    # 6. Retrieve Value
    value = node_level1.get_buffer()[leaf_index]
    return value
```

## Subtopics

### [VDB Volume Rendering with OpenVDB/NanoVDB](804-vdb-volume-rendering-with-openvdb-nanovdb.md)
GPU rendering method using offline compression and on-the-fly decompression.

### [NanoVDB Linear Representation](1527-nanovdb-linear-representation.md)
GPU-optimized linear serialization of VDB for static rendering.

### [VDB 3-4-5 Tree Traversal](4996-vdb-3-4-5-tree-traversal.md)
Traversal method for compressed texture atlases with varying branching factors.

### [OpenVDB File Format Parsing](5173-openvdb-file-format-parsing.md)
Reading binary VDB files with variable-length node types.

### [Sparse Field Training](8750-sparse-field-training.md)
Optimizing MLPs by restricting training to active VDB voxels.

### [OpenVDB Memory Optimization Strategies](10351-openvdb-memory-optimization-strategies.md)
Techniques to reduce memory overhead of broad tile initialization.

### [OpenVDB Data Structure](11150-openvdb-data-structure.md)
1:1 mapping of VDB tree to rectangular grids for VFX.

### [VDB Sparse Voxel Tree Data Structure (5-4-3 Variant)](21016-vdb-sparse-voxel-tree-data-structure-5-4-3-variant.md)
Alternative fixed 5-4-3 hierarchy for compact bitmask tracking.

## Operating characteristics
*   **Time Complexity:** Random access is $O(1)$ on average due to fixed tree depth and direct bit-mask indexing [S2][S3, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of active voxels and nodes, not the bounding box volume [S3, unofficial]. Empty space costs almost nothing [S4, unofficial].
*   **Measured Performance:** Standard configurations (4 levels, $8^3$ leaves) provide fast random access for high-resolution grids with minimal memory overhead compared to dense grids [S3, unofficial].
*   **Strengths:** Dynamic topology support, out-of-core streaming capability, and adaptive resolution [S3, unofficial]. Industry-standard file format support [S4, unofficial].
*   **Limitations:** Hash RootNodes can suffer from cache misses and collisions [S3, unofficial]. Dynamic vertical growth is not supported, limiting arbitrary depth expansion [S3, unofficial]. Large branching factors at top levels can increase memory overhead if not managed carefully [S3, unofficial].
*   **When to Use:** Ideal for large, sparse volumetric datasets in VFX, fluid simulation, and scientific visualization where random access and dynamic modification are required [S3, S4, unofficial].

## Background
OpenVDB was originally developed at DreamWorks Animation and open-sourced in 2012 [S4, unofficial]. It was honored with an Academy Award for Technical Achievement [S4, unofficial]. The structure is maintained by the Academy Software Foundation [S4, unofficial]. It is widely used in the visual effects industry, exported from tools like Houdini, EmberGen, and Cinema 4D [S4, S7, unofficial]. The format is often compared to EXR for images, serving as the standard for volumetric data [S4, S7, unofficial]. The foundational paper "VDB: High-Resolution Sparse Volumes with Dynamic Topology" was published by Ken Museth in 2013 [S3, unofficial].

## Sources
[S1] GPU Volume Rendering with Hierarchical Compression Using VDB, https://arxiv.org/pdf/2504.04564, fetched 2026-10-26
[S2] VDB-GPDF: Online Gaussian Process Distance Field With VDB Structure, https://doi.org/10.1109/lra.2024.3505814, fetched 2026-10-26
[S3] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
[S4] What Is Volumetric Rendering? Volume Shaders Explained, from ... - Maxon, https://www.maxon.net/en/article/volumetric-rendering, fetched 2026-10-26 (unofficial)
[S5] Tree Structure | AcademySoftwareFoundation/openvdb | DeepWiki, https://deepwiki.com/AcademySoftwareFoundation/openvdb/2.1-tree-structure, fetched 2026-10-27
[S6] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S7] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
