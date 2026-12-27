# Sparse Voxel Octree Structure Encoding/Decoding


## Overview
This method provides the CPU-side algorithms to encode and decode the structural topology of a Sparse Voxel Octree (SVO) [S1, unofficial]. It serializes the octree hierarchy into a byte stream or file, supporting optional padding to a maximum Morton code depth and incremental compression [S2, unofficial].

## How it works
**Inputs:** In-memory SVO root node, maximum Morton code depth, compression flag, and file handle [S1, S2, unofficial].
**Outputs:** Serialized byte stream or file containing the octree structure [S1, unofficial].

**Data Structures:**
*   **Node:** Contains an array of 8 child pointers or indices, and metadata such as depth [S2, unofficial].
*   **Header:** Contains structural metadata for the serialized octree [S2, unofficial].

**Steps:**
1. If current Morton depth < max Morton depth, call `FastAddEmptyVoxel` with difference + 1 [S2, unofficial].
2. Write root node (`m_Children[0][0]`) [S2, unofficial].
3. Write header [S2, unofficial].
4. If compression != NONE, call `CompressFileIncremental(true)` [S2, unofficial].
5. Close file [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SvoNode:
    def __init__(self):
        self.children = [None] * 8
        self.depth = 0

def encode_svo(root_node, max_morton_depth, file_handle, compression_type):
    """Encodes the SVO structure following the finalization steps."""
    # 1. If current Morton depth < max Morton depth, call FastAddEmptyVoxel with difference + 1
    if root_node.depth < max_morton_depth:
        # FastAddEmptyVoxel implementation not provided in sources [G]
        pass

    # 2. Write root node (m_Children[0][0])
    file_handle.write(root_node.children[0])

    # 3. Write header
    # Header field layout not provided in sources [G]
    file_handle.write_header()

    # 4. If compression != NONE, call CompressFileIncremental(true)
    if compression_type != "NONE":
        # CompressFileIncremental implementation not provided in sources [G]
        pass

    # 5. Close file
    file_handle.close()

def decode_svo(file_handle):
    """Decodes the SVO structure from a file handle. Returns the root node."""
    # Read header
    # Header field layout not provided in sources [G]
    file_handle.read_header()

    # Read root node
    root_node = SvoNode()
    root_node.children[0] = file_handle.read_node()

    # Traverse and reconstruct tree
    def deserialize_node(node, depth):
        mask = file_handle.read_byte()
        for i in range(8):
            if (mask >> i) & 1:
                node.children[i] = SvoNode()
                node.children[i].depth = depth + 1
                deserialize_node(node.children[i], depth + 1)
        return node

    deserialize_node(root_node.children[0], 0)
    return root_node
```

**Parameters:**
*   `max_morton_depth`: The maximum depth of the octree. Used for padding empty voxels [S2, unofficial].
*   `compression_type`: Enum indicating if the output stream is compressed (e.g., NONE, LZ4) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Padding Bounds:** Ensure padding stops exactly at `max_morton_depth` to avoid infinite recursion or oversized files [G].
*   **Empty Tree:** An empty volume should produce a valid header and a single root node with an all-zero mask to maintain decoder consistency [G].
*   **Stream Alignment:** The decoder must read bytes in the exact order they were written; mismatched endianness or padding bytes will corrupt the tree structure [G].

## Subtopics

### [Octree File I/O Format](5032-octree-file-i-o-format.md)
This format stores octree metadata in a separate text header file containing compression type, grid size, node count, and data position. It solves the problem of persistent storage for CPU-based ray casting by separating structural metadata from voxel data, allowing the renderer to map memory efficiently without parsing complex binary headers for every access. It differs from file-system-based indexing methods by storing the entire octree structure in a single file rather than distributing nodes across a directory hierarchy.

### [Tolerance-based Voxel Fusion](5866-tolerance-based-voxel-fusion.md)
Tolerance-based Voxel Fusion is a performance optimization strategy that renders volume data at variable resolutions across the spatial domain by fusing voxels with similar values. It solves the trade-off between rendering fidelity and computational cost by coarsening the representation in regions where visual detail is less critical, achieving significant savings in storage and rendering time without perceptible quality loss in moderate coarsening modes. It differs from image-space skipping, which creates blocky artifacts, by operating in the spatial domain to maintain visual continuity.

### [Temporal Difference Encoding](5869-temporal-difference-encoding.md)
Temporal Difference Encoding is a compression technique for time-varying volume data that exploits high temporal correlation between consecutive time steps. It predicts each sample based on past data and encodes the difference between the prediction and the actual value. Structurally, it merges octrees from consecutive time steps by storing pointers to unchanged subtrees from previous steps instead of duplicating data. Unlike methods that treat all dimensions uniformly, this approach applies difference encoding specifically to the time domain.

### [Sparse Voxel DAG](5984-sparse-voxel-dag.md)
Sparse Voxel DAG is a compression technique for sparse voxel octrees that reduces memory footprint by merging identical nodes and redirecting parent pointers to single shared instances. It builds on [Sparse Voxel Octree Structure Encoding/Decoding](3012-sparse-voxel-octree-structure-encoding-decoding.md) by introducing node deduplication, distinguishing itself from standard SVOs which store separate nodes for identical subtrees.

### [G-PCC PlenOctree Compression](11441-g-pcc-plenoctree-compression.md)
G-PCC PlenOctree Compression is a method for compressing PlenOctree models by treating the voxelized tree nodes as a point cloud (PC) and applying Geometry-based Point Cloud Coding (G-PCC) standards. It encodes the geometry (voxel positions) losslessly to preserve the octree structure and encodes the attributes (opacity $\sigma$ and spherical harmonic coefficients $k$) lossily using Region Adaptive Hierarchical Transform (RAHT) or Predlift transforms. It is distinguished from sibling methods like [Octree File I/O Format](5032-octree-file-i-o-format.md) by its specific use of G-PCC attribute coders on PlenOctree parameters, and from [Tolerance-based Voxel Fusion](5866-tolerance-based-voxel-fusion.md) by its focus on bitstream compression rather than structural simplification [G].

### [Dense-to-Sparse Voxel Octree Conversion](19313-dense-to-sparse-voxel-octree-conversion.md)
This method converts a fixed-size dense 3D voxel grid into a sparse octree structure by recursively hashing child nodes to detect and merge identical subtrees.

#### Octree Finalization & Empty Voxel Padding
Finalizes the octree by padding empty voxels to match maximum Morton code depth, writing the root node, header, and optionally compressing [S2, unofficial].
1. If current Morton depth < max Morton depth, call FastAddEmptyVoxel with difference + 1 [S2, unofficial].
2. Write root node (m_Children[0][0]) [S2, unofficial].
3. Write header [S2, unofficial].
4. If compression != NONE, call CompressFileIncremental(true) [S2, unofficial].
5. Close file [S2, unofficial].

#### Sparse Voxel Octree Attribute Encoding (Light)
A storage method for light values (0-15) that packs four 4-bit nibbles into a single 32-bit integer per 2x2x2 voxel region, reducing memory overhead and removing the need for the lowest octree layer [S3, unofficial].
1. Initialize light values to 0 for non-illuminated blocks [S3, unofficial].
2. Assign 1-15 to light-emitting blocks [S3, unofficial].
3. Propagate light by decrementing the value by 1 for each neighboring block until it reaches 0 [S3, unofficial].
4. Pack four 4-bit light values (one per voxel in a 2x2x2 region) into a single 32-bit integer [S3, unofficial].
5. Store packed integers in a 4-layer octree per 16x16x16 area [S3, unofficial].
6. Stack multiple octrees vertically to cover the full 256-block chunk height [S3, unofficial].

Formula:
$$ \text{light}(Pos) = \max(\{0\} \cup \{LVal - \|LPos - Pos\|_1 \mid (LPos, LVal) \in \text{Lights}\}) $$

Layout: Each 2x2x2 voxel region is stored as a single 32-bit integer. Four 4-bit nibbles represent the light value of each voxel. The octree uses 4 layers instead of 5 due to the 2x2x2 packing granularity. Multiple octrees are stacked vertically to cover the 256-block chunk height [S3, unofficial].

Comparison: Unlike naive byte-per-block storage which wastes 50% of allocated memory per block, bit-packing utilizes 100% of the allocated 32-bit integer space for four voxels [S3, unofficial].

#### Hyper Octree
A compact data structure for lossy compression of voxel data in an animation sequence, designed to reduce memory consumption [S4, unofficial].
1. Use a modified sparse voxel octree that exploits spatiotemporal coherency between each consecutive frame in a sequence [S4, unofficial].
2. Compress colours using the DXT1 format [S4, unofficial].
3. Sort or reorder colours using HSV values to place similar colours in close proximity in memory before DXT1 compression [S4, unofficial].
4. Reduce redundant data generated by the DXT1 format to further compress the data [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Supports incremental compression and fixed-depth padding for consistent file sizes [S2, unofficial].
*   **Limitations:** Does not handle attribute data directly; requires additional logic for padding and finalization [S2, unofficial].

## Background
The method originates from CPU-based implementations of Sparse Voxel Octrees for volume rendering and game engines [S1, S2, unofficial]. The approach is commonly used in real-time rendering applications where memory bandwidth and storage efficiency are critical [S3, unofficial].

## Sources
[S1] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S2] GilesPenfold/MasterThesisSVO, https://github.com/GilesPenfold/MasterThesisSVO, fetched 2026-10-26 (unofficial)
[S3] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S4] Compression of Sequential Voxel Data for Sequence-based Animation, https://core.ac.uk/download/620674356.pdf, fetched 2026-10-26 (unofficial)
