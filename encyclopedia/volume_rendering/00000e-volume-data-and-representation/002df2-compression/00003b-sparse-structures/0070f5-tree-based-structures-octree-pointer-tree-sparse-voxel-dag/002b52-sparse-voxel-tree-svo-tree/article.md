# Sparse Voxel Tree (SVO Tree)

Also called: ESVO, Hierarchical Voxel Storage, Sparse Voxel Octree (OpenVDB)

## Overview
A Sparse Voxel Tree (SVO) is a hierarchical data structure for representing sparse volumetric data, typically using an octree topology where each internal node has 8 children [S3, S4, unofficial]. It solves the memory inefficiency of dense 3D grids by storing data only in leaf nodes where geometry or density exists, allowing ray marching to skip empty space efficiently [S3, S1, unofficial]. Unlike dense grids which require $O(N^3)$ memory, SVOs adapt resolution to local detail, storing only non-empty leaves [S3, unofficial]. OpenVDB popularized this structure, drawing inspiration from B+ trees used in databases [S3, unofficial].

## How it works
**Inputs:** 3D voxel positions (coordinates), volumetric data (density $\sigma$, color $c$, or occupancy $\alpha$) [S1, S3, unofficial].
**Outputs:** A tree structure enabling $O(1)$ (constant depth) lookup, insertion, and deletion of voxels, and efficient ray traversal [S4, unofficial].

**Data Structures:**
The implementation uses a template class `tree<FORMAT_T, BIT_WIDTH, DETAILS>` [S1, unofficial].
1.  **`node_format`**: Stores internal node metadata: `_depth` (`uint32_t`), `_mask` (bitmask for 8 children), and `_block_index` (index into the memory pool's block array) [S1, unofficial].
2.  **`mem_pool<T>`**: Manages fixed-size blocks of memory with `_blocks` (array of `T[]`) and `_free` (free list), with a fixed capacity of 8 elements per block [S1, unofficial].
3.  **`_root_node`**: Holds the root of the tree as a `node_format` instance [S1, unofficial].
4.  **`_node_pool`**: Manages memory for `node_format` instances [S1, unofficial].
5.  **`_voxel_pool`**: Manages memory for `FORMAT_T` (voxel data) instances [S1, unofficial].

**Parameters:**
*   `BIT_WIDTH`: Template parameter determining coordinate precision, with values of 16 or 32 [S1, unofficial].
*   `MAX_DEPTH`: Derived from `BIT_WIDTH`: 5 for 16-bit ($32^3$ space) and 10 for 32-bit ($1024^3$ space) [S1, unofficial].
*   `BOUNDS[3]`: Maximum bounds per axis, defaulting to `ABSOLUTE_AXIS_WIDTH` if unspecified [S1, unofficial].
*   `_discard_overflow`: Boolean flag that silently drops out-of-bounds voxels if `true`, or triggers an assertion if `false` [S1, unofficial].

**Algorithm Steps:**
1.  **Overflow Check:** Compare voxel position components against `BOUNDS[0..2]` and handle according to `_discard_overflow` [S1, unofficial].
2.  **Coordinate Transform:** Shift position left by 1 bit (multiply by 2) to align with even-space grid [S1, unofficial].
3.  **Root Initialization:** Start traversal at `_root_node` and set `node_position` to `{0,0,0}` [S1, unofficial].
4.  **Internal Node Traversal:** Iterate `i` from 0 to `MAX_DEPTH-2`, compute `depth_ = i` and `node_extent = AXIS_WIDTH >> depth_`, execute relation math to compute `index`, `child_bit`, `exist`, and `next_node_position`, set `node_->_mask |= child_bit`, fetch `node_block_` from `_node_pool._blocks[node_->_block_index]`, allocate a new node block if `!exist` (setting `_depth=depth_+1`, `_mask=0`, `_block_index=_node_pool.acquire_next_index()`, storing in `node_block_[index]`, and allocating a new pool block), otherwise update `node_` to `&node_block_[index]`, and set `node_position = next_node_position` [S1, unofficial].
5.  **Voxel Octant Allocation:** At `depth_ = MAX_DEPTH-1`, set `node_extent = 4`, run relation math, set mask, and if `!exist`, create a node with `_depth=MAX_DEPTH-1`, `_block_index=_voxel_pool.acquire_next_index()`, store in block, allocate voxel block, and update node [S1, unofficial].
6.  **Voxel Allocation:** At `depth_ = MAX_DEPTH`, set `node_extent = 2`, run relation math, fetch `voxel_block_` from `_voxel_pool._blocks[node_->_block_index]`, and store voxel in `voxel_block_[index]` [S1, unofficial].

**Pseudocode (Allocation):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures
class NodeFormat:
    def __init__(self):
        self.depth = 0
        self.mask = 0
        self.block_index = 0

class MemPool:
    def __init__(self):
        self.blocks = []
        self.free = []
    def alloc(self):
        self.blocks.append([None] * 8)
        return len(self.blocks) - 1
    def acquire_next_index(self):
        return self.alloc()
    def dealloc(self, index):
        self.blocks[index] = None

# Parameters
MAX_DEPTH = 5  # 5 for 16-bit, 10 for 32-bit [S1, unofficial]
AXIS_WIDTH = 1 << MAX_DEPTH
BOUNDS = [AXIS_WIDTH, AXIS_WIDTH, AXIS_WIDTH]
_discard_overflow = False

# Helper: Standard octree coordinate-to-child mapping
def compute_node_relation(voxel_pos, node_pos, extent):
    ix = int((voxel_pos[0] - node_pos[0]) // extent)
    iy = int((voxel_pos[1] - node_pos[1]) // extent)
    iz = int((voxel_pos[2] - node_pos[2]) // extent)
    index = (ix << 2) | (iy << 1) | iz
    child_bit = 1 << index
    exist = False  # Allocation path assumes child does not exist yet
    next_node_pos = (node_pos[0] + ix * extent, node_pos[1] + iy * extent, node_pos[2] + iz * extent)
    return index, child_bit, exist, next_node_pos

def alloc(voxel_position, voxel_data, _root_node, _node_pool, _voxel_pool):
    # 1. Overflow check
    if voxel_position[0] >= BOUNDS[0] or voxel_position[1] >= BOUNDS[1] or voxel_position[2] >= BOUNDS[2]:
        if _discard_overflow:
            return
        else:
            assert False, "Out of bounds"

    # 2. Coordinate transform
    voxel_transformed = (voxel_position[0] << 1, voxel_position[1] << 1, voxel_position[2] << 1)

    # 3. Root initialization
    node = _root_node
    node_position = (0, 0, 0)

    # 4. Internal node traversal
    for i in range(MAX_DEPTH - 2):
        depth = i
        node_extent = AXIS_WIDTH >> depth

        index, child_bit, exist, next_node_position = compute_node_relation(voxel_transformed, node_position, node_extent)

        node.mask |= child_bit

        node_block = _node_pool.blocks[node.block_index]

        if not exist:
            new_node = NodeFormat()
            new_node.depth = depth + 1
            new_node.mask = 0
            new_node.block_index = _node_pool.acquire_next_index()

            node_block[index] = new_node
            _node_pool.alloc()

            node = node_block[index]
        else:
            node = node_block[index]

        node_position = next_node_position

    # 5. Voxel Octant Allocation (Parent of leaves)
    depth = MAX_DEPTH - 1
    node_extent = 4
    index, child_bit, exist, next_node_position = compute_node_relation(voxel_transformed, node_position, node_extent)
    node.mask |= child_bit

    if not exist:
        new_node = NodeFormat()
        new_node.depth = MAX_DEPTH - 1
        new_node.mask = 0
        new_node.block_index = _voxel_pool.acquire_next_index()

        node_block = _node_pool.blocks[node.block_index]
        node_block[index] = new_node
        _voxel_pool.alloc()

        node = node_block[index]

    # 6. Voxel Allocation
    depth = MAX_DEPTH
    node_extent = 2
    index, child_bit, exist, next_node_position = compute_node_relation(voxel_transformed, node_position, node_extent)

    voxel_block = _voxel_pool.blocks[node.block_index]
    voxel_block[index] = voxel_data
```

**Deallocation:**
1.  **Trace:** Call `get_traced(voxel_position)` to retrieve the voxel pointer and fill `path_` and `child_bits` arrays up to the reached depth [S1, unofficial].
2.  **Voxel Block Deallocation:** Clear child bit from `path_[depth_]->_mask`, return if mask is not 0, else dealloc voxel block via `_voxel_pool.dealloc(path_[depth_]->_block_index)` [S1, unofficial].
3.  **Node Block Deallocation:** Loop `depth_` from current down to 1, break if `path_[depth_]->_mask != 0`, else dealloc node block via `_node_pool.dealloc(path_[depth_]->_block_index)`, clear child bit from `path_[depth_-1]->_mask`, and decrement depth [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** `BIT_WIDTH` determines the maximum coordinate range [S1, unofficial].
*   **Overflow:** Out-of-bounds voxels are either discarded or cause an assertion failure based on `_discard_overflow` [S1, unofficial].
*   **Performance:** The traversal loop causes significant branch/pipeline overhead on MSVC, with loop unrolling yielding ~2x speedup on Clang/Windows [S1, unofficial].
*   **Traversal Efficiency:** Octree traversal can be up to 60% slower than hierarchical-grid methods [S2].

## Subtopics

### [Sparse Voxel Octree for Indirect Illumination](8483-sparse-voxel-octree-for-indirect-illumination.md)
Uses a pre-filtered dynamic SVO on the GPU to estimate visibility and integrate indirect energy without mesh geometry. Solves real-time indirect illumination by replacing dense mip-mapped grids, avoiding resolution loss and temporal discontinuities. Maintains high precision and supports specular lighting, unlike KD10.

### [Least Squares Surface Simplification](11029-least-squares-surface-simplification.md)
Reduces SVO resolution by finding best-fit scalar field values for coarser levels. Minimizes energy difference between prolonged coarse field and original fine field via least squares. Optimizes field values to minimize error, unlike Morton-coded SVOs which rely on structural sparsity.

### [GigaVoxels Data Synthesis](16702-gigavoxels-data-synthesis.md)
Generates 3D environments within an SVO using internal branch instancing and recursion. Reduces memory by allowing multiple nodes to reference a single voxel brick, effective for fractal structures. Synthesizes geometry through pointer indirection rather than explicit leaf storage.

### [Sparse Voxel Tree Data Layout](21134-sparse-voxel-tree-data-layout.md)
Defines memory layout for leaf-level occupancy and color data. Packs 8 voxels along the x-axis into a single byte to reduce memory overhead compared to uncompressed grids.

### [Voxel Tree Mipmap Generation](21257-voxel-tree-mipmap-generation.md)
Constructs hierarchical SVO representation by downsampling occupancy data. Enables efficient ray marching and culling at varying distances. Operates on volumetric occupancy bits, not geometric meshes.

### [SparseVoxelOctree](21324-sparsevoxeloctree.md)
Hierarchical structure omitting empty space. Differs from the parent SVO Tree by implementing specific memory layouts and traversal optimizations for sparse data.

### SVO Culling and Sorting
Post-processing steps: culling unfilled branches, breadth-sorting for cache locality, and depth-sorting for traversal order [S5, unofficial]. Culling recursively removes zero-color leaves and updates parent occupancy [S5, unofficial].

### VOLA (Octree with branching factor 64)
Efficient file format for quantized point cloud data [S6]. Combines two octree layers into one, creating a branching factor of 64 [S6].

### Sparse Voxel Octree Traversal
Traversal method described by Laine & Karras (2010) [S7, unofficial]. Performed well in complex scenes due to improved cache coherency from compact storage [S7, unofficial].

### Depth-First SVO Traversal
Ray traversal algorithm using a stack in depth-first order [S8, unofficial]. Evaluates stack emptiness, ray intersection, and last-child status [S8, unofficial]. High branch count causes severe inefficiency on GPUs; consistently the slowest algorithm [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(MAX\_DEPTH)$ for allocation, lookup, and deallocation [S1, unofficial]. Since `MAX_DEPTH` is constant (3 to 10), operations are effectively $O(1)$ with a small constant factor [S1, unofficial].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of allocated voxels [S1, unofficial]. Each block holds exactly 8 elements [S1, unofficial].
*   **Measured Performance:**
    *   ESVO requires ~5 bytes per voxel (with color, normal, contour) or 6.67 bytes per finest-level sample including mipmaps [S2].
    *   If only surfaces are encoded, memory usage drops to $O(N^2)$ [S2].
    *   Depth-First SVO Traversal performance varies: TNG300 achieved 2.60 Mray/s (1.00 fps); Snake (cd 70) achieved 42.74 Mray/s (19.94 fps) [S8, unofficial].
*   **Strengths:** Adapts to scene geometry, skipping empty space efficiently [S3, unofficial]. Compact storage for sparse data [S7, unofficial].
*   **Limitations:** Octree traversal can be up to 60% slower than hierarchical-grid methods [S2]. SVOs are considered "good only for storage and rendering, and not even great at those" [S2]. High branch count in depth-first traversal hurts GPU performance [S8, unofficial].
*   **When to Use:** Sparse volumetric data with significant empty space [S3, unofficial].
*   **When Not to Use:** Dense volumes where hierarchical-grid methods may be faster [S2].

## Background
The Sparse Voxel Octree (SVO) is a tree structure for representing sparse volumetric data [S3, S4, unofficial]. OpenVDB popularized this structure, drawing inspiration from B+ trees used in databases [S3, unofficial]. The concept of storing occupancy or density fields in an octree structure, rather than triangles, allows for efficient ray marching by skipping empty space [S3, unofficial]. Laine & Karras (2010) described a sparse voxel octree traversal method that performed well in complex scenes due to cache coherency [S7, unofficial].

## Sources
[S1] SeveriSuominen/rapid-svo, https://github.com/SeveriSuominen/rapid-svo, fetched 2026-10-26 (unofficial)
[S2] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S3] PDF Lecture 15: Rendering Volumes, Points, and Gaussians, https://gfxcourses.stanford.edu/cs248a/winter25content/media/volumespoints/15_volumespoints.pdf, fetched 2026-10-28 (unofficial)
[S4] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S5] marceline-cramer/svo-cpu, https://github.com/marceline-cramer/svo-cpu, fetched 2026-10-27 (unofficial)
[S6] Voxel Compression - GitHub Pages, https://eisenwave.github.io/voxel-compression-docs/introduction.html, fetched 2026-10-27
[S7] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S8] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
