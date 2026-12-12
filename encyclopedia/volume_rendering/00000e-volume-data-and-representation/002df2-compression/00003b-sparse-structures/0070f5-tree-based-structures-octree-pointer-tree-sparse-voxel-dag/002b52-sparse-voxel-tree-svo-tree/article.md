# Sparse Voxel Tree (SVO Tree)

Also called: ESVO, Hierarchical Voxel Storage, Sparse Voxel Octree (OpenVDB)

## Overview
A Sparse Voxel Tree (SVO) is a hierarchical data structure for representing sparse volumetric data, partitioning 3D space recursively into octants and storing density or occupancy samples only in leaf nodes where data exists [S3, S4, unofficial]. It avoids the massive memory overhead of dense 3D grids by adapting to the location of scene geometry, storing only the active volume [S3, unofficial]. OpenVDB, a popular implementation, is inspired by B+ trees used in databases [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D domain defined by bounds and a maximum depth, plus volumetric data (density $\sigma$, opacity $\alpha$, or color) at specific voxel positions [S1, S3, unofficial].
*   **Output:** A tree structure supporting allocation, retrieval, and deallocation of voxels, enabling efficient traversal for rendering or querying [S4, unofficial].

**Data Structures:**
The implementation uses a template class `tree<FORMAT_T, BIT_WIDTH, DETAILS>` [S1, unofficial].
*   **`node_format`:** Stores metadata for internal nodes.
    *   `_depth`: `uint32_t`, current depth in the tree.
    *   `_mask`: Bitmask indicating which of the 8 children exist.
    *   `_block_index`: Index into the memory pool's block array.
*   **`mem_pool<T>`:** Manages fixed-size blocks of memory.
    *   `_blocks`: Array of `T[]` (blocks).
    *   `_free`: Free list for reuse.
    *   **Capacity:** Each block holds exactly 8 elements (nodes or voxels) [S1, unofficial].
*   **`_root_node`:** The root of the tree (`node_format`).
*   **`_node_pool`:** Memory pool for `node_format` instances.
*   **`_voxel_pool`:** Memory pool for `FORMAT_T` (voxel data) instances.

**Parameters:**
*   **`BIT_WIDTH`:** Template parameter determining coordinate precision. Values are 16 or 32 [S1, unofficial].
    *   If 16: `SPACE_ABSOLUTE_MAX_DEPTH` = 5, `ABSOLUTE_AXIS_WIDTH` = $32^3$ [S1, unofficial].
    *   If 32: `SPACE_ABSOLUTE_MAX_DEPTH` = 10, `ABSOLUTE_AXIS_WIDTH` = $1024^3$ [S1, unofficial].
*   **`BOUNDS[3]`:** Maximum bounds per axis. Defaults to `ABSOLUTE_AXIS_WIDTH` if `DETAILS._limit_max_bounds` is 0 [S1, unofficial].
*   **`DETAILS._discard_overflow`:** Boolean flag. If `true`, out-of-bounds voxels are silently dropped; if `false`, an assertion triggers [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Set `_root_node._depth = 0` [S1, unofficial].
    *   Allocate a block for the root in `_node_pool` and set `_root_node._block_index` [S1, unofficial].
    *   Initialize `node_position` to `{0, 0, 0}` [S1, unofficial].

2.  **Allocation (`alloc`):**
    *   **Overflow Check:** Compare `voxel_position` components against `BOUNDS`. If any exceed bounds, handle per `_discard_overflow` [S1, unofficial].
    *   **Coordinate Transform:** Shift position left by 1 bit (multiply by 2) to align with even-space grid: `voxel_transformed = voxel_position << 1` [S1, unofficial].
    *   **Traversal Loop:** Iterate `i` from 0 to `MAX_DEPTH-2` [S1, unofficial]:
        *   Compute `depth_ = i`.
        *   Compute `node_extent = AXIS_WIDTH >> depth_` [S1, unofficial].
        *   Compute child `index`, `child_bit`, `exist`, and `next_node_position` using spatial relation math (based on `voxel_transformed` and `node_position`) [S1, unofficial].
        *   Update `node_->_mask |= child_bit` [S1, unofficial].
        *   Fetch `node_block_` from `_node_pool._blocks[node_->_block_index]` [S1, unofficial].
        *   If `!exist`:
            *   Allocate new node block.
            *   Set `new_node_._depth = depth_ + 1`, `_mask = 0` [S1, unofficial].
            *   Set `new_node_._block_index = _node_pool.acquire_next_index()` [S1, unofficial].
            *   Store `new_node_` in `node_block_[index]` [S1, unofficial].
            *   Allocate new block in `_node_pool`.
            *   Update `node_` to `&node_block_[index]` [S1, unofficial].
        *   Else: Update `node_` to `&node_block_[index]` [S1, unofficial].
        *   Set `node_position = next_node_position` [S1, unofficial].
    *   **Voxel Octant Allocation:**
        *   Set `depth_ = MAX_DEPTH - 1`.
        *   Set `node_extent = 4` [S1, unofficial].
        *   Run spatial relation math to compute `index`, `child_bit`, `exist` [S1, unofficial].
        *   Set `node_->_mask |= child_bit` [S1, unofficial].
        *   If `!exist`:
            *   Create node with `_depth = MAX_DEPTH - 1`, `_block_index = _voxel_pool.acquire_next_index()` [S1, unofficial].
            *   Store in block, allocate voxel block, update `node_` [S1, unofficial].
    *   **Voxel Allocation:**
        *   Set `depth_ = MAX_DEPTH`.
        *   Set `node_extent = 2` [S1, unofficial].
        *   Run spatial relation math [S1, unofficial].
        *   Fetch `voxel_block_` from `_voxel_pool._blocks[node_->_block_index]` [S1, unofficial].
        *   Store voxel in `voxel_block_[index]` [S1, unofficial].

3.  **Retrieval (`get`):**
    *   Perform overflow check [S1, unofficial].
    *   Transform coordinates [S1, unofficial].
    *   Traverse tree from root up to `MAX_DEPTH - 1` using the same loop logic as allocation, but without allocation steps. If a child does not exist (`!exist`), return `nullptr` [S1, unofficial].
    *   At the final level (`node_extent = 2`), compute index and return a pointer to the voxel in `_voxel_pool` [S1, unofficial].

4.  **Deallocation (`dealloc`):**
    *   Call `get_traced` to retrieve the voxel pointer and fill `path_` and `child_bits` arrays up to the reached depth [S1, unofficial]. Return false if not found.
    *   **Voxel Block Deallocation:**
        *   Clear child bit from `path_[depth_]->_mask` [S1, unofficial].
        *   If `mask != 0`, return true (parent still has children) [S1, unofficial].
        *   Else, dealloc voxel block via `_voxel_pool.dealloc(path_[depth_]->_block_index)` [S1, unofficial].
        *   Clear child bit from `path_[depth_-1]->_mask` and decrement depth [S1, unofficial].
    *   **Node Block Deallocation:**
        *   Loop `depth_` from current down to 1 [S1, unofficial].
        *   If `path_[depth_]->_mask != 0`, break [S1, unofficial].
        *   Else, dealloc node block via `_node_pool.dealloc(path_[depth_]->_block_index)` [S1, unofficial].
        *   Clear child bit from `path_[depth_-1]->_mask` and decrement depth [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
MAX_DEPTH = 10 # Example for 32-bit
AXIS_WIDTH = 1 << MAX_DEPTH

class Node:
    depth: int
    mask: int
    block_index: int

class Voxel:
    # FORMAT_T fields (e.g., density, color)
    pass

class Tree:
    root_node: Node
    node_pool: MemPool[Node]
    voxel_pool: MemPool[Voxel]
    bounds: tuple[int, int, int]
    discard_overflow: bool

    def alloc(self, voxel_position: tuple[int, int, int], voxel: Voxel):
        # 1. Overflow Check
        if (voxel_position[0] >= self.bounds[0] or
            voxel_position[1] >= self.bounds[1] or
            voxel_position[2] >= self.bounds[2]):
            if self.discard_overflow:
                return
            else:
                raise AssertionError("Out of bounds")

        # 2. Coordinate Transform
        pos = (voxel_position[0] << 1, voxel_position[1] << 1, voxel_position[2] << 1)
        
        node = self.root_node
        node_position = (0, 0, 0)
        
        # 3. Internal Node Traversal
        for i in range(MAX_DEPTH - 2):
            depth = i
            node_extent = AXIS_WIDTH >> depth
            
            index, child_bit, exist, next_node_position = self.compute_svo_relation(pos, node_position, node_extent, node)
            
            node.mask |= child_bit
            
            node_block = self.node_pool.blocks[node.block_index]
            
            if not exist:
                new_node = Node()
                new_node.depth = depth + 1
                new_node.mask = 0
                new_node.block_index = self.node_pool.acquire_next_index()
                
                node_block[index] = new_node
                self.node_pool.alloc()
                node = node_block[index]
            else:
                node = node_block[index]
            
            node_position = next_node_position

        # 4. Voxel Octant Allocation (Depth MAX_DEPTH - 1)
        depth = MAX_DEPTH - 1
        node_extent = 4
        
        index, child_bit, exist, next_node_position = self.compute_svo_relation(pos, node_position, node_extent, node)
        node.mask |= child_bit
        
        if not exist:
            new_node = Node()
            new_node.depth = MAX_DEPTH - 1
            new_node.mask = 0
            new_node.block_index = self.voxel_pool.acquire_next_index()
            
            node_block = self.node_pool.blocks[node.block_index]
            node_block[index] = new_node
            self.voxel_pool.alloc()
            node = node_block[index]
            
        # 5. Voxel Allocation (Depth MAX_DEPTH)
        depth = MAX_DEPTH
        node_extent = 2
        
        index, child_bit, exist, next_node_position = self.compute_svo_relation(pos, node_position, node_extent, node)
        
        voxel_block = self.voxel_pool.blocks[node.block_index]
        voxel_block[index] = voxel

    def get(self, voxel_position: tuple[int, int, int]) -> Voxel:
        # Overflow Check
        if (voxel_position[0] >= self.bounds[0] or
            voxel_position[1] >= self.bounds[1] or
            voxel_position[2] >= self.bounds[2]):
            if self.discard_overflow:
                return None
            else:
                raise AssertionError("Out of bounds")

        pos = (voxel_position[0] << 1, voxel_position[1] << 1, voxel_position[2] << 1)
        node = self.root_node
        node_position = (0, 0, 0)
        
        # Traverse to parent of voxel
        for i in range(MAX_DEPTH - 1):
            depth = i
            node_extent = AXIS_WIDTH >> depth
            
            index, child_bit, exist, next_node_position = self.compute_svo_relation(pos, node_position, node_extent, node)
            
            if not exist:
                return None
            
            node_block = self.node_pool.blocks[node.block_index]
            node = node_block[index]
            node_position = next_node_position
            
        # Final step to voxel
        node_extent = 2
        index, child_bit, exist, next_node_position = self.compute_svo_relation(pos, node_position, node_extent, node)
        
        if not exist:
            return None
            
        voxel_block = self.voxel_pool.blocks[node.block_index]
        return voxel_block[index]

    def compute_svo_relation(self, pos: tuple[int, int, int], node_pos: tuple[int, int, int], extent: int, current_node: Node):
        # Standard octree child calculation [G]
        half = extent >> 1
        index = 0
        next_pos = list(node_pos)
        if pos[0] >= next_pos[0] + half: index |= 4; next_pos[0] += half
        if pos[1] >= next_pos[1] + half: index |= 2; next_pos[1] += half
        if pos[2] >= next_pos[2] + half: index |= 1; next_pos[2] += half
        child_bit = 1 << index
        exist = bool(current_node.mask & child_bit)
        return index, child_bit, exist, tuple(next_pos)
```

## Subtopics

### [Sparse Voxel Octree for Indirect Illumination](8483-sparse-voxel-octree-for-indirect-illumination.md)
This method uses a pre-filtered dynamic sparse voxel octree (SVO) on the GPU to efficiently estimate visibility and integrate incoming indirect energy without involving the actual mesh geometry. It solves the problem of real-time indirect illumination in complex scenes by replacing dense mip-mapped volume grids, which suffer from resolution loss and temporal discontinuities, with a sparse, adaptive hierarchy. Unlike [KD10], which uses nested regular voxel grids and lacks precision, this approach uses sparse storage and ray tracing to maintain high precision and support specular indirect lighting. Unlike path-tracing or photon mapping, it always gives smooth results and does not suffer from noise or temporal discontinuities.

### [Least Squares Surface Simplification](11029-least-squares-surface-simplification.md)
Least Squares Surface Simplification reduces the resolution of a Sparse Voxel Octree (SVO) by finding the best-fit scalar field values for a coarser voxel level. It solves the data reduction problem by minimizing the energy difference between the prolonged coarse field and the original fine field, formulated as a least squares problem. It sets itself apart from sibling methods like Morton-coded SVOs by explicitly optimizing field values to minimize approximation error rather than relying solely on structural sparsity or hashing.

### [GigaVoxels Data Synthesis](16702-gigavoxels-data-synthesis.md)
GigaVoxels Data Synthesis generates 3D environments within a Sparse Voxel Octree (SVO) by leveraging internal branch instancing and recursion via node pointers. It significantly reduces memory consumption by allowing multiple nodes to reference a single voxel brick, a technique particularly effective for fractal structures. It distinguishes itself from standard SVO traversal by treating the data structure as a generative graph where geometry is synthesized through pointer indirection rather than explicit storage at every leaf.

### [Sparse Voxel Tree Data Layout](21134-sparse-voxel-tree-data-layout.md)
This method defines the memory layout for the leaf-level occupancy and color data of a Sparse Voxel Octree (SVO). It packs 8 voxels along the x-axis into a single byte to reduce memory overhead compared to uncompressed grids.

### [Voxel Tree Mipmap Generation](21257-voxel-tree-mipmap-generation.md)
Voxel Tree Mipmap Generation constructs a hierarchical representation of a Sparse Voxel Octree (SVO) by downsampling occupancy data from one level to the next, enabling efficient ray marching and culling at varying distances. It operates strictly on volumetric occupancy bits rather than geometric meshes, distinguishing it from surface-based simplification methods.

### [SparseVoxelOctree](21324-sparsevoxeloctree.md)
SparseVoxelOctree is a hierarchical data structure that represents 3D volumetric data by omitting empty space, solving the memory inefficiency of uniform voxel grids. It differs from its parent [Sparse Voxel Tree (SVO Tree)](4983-sparse-voxel-tree-svo-tree.md) by implementing specific memory layouts and traversal optimizations for sparse data.

### SVO Culling and Sorting
Post-processing steps for the SVO: culling unfilled branches, breadth-sorting for cache locality, and depth-sorting for traversal order [S5, unofficial].
*   **Cull unfilled:** Recursively traverse from root. If leaf node has color 0, return false (cull). If internal node, recursively cull children. If a child is culled, remove its bit from parent.occupancy. If parent becomes a leaf (only 1 child or 0 children depending on logic, code checks is_leaf after loop), return false. Otherwise update parent in nodes array and return true [S5, unofficial].
*   **Breadth-sort:** Create new nodes vector. Queue root. While queue not empty, pop node_ref. Clone node. For each child, push child_ref to queue front, update child reference in node to cursor, increment cursor. If node has color, encode node_ref into color (shifted and masked). Push node to new nodes vector [S5, unofficial].
*   **Depth-sort:** Create new nodes vector. Recursively traverse from root. For each node, create new reference (current nodes.len()), clone node, push to new nodes. Recursively update child references. Update node in new nodes array with updated children. Return new reference [S5, unofficial].

### VOLA (Octree with branching factor 64)
An efficient file format for storing quantized point cloud data with no attributes other than geometry, using an octree where two layers are combined into one [S6].
*   Store voxels as an octree rather than an array [S6].
*   Combine two layers of the octree into one, creating a tree with a branching factor of 64 [S6].

### Sparse Voxel Octree Traversal
A sparse voxel octree traversal method as described by Laine & Karras (2010) [S7, unofficial]. Performed well compared to other techniques in complex scenes, speculated due to improved cache coherency from more compact data storage [S7, unofficial].

### Depth-First SVO Traversal
A ray traversal algorithm for SVOs that processes nodes using a stack in depth-first order [S8, unofficial]. At each step, evaluates multiple conditions: checks if the stack is empty, whether the ray intersects a child node, and whether the current child is the last one [S8, unofficial]. High branch count causes severe inefficiency on GPUs. Consistently the slowest algorithm across all tested datasets [S8, unofficial]. Performance metrics: TNG300: 2.60 Mray/s, 1.00 fps. Snake (cd 70): 42.74 Mray/s, 19.94 fps. Snake (sd 40): 0.67 Mray/s, 0.30 fps. TNG100 (sd 40): 3.18 Mray/s, 1.39 fps [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(\text{MAX\_DEPTH})$ for allocation, retrieval, and deallocation. Since MAX_DEPTH is constant (typically 3 to 10), operations are effectively $O(1)$ with a small constant factor [S1, unofficial].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of allocated voxels. Each block holds exactly 8 elements (nodes or voxels). Overhead includes block metadata and free lists [S1, unofficial].
*   **Measured Performance:**
    *   Requires about 5 bytes per voxel with color, normal, and contour, or 6.67 bytes per finest-level sample once the mip hierarchy is counted [S2].
    *   If only surfaces are encoded, memory usage drops to $O(N^2)$ [S2].
    *   Node layout is 4 bytes per node, with a 16-bit relative pointer plus far pointers [S2].
*   **Strengths:** Adapts to scene geometry, storing only active volume, avoiding the massive memory overhead of dense grids (e.g., $4096^3$ cells requiring ~128 GB for rgb$\sigma$) [S3, unofficial]. Facilitates dynamic updates and streaming via relative pointers in blocks [S2].
*   **Limitations:** Octree traversal can be worse than hierarchical-grid methods by as much as 60% [S2]. Some implementations consider SVOs "good only for storage and rendering, and not even great at those" [S2]. MSVC vs Clang performance differences: traversal loop causes significant branch/pipeline overhead on MSVC; applying `LOOP_UNROLL` yields ~2x speedup on Clang/Windows (~1.6M ns -> ~800k ns) [S1, unofficial].
*   **When to Use:** When memory efficiency is critical for sparse volumetric data, and the data distribution is non-uniform. Suitable for rendering and storage [S2].
*   **When Not to Use:** When dense, uniform resolution is required, or when traversal performance is critical and hierarchical-grid methods are available. Not suitable for bulk allocation estimation without spatial analysis due to performance risks [S1, unofficial].

## Background
The Sparse Voxel Tree (SVO) is a tree-structure for representing sparse volumetric data [S3, S4, unofficial]. The concept of storing samples of occupancy or density fields in an octree structure, rather than triangles, allows ray marching to skip empty space efficiently [S3, unofficial]. Laine & Karras (2010) presented a sparse voxel octree-based technique for representing geometry and shading attributes, which is a key reference for this structure [S6][S7, unofficial].

## Sources
[S1] SeveriSuominen/rapid-svo, https://github.com/SeveriSuominen/rapid-svo, fetched 2026-10-26 (unofficial)
[S2] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S3] PDF Lecture 15: Rendering Volumes, Points, and Gaussians, https://gfxcourses.stanford.edu/cs248a/winter25content/media/volumespoints/15_volumespoints.pdf, fetched 2026-10-28 (unofficial)
[S4] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S5] marceline-cramer/svo-cpu, https://github.com/marceline-cramer/svo-cpu, fetched 2026-10-27 (unofficial)
[S6] Voxel Compression - GitHub Pages, https://eisenwave.github.io/voxel-compression-docs/introduction.html, fetched 2026-10-27
[S7] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S8] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
