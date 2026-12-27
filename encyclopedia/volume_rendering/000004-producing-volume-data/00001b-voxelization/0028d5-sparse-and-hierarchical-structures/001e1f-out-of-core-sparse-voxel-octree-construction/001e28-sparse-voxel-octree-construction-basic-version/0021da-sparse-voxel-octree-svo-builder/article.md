# Sparse Voxel Octree (SVO) Builder

Also called: SVO Builder, BuildSVO, SVO construction, Sparse Voxel Octree (SVO) Construction, Voxel-to-SVO Builder

## Overview
The Sparse Voxel Octree (SVO) Builder constructs a hierarchical Sparse Voxel Octree from a flat list of voxelized geometry fragments using GPU compute shaders [S1, unofficial]. It solves the problem of efficiently converting triangle meshes into a compact, hierarchical voxel representation, reducing memory consumption compared to dense grids [S1, unofficial]. Unlike brute-force grid approaches, it only allocates nodes for occupied regions, building the tree level-by-level from leaves to the root [S1, unofficial]. It differs from [Sparse Voxel Octree Construction (Basic Version)](1694-sparse-voxel-octree-construction-basic-version.md) by relying on parallel compute shader dispatches for flagging and allocation rather than CPU-side queue merging [S1, unofficial].

## How it works
The method constructs the SVO in five main phases: fragment collection, hierarchical tree building (flagging and allocation), attribute injection, and mipmap generation [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   A list of voxelized meshes, represented as a flat list of voxel coordinates (`Vec<IVec3>`) [S2, unofficial].
*   `voxel_size`: Physical size of a single voxel in world space [S2, unofficial].
*   `min` and `max`: Bounding box in voxel coordinates, computed as `(world_min / voxel_size).floor()` and `(world_max / voxel_size).ceil()` [S2, unofficial].

**Outputs:**
*   A `SparseVoxelOctree` structure containing:
    *   `origin`: The minimum voxel coordinate of the bounding box [S2, unofficial].
    *   `layers`: A vector of vectors, where each inner vector represents a depth level of the octree [S2, unofficial].
    *   `leafs`: A list of leaf nodes (`Vec<CompoundNode>`) [S2, unofficial].
    *   `voxel_size`: The input voxel size [S2, unofficial].

### Data Structures
The tree is stored in a flat array `_tree` of `uint32_t` values [S3, unofficial]. Each node is encoded as follows:
*   **Bits 0-16 (17 bits):** Index of the first child node in the `_tree` array [S3, unofficial].
*   **Bit 17 (1 bit):** Leaf flag. If set, the node is a leaf.
*   **Empty Node Value:** `0x0000FFFF` (Child index 0, not a leaf) [S3, unofficial].
*   **Solid Leaf Node Value:** `0x00004200` [S3, unofficial].

Individual node metadata (used during construction or in alternative implementations) may include:
*   **Depth:** 7 bits (Bits 0-6) [S4, unofficial].
*   **IsLeaf:** 1 bit (Bit 7) [S4, unofficial].
*   **Position, Size, Parent Index, Children Indices:** Stored in additional fields or derived from Morton codes [S4, unofficial].

### Algorithm Steps

#### 1. Build Voxel Fragment List
Collect all voxels from input meshes into a flat list [S2, unofficial]. Compute the bounding box `min` and `max` in voxel coordinates [S2, unofficial]. Calculate the origin (min) and size (max dimension rounded up to the next power of two) [S2, unofficial].

#### 2. Initialize Root and Level 0
Initialize the root node (Level 0) by clearing memory for the first 8 nodes (indices 0-7) using the `node_init` shader [S5, unofficial].

#### 3. Iterative Tree Construction (Level-by-Level)
Iterate from level $L=1$ to $L_{max}$ (where $2^{L_{max}} \ge \text{size}$) [S2, unofficial]. For each level:

**A. Flag Nodes (`node_flag` shader)**
Determine which nodes at the current level $L-1$ are internal (have children) or leaves [S5, unofficial].
1.  Bind the octree buffer and the voxel list [S1, unofficial].
2.  For each node at level $L-1$, check if it contains any voxels from the fragment list [S5, unofficial].
3.  If a node contains voxels, mark it as internal (clear the leaf bit, prepare for child allocation) [S5, unofficial].
4.  Output a list of internal nodes that require children [S5, unofficial].

**B. Allocate Memory (`node_alloc` shader)**
Allocate memory for the children of the internal nodes identified in step A [S5, unofficial].
1.  Use an atomic counter to track the number of allocated nodes [S5, unofficial].
2.  For each internal node at level $L-1$, reserve space for 8 children in the `_tree` array [S5, unofficial].
3.  The output start address is `alloc_start`, and the count of new nodes is `alloc_count * 8` [S5, unofficial].
4.  Update state variables for the next iteration: `start` becomes `alloc_start`, `count` becomes `alloc_count * 8`, and `alloc_start` becomes `start + count` [S5, unofficial].

**C. Initialize Allocated Nodes (`node_init` shader)**
Clear the memory for the newly allocated nodes using the `node_init` shader [S5, unofficial].

**D. Link Parents and Children**
For each internal node at level $L-1$, update its value in `_tree` to store the index of its first child (the `alloc_start` for that node) [S3, unofficial].

#### 4. Inject Attributes into Leaves
After the octree structure is built, inject voxel attributes (albedo, normal, etc.) into the leaf nodes [S1, unofficial].
1.  Execute the `store_leaf` shader [S5, unofficial].
2.  Bind the octree buffer and voxel list [S5, unofficial].
3.  For each leaf node, gather all voxel fragments that fall into it [S1, unofficial].
4.  If multiple fragments fall into the same leaf, average their attribute values [S1, unofficial].

#### 5. Mipmap Generation
Mipmap node values from bottom to top, level by level, into the interior nodes [S1, unofficial].
1.  Iterate from the deepest level up to Level 1 [S1, unofficial].
2.  For each interior node, aggregate values from its children [S1, unofficial].
3.  Store the aggregated value in the interior node [S1, unofficial]. This allows for efficient ray marching by skipping empty or uniform regions [S1, unofficial].

### Pseudocode
The following pseudocode synthesizes the GPU-based approach described in [S1, unofficial] and [S5, unofficial], adapted for clarity. It assumes a CPU-side orchestration of compute shader dispatches [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_svo(voxel_list, voxel_size, world_min, world_max):
    # 1. Compute bounding box and size
    min_coord = (int(world_min[0] / voxel_size), int(world_min[1] / voxel_size), int(world_min[2] / voxel_size))
    max_coord = (int(world_max[0] / voxel_size), int(world_max[1] / voxel_size), int(world_max[2] / voxel_size))
    origin = min_coord
    size_dim = max(max_coord[0] - min_coord[0], max_coord[1] - min_coord[1], max_coord[2] - min_coord[2])
    size = 1
    while size < size_dim:
        size *= 2
    max_depth = int(size.bit_length())

    # 2. Initialize tree buffer
    # _tree stores node values as uint32_t. 
    tree = [0x0000FFFF] * 8  # Root level (8 children)
    level_start = 0
    level_size = 8
    active_nodes = list(range(8))  # Indices of nodes at current level

    # 3. Iterative construction level-by-level
    for level in range(1, max_depth + 1):
        # A. Flag nodes: identify internal nodes at previous level
        internal_indices = []
        for i in active_nodes:
            val = tree[i]
            if not (val & 0x10000):  # Not a leaf
                # Check if node contains voxels [G]
                if node_contains_voxels(i, level - 1, voxel_list, origin, size, level_start):
                    internal_indices.append(i)
        
        # B. Allocate memory for children
        alloc_start = len(tree)
        alloc_count = len(internal_indices)
        tree.extend([0x0000FFFF] * (alloc_count * 8))  # C. Initialize to empty
        
        # D. Link parents to children
        for idx, parent_idx in enumerate(internal_indices):
            child_start = alloc_start + idx * 8
            # Clear leaf bit, set child index
            tree[parent_idx] = (tree[parent_idx] & ~0x10000) | child_start
            
        # Update state for next level
        active_nodes = list(range(alloc_start, alloc_start + alloc_count * 8))
        level_start = alloc_start
        level_size = alloc_count * 8
        
        if alloc_count == 0:
            break

    # 4. Inject attributes into leaves
    leaf_data = []
    for i in range(len(tree)):
        if tree[i] & 0x10000:  # Is leaf
            attrs = gather_voxel_attributes(i, get_node_level(i), voxel_list, origin, size, level_start)
            if attrs:
                leaf_data.append((i, average_values(attrs)))

    # 5. Mipmap generation (bottom to top)
    for level in range(max_depth, 0, -1):
        for i in range(len(tree)):
            if not (tree[i] & 0x10000):  # Internal node
                child_start = tree[i] & 0x1FFFF
                child_vals = [tree[child_start + j] for j in range(8)]
                tree[i] = set_aggregated_value(tree[i], aggregate_values(child_vals))

    return {"origin": origin, "tree": tree, "leafs": leaf_data, "voxel_size": voxel_size}

def node_contains_voxels(node_idx, level, voxel_list, origin, size, level_start):
    node_size = size / (2 ** level)
    # Compute local index within the level [G]
    local_idx = node_idx - level_start if level > 0 else node_idx
    # Decode 3D coordinates from local index in Morton-like or row-major order [G]
    x = (local_idx % 2) * node_size
    y = ((local_idx // 2) % 2) * node_size
    z = ((local_idx // 4) % 2) * node_size
    node_min = (origin[0] + x, origin[1] + y, origin[2] + z)
    node_max = (node_min[0] + node_size, node_min[1] + node_size, node_min[2] + node_size)
    for v in voxel_list:
        if node_min[0] <= v[0] < node_max[0] and node_min[1] <= v[1] < node_max[1] and node_min[2] <= v[2] < node_max[2]:
            return True
    return False

def get_node_level(node_idx):
    # Determine depth of a node based on its position in the flat array [G]
    return 0

def gather_voxel_attributes(node_idx, level, voxel_list, origin, size, level_start):
    node_size = size / (2 ** level)
    local_idx = node_idx - level_start if level > 0 else node_idx
    x = (local_idx % 2) * node_size
    y = ((local_idx // 2) % 2) * node_size
    z = ((local_idx // 4) % 2) * node_size
    node_min = (origin[0] + x, origin[1] + y, origin[2] + z)
    node_max = (node_min[0] + node_size, node_min[1] + node_size, node_min[2] + node_size)
    attrs = []
    for v in voxel_list:
        if node_min[0] <= v[0] < node_max[0] and node_min[1] <= v[1] < node_max[1] and node_min[2] <= v[2] < node_max[2]:
            attrs.append(v.attributes)
    return attrs

def average_values(attrs):
    if not attrs: return None
    return [sum(a) / len(attrs) for a in zip(*attrs)]

def aggregate_values(child_vals):
    # Aggregate values from children (e.g., average density/color) [G]
    return 0

def set_aggregated_value(node_val, agg):
    # Update node value with aggregated data while preserving index/flag [G]
    return node_val
```

### Parameters
*   `voxel_size`: Physical size of a voxel. Typical values depend on scene scale (e.g., 0.1 units) [S2, unofficial].
*   `maxDepth`: Maximum subdivision depth. Typical values are not specified in sources, but determine when leaf nodes are created [S3, unofficial].
*   `min`, `max`: Bounding box in voxel coordinates. Computed from world-space bounds [S2, unofficial].

### Edge Cases and Pitfalls
*   **Empty Input:** If the voxel list is empty, `min` and `max` return `(0,0,0)`. The builder handles `min == max` by returning a size of 1 [S2, unofficial].
*   **Bounds Expansion:** If input meshes fall outside user-specified bounds, the builder automatically expands `min`/`max` to include them. Final bounds are extended to a power of two [S2, unofficial].
*   **Work Imbalance:** In parallel implementations, SVO sparsity can cause work imbalance. Mitigated by using unbalanced scheduling strategies [S4, unofficial].
*   **Missing Neighbors:** If a neighbor node lacks children, the current node's children link directly to the neighbor instead of its children [S2, unofficial].

## Subtopics

### [GPU-based Octree Generation](5332-gpu-based-octree-generation.md)
Generates an octree by partitioning the volume into fixed $32 \times 32 \times 32$ blocks, simplifying compute shader dispatch but generating nodes for empty space.

### [Sparse Octree Voxelization Performance](9137-sparse-octree-voxelization-performance.md)
Documents GPU-based voxelization performance, optimizing for parallel triangle processing and minimizing atomic contention.

### [GPU-based SVO Construction and Mipmap Generation](16487-gpu-based-svo-construction-and-mipmap-generation.md)
Details the dispatch dimensions, constant buffer bindings, and loop structure for mipmap generation in a GPU compute shader pipeline.

### [FlagOctree Construction](16509-flagoctree-construction.md)
Uses atomic operations to mark nodes in a shared pool and builds the tree implicitly via pointers in a single `childPtr` field.

### [Sparse Voxel Octree Leaf Population](18654-sparse-voxel-octree-leaf-population.md)
Focuses on writing leaf data into pre-allocated brick pools or computing variance-driven subdivision thresholds.

### [Sparse Voxel Octree Construction via GPU Coarse-to-Fine Voxelization](21316-sparse-voxel-octree-construction-via-gpu-coarse-to-fine-voxe.md)
Starts with a coarse voxelization of the entire bounding box and refines only occupied regions, reducing memory overhead.

## Operating characteristics
*   **Time Complexity:** Linear in the number of input voxels for collection and leaf grouping. Iterative layer construction scales with tree depth ($\log_2(\text{size})$). Parent/neighbor filling scales linearly with total node count [S2, unofficial].
*   **Memory Complexity:** Proportional to the number of non-empty nodes. Each node uses 4 bytes (32-bit index + flag) [S3, unofficial].
*   **Performance:** Efficient for sparse scenes. Reduces memory consumption compared to dense voxel grids [S1, unofficial].
*   **Strengths:** Compact representation, supports efficient ray marching and global illumination.
*   **Limitations:** Construction can be bottlenecked by atomic contention on GPU. Sparsity can lead to load imbalance in parallel execution [S4, unofficial].
*   **When to Use:** Real-time rendering, global illumination, pathfinding in large sparse environments [S2, unofficial].
*   **When Not to Use:** Dense volumes where grid-based methods are more efficient, or when dynamic updates are frequent and costly [G].

## Background
The method is based on the algorithm described in Chapter 22 of *OpenGL Insights* by Cyril Crassin and Simon Green [S1, unofficial]. It is also referenced in *Game AI Pro 3*, Chapter 21, "3D Flight Navigation Using Sparse Voxel Octrees" [S2, unofficial]. The implementation in `svo-rs` is used for pathfinding in the Bevy engine [S2, unofficial].

## Sources
[S1] otaku690/SparseVoxelOctree, https://github.com/otaku690/SparseVoxelOctree, fetched 2026-10-26 (unofficial)
[S2] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S3] cianjinks/Sparse-Voxel-Octree, https://github.com/cianjinks/Sparse-Voxel-Octree, fetched 2026-10-26 (unofficial)
[S4] UE5 Tutorial | Simple SVO Pathfinder for 3D Pathfinding, https://www.youtube.com/watch?v=QmDbX_gZSLA, fetched 2026-10-27 (unofficial)
[S5] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
