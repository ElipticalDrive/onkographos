# Tree64
Also called: Sparse 64-trees, contree, wide 4³ trees

## Overview
Tree64 is a sparse voxel tree data structure with a 4³ (64-way) branching factor, also known as a contree [S1, unofficial][S2]. It achieves this by storing only existing children via a bitmask, resulting in a compact 12-byte node layout [S2]. It is used for real-time ray tracing of large voxel scenes, offering significantly lower memory consumption than Sparse Voxel Octrees (SVOs) [S2]. It builds on [Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)](4139-tree-based-structures-octree-pointer-tree-sparse-voxel-dag.md) and differs from siblings like [Compact pointer tree](844-compact-pointer-tree.md) and [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by using a fixed 4×4×4 block subdivision with bitmask-driven traversal rather than pointer arrays or subtree merging [G].

## How it works
**Inputs:** A 3D voxel grid (implicit or explicit) defining the scene geometry and material properties [G].
**Outputs:** A hierarchical tree structure of nodes, where each node represents a 4×4×4 sub-volume [G].

**Data Structures:**
Each node is 12 bytes (96 bits) packed as follows [S2]:
1.  **Child Mask (64 bits):** A bitmask where the $i$-th bit is set if the $i$-th child (in Morton/Z-order) exists [S2].
2.  **Leaf Flag (1 bit):** Indicates if the node is a leaf (contains voxel data) or an internal node [S2].
3.  **Child Pointer (31 bits):** An offset or index to the first child node [S2]. This pointer is valid only if the node is not a leaf [G]. The pointer is stored as a "backwards" relative offset to allow depth-first tree construction without intermediate buffers [S1, unofficial].

**Algorithm: Traversal**
Traversal is optimized for GPU execution using a ray marching algorithm that benefits from bitmasks for longer ray steps and reduced divergence [S1, unofficial].

1.  **Coordinate Mirroring:** Transform the ray origin and direction to the negative ray octant [S1, unofficial].
2.  **Initialization:** Start at the root node [G].
3.  **Step Loop:**
    a.  Advance the ray to the current block boundary using the DDA state [G].
    b.  Check the current node's **Leaf Flag** [G].
    c.  If **Leaf**:
        i.  Sample the voxel data at the current coordinate [G].
        ii. If opaque, return the color. If transparent, continue marching [G].
    d.  If **Internal**:
        i.  Compute the child index $c$ corresponding to the current ray position within the node's 4×4×4 child space [G].
        ii. Check if bit $c$ is set in the **Child Mask** [G].
        iii. If set, load the child node using the **Child Pointer** and update the local coordinate tracking [G].
        iv. If not set, the ray passes through empty space [G]. Skip the entire 4×4×4 block by advancing the DDA state [G].
4.  **Ancestor Stack:** Maintain a stack of ancestor nodes to support backtracking or complex traversal logic [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_tree64(ray_origin, ray_direction, root_node, memory_pool, max_t=float('inf')):
    # 1. Coordinate mirroring to negative ray octant [S1, unofficial]
    origin = list(ray_origin)
    direction = list(ray_direction)
    for i in range(3):
        if direction[i] < 0:
            origin[i] = -origin[i]
            direction[i] = -direction[i]

    # 2. DDA initialization for 4x4x4 blocks [G]
    inv_dir = [1.0 / direction[i] if direction[i] != 0 else float('inf') for i in range(3)]
    block_x = int(origin[0] // 4)
    block_y = int(origin[1] // 4)
    block_z = int(origin[2] // 4)

    t_max_x = (block_x * 4 + 4 - origin[0]) * inv_dir[0] if inv_dir[0] != float('inf') else float('inf')
    t_max_y = (block_y * 4 + 4 - origin[1]) * inv_dir[1] if inv_dir[1] != float('inf') else float('inf')
    t_max_z = (block_z * 4 + 4 - origin[2]) * inv_dir[2] if inv_dir[2] != float('inf') else float('inf')

    step_x = 1 if direction[0] > 0 else -1
    step_y = 1 if direction[1] > 0 else -1
    step_z = 1 if direction[2] > 0 else -1

    current_node = root_node
    t = 0.0
    # Ancestor stack for backtracking [S1, unofficial]
    stack = []

    # Helper: 3D Morton code for 4x4x4 child index (0-63) [G]
    def morton_3d(x, y, z):
        return (x << 4) | (y << 2) | z

    # Helper: Sample voxel data from leaf node [G]
    def sample_voxel(data, lx, ly, lz):
        idx = lz * 16 + ly * 4 + lx
        return data[idx]

    # Helper: Load child node from memory pool [G]
    def load_node(ptr):
        return memory_pool[ptr]

    transparent = [0.0, 0.0, 0.0, 0.0]

    while t < max_t:
        # Advance ray to current block boundary [G]
        t = min(t_max_x, t_max_y, t_max_z)

        # Check leaf flag [G]
        if current_node.is_leaf:
            lx = int((origin[0] + t * direction[0]) % 4)
            ly = int((origin[1] + t * direction[1]) % 4)
            lz = int((origin[2] + t * direction[2]) % 4)
            color = sample_voxel(current_node.data, lx, ly, lz)
            if color.a > 0:
                return color
            # Transparent/empty, continue marching [G]
            if t == t_max_x:
                block_x += step_x
                t_max_x += 4 * inv_dir[0]
            if t == t_max_y:
                block_y += step_y
                t_max_y += 4 * inv_dir[1]
            if t == t_max_z:
                block_z += step_z
                t_max_z += 4 * inv_dir[2]
            continue

        # Internal node: find child using bitmask [G]
        local_x = block_x % 4
        local_y = block_y % 4
        local_z = block_z % 4
        child_idx = morton_3d(local_x, local_y, local_z)

        if (current_node.child_mask >> child_idx) & 1:
            child_ptr = current_node.child_pointer + child_idx
            current_node = load_node(child_ptr)
            stack.append(current_node)
        else:
            # Child missing (empty space) [G]
            if t == t_max_x:
                block_x += step_x
                t_max_x += 4 * inv_dir[0]
            if t == t_max_y:
                block_y += step_y
                t_max_y += 4 * inv_dir[1]
            if t == t_max_z:
                block_z += step_z
                t_max_z += 4 * inv_dir[2]

    return transparent
```

**Parameters:**
-   **Branching Factor:** 64 (4×4×4) [S2].
-   **Node Size:** 12 bytes [S2].
-   **Pointer Size:** 31 bits [S2].

**Edge Cases:**
-   **Empty Regions:** Represented by missing children in the mask, allowing large skips [S2].
-   **Dynamic Updates:** Editing requires rebuilding the tree within chunks [S2].
-   **Deduplication:** Less effective than Sparse Voxel DAGs because the node layout cannot represent complete leaf paths [S2].

## Subtopics

### [Voxtree](4994-voxtree.md)
A Rust implementation of Tree64 optimized for CPU performance. It packs node type information into the address field of branch nodes and uses a specific memory layout and address-shifting mechanism for dynamic updates. Choose it when maximal CPU throughput and simple surface APIs are required over GPU ray tracing.

## Operating characteristics
**Time Complexity:**
-   **Traversal:** $O(\log_{64} N)$ steps for a scene of $N$ voxels, compared to $O(\log_8 N)$ for octrees. Each step skips 4³ cells [S2].
-   **Editing:** Approximately $O(\log m)$ due to path copying capabilities [S1, unofficial].

**Memory Complexity:**
-   **Node Overhead:** 12 bytes per node [S2].
-   **Voxel Density:** ~0.19 bytes per voxel when fully populated, nearly 3x less than SVOs [S2].
-   **Real-world Example:** Bistro scene at 8K resolution: 224 MB (0.62 bytes/voxel) vs 368 MB for ESVO [S2].

**Performance:**
-   **Throughput:** On Sponza 2k, Tree64 achieves 182.6 Mrays/s for primary rays and 124.2 Mrays/s for primary + 1 diffuse bounce [S1, unofficial].
-   **Comparison:** Faster than ESVO for primary rays due to shallower tree and larger steps [S1, unofficial].
-   **Hardware:** Tested on GPU (Vulkan). Group-shared memory for ancestor stack provides ~9% speedup [S1, unofficial].

**Strengths:**
-   Low memory footprint [S2].
-   Shallower tree reduces traversal overhead [S2].
-   Fast primary ray traversal [S1, unofficial].

**Limitations:**
-   Complex editing with compressed nodes [S2].
-   Poor deduplication compared to DAGs [S2].
-   Performance can be scene-dependent; some implementations report slower speeds on certain GPUs compared to custom tracers [S2].

## Background
Tree64 was introduced as a sparse voxel tree variant with a 4³ branching factor, also known as a contree [S1, unofficial]. It was developed to address the memory overhead and depth issues of standard octrees in voxel rendering [S1, unofficial]. The concept is discussed in the context of real-time ray tracing and editing of large voxel scenes [S1, unofficial].

## Sources
[S1] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S2] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
