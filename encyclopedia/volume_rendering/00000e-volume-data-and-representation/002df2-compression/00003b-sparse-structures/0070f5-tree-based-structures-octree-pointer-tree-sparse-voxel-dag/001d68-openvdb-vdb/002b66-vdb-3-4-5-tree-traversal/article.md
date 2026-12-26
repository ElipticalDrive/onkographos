# VDB 3-4-5 Tree Traversal

Also called: OpenVDB 3-4-5 Tree, VDB345

## Overview
The VDB 3-4-5 tree traversal is a method for accessing sparse voxel data stored in a hierarchical structure with fixed depth but varying branching factors [S2, unofficial]. It solves the problem of efficient random access to arbitrary Cartesian coordinates in a sparse 3D domain by navigating compressed texture atlases representing the tree nodes [S1, unofficial]. The structure covers a sparse 3D voxel domain with aligned macroscopic root tiles and uses aggressive, varying branching factors to balance memory overhead and traversal depth [S2, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A 3D position in Cartesian space ($pos \in \mathbb{R}^3$), typically integer voxel coordinates or floating-point world coordinates mapped to the grid [S2, unofficial].
*   **Output:** A `VdbLeaf` structure containing the voxel value, distance, number of parents, and parent origins/indices [S1, unofficial].

### Data Structures

**VdbLeaf**
Represents the result of a traversal or a leaf node state [S1, unofficial].
*   `color`: `vec3<f32>` – The voxel value (e.g., density, color) [S1, unofficial].
*   `dist`: `u32` – Distance metric or child index passed up the stack [S1, unofficial].
*   `num_parents`: `u32` – Number of valid entries in the `parents` array (1, 2, or 3) [S1, unofficial].
*   `parents`: `array<Parent, 3>` – Stack of parent nodes encountered during traversal [S1, unofficial].

**Parent**
Identifies a node in the hierarchy [S1, unofficial].
*   `origin`: `vec3<i32>` – The global 3D origin of the node [S1, unofficial].
*   `idx`: `u32` – The index of the node within its parent's texture atlas or list [S1, unofficial].

**Texture Atlases**
The tree nodes are stored in compressed 2D texture atlases [S1, unofficial].
*   `node5s`: Atlas for level-5 nodes ($5^5$ voxels) [S1, unofficial].
*   `node4s`: Atlas for level-4 nodes ($4^4$ voxels) [S1, unofficial].
*   `node3s`: Atlas for level-3 nodes ($3^3$ voxels) [S1, unofficial].
*   Each atlas contains arrays for masks (`kids`, `vals`) and data (`vals` for values, `kids` for child indices) [S1, unofficial].

**Constants**
*   `NODE5_TOTAL_LOG_D`: `u32 = 12` – Used for coordinate shifting/masking at the $5^5$ level [S1, unofficial].
*   `NODE4_TOTAL_LOG_D`: `u32 = 7` – Used for coordinate shifting/masking at the $4^4$ level [S1, unofficial].
*   `NODE3_TOTAL_LOG_D`: `u32 = 3` – Used for coordinate shifting/masking at the $3^3$ level [S1, unofficial].

### Pseudocode
The traversal follows a fixed sequence of checks against cached parent origins, falling back to root origin iteration, and descending through compressed atlases using bit-packed masks [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z

class Parent:
    def __init__(self, origin, idx):
        self.origin = origin
        self.idx = idx

class VdbLeaf:
    def __init__(self, color, dist, num_parents, parents):
        self.color = color
        self.dist = dist
        self.num_parents = num_parents
        self.parents = parents

class Atlas:
    def __init__(self, vals_mask, kids_mask, vals_data, kids_data):
        self.vals_mask = vals_mask
        self.kids_mask = kids_mask
        self.vals_data = vals_data
        self.kids_data = kids_data

node5s = Atlas([], [], [], [])
node4s = Atlas([], [], [], [])
node3s = Atlas([], [], [], [])

def get_node5_global(pos):
    return Vec3((pos.x // 3125) * 3125, (pos.y // 3125) * 3125, (pos.z // 3125) * 3125)

def get_node4_global(pos):
    return Vec3((pos.x // 256) * 256, (pos.y // 256) * 256, (pos.z // 256) * 256)

def get_node3_global(pos):
    return Vec3((pos.x // 27) * 27, (pos.y // 27) * 27, (pos.z // 27) * 27)

def get_node4_origin(idx):
    return Vec3((idx // 256) * 256, (idx % 256 // 16) * 256, (idx % 16) * 256)

def get_node3_origin(idx):
    return Vec3((idx // 27) * 27, (idx % 27 // 9) * 27, (idx % 9) * 27)

def get_vdb_leaf_from_leaf(pos, cached_leaf, root_origins):
    if cached_leaf.num_parents == 3:
        if cached_leaf.parents[2].origin == get_node3_global(pos):
            return cached_leaf
    elif cached_leaf.num_parents == 2:
        if cached_leaf.parents[1].origin == get_node4_global(pos):
            return cached_leaf
    elif cached_leaf.num_parents == 1:
        if cached_leaf.parents[0].origin == get_node5_global(pos):
            return cached_leaf
    return get_vdb_leaf_from_nothing(pos, root_origins)

def get_vdb_leaf_from_nothing(pos, root_origins):
    node5_global = get_node5_global(pos)
    for node5_idx, node5_origin in enumerate(root_origins):
        if node5_origin == node5_global:
            leaf = VdbLeaf(Vec3(0.0, 0.0, 0.0), 1, 0, [Parent(None, 0)] * 3)
            leaf.parents[0] = Parent(node5_origin, node5_idx)
            leaf.num_parents = 1
            return get_vdb_leaf_from_node5(pos, leaf)
    return VdbLeaf(Vec3(0.0, 0.0, 0.0), 1, 0, [Parent(None, 0)] * 3)

def get_vdb_leaf_from_node5(pos, leaf):
    node5_origin = leaf.parents[0].origin
    node5_local = Vec3(pos.x - node5_origin.x, pos.y - node5_origin.y, pos.z - node5_origin.z)
    node5_child = node5_local.x * 25 + node5_local.y * 5 + node5_local.z
    node5_offset = node5_child

    in_val5 = (node5s.vals_mask[node5_offset >> 3] >> (node5_offset & 7)) & 1
    in_kid5 = (node5s.kids_mask[node5_offset >> 3] >> (node5_offset & 7)) & 1

    if in_val5:
        return VdbLeaf(Vec3(0.2, 0.2, 0.2), 0, 1, leaf.parents)
    if not in_kid5:
        return VdbLeaf(Vec3(0.0, 0.0, 0.0), node5s.kids_data[node5_offset], 1, leaf.parents)

    node4_idx = node5s.kids_data[node5_offset]
    node4_origin = get_node4_origin(node4_idx)
    leaf.parents[1] = Parent(node4_origin, node4_idx)
    leaf.num_parents = 2
    return get_vdb_leaf_from_node4(pos, leaf)

def get_vdb_leaf_from_node4(pos, leaf):
    node4_origin = leaf.parents[1].origin
    node4_local = Vec3(pos.x - node4_origin.x, pos.y - node4_origin.y, pos.z - node4_origin.z)
    node4_child = node4_local.x * 16 + node4_local.y * 4 + node4_local.z
    node4_offset = node4_child

    in_val4 = (node4s.vals_mask[node4_offset >> 3] >> (node4_offset & 7)) & 1
    in_kid4 = (node4s.kids_mask[node4_offset >> 3] >> (node4_offset & 7)) & 1

    if in_val4:
        return VdbLeaf(Vec3(0.2, 0.2, 0.2), 0, 2, leaf.parents)
    if not in_kid4:
        return VdbLeaf(Vec3(0.0, 0.0, 0.0), node4s.kids_data[node4_offset], 2, leaf.parents)

    node3_idx = node4s.kids_data[node4_offset]
    node3_origin = get_node3_origin(node3_idx)
    leaf.parents[2] = Parent(node3_origin, node3_idx)
    leaf.num_parents = 3
    return get_vdb_leaf_from_node3(pos, leaf)

def get_vdb_leaf_from_node3(pos, leaf):
    node3_origin = leaf.parents[2].origin
    node3_local = Vec3(pos.x - node3_origin.x, pos.y - node3_origin.y, pos.z - node3_origin.z)
    node3_child = node3_local.x * 9 + node3_local.y * 3 + node3_local.z
    node3_offset = node3_child

    in_val3 = (node3s.vals_mask[node3_offset >> 3] >> (node3_offset & 7)) & 1

    if in_val3:
        return VdbLeaf(Vec3(0.1, 0.1, 0.1), 0, 3, leaf.parents)
    voxel = node3s.vals_data[node3_offset]
    return VdbLeaf(Vec3(0.0, 0.0, 0.0), voxel, 3, leaf.parents)
```

### Parameters
*   `NODE5_TOTAL_LOG_D`: 12 [S1, unofficial].
*   `NODE4_TOTAL_LOG_D`: 7 [S1, unofficial].
*   `NODE3_TOTAL_LOG_D`: 3 [S1, unofficial].
*   Leaf size: $8 \times 8 \times 8$ voxels [S2, unofficial].
*   Lower node size: $128 \times 128 \times 128$ voxels [S2, unofficial].
*   Root tile size: $4096 \times 4096 \times 4096$ voxels [S2, unofficial].

### Edge Cases and Pitfalls
*   **Unsupported Version:** If the VDB file version is less than 218, the reader must return an `UnsupportedVersion` error [S1, unofficial].
*   **Magic Mismatch:** If the file magic bytes are not `0x56444220`, return a `MagicMismatch` error [S1, unofficial].
*   **GPU Compatibility:** The accessor design is prone to warp divergence on GPUs because it modifies its internal cache even for read-only access [S2, unofficial].
*   **Precision:** Coordinate transformations must handle the mapping from world space to voxel indices accurately, especially near boundaries of root tiles and nodes [G].

## Operating characteristics

*   **Time Complexity:** $O(1)$ average case for random access if the accessor cache hits [S2, unofficial].
*   **Memory Complexity:** Sparse. Leaf nodes use a bit-encoded mask for active/inactive voxels, and the structure supports on-demand allocation to create storage for any location that was not previously provisioned for [S2, unofficial].
*   **Performance:** Optimized for CPU usage with spatially coherent access patterns due to the software cache [S2, unofficial]. Performance degrades on GPUs due to warp divergence [S2, unofficial].
*   **Strengths:** Fast random access on CPU, compact storage, supports infinite-extent grid abstraction [S2, unofficial].
*   **Limitations:** Targeted for CPU-only usage; accessors are prone to warp divergence due to cache modification on reads, and the allocate-on-insertion model is challenging for GPU/CUDA paradigms [S2, unofficial].

## Background

The VDB 3-4-5 tree is part of the OpenVDB ecosystem, introduced by Museth in 2013 [S2, unofficial]. It was designed to provide a hierarchical sparse voxel grid structure with aggressive and varying branching factors to cover a sparse 3D voxel domain [S2, unofficial]. The structure uses fixed-depth levels with $5^5$, $4^4$, and $3^3$ nodes to balance memory overhead and traversal depth [S1, unofficial]. NanoVDB, introduced by Museth in 2021, froze these geometric sizes to a standardized 4096/128/8 node size to improve portability and GPU support [S2, unofficial].

## Sources

[S1] NemoInfo/woxel, https://github.com/NemoInfo/woxel, fetched 2026-10-24 (unofficial)
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
