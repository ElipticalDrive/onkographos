# Residency Octree

Also called: Residency-Octree Hierarchy, hybrid data structure for out-of-core volume rendering, multi-resolution page tables combined with a special octree data structure

## Overview
The Residency Octree is a hybrid data structure for out-of-core direct volume rendering (DVR) of multi-volume datasets that decouples the cache residency of multi-resolution data from the spatial subdivision determined by the octree [S1, unofficial][S2]. Unlike standard octrees where each node represents exactly one brick (one-to-one node-to-brick correspondence), each residency octree node represents a resolution-independent spatial region and references all resolution levels in a bricked volume hierarchy [S1, unofficial][S2]. This decoupling enables efficient mixing of channel resolutions, cache-miss compensation by substituting missing bricks with available resolutions, and fine-grained empty-space skipping independent of the underlying bricking granularity [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-resolution, multi-channel bricked volume hierarchy with $n$ total channels. The user specifies the number of simultaneously visualized channels $m$ ($m \le n$) [S2] and an approximate leaf-node size in voxels [S1, unofficial].
*   **Output:** An octree structure that tracks which bricks are resident in the GPU cache and how they map to spatial regions, decoupled from brick resolution levels [S1, unofficial].

**Data Structures:**
The residency octree is implemented as a full, pointerless octree where all nodes are pre-allocated with fixed locations in a storage buffer to remove indirection [S1, unofficial].
*   **Node Layout:** Each node consists of $m$ unsigned 32-bit integers, one per visualized channel [S1, unofficial].
    *   **Per Channel (32 bits):**
        *   **16 bits:** Bitmap indicating which resolution levels the node is at least partially mapped in [S1, unofficial].
        *   **8 bits:** Minimum scalar value in the spatial region [S1, unofficial].
        *   **8 bits:** Maximum scalar value in the spatial region [S1, unofficial].
    *   **Multi-Channel Extension:** For channels where information is not yet initialized, a special `INVALID` value is stored [S1, unofficial]. If invalid, the node stores a pointer to the next lower subdivision level node with valid information for that channel, or `UNKNOWN` if none exists [S1, unofficial]. This pointer replaces the metadata for that channel to reduce memory [S1, unofficial].
*   **Backing Store:** Internally backed by a multi-channel page-table hierarchy and a brick cache [S2]. The page table references bricks of different resolution levels and channels [S1, unofficial].

**Node States:**
For a given resolution level, a node can be in one of three states [S1, unofficial]:
1.  **Fully Mapped:** Cache-resident bricks of that level fully cover the node's spatial extent [S2].
2.  **Partially Mapped:** At least one brick of that level spatially overlaps with the node's extent and is resident in the cache [S2].
3.  **Not Mapped:** No bricks of that level are resident [S1, unofficial].

**Properties:**
*   If a node is fully mapped in a resolution level, all its children are also fully mapped in that level [S2].
*   If a node is partially mapped in a resolution level, its parent is also partially mapped [S2].
*   A node that is fully mapped is implicitly considered partially mapped [S2].
*   Empty or homogeneous nodes are implicitly considered fully mapped in all resolution levels, meaning their bricks do not need to be resident [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:**
    *   Determine the number of subdivision levels indirectly by specifying an approximate leaf-node size in voxels [S1, unofficial].
    *   Subdivide the volume iteratively: at each step, each dimension is halved if the node's extent exceeds the leaf size in that dimension [S1, unofficial].
    *   Pre-allocate the pointerless octree nodes in a storage buffer [S1, unofficial].
    *   Initialize node metadata as `INVALID` for all channels [S2].
2.  **Ray Traversal and Culling:**
    *   Traverse the octree for spatial regions corresponding to octree nodes, independent of the number of channels [S2].
    *   Start traversal at the third level instead of the root, and resume from the parent node of the last visited node rather than restarting per sample [S2].
    *   For each node, check the bitmap to see which resolution levels are mapped [S1, unofficial].
    *   Use the stored min/max metadata for empty-space skipping [S1, unofficial]. If the target isovalue/transfer function range does not intersect $[min, max]$, skip the node [S2].
    *   If a node is empty or homogeneous, treat it as fully mapped and skip loading bricks [S1, unofficial].
3.  **Resolution Selection and Data Loading:**
    *   If metadata or brick data is missing for a node, generate a request to the server during ray traversal (ray-guided) [S2].
    *   Select an available slot in the brick cache for new bricks [S2].
    *   Identify all residency octree leaf nodes whose spatial extent overlaps the new brick's spatial extent [S2].
    *   Mark these leaf nodes as **partially mapped** in the brick's resolution level and channel [S2].
    *   Propagate the update up the tree to the root node [S2].
    *   If a node becomes fully mapped in a resolution level, mark it as such [S2].
4.  **Metadata Computation:**
    *   Compute parent metadata from children: the parent's minimum and maximum are the minimum and maximum values of its children's respective values [S1, unofficial]. This allows parallel bottom-up construction [S1, unofficial].
    *   If the server does not support metadata queries, compute metadata on the fly from brick data [S2]. Specify a minimum number of voxels to avoid inaccuracies from too few voxels in coarse resolutions [S1, unofficial].
5.  **Channel Management:**
    *   Support run-time changes to visible channels by replacing only the parts of nodes related to affected channels [S1, unofficial].
    *   When a channel is replaced, mark all nodes storing valid data for the old channel as `INVALID` for the new channel [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained pseudocode for Residency Octree operations
# Assumes a pre-allocated buffer `octree_buffer` of size VOLUME_DEPTH * 8^VOLUME_DEPTH
# Each node stores m ChannelInfo structs.

class ChannelInfo:
    partially_mapped_resolutions: int  # 16-bit bitmask
    min_value: int                     # 8-bit signed
    max_value: int                     # 8-bit signed
    is_initialized: bool               # True if metadata is valid
    invalid_pointer: int               # Index to next lower level node with valid info, or -1 (UNKNOWN)

def get_node_index(level, x, y, z):
    """Calculate fixed buffer index for a node at (level, x, y, z)."""
    nodes_per_level = 8 ** level
    return (level * nodes_per_level) + (x * 8 ** (level - 1) * 8 ** (level - 1) * 8 ** (level - 1)) + \
           (y * 8 ** (level - 1) * 8 ** (level - 1)) + z

def get_parent_index(node_idx):
    """Return parent index in the pre-allocated buffer."""
    return node_idx // 8

def is_empty_or_homogeneous(node):
    """Check if node's scalar range [min, max] is outside the transfer function range [G]."""
    return node.min_value > TRANSFER_MAX or node.max_value < TRANSFER_MIN

def get_available_resolutions(node, channel_id):
    """Return list of resolution levels where the node is at least partially mapped."""
    return [r for r in range(NUM_RESOLUTIONS) if (node.channel_data[channel_id].partially_mapped_resolutions >> r) & 1]

def select_best_resolution(resolutions):
    """Select the highest available resolution level."""
    return max(resolutions) if resolutions else -1

def update_residency(brick_extent, resolution_level, channel_id):
    """Mark overlapping leaf nodes as partially mapped and propagate up."""
    # 1. Find all leaf nodes overlapping the brick's spatial extent
    overlapping_leaves = []
    for leaf_idx in range(LEAF_START_INDEX, len(octree_buffer)):
        # Standard AABB overlap test [G]
        if max(brick_extent.min.x, node_extent(leaf_idx).min.x) <= min(brick_extent.max.x, node_extent(leaf_idx).max.x) and \
           max(brick_extent.min.y, node_extent(leaf_idx).min.y) <= min(brick_extent.max.y, node_extent(leaf_idx).max.y) and \
           max(brick_extent.min.z, node_extent(leaf_idx).min.z) <= min(brick_extent.max.z, node_extent(leaf_idx).max.z):
            overlapping_leaves.append(leaf_idx)
            
    # 2. Mark them as partially mapped
    for leaf_idx in overlapping_leaves:
        node = octree_buffer[leaf_idx]
        node.channel_data[channel_id].partially_mapped_resolutions |= (1 << resolution_level)
        
        # 3. Propagate up to root
        current_idx = leaf_idx
        while current_idx != 0:  # 0 is root
            parent_idx = get_parent_index(current_idx)
            parent_node = octree_buffer[parent_idx]
            
            # Check if parent should be fully mapped
            # If all children are fully mapped in this resolution, parent is fully mapped
            # If any child is partially mapped, parent is partially mapped
            update_parent_residency(parent_node, resolution_level, channel_id)
            
            current_idx = parent_idx

def traverse_ray(ray, last_visited_parent_idx):
    """Ray-guided traversal starting from level 3."""
    current_node_idx = last_visited_parent_idx
    level = 3
    
    while current_node_idx != -1:
        node = octree_buffer[current_node_idx]
        
        # Check culling metadata
        if is_empty_or_homogeneous(node):
            return  # Skip subtree
            
        # Check resolution availability for visible channels
        available_resolutions = []
        for ch in ray.visible_channels:
            available_resolutions.extend(get_available_resolutions(node, ch))
        
        if not available_resolutions:
            # Request data from server [G]
            request_data(current_node_idx, ray)
            continue
            
        # Select best resolution (e.g., highest available)
        selected_res = select_best_resolution(available_resolutions)
        
        # Sample data [G]
        sample_volume(ray, selected_res)
        
        # Move to children or next sibling [G]
        current_node_idx = get_next_node(current_node_idx, ray)
        level += 1
```

**Edge Cases and Pitfalls:**
*   **Metadata Inaccuracy:** If computing metadata from brick data on the client (server lacks metadata queries), too coarse a resolution may result in only a single voxel being considered. A minimum number of voxels must be specified to avoid this [S1, unofficial].
*   **Memory Scaling:** Memory usage scales linearly with the number of simultaneously visualized channels $m$ [S2]. Mitigate by combining channels via dimensionality reduction, interleaving channels in four-component textures, or using compressed texture formats [S2].
*   **Brick ID Limits:** The bit-width of the brick ID data type (e.g., 32-bit or 64-bit) constrains the maximum volume size and the maximum number of channels representable by the multi-channel page table hierarchy [S2]. Use CPU-side mapping to translate GPU-generated brick IDs to server requests for runtime channel exchange [S2].
*   **Partial Mapping Logic:** A single brick can fully map some nodes while only partially mapping others [S2]. Ensure traversal logic correctly handles nodes that are partially mapped in some resolutions and fully mapped in others [S2].

## Subtopics

### [Octree-based memory virtualization](5140-octree-based-memory-virtualization.md)
Octree-based memory virtualization is an out-of-core rendering technique for multi-channel volume datasets that uses operating system memory mapping to load octree nodes and bricks on demand. It stores culling metadata and channel information in octree nodes, and supports a homogeneous optimization where nodes store average brick values instead of cache pointers when all voxels match within a threshold. Breadth-first tree storage enables progressive loading and fast recursive refinements. It is chosen when OS-level memory management is preferred over explicit cache management. See [Octree-based memory virtualization](5140-octree-based-memory-virtualization.md).

### [Residency Octree Update](5181-residency-octree-update.md)
Residency Octree Update is a fully GPU-parallel, incremental method for maintaining the spatial residency state of volumetric data bricks within a hierarchical octree. It solves the consistency problem between a dynamic brick cache and the octree during data loading and cache eviction, ensuring the tree accurately reflects which data is resident in the GPU cache. Unlike static octree construction, this technique updates nodes only when bricks are added or removed, enabling efficient culling of non-resident volume regions during rendering. It sets itself apart from [Octree-based memory virtualization](5140-octree-based-memory-virtualization.md) by being event-driven and fully GPU-resident, avoiding CPU readback in the hot loop. See [Residency Octree Update](5181-residency-octree-update.md).

### [Mixed-Resolution Multi-Volume Renderer](5215-mixed-resolution-multi-volume-renderer.md)
A ray-guided renderer that accesses metadata and cached volume data through the [Residency Octree](4950-residency-octree.md) to enable efficient mixing of resolutions across different channels in multi-volume datasets. It is implemented as a WebGPU compute shader that evaluates each visible channel at every sample along a ray, even when channels have different resolutions, to reduce shader divergence. See [Mixed-Resolution Multi-Volume Renderer](5215-mixed-resolution-multi-volume-renderer.md).

### Residency Octree with Channel-Agnostic Brick Cache
Uses accumulation-level intermixing to combine different channels [S1, unofficial]. The residency octree is backed by a channel-agnostic brick cache where each cache entry only contains data belonging to a single channel [S1, unofficial]. The number of channels is not limited by the texture format used by the brick cache implementation, unlike Brix et al.'s approach [S1, unofficial]. Residency octrees support changes to the selection of visible channels at run-time by replacing only the parts of their nodes related to the affected channels [S1, unofficial].

### Residency-Octree Node Classification
Classification of octree nodes based on cache residency of bricks covering their spatial extent at a given resolution level [S1, unofficial]. A node is fully mapped if cache-resident bricks of that level fully cover the node's spatial extent [S2]. A node is partially mapped if at least one brick of that level overlaps with the node's spatial extent and is resident in the cache [S2]. Fully mapped implies partially mapped, but not vice versa [S2]. If a node is fully mapped in a resolution level, all child nodes are also fully mapped in that level [S2]. If a node is partially mapped in a resolution level, its parent node is also partially mapped [S2].

### Multi-Channel Residency Octree
An extension where all channels share the same octree structure, but each node stores culling and residency information for up to $m \le n$ channels [S2]. This allows using the same spatial subdivision for empty-space skipping while rendering each channel in a different resolution [S1, unofficial]. When a channel is replaced by another one, all nodes storing valid data for the old channel are marked as INVALID for the new channel [S1, unofficial]. Each node stores for each of the $m$ channels whether the channel information is initialized or not using a special INVALID value. If invalid, it stores a pointer to the node in the next lower subdivision level that has valid information for that channel, or a special UNKNOWN value if no such node exists. The pointer replaces the metadata for that channel to reduce memory [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Ray traversal is performed once per sample, starting at the third level and resuming from the last visited parent, minimizing hierarchy traversal cost during multi-channel rendering [S2].
*   **Memory Complexity:** Scales linearly with the number of simultaneously visualized channels $m$ [S2]. Each node stores $m$ 32-bit integers for channel data plus pointers [S1, unofficial].
*   **Measured Performance:** Implemented as a web-based, pure client-side renderer using WebGPU and WebAssembly, it is faster than prior approaches and efficient for many data channels with a flexible and adaptive choice of data resolution [S2].
*   **Strengths:** Decouples resolution levels from spatial subdivision, allowing independent management of brick residency per resolution level [S1, unofficial]. Enables efficient mixing of channel resolutions and substituting alternative resolutions on cache misses [S2]. Supports fine-grained empty-space skipping independent of the underlying bricking granularity [S2].
*   **Limitations:** Memory usage increases with channel count [S2]. The bit-width of the brick ID data type constrains the maximum volume size and the maximum number of channels representable by the multi-channel page table hierarchy [S2].
*   **When to Use:** Out-of-core DVR of large-scale volumetric data sets with a large number of channels, such as Immunofluorescence (IF) imaging data [S2].
*   **When Not to Use:** When the number of channels is small and all data fits in memory, simpler octree or page-table approaches may be more efficient. When hardware-accelerated BVH traversal is preferred over hierarchical software traversal [S2].

## Background
The Residency Octree was introduced as a hybrid data structure for out-of-core multi-volume rendering that combines the advantages of page-table hierarchies with those of octrees [S1, unofficial][S2]. It addresses the limitations of previous octree-based out-of-core methods [CNLE09, BPH14] where each node corresponds to one brick, and page-table approaches that lack efficient strategies for substituting missing high-resolution data [S1, unofficial][S2]. The method was developed for large-scale volumetric data sets, such as Immunofluorescence (IF) imaging data, which can range from gigabytes to terabytes and contain up to 60 channels [S2]. It is implemented as a web-based renderer using WebGPU and WebAssembly to facilitate collaboration and eliminate local data storage [S2].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
