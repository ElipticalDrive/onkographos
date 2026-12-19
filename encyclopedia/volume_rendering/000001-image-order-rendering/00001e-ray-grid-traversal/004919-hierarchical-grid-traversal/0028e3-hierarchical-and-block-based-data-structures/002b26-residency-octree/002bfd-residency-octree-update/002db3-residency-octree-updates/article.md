# Residency-Octree Updates
## Overview
Residency-Octree Updates maintains the spatial residency state of volumetric data bricks within a hierarchical octree, ensuring the tree accurately reflects which data is resident in the GPU cache [S1, unofficial]. It solves the consistency problem between the dynamic brick cache and the octree during data loading and cache eviction, enabling efficient culling of non-resident volume regions during rendering [S1, unofficial]. It differs from static octree construction by being fully GPU-parallel and event-driven, updating nodes only when bricks are added or removed from the cache [S1, unofficial].

## How it works
The method maintains a multi-channel residency octree where each node stores channel-specific metadata and a residency bitmap [S1, unofficial]. Updates are triggered by two events: receiving new metadata for a volume region and receiving a new brick (or evicting one) [S1, unofficial].

### Data Structures
*   **Residency Octree Node**:
    *   `metadata`: Dictionary or array mapping channel IDs to status values (e.g., `INVALID`, `VALID`) [S1, unofficial].
    *   `residency_bitmap`: Integer bitfield where each bit corresponds to a resolution level. A bit is set to 1 if the node is partially mapped (i.e., at least one brick at that resolution level is resident in the cache) [S1, unofficial].
    *   `children`: List of references to child nodes (for non-leaf nodes) [G].
*   **Brick Cache**:
    *   Fixed-size LRU cache storing resident bricks [S1, unofficial].
    *   Each brick entry stores its spatial extent, resolution level, and channel [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   New metadata for a volume region (channel ID, list of resolution levels, spatial bounds) [S1, unofficial].
    *   New brick data (spatial bounds, resolution level, channel) [S1, unofficial].
    *   Eviction trigger (brick to remove) [S1, unofficial].
*   **Outputs**:
    *   Updated residency octree with correct `metadata` and `residency_bitmap` values [S1, unofficial].

### Algorithm Steps
1.  **Metadata Update**: When new metadata for a volume region is received:
    *   Check if a node corresponding to the region's spatial extent exists in the octree [S1, unofficial].
    *   If the node is new, create it and add it to the octree [S1, unofficial]. Initialize `metadata` as `INVALID` for all channels except the received one [S1, unofficial]. Initialize `residency_bitmap` by checking each resolution level to see if the node is partially mapped [S1, unofficial].
    *   If the node exists, update its `metadata` for the specific channel [S1, unofficial]. If this is a multi-channel volume and the node already holds metadata for another channel, re-initialize the `residency_bitmap` for the new channel's resolution levels by checking cache residency [S1, unofficial].
2.  **Brick Addition**: When a new brick is received and stored in the cache:
    *   Select an available slot in the brick cache [S1, unofficial].
    *   Determine all residency-octree leaf nodes whose spatial extent overlaps the brick's spatial extent [S1, unofficial].
    *   Mark them as partially mapped in the brick's resolution level and channel by setting the corresponding bit in the node's `residency_bitmap` [S1, unofficial].
    *   Propagate the update up the tree until the root node is reached [S1, unofficial].
3.  **Non-Leaf Propagation**: Residency information is stored as bitmaps [S1, unofficial]. Update non-leaf nodes by combining child node bitmaps via bit-wise OR [S1, unofficial]. Terminate upwards propagation as soon as a node's bitmap remains unchanged by this operation [S1, unofficial].
4.  **LRU Cache Eviction**: If no slot is available, evict the least recently accessed brick [S1, unofficial]. Check all leaf nodes overlapping the evicted brick's spatial extent [S1, unofficial]. For each, check if any other brick in that resolution level is resident [S1, unofficial]. If not, the node is no longer partially mapped in that resolution level; set the corresponding bit in the node's bitmap to zero [S1, unofficial]. Update non-leaf nodes by setting their bitmaps to the bit-wise OR of their child nodes' bitmaps [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def set_bit(bitmap, level):
    return bitmap | (1 << level)

def clear_bit(bitmap, level):
    return bitmap & ~(1 << level)

class BrickCache:
    def __init__(self, max_size):
        self.max_size = max_size
        self.bricks = []  # List of (brick, last_access_time)
    
    def add(self, brick, current_time):
        if len(self.bricks) >= self.max_size:
            self.evict_lru()
        self.bricks.append((brick, current_time))
        
    def remove(self, brick):
        self.bricks = [(b, t) for b, t in self.bricks if b is not brick]
        
    def evict_lru(self):
        if not self.bricks: return
        self.bricks.sort(key=lambda x: x[1])
        self.bricks.pop(0)
        
    def has_brick_overlapping(self, node_extent, level, channel):
        # [G] Standard spatial query; returns True if any resident brick overlaps node_extent
        # at the given level and channel.
        return any(b.spatial_extent.overlaps(node_extent) and b.level == level and b.channel == channel 
                   for b, _ in self.bricks)
    
    def has_brick_at_level(self, node_extent, level):
        # [G] Checks if any resident brick overlaps node_extent at the given level
        return any(b.spatial_extent.overlaps(node_extent) and b.level == level 
                   for b, _ in self.bricks)

def propagate_up(node):
    current = node
    while current.parent is not None:
        parent = current.parent
        new_bitmap = 0
        for child in parent.children:
            new_bitmap |= child.residency_bitmap
        if parent.residency_bitmap == new_bitmap:
            break
        parent.residency_bitmap = new_bitmap
        current = parent

def update_residency_on_metadata(node_id, channel, all_channels, resolution_levels, cache):
    # [G] Standard tree lookup or allocation
    node = get_or_create_node(node_id)
    
    if node.is_new:
        node.metadata = {ch: "INVALID" for ch in all_channels}
        node.metadata[channel] = "VALID"
    else:
        node.metadata[channel] = "VALID"
        
    for res_level in resolution_levels:
        if cache.has_brick_overlapping(node.spatial_extent, res_level, channel):
            node.residency_bitmap = set_bit(node.residency_bitmap, res_level)
        else:
            node.residency_bitmap = clear_bit(node.residency_bitmap, res_level)

def update_residency_on_brick_add(brick, cache):
    cache.add(brick, current_time=0)
    # [G] Standard spatial index query for leaf nodes
    leaf_nodes = find_leaf_nodes_overlapping(brick.spatial_extent)
    
    for node in leaf_nodes:
        node.residency_bitmap = set_bit(node.residency_bitmap, brick.resolution_level)
        
    for node in leaf_nodes:
        propagate_up(node)

def update_residency_on_eviction(evicted_brick, cache):
    cache.remove(evicted_brick)
    # [G] Standard spatial index query for leaf nodes
    leaf_nodes = find_leaf_nodes_overlapping(evicted_brick.spatial_extent)
    
    for node in leaf_nodes:
        if not cache.has_brick_at_level(node.spatial_extent, evicted_brick.resolution_level):
            node.residency_bitmap = clear_bit(node.residency_bitmap, evicted_brick.resolution_level)
            propagate_up(node)
```

### Parameters and Edge Cases
*   **Bitmap Size**: The number of bits in `residency_bitmap` corresponds to the number of resolution levels [S1, unofficial].
*   **Multi-channel Volumes**: Residency is tracked per channel [S1, unofficial]. A node may be partially mapped for one channel but not another [S1, unofficial].
*   **Boundaries**: Spatial overlap checks must be robust to handle bricks that exactly match node boundaries or are slightly larger/smaller due to discretization [G].
*   **Degenerate Input**: If a brick has no overlap with any node, no updates occur [G].
*   **Parameters**: Not given in the sources.

## Subtopics

### Dynamic Octree Generation
A technique used in Mega-NeRF to manage octree size by bounding it to available GPU memory and pruning nodes that do not contribute to rendering [S2]. It differs from static residency updates by actively growing and shrinking the tree based on rendering visibility rather than just cache residency [S2]. The method tracks the number of pixels visible from each node during rendering traversal, subdivides the top $k$ nodes with the most visible pixels, and prunes entries that have not recently contributed to reclaim space when capacity is hit [S2]. The maximum tree size is bounded to 20M elements, the top $k$ nodes to subdivide is 16,384, and the maximum tree depth observed in practice is roughly 12 [S2]. It should be chosen when memory is constrained and the scene has varying levels of detail that can be dynamically adjusted based on camera view, rather than when managing a fixed set of pre-computed volume bricks [S2]. See also [Decoupling Resolution Levels from Spatial Subdivision](5250-decoupling-resolution-levels-from-spatial-subdivision.md).

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial]. Propagation terminates early if bitmaps are unchanged, reducing average update cost [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial]. Each node stores a small bitmap and metadata [S1, unofficial].
*   **Strengths**: Efficiently maintains hierarchical residency information using bit-wise operations [S1, unofficial]. Early termination in propagation reduces update cost [S1, unofficial]. Supports multi-channel volumes with per-channel residency tracking [S1, unofficial].
*   **Limitations**: Requires frequent spatial overlap checks and cache residency queries to maintain bitmap accuracy [S1, unofficial].
*   **When to use**: When rendering large volumetric datasets with dynamic caching and hierarchical culling is required [S1, unofficial].
*   **When not to use**: For static volumes where the entire dataset is resident, or for scenes where dynamic LOD based on visibility is more important than cache residency [S2].

## Background
The Residency-Octree Update method was introduced in the context of scalable web-based volume rendering of large biomedicine datasets [S1, unofficial]. It was designed to efficiently manage the residency of volume bricks in a GPU cache while maintaining a hierarchical octree structure for culling [S1, unofficial]. The method builds on earlier work in spatial culling and LRU cache eviction [S1, unofficial]. Dynamic Octree Generation was introduced in the context of Mega-NeRF for scalable construction of large-scale NeRFs [S2]. It addresses the challenge of managing octree size in memory-constrained environments by dynamically adjusting the tree based on rendering visibility [S2].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs, https://doi.org/10.1109/cvpr52688.2022.01258, fetched 2026-10-26
