# Sparse Voxel Octree Layer Construction

Also called: Octree Level Up, SVO Builder Layer Generation

## Overview
Sparse Voxel Octree Layer Construction constructs the next hierarchical level of a sparse voxel octree by grouping eight child nodes from the current layer into a single parent node [S1, unofficial]. It operates on bulk layers rather than individual dynamic insertions, and handles the structural promotion of existing nodes rather than initial placement [S1, unofficial]. This method is essential for building the tree structure from leaf nodes upward [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: `layers`: a mutable reference to a vector of layer vectors (`Vec<Vec<SparseVoxelOctreeNode>>`), where each inner vector represents a specific depth level of the octree; `current_node_size`: the side length of the nodes in the layer being processed (u32); `size`: the target maximum node size for the root or highest level (u32) [S1, unofficial].
- **Outputs**: A tuple containing the `next_node_size` (u32) and the `next_layer` (vector of nodes) [S1, unofficial].

**Data Structures**
- **SparseVoxelOctreeNode**: Contains `position` (UVec3), `size` (u32), and `first_child` (Option<SparseVoxelOctreeLink>) [S1, unofficial].
- **SparseVoxelOctreeLink**: Stores `layer_index`, `node_index`, and `child_data` (constructed via `new(next_layer_index - 1, i, None)`) [S1, unofficial].

**Steps**
1. Calculate `next_layer_index` as the current length of the `layers` vector [S1, unofficial].
2. Calculate `next_node_size` as `current_node_size * 2` [S1, unofficial].
3. Retrieve `last_layer` from `layers` [S1, unofficial].
4. Assert that the length of `last_layer` is a multiple of 8, as all 8 children of a parent node must be present before promotion [S1, unofficial].
5. Initialize an empty `layer` vector for the new level [S1, unofficial].
6. Iterate through `last_layer` with index `i` from 0 to `last_layer.len()` stepping by 8:
    a. Extract `position` from `last_layer[i]` [S1, unofficial].
    b. Create a new `SparseVoxelOctreeNode` with `position` and `next_node_size` [S1, unofficial].
    c. Set `node.first_child` to `Some(SparseVoxelOctreeLink::new(next_layer_index - 1, i, None))` [S1, unofficial].
    d. Push the node to `layer` [S1, unofficial].
7. If `next_node_size < size`, fill empty children spots by looping `i` from 0, checking if a node exists, and inserting missing nodes using `fill_node_if_it_doesnt_exist` with `OFFSETS_IN_MORTON_CODE_ORDER` [S1, unofficial].
8. Return `(next_node_size, layer)` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SparseVoxelOctreeNode:
    def __init__(self, position, size):
        self.position = position
        self.size = size
        self.first_child = None

class SparseVoxelOctreeLink:
    def __init__(self, layer_index, node_index, child_data):
        self.layer_index = layer_index
        self.node_index = node_index
        self.child_data = child_data

def sparse_voxel_octree_layer_construction(layers, current_node_size, size):
    """
    Constructs the next level of a sparse voxel octree from the current layer.
    
    Args:
        layers: List of lists of SparseVoxelOctreeNode, representing the current tree levels.
        current_node_size: Size of nodes in the current layer (u32).
        size: Target maximum node size for the octree (u32).
        
    Returns:
        Tuple of (next_node_size, next_layer).
    """
    next_layer_index = len(layers)
    next_node_size = current_node_size * 2
    last_layer = layers[-1]
    
    # Assert all children are present (multiple of 8)
    assert len(last_layer) % 8 == 0, "Not all 8 children of a parent node are present"
    
    layer = []
    
    # Group 8 children into 1 parent
    for i in range(0, len(last_layer), 8):
        position = last_layer[i].position
        node = SparseVoxelOctreeNode(position, next_node_size)
        # Link points to the layer of children (next_layer_index - 1)
        node.first_child = SparseVoxelOctreeLink(next_layer_index - 1, i, None)
        layer.append(node)
        
    # Fill empty children spots if not at max size
    if next_node_size < size:
        expected_count = (len(last_layer) + 7) // 8
        for j in range(expected_count):
            if j < len(layer):
                continue
            # [G] Standard octree gap-filling: compute position using Morton offsets
            # relative to the parent node at layer[j // 8].position, size next_node_size.
            parent_idx = j // 8
            child_idx = j % 8
            offsets = [(0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)]
            ox, oy, oz = offsets[child_idx]
            new_pos = (layer[parent_idx].position[0] + ox * next_node_size,
                       layer[parent_idx].position[1] + oy * next_node_size,
                       layer[parent_idx].position[2] + oz * next_node_size)
            layer.append(SparseVoxelOctreeNode(new_pos, next_node_size))
            
    return next_node_size, layer
```

**Parameters**
- `current_node_size`: u32, size of nodes in the current layer [S1, unofficial].
- `size`: u32, target maximum node size [S1, unofficial].
- `layers`: Vec<Vec<SparseVoxelOctreeNode>>, mutable reference to layer vectors [S1, unofficial].

**Edge Cases and Pitfalls**
- If not all 8 children of a parent node are present in the current layer, the assertion fails and panics [S1, unofficial]. The code explicitly validates this before creating the parent [S1, unofficial].

## Subtopics

### [Octree-based Mesh Voxelization](3071-octree-based-mesh-voxelization.md)
Converts mesh geometry into voxel data. Choose when starting from polygonal models.

### [Voxel Placement in Octree](3097-voxel-placement-in-octree.md)
Places individual voxels into the octree structure. Choose for initial data insertion.

### [Dynamic Sparse Voxel Octree with Morton Codes](4099-dynamic-sparse-voxel-octree-with-morton-codes.md)
Uses Morton codes for efficient spatial indexing. Choose for dynamic updates and cache-friendly traversal.

### [Octree Node Insertion and Parent Finding](12106-octree-node-insertion-and-parent-finding.md)
Finds the parent node for a given child. Choose when navigating the tree structure.

## Operating characteristics
Not given in the sources.

## Background
Sparse Voxel Octree Layer Construction is a method for building sparse voxel octrees, commonly used in volume rendering and real-time graphics for efficient storage and traversal of volumetric data [S1, unofficial].

## Sources
[S1] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
