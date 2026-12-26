# Occupancy Visibility-Ordering

Also called: Visibility-sorted index array generation, Front-to-back node emission

## Overview
Occupancy Visibility-Ordering computes a view-dependent, visibility-sorted index array that references the occupancy geometry in front-to-back order relative to the current viewpoint [S1, unofficial]. This step is required to ensure correct rasterization of ray segment lists, distinguishing between bounding box front and back faces [S1, S2, unofficial]. It differs from standard tree traversal by emitting indices for all nodes (not just leaves) and processing them in a specific sequence to support on-the-fly event merging [S1, S2, unofficial]. Builds on [Ordered Child Traversal](3008-ordered-child-traversal.md) [G].

## How it works
**Inputs and Outputs**
- Input: The occupancy histogram tree structure; the current viewpoint (for perspective projection) or view direction (for orthogonal projection) [S1, unofficial].
- Output: A list of node indices, where each index is emitted twice with a marker indicating whether it corresponds to a front face or back face rasterization event [S1, unofficial].

**Data Structures**
- Node Index: An identifier for a node in the occupancy histogram tree [G].
- Event Marker: A flag indicating the rasterization type: `FRONT` or `BACK` [G].
- Index Array: A sequence of pairs `(node_index, marker)` [G].

**Algorithm Steps**
1. **Determine Octant**: Compute which of the eight possible octants the viewpoint (perspective) or view direction (orthogonal) lies in [S1, unofficial].
2. **Determine Child Order**: Use the computed octant to determine the visitation order of the eight child nodes [S1, unofficial].
3. **Traverse Tree**: Perform a depth-first traversal of the occupancy histogram tree, visiting child nodes in the determined front-to-back visibility order [S1, S2, unofficial].
4. **Emit Non-Leaf Indices**: For each non-leaf node visited:
    a. Emit the node's index marked as `FRONT` before visiting its children [S1, unofficial].
    b. Recursively visit children in the determined order [S1, S2, unofficial].
    c. Emit the node's index marked as `BACK` after visiting all children [S1, unofficial].
5. **Emit Leaf Indices**: For each leaf node visited:
    a. Emit the leaf's index marked as `FRONT`.
    b. Emit the leaf's index marked as `BACK` immediately afterward [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_visibility_order(node, viewpoint, view_direction, projection_type):
    """
    Computes the visibility-sorted index array for the occupancy tree.
    """
    result = []
    
    # Step 1: Determine the octant based on projection type
    if projection_type == 'perspective':
        octant = get_octant_from_point(node.bounding_box, viewpoint)
    else: # orthogonal
        octant = get_octant_from_direction(node.bounding_box, view_direction)
        
    # Step 2: Determine child visitation order based on octant
    child_order = get_child_order(octant)
    
    # Step 4a: Emit non-leaf index for front face
    if not node.is_leaf():
        result.append((node.index, 'FRONT'))
        
        # Step 3 & 4b: Recursively visit children in order
        for child_index in child_order:
            child = node.children[child_index]
            result.extend(compute_visibility_order(child, viewpoint, view_direction, projection_type))
            
        # Step 4c: Emit non-leaf index for back face
        result.append((node.index, 'BACK'))
    else:
        # Step 5: Emit leaf indices back-to-back
        result.append((node.index, 'FRONT'))
        result.append((node.index, 'BACK'))
        
    return result

def get_octant_from_point(bounding_box, point):
    """Determines which of the 8 octants a point lies in relative to a bounding box."""
    center = bounding_box.center
    octant = 0
    if point.x > center.x: octant |= 1
    if point.y > center.y: octant |= 2
    if point.z > center.z: octant |= 4
    return octant

def get_octant_from_direction(bounding_box, direction):
    """Determines which of the 8 octants a view direction points into relative to a bounding box."""
    octant = 0
    if direction.x > 0: octant |= 1
    if direction.y > 0: octant |= 2
    if direction.z > 0: octant |= 4
    return octant

def get_child_order(octant):
    """Returns the front-to-back visitation order for children based on the octant."""
    # [G] Standard octree child ordering: the octant bits directly map to the child index
    # that is closest to the viewpoint/direction. The remaining children are visited
    # in increasing index order. This ensures front-to-back traversal relative to the octant.
    return [octant] + [i for i in range(8) if i != octant]
```

**Parameters**
- Projection Type: 'perspective' or 'orthogonal' [S1, unofficial].
- Viewpoint: 3D vector [G].
- View Direction: 3D vector [G].

**Edge Cases and Pitfalls**
- Precision: Ensure robust comparison of point/direction against box boundaries to correctly assign octants [G].
- Degenerate Input: If the viewpoint lies exactly on a face or edge, the octant assignment may be ambiguous [G]. Standard practice is to use a consistent tie-breaking rule (e.g., strict inequality for one side, non-strict for the other) [G].
- Traversal Scope: The method traverses the *occupancy* histogram tree [S1, unofficial]. Not given in the sources whether empty nodes are skipped or always visited [S1, S2, unofficial].

## Operating characteristics
- Time Complexity: Not given in the sources [S1, S2, unofficial]. The traversal is depth-first and visits nodes in visibility order [S1, S2, unofficial].
- Memory Complexity: Not given in the sources [S1, S2, unofficial]. The output array size is proportional to the number of nodes (2 indices per node) [G].
- Strengths: Enables correct rasterization of ray segments in front-to-back order, which is fundamental for the Sparse-Leap algorithm's on-the-fly merging and deletion of events [S1, S2, unofficial]. It handles nested boxes correctly (smaller boxes inside larger boxes are preceded by the larger box's front face and succeeded by its back face) [S1, unofficial].
- Limitations: Requires recomputation whenever the view changes [S1, unofficial].

## Background
Occupancy Visibility-Ordering is a component of the Sparse-Leap algorithm for efficient empty space skipping in large-scale volume rendering [S1, unofficial]. It was introduced to address the need for view-dependent visibility ordering in rasterization-based volume rendering techniques that use occupancy histograms [S1, unofficial].

## Sources
[S1] SparseLeap: Efficient Empty Space Skipping, https://vcg.seas.harvard.edu/publications/20180101-sparseleap-efficient-empty-space-skipping-for-large-scale-volume-rendering/paper, fetched 2026-10-24 (unofficial)
[S2] Sparseleap Vis17 | PDF | Rendering (Computer Graphics) | Shader - Scribd, https://www.scribd.com/document/936110842/sparseleap-vis17, fetched 2026-11-05 (unofficial)
