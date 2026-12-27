# SVO Node Location
## Overview
SVO Node Location traverses a Sparse Voxel Octree to find the specific octree node (internal or leaf) that contains a given ray position within the volume bounds [S1, unofficial]. It solves the problem of mapping a continuous 3D ray coordinate to a discrete sparse tree index, enabling subsequent shading or data retrieval [S1, unofficial]. It differs from [Octree Node Lookup by Voxel](5120-octree-node-lookup-by-voxel.md) by operating on continuous ray positions and bounding box intersections rather than discrete integer voxel coordinates [S1, unofficial]. It differs from [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by focusing solely on the node identification step rather than the full traversal loop or stack management for empty space skipping [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
- `raypos`: 3D vector, the origin of the ray in world space [S1, unofficial].
- `raydir`: 3D vector, the direction of the ray [S1, unofficial].
- `root_lower`: 3D vector, the lower bound of the root node's bounding box [S1, unofficial].
- `root_scale`: scalar, the side length of the root node's bounding box [S1, unofficial].
- `max_depth`: integer, the maximum traversal depth. If 0, traverse until a leaf node is reached [S1, unofficial].
- `address_space`: memory buffer containing the SVO data [S1, unofficial].
- `stack`: array or structure used to record the traversal path for later reconstruction [S1, unofficial].

**Outputs:**
- `located_node`: A structure containing the index of the located node in the `address_space` and its bounding box information (`lower`, `scale`) [S1, unofficial]. If the ray is outside the root bounds or no child exists at a step, a null/invalid node indicator is returned [S1, unofficial].

### Data Structures
- **Node Index**: An integer identifier for a node within the `address_space` buffer [S1, unofficial].
- **Bounding Box**: Defined by `lower` (3D vector, min corner) and `scale` (scalar, side length) [S1, unofficial].
- **Corner Indices**: 3-bit integer (0-7) representing the child octant [S1, unofficial].
- **first_node_t**: A structure returned by the initial selection routine containing the node info, the 3-bit corner index, and the lower bound of the selected child [S1, unofficial].

### Steps
1. **Initialization**:
   - Set `pos = raypos` [S1, unofficial].
   - Set `lower = root_lower`, `upper = lower + root_scale`, and `center = lower + root_scale / 2.0` [S1, unofficial].
   - Set `scale = root_scale / 2.0` [S1, unofficial].
   - Set `depth = 0` [S1, unofficial].
   - Select the first child node to enter using the first node selection routine (see Subtopics) [S1, unofficial].
   - Initialize `current_node`, `lower`, `upper`, and `center` based on the selected first node [S1, unofficial].
   - If the ray position is not contained within the root bounds, return a null located node [S1, unofficial].

2. **Traversal Loop**:
   - While `(max_depth == 0 || depth < max_depth)`:
     - Determine the child corner indices based on the position relative to the center: `xcorneridx = (pos.x < center.x) ? 0 : 1`, `ycorneridx = (pos.y < center.y) ? 0 : 1`, `zcorneridx = (pos.z < center.z) ? 0 : 1` [S1, unofficial].
     - Combine indices into a single `corner_idx` [S1, unofficial].
     - Get the child node info from the `address_space` using the current node and `corner_idx` [S1, unofficial].
     - If the current node has no children (child is invalid), break the loop [S1, unofficial].
     - Push the `current_node` onto the `stack` [S1, unofficial].
     - Increment `depth` and update `current_node` to the child node index [S1, unofficial].
     - Update `lower`, `upper`, and `center` for the new child node using `child_scale = scale / 2.0` [S1, unofficial].

3. **Return**:
   - Return `current_node` and its associated bounding box (`lower`, `scale`) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def svo_locate_node(raypos, raydir, root_lower, root_scale, max_depth, address_space, stack):
    pos = raypos
    lower = root_lower
    upper = (lower[0] + root_scale, lower[1] + root_scale, lower[2] + root_scale)
    center = (lower[0] + root_scale / 2.0, lower[1] + root_scale / 2.0, lower[2] + root_scale / 2.0)
    scale = root_scale / 2.0
    depth = 0
    
    # Select first intersecting child
    first_node = select_first_node(root_lower, scale, raypos, raydir, address_space)
    
    # If ray does not intersect root bounds, return null
    if first_node is None:
        return None
    
    current_node = first_node['node_info']
    lower = first_node['lower']
    scale = root_scale / 2.0
    upper = (lower[0] + scale, lower[1] + scale, lower[2] + scale)
    center = (lower[0] + scale / 2.0, lower[1] + scale / 2.0, lower[2] + scale / 2.0)
    
    # Traversal loop
    while max_depth == 0 or depth < max_depth:
        # Determine corner index based on position relative to center
        xcorneridx = 0 if pos[0] < center[0] else 1
        ycorneridx = 0 if pos[1] < center[1] else 1
        zcorneridx = 0 if pos[2] < center[2] else 1
        corner_idx = (zcorneridx << 2) | (ycorneridx << 1) | xcorneridx
        
        # Get child node from address space
        child_node = address_space[current_node.child_ptr + corner_idx]
        
        # If child does not exist, break loop
        if child_node is None:
            break
            
        # Push current node to stack
        stack.append(current_node)
        
        # Update bounds for child
        child_scale = scale / 2.0
        offset_x = xcorneridx * child_scale
        offset_y = ycorneridx * child_scale
        offset_z = zcorneridx * child_scale
        lower = (lower[0] + offset_x, lower[1] + offset_y, lower[2] + offset_z)
        upper = (lower[0] + child_scale, lower[1] + child_scale, lower[2] + child_scale)
        center = (lower[0] + child_scale / 2.0, lower[1] + child_scale / 2.0, lower[2] + child_scale / 2.0)
        scale = child_scale
        
        current_node = child_node
        depth += 1
        
    return {
        'node': current_node,
        'lower': lower,
        'scale': scale
    }

def select_first_node(root_lower, scale, raypos, raydir, address_space):
    best_corner = None
    best_distance = float('inf')
    best_child_lower = root_lower
    
    for corneri in range(8):
        child_scale = scale / 2.0
        corner_offset = ((corneri & 1) * child_scale, (corneri & 2) * child_scale, (corneri & 4) * child_scale)
        child_lower = (root_lower[0] + corner_offset[0], root_lower[1] + corner_offset[1], root_lower[2] + corner_offset[2])
        child_upper = (child_lower[0] + child_scale, child_lower[1] + child_scale, child_lower[2] + child_scale)
        
        # Check ray-cube intersection
        t_enter, t_exit = ray_aabb_intersect(raypos, raydir, child_lower, child_upper)
        if t_enter is None:
            continue
            
        # Calculate distance from ray origin to exit point
        distance = t_exit
        
        if distance < best_distance:
            best_distance = distance
            best_corner = corneri
            best_child_lower = child_lower
            
    if best_corner is None:
        return None
        
    return {
        'node_info': address_space[0].child_ptr + best_corner,
        'best_corner': best_corner,
        'lower': best_child_lower
    }

def ray_aabb_intersect(origin, direction, lower, upper):
    # Standard slab method handling zero direction components correctly [G]
    t_enter = -float('inf')
    t_exit = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < lower[i] or origin[i] > upper[i]:
                return None, None
        else:
            t1 = (lower[i] - origin[i]) / direction[i]
            t2 = (upper[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            t_enter = max(t_enter, t1)
            t_exit = min(t_exit, t2)
            if t_enter > t_exit:
                return None, None
    return t_enter, t_exit
```

### Parameters
- `max_depth`: Typical values depend on the SVO depth. If 0, traverse to leaf [S1, unofficial].
- `root_scale`: Scalar defining the side length of the root node's bounding box [S1, unofficial].

### Edge Cases and Pitfalls
- **Ray Outside Root**: If `raypos` is not within `[root_lower, root_lower + root_scale]`, return a null located node immediately [S1, unofficial].
- **Empty Children**: If the calculated child node does not exist in the SVO, the traversal stops at the current parent node [S1, unofficial].
- **Precision**: Floating-point comparisons for `pos.x >= center.x` should be handled carefully to avoid jitter at boundaries [G].
- **Degenerate Direction**: If `raydir` contains zero components, the inverse direction calculation in `ray_aabb_intersect` must handle division by zero by treating the ray as axis-aligned and clamping `t_enter`/`t_exit` appropriately [G].
## Subtopics

### SVO First Node Selection
SVO First Node Selection determines the initial child node of the root (or any node) that the ray enters, optimizing the start of the traversal by finding the closest intersecting child [S1, unofficial]. It differs from standard corner-based lookup by explicitly checking ray-cube intersections for all 8 children and selecting the one with the minimum exit distance [S1, unofficial]. Link: [S1, unofficial].

**Steps:**
1. Initialize `best_corner` to null, `best_distance` to infinity, `best_child_lower` to `lower` [S1, unofficial].
2. Loop `corneri` from 0 to 7:
   - Calculate `child_scale = scale / 2.0` [S1, unofficial].
   - Calculate `child_lower = lower + corner_offset(corneri) * child_scale` [S1, unofficial].
   - Calculate `child_upper = child_lower + child_scale` [S1, unofficial].
   - Check if ray intersects `child_lower` to `child_upper` [S1, unofficial].
   - If no intersection, continue [S1, unofficial].
   - Calculate exit point `t1` and exit face using ray-cube intersection logic [S1, unofficial].
   - Calculate `distance = t1 * length(raydir)` [S1, unofficial].
   - If `distance < best_distance`:
     - `best_distance = distance`
     - `best_corner = corneri`
     - `best_child_lower = child_lower`
3. Return `first_node_t` with `node_info` (`root_cd_goffset + best_corner`), `best_corner`, and `best_child_lower` [S1, unofficial].

**Pitfalls:**
- If the exit face is null (no intersection or invalid), skip this child [S1, unofficial].

### SVO Point Location
SVO Point Location traverses the SVO from the root to find the leaf node containing a specific 3D position [S2, unofficial]. It differs from SVO Node Location by using discrete binary mapping based on the position relative to the center, rather than ray intersection [S2, unofficial]. Link: [S2, unofficial].

**Steps:**
1. If position is outside volume bounds, return `INDEX_NONE` [S2, unofficial].
2. Start at root node index [S2, unofficial].
3. While current node is not a leaf:
   - Compute child index using binary mapping: front=1, back=0 for X, Y, Z axes [S2, unofficial].
   - Update `NodeIndex` to the child index [S2, unofficial].
   - If child does not exist, return `INDEX_NONE` [S2, unofficial].
4. Return `NodeIndex` [S2, unofficial].

### Face Position Calculation
Face Position Calculation computes the precise geometric boundary between two connected octree nodes to generate smooth continuous path coordinates from discrete voxel graph traversal [S3, unofficial]. It differs from node location by operating on the interface between two already-located nodes rather than finding a single node [S3, unofficial]. Link: [S3, unofficial].

**Steps:**
1. Given two adjacent SVO nodes `start` and `end` [S3, unofficial].
2. Compute the exact 3D position of the shared face using `tree.face_position_between(start, end)` [S3, unofficial].

## Operating characteristics
Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] realazthat/landscapes, https://github.com/realazthat/landscapes, fetched 2026-10-26 (unofficial)
[S2] UE5 Tutorial | Simple SVO Pathfinder for 3D Pathfinding, https://www.youtube.com/watch?v=QmDbX_gZSLA, fetched 2026-10-27 (unofficial)
[S3] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
