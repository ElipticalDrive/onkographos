# Recursive Octree Traversal
Also called: Octree Node Traversal (Standard), Raycast Entry Point

## Overview
Recursive octree traversal is a standard algorithm for ray casting against a 3D sparse voxel octree, implemented via a recursive function that visits nodes in depth-first order [S1, unofficial]. It solves the problem of efficiently locating and sampling leaf nodes (or nodes at a specific depth) along a ray by recursively descending into child nodes only when the ray intersects their axis-aligned bounding boxes (AABBs) [S1, unofficial]. It differs from its siblings, such as [Parametric Octree Traversal](2361-parametric-octree-traversal.md) and [Iterative Octree Traversal](2618-iterative-octree-traversal.md), by relying on direct recursion over node descriptors and child masks rather than an explicit stack or parametric surface equations [S1, unofficial].

## How it works
**Inputs and outputs:**
- **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, octree node array, root AABB, maximum depth, and branching mode (e.g., `Wide4`) [S1, unofficial].
- **Outputs:** A hit record containing the closest intersection distance, leaf ID, and depth, or an empty result if no intersection occurs [S1, unofficial].

**Data structures:**
- **NodeDescriptor:** A compact structure stored in a linear array. It contains:
  - `child_mask`: `std::uint8_t`, bitmask of existing children [S1, unofficial].
  - `leaf_mask`: `std::uint8_t`, bitmask of children that are leaves [S1, unofficial].
  - `internal_child_mask`: `std::uint8_t`, bitmask of children that are internal nodes [S1, unofficial].

**Algorithm Steps:**
1. **Validation:** Validate that the ray origin is finite and the direction is non-zero. Normalize the direction [S1, unofficial].
2. **Root Check:** If the octree has no nodes, return an empty hit. Get the root AABB and intersect the ray with it. If no intersection, return empty [S1, unofficial].
3. **Depth Check:** If `max_depth` is 0, consider the root as a leaf with `leaf_id=0` and `depth=0`, then return [S1, unofficial].
4. **Dispatch:** If the branching mode is `Wide4`, call `traverse_wide_node`. Otherwise, call `traverse_node` with the root, origin, normalized direction, and initial $t$-near/far values [S1, unofficial].
5. **Recursive Traversal (`traverse_node`):**
   - **Base Case:** If `node_index` is out of bounds or `depth_remaining <= 0`, return [S1, unofficial].
   - **Descriptor Load:** Retrieve `NodeDescriptor` for `node_index`. Extract `child_mask`, `leaf_mask`, and `internal_child_mask` [S1, unofficial].
   - **Child Iteration:** Loop through 8 children ($i = 0$ to $7$).
     - **Mask Check:** If the bit `(1u << i)` is not set in `child_mask`, skip [S1, unofficial].
     - **AABB Intersection:** Compute the child's AABB. Intersect the ray with this AABB. If no intersection, continue [S1, unofficial].
     - **Pruning:** If a previous hit exists (`best.hit`) and the new $t_{near} > best.t + \epsilon$, skip this child [S1, unofficial].
     - **Leaf Handling:** If the bit `(1u << i)` is set in `leaf_mask`:
       - Compute `leaf_id` using `descriptor.payload_base()` and `prefix_rank(leaf_mask, i)` [S1, unofficial].
       - Compute `depth` as `octree.max_depth() - depth_remaining + 1` [S1, unofficial].
       - Call `consider_leaf(child_aabb, leaf_id, depth)` [S1, unofficial].
     - **Internal Node Recursion:** If the bit `(1u << i)` is set in `internal_child_mask`:
       - Recursively call `traverse_node` with the child's address/offset and `depth + 1` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class AABB:
    def __init__(self, min_v, max_v):
        self.min = min_v
        self.max = max_v

class Hit:
    def __init__(self):
        self.t = float('inf')
        self.leaf_id = -1
        self.depth = -1
        self.hit = False

class ValidationError(Exception):
    pass

def is_finite(v):
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)

def intersect_ray_aabb(origin, direction, aabb):
    t_near = -float('inf')
    t_far = float('inf')
    for i in range(3):
        o = [origin.x, origin.y, origin.z][i]
        d = [direction.x, direction.y, direction.z][i]
        min_v = [aabb.min.x, aabb.min.y, aabb.min.z][i]
        max_v = [aabb.max.x, aabb.max.y, aabb.max.z][i]
        if abs(d) < 1e-8:
            if o < min_v or o > max_v:
                return (float('inf'), -float('inf'))
        else:
            t1 = (min_v - o) / d
            t2 = (max_v - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)
    return (t_near, t_far)

def prefix_rank(mask, index):
    return bin(mask & ((1 << index) - 1)).count('1')

def compute_child_aabb(root_bounds, node_index, child_index, depth):
    # Simplified AABB computation for demonstration
    size = 1.0 / (1 << depth)
    offset = child_index
    min_v = Vec3(
        root_bounds.min.x + (offset % 2) * size,
        root_bounds.min.y + ((offset // 2) % 2) * size,
        root_bounds.min.z + ((offset // 4) % 2) * size
    )
    max_v = Vec3(min_v.x + size, min_v.y + size, min_v.z + size)
    return AABB(min_v, max_v)

def traverse_wide_node(root, origin, direction, t_near, t_far, best_hit):
    # Not given in the sources.
    pass

def traverse_recursive(node_index, depth_remaining, ray_origin, ray_direction, t_near, t_far, octree, best_hit):
    if node_index >= octree.num_nodes or depth_remaining <= 0:
        return

    descriptor = octree.nodes[node_index]
    child_mask = descriptor.child_mask
    leaf_mask = descriptor.leaf_mask
    internal_child_mask = descriptor.internal_child_mask

    for i in range(8):
        child_bit = 1 << i
        if not (child_bit & child_mask):
            continue

        child_aabb = compute_child_aabb(octree.root_bounds, node_index, i, depth_remaining)
        t_child_near, t_child_far = intersect_ray_aabb(ray_origin, ray_direction, child_aabb)

        if t_child_far < t_near or t_child_near > t_far:
            continue

        if best_hit.hit and t_child_near > best_hit.t + 1e-6:
            continue

        if child_bit & leaf_mask:
            leaf_id = descriptor.payload_base + prefix_rank(leaf_mask, i)
            depth = octree.max_depth - depth_remaining + 1
            if t_child_near < best_hit.t:
                best_hit.t = t_child_near
                best_hit.leaf_id = leaf_id
                best_hit.depth = depth
                best_hit.hit = True
        else:
            child_index = node_index * 8 + i
            traverse_recursive(child_index, depth_remaining - 1, ray_origin, ray_direction, t_child_near, t_child_far, octree, best_hit)

def raycast_one(octree, ray_origin, ray_direction):
    if not is_finite(ray_origin) or not is_finite(ray_direction) or (ray_direction.x == 0 and ray_direction.y == 0 and ray_direction.z == 0):
        raise ValidationError("Invalid ray")
    
    normalized_direction = Vec3(
        ray_direction.x / math.sqrt(ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2),
        ray_direction.y / math.sqrt(ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2),
        ray_direction.z / math.sqrt(ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2)
    )
    
    if octree.num_nodes == 0:
        return Hit()
    
    root_aabb = octree.root_bounds
    t_near, t_far = intersect_ray_aabb(ray_origin, normalized_direction, root_aabb)
    if t_far < 0 or t_near > t_far:
        return Hit()
    
    if octree.max_depth == 0:
        hit = Hit()
        hit.t = max(t_near, 0.0)
        hit.leaf_id = 0
        hit.depth = 0
        hit.hit = True
        return hit
    
    best_hit = Hit()
    
    if octree.branching_mode == "Wide4":
        traverse_wide_node(octree.root, ray_origin, normalized_direction, t_near, t_far, best_hit)
    else:
        traverse_recursive(octree.root_index, octree.max_depth, ray_origin, normalized_direction, t_near, t_far, octree, best_hit)
        
    return best_hit
```

**Parameters:**
- `BranchingMode::Wide4`: Indicates the octree uses wide nodes (4x4x4 cells) for traversal [S1, unofficial].
- `max_depth`: Maximum depth of the octree. Typically in the range [0, 30] [S1, unofficial].

**Edge cases and pitfalls:**
- **Precision:** Use `prefix_rank` to correctly map child indices to payload indices based on sparse masks [S1, unofficial].
- **Boundaries:** Ensure $t_{near}$ is clamped to 0.0 if the ray origin is inside the volume [S1, unofficial].
- **Degenerate Input:** Throw `ValidationError` if the ray direction is zero or origin is non-finite [S1, unofficial].

## Subtopics

### [Top Level Octree Rendering](4990-top-level-octree-rendering.md)
Top Level Octree Rendering is a rendering technique that stops octree traversal at a specific depth level determined by the pixel's y-coordinate, then applies lighting. It differs from standard recursive traversal by using the vertical screen position to limit the traversal depth, effectively culling deeper nodes based on their apparent height in the viewport.

### DMC Edge Processing (edgeProcX/Y/Z)
DMC Edge Processing recursively processes edges of the octree to resolve subdivisions and trigger vertex processing [S4, unofficial]. It resolves nodes using a subTable mapping, recursively calls edge processing functions on pairs of sub-nodes, and invokes vertex processing on the resolved sub-nodes [S4, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Recursive octree traversal is described in open-source implementations for sparse voxel visualization and mesh generation [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].

## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S2] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S3] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S4] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
[S5] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
[S6] GitHub - saurlax/model_voxelizer: A 3D model voxelization tool that ..., https://github.com/saurlax/model_voxelizer, fetched 2026-10-30 (unofficial)
