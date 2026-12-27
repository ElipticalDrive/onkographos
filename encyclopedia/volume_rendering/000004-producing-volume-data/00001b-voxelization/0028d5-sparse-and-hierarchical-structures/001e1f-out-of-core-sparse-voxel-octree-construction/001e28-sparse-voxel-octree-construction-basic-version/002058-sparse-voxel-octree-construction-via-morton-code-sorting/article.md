# Sparse Voxel Octree Construction via Morton Code Sorting

Also called: BVH Construction via Morton Code Sorting, Bottom-up SVO Construction with Morton Sort, Morton Code Sorting SVO Construction, Morton-based octree insertion, Octree Construction via Morton Code Sorting, Z-order octree builder

## Overview
This method constructs a static Sparse Voxel Octree (SVO) from a set of 3D points or voxels by converting them to Z-order (Morton) codes, sorting them for spatial locality, and recursively partitioning the sorted array into octree nodes and leaf voxels [S1, unofficial]. It differs from dynamic insertion methods by pre-sorting all points into Morton order, which guarantees spatial locality and allows $O(1)$ range queries via binary search instead of tree traversal during construction [S1, unofficial].

## How it works
**Inputs:** A list of 3D points (or voxel centers) with associated data (e.g., color, model address) [S1, unofficial].
**Outputs:** A serialized SVO consisting of an array of `octree_node` structures and an array of `octree_voxel` structures [S1, unofficial].

**Data Structures:**
*   `octree_node`: 8 bytes total. `info` (uint32_t): bits 0-7 store the occupancy mask, bit 8 is the `is_leaf` flag, bits 9-31 are padding. `child_ptr` (uint32_t): index into the nodes array (if internal) or voxels array (if leaf) [S1, unofficial].
*   `octree_voxel`: 4 bytes total. `rgb` (uint32_t): bits 0-7 padding, bits 8-15 Blue, 16-23 Green, 24-31 Red [S1, unofficial].
*   Binary Serialization: `size_t num_nodes`, `size_t num_voxels`, followed by `num_nodes * sizeof(octree_node)` bytes, then `num_voxels * sizeof(octree_voxel)` bytes [S1, unofficial].

**Parameters:**
*   `max_depth`: Maximum recursion depth. Controls grid resolution. Valid range [1, 12]. Default 8. $2^{\text{max\_depth}}$ defines the side length in voxels [S1, unofficial].

**Algorithm Steps:**

1.  **Compute Bounding Box:** Initialize `min_bound` and `max_bound` to the first point [S1, unofficial]. Iterate through all points $p$:
    $$ \text{min\_bound} = \min(\text{min\_bound}, p) $$
    $$ \text{max\_bound} = \max(\text{max\_bound}, p) $$ [S1, unofficial]
2.  **Equalize Aspect Ratio:** Compute `extent = max_bound - min_bound` [S1, unofficial]. Find `max_extent = \max(\text{extent.x}, \text{extent.y}, \text{extent.z})` [S1, unofficial]. Calculate `margin = (\text{vec3}(\text{max\_extent}) - \text{extent}) \times 0.5` [S1, unofficial]. Shift `min_bound -= margin` to ensure the bounding box is cubic [S1, unofficial].
3.  **Compute Grid Scale:**
    $$ \text{scale} = \frac{2^{\text{max\_depth}}}{\max(\text{max\_extent}, 10^{-6})} $$ [S1, unofficial]
    *Pitfall:* Division by zero when `max_extent` is 0 is handled by the `\max(\dots, 10^{-6})` term [S1, unofficial].
4.  **Convert to Grid Coordinates:** For each point $p$:
    $$ \text{grid\_pos} = \lfloor (p - \text{min\_bound}) \times \text{scale} \rfloor $$ [S1, unofficial]
    *Pitfall:* Clamp `grid_pos` to `max_depth` bounds to prevent overflow:
    $$ \text{grid\_pos} = \min(\text{grid\_pos}, \text{uvec3}((1 \ll \text{max\_depth}) - 1)) $$ [S1, unofficial]
    *Pitfall:* `max_depth` is clamped to 12 to ensure $2^{\text{max\_depth}}$ fits in standard integer types and positions stay $< 4096$ [S1, unofficial].
5.  **Encode Morton Codes:** For each `grid_pos` $(x, y, z)$, compute a 64-bit Morton code [S1, unofficial]. For $i$ in $[0, 11]$:
    $$ \text{index} \ |= \ ((\text{uint64\_t}(pos.x) \ \& \ (1 \ll i)) \ll 2i) \ | \ ((\text{uint64\_t}(pos.y) \ \& \ (1 \ll i)) \ll (2i + 1)) \ | \ ((\text{uint64\_t}(pos.z) \ \& \ (1 \ll i)) \ll (2i + 2)) $$ [S1, unofficial]
6.  **Sort and Deduplicate:** Sort the list of Morton codes [S1, unofficial]. Remove duplicates using `std::unique` or equivalent to handle multiple voxels mapping to the same grid cell [S1, unofficial].
7.  **Recursive Construction:** Call `insert_children_recursive([0, 0, 0], 0, num_points, 1)` where the initial minimum bound is the grid origin [S1, unofficial].
    *   `current_min`: Current node's minimum bound in grid coordinates [S1, unofficial].
    *   `start_index`, `end_index`: Range in the sorted Morton array relevant to this node [S1, unofficial].
    *   `depth`: Current tree depth [S1, unofficial].
    *   Compute `half_size = 1 << (max_depth - depth)` [S1, unofficial].
    *   For each octant $i \in [0, 7]$:
        *   Compute `child_min = current_min + nth_child_octant(i) * half_size` [S1, unofficial].
        *   Compute `child_max = child_min + half_size - 1` [S1, unofficial].
        *   *Pitfall:* `child_max` is decremented by 1 because `z_order(child_max)` must fall within the same octant as `z_order(child_min)` [S1, unofficial].
        *   Find occupied range in sorted array using binary search:
            $$ \text{range\_start} = \text{lower\_bound}(\text{morton\_points}[\text{start\_index}:\text{end\_index}], \text{z\_order}(\text{child\_min})) $$
            $$ \text{range\_end} = \text{upper\_bound}(\text{range\_start}, \text{morton\_points}[\text{start\_index}:\text{end\_index}], \text{z\_order}(\text{child\_max})) $$ [S1, unofficial]
        *   If `range_start < range_end`:
            *   Set occupancy bit: `occupancy_mask |= (1 << i)` [S1, unofficial].
            *   If `depth == max_depth` (leaf): Add voxel data to `children_voxels[depth]` [S1, unofficial].
            *   Else: Recurse `insert_children_recursive(child_min, range_start, range_end, depth + 1)` and store result in `children_nodes[depth]` [S1, unofficial].
    *   Create `octree_node` with `occupancy_mask` and `child_ptr` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_svo(points, max_depth=8):
    if not points:
        return [], []

    # 1. Compute Bounding Box
    min_bound = [points[0][0], points[0][1], points[0][2]]
    max_bound = [points[0][0], points[0][1], points[0][2]]
    for p in points:
        for i in range(3):
            min_bound[i] = min(min_bound[i], p[i])
            max_bound[i] = max(max_bound[i], p[i])

    # 2. Equalize Aspect Ratio
    extent = [max_bound[i] - min_bound[i] for i in range(3)]
    max_extent = max(extent)
    margin = [(max_extent - extent[i]) * 0.5 for i in range(3)]
    min_bound = [min_bound[i] - margin[i] for i in range(3)]

    # 3. Compute Grid Scale
    scale = (1 << max_depth) / max(max_extent, 1e-6)

    # 4. Convert to Grid Coordinates & Encode Morton
    morton_points = []
    limit = (1 << max_depth) - 1
    for p in points:
        grid_pos = [int((p[i] - min_bound[i]) * scale) for i in range(3)]
        grid_pos = [min(grid_pos[i], limit) for i in range(3)]
        
        code = 0
        for i in range(12):
            code |= ((grid_pos[0] & (1 << i)) << (2 * i))
            code |= ((grid_pos[1] & (1 << i)) << (2 * i + 1))
            code |= ((grid_pos[2] & (1 << i)) << (2 * i + 2))
        
        morton_points.append((code, p))

    # 5. Sort and Deduplicate
    morton_points.sort(key=lambda x: x[0])
    unique_points = []
    if morton_points:
        last_code = morton_points[0][0]
        unique_points.append(morton_points[0])
        for code, p in morton_points[1:]:
            if code != last_code:
                unique_points.append((code, p))
                last_code = code

    nodes = []
    voxels = []

    # 7. Recursive Construction
    def insert_children_recursive(current_min, start_idx, end_idx, depth):
        if start_idx >= end_idx:
            return None

        node_idx = len(nodes)
        nodes.append({'info': 0, 'child_ptr': 0})
        
        occupancy_mask = 0
        half_size = 1 << (max_depth - depth)
        first_child_idx = None
        
        for i in range(8):
            child_min = [current_min[j] + nth_child_octant(i)[j] * half_size for j in range(3)]
            child_max = [child_min[j] + half_size - 1 for j in range(3)]
            
            z_min = encode_morton(child_min)
            z_max = encode_morton(child_max)
            
            range_start = lower_bound(unique_points, start_idx, end_idx, z_min)
            range_end = upper_bound(unique_points, range_start, end_idx, z_max)
            
            if range_start < range_end:
                occupancy_mask |= (1 << i)
                
                if depth == max_depth:
                    voxel_idx = len(voxels)
                    voxels.append({'rgb': point_to_rgb(unique_points[range_start][1])})
                    if first_child_idx is None:
                        first_child_idx = voxel_idx
                else:
                    child_node_idx = insert_children_recursive(child_min, range_start, range_end, depth + 1)
                    if first_child_idx is None:
                        first_child_idx = child_node_idx

        is_leaf = (depth == max_depth) or (occupancy_mask == 0)
        info = occupancy_mask | (1 if is_leaf else 0) << 8
        nodes[node_idx]['info'] = info
        nodes[node_idx]['child_ptr'] = first_child_idx if first_child_idx is not None else 0
        
        return node_idx

    root_idx = insert_children_recursive([0, 0, 0], 0, len(unique_points), 1)
    return nodes, voxels

def nth_child_octant(i):
    return [(i & 1), (i & 2) >> 1, (i & 4) >> 2]

def encode_morton(grid_pos):
    code = 0
    for i in range(12):
        code |= ((grid_pos[0] & (1 << i)) << (2 * i))
        code |= ((grid_pos[1] & (1 << i)) << (2 * i + 1))
        code |= ((grid_pos[2] & (1 << i)) << (2 * i + 2))
    return code

def lower_bound(arr, start, end, key):
    low = start
    high = end
    while low < high:
        mid = (low + high) // 2
        if arr[mid][0] < key:
            low = mid + 1
        else:
            high = mid
    return low

def upper_bound(arr, start, end, key):
    low = start
    high = end
    while low < high:
        mid = (low + high) // 2
        if arr[mid][0] <= key:
            low = mid + 1
        else:
            high = mid
    return low

def point_to_rgb(p):
    return p[3] if len(p) > 3 else 0xFF00FF
```

## Subtopics

### [Octree Volume Construction](3332-octree-volume-construction.md)
Constructs a hierarchical octree data structure from a 3D volume grid to accelerate ray marching, where leaf nodes store a bitmask representing the presence of density values in their spatial extent. It differs from sibling methods by explicitly quantizing volume samples into discrete brackets to drive mask compression, and by converting fully uniform internal nodes to leaves without freeing child memory.

### [K-D Tree Construction for Volume Rendering](3424-k-d-tree-construction-for-volume-rendering.md)
This method constructs a K-D tree from a Sparse Voxel Octree to optimize volume rendering and mesh extraction by partitioning space based on Quadratic Error Function (QEF) variance. It recursively partitions octree nodes into a K-D tree structure using aggregate QEF statistics to determine optimal splitting axes and planes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Guarantees spatial locality due to Morton sorting [S1, unofficial]. Efficient construction compared to dynamic insertion [S1, unofficial]. Simple binary search for range queries [S1, unofficial].
*   **Limitations:** Static structure; requires all points upfront [S1, unofficial]. Morton code computation and sorting can be costly for very large $N$ [S1, unofficial].
*   **When to use:** When building a static SVO from a known set of voxels/points [S1, unofficial].
*   **When not to use:** For dynamic scenes requiring frequent insertions/deletions (use Dynamic Octree Growth) [S1, unofficial].

## Background
This method is described in the voxel engine repository [S1, unofficial].

## Sources
[S1] rayferric/voxel-engine, https://github.com/rayferric/voxel-engine, fetched 2026-10-24 (unofficial)
[S2] mxbrt/svo, https://github.com/mxbrt/svo, fetched 2026-10-26 (unofficial)
