# Octree-based Raycasting

Also called: OctreeRayCast, Raycasting mit Octree-Beschleunigungsstruktur, Raycasting with Octree Traversal, Voxel-Raycasting mit Octree

## Overview
Octree-based raycasting renders sparse volumetric data or geometric primitives stored in an octree hierarchy by casting rays from a camera through screen pixels and traversing the structure to skip empty space [S1, unofficial][S3, unofficial]. It accelerates rendering by avoiding traversal of empty nodes, though worst-case runtime remains linear with respect to visited nodes [S2, unofficial]. Performance scales efficiently, reducing raycasting 1,048,576 spheres from >65ms to <0.5ms with a tree depth of D=5 [S4]. It differs from uniform grid traversal by adapting resolution to data density and from bottom-up neighbor-finding by using a top-down parametric approach to determine entry and exit planes [S4].

## How it works
**Inputs:** Camera position, view direction, screen dimensions, and an octree root node containing bounding boxes and child pointers [S1, unofficial][G].
**Outputs:** A list of intersected leaf nodes or surface points for each pixel [G].

**Data Structures:**
*   `OctreeNode`: Contains `m_children` (array of 8 pointers to child nodes or null), `m_bounds` (AxisAlignedBox), and `IsLeaf()` method [S3, unofficial].
*   `AxisAlignedBox`: Contains `GetMinimum()`, `GetMaximum()`, `GetHalfSize()`, `GetCenter()`, `GetSize()`, `SetMinimum()`, `SetMaximum()` [S3, unofficial].
*   `Ray`: Contains `origin` (vec3) and `dir` (vec3) [G].
*   `a`: An unsigned char flag (0-7) tracking negative ray direction components to map logical child indices to physical memory order via XOR [S3, unofficial].

**Steps:**

1.  **Preprocessing (Global Setup):**
    *   Initialize `a = 0` [S3, unofficial].
    *   Retrieve root bounds: `minimum`, `maximum`, `halfsize`, `center` [S3, unofficial].
    *   Transform ray origin to local space relative to the root:
        $$origin = origin - center + halfsize$$
    *   Adjust bounds to start at zero:
        $$minimum = (0.0, 0.0, 0.0)$$
        $$maximum = maximum - minimum$$
    *   Let `boxSize` be the size of the root bounding box [S3, unofficial].

2.  **Handle Negative Directions:**
    For each axis $i \in \{x, y, z\}$:
    *   If $dir.i < 0$:
        *   Flip direction: $dir.i = -dir.i$
        *   Reflect origin: $origin.i = boxSize.i - origin.i$
        *   Set flag bit: $a |= 2^{(2-i)}$ (i.e., $x \to 4, y \to 2, z \to 1$) [S3, unofficial].

3.  **Calculate Intersection Parameters:**
    *   Compute inverse direction: $invDir = 1.0 / dir$ [S3, unofficial].
    *   Compute entry ($t_0$) and exit ($t_1$) times for the root bounding box:
        $$tx0 = (minimum.x - origin.x) \times invDir.x$$
        $$tx1 = (maximum.x - origin.x) \times invDir.x$$
        $$ty0 = (minimum.y - origin.y) \times invDir.y$$
        $$ty1 = (maximum.y - origin.y) \times invDir.y$$
        $$tz0 = (minimum.z - origin.z) \times invDir.z$$
        $$tz1 = (maximum.z - origin.z) \times invDir.z$$
    *   Determine validity:
        $$maxOf0 = \max(tx0, ty0, tz0)$$
        $$minOf1 = \min(tx1, ty1, tz1)$$
    *   If $maxOf0 < minOf1$, the ray intersects the root bounding box; call `ProcessSubNode` with initial t-values [S3, unofficial].

4.  **Recursive Traversal (`ProcessSubNode`):**
    *   **Base Cases:**
        *   If `node` is NULL, return.
        *   If $tx1 < 0$ or $ty1 < 0$ or $tz1 < 0$, return (ray has exited the current node's bounds) [S3, unofficial].
        *   If `node` is a leaf, add to results list and return [S3, unofficial].
    *   **Midpoint Calculation:**
        $$txM = 0.5 \times (tx0 + tx1)$$
        $$tyM = 0.5 \times (ty0 + ty1)$$
        $$tzM = 0.5 \times (tz0 + tz1)$$
    *   **Find Entry Child:**
        Call `GetFirstNode(tx0, ty0, tz0, txM, tyM, tzM, a)` to determine the first child index (0-7) the ray enters [S3, unofficial].
    *   **Traverse Children:**
        Use a loop starting with `currentNode = GetFirstNode(...)`.
        For each `currentNode` (0-7):
        *   Recursively call `ProcessSubNode` on the appropriate child:
            $$child = node.m_children[a \oplus currentNode]$$
            Pass the specific t-bounds for the sub-box defined by the child's position relative to the midplanes [S3, unofficial].
        *   Update `currentNode = GetNextNode(currentNode, tx1, ty1, tz1)` [S3, unofficial].
        *   Terminate if `currentNode` becomes 8 (no more children) [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octree_ray_cast(root, ray_origin, ray_dir):
    # 1. Preprocessing
    a = 0
    bounds = root.m_bounds
    minimum = bounds.GetMinimum()
    maximum = bounds.GetMaximum()
    center = bounds.GetCenter()
    halfsize = bounds.GetHalfSize()
    
    # Transform origin to local space
    origin = ray_origin - center + halfsize
    
    # Adjust bounds to start at zero
    minimum = (0.0, 0.0, 0.0)
    maximum = (maximum.x - minimum.x, maximum.y - minimum.y, maximum.z - minimum.z)
    box_size = bounds.GetSize()
    
    # 2. Handle Negative Directions
    if ray_dir.x < 0.0:
        origin.x = box_size.x - origin.x
        ray_dir.x = -ray_dir.x
        a |= 4
    if ray_dir.y < 0.0:
        origin.y = box_size.y - origin.y
        ray_dir.y = -ray_dir.y
        a |= 2
    if ray_dir.z < 0.0:
        origin.z = box_size.z - origin.z
        ray_dir.z = -ray_dir.z
        a |= 1
        
    # 3. Calculate Intersection Parameters
    inv_dir = (1.0 / ray_dir.x, 1.0 / ray_dir.y, 1.0 / ray_dir.z)
    
    tx0 = (minimum.x - origin.x) * inv_dir.x
    tx1 = (maximum.x - origin.x) * inv_dir.x
    ty0 = (minimum.y - origin.y) * inv_dir.y
    ty1 = (maximum.y - origin.y) * inv_dir.y
    tz0 = (minimum.z - origin.z) * inv_dir.z
    tz1 = (maximum.z - origin.z) * inv_dir.z
    
    max_of_0 = max(tx0, ty0, tz0)
    min_of_1 = min(tx1, ty1, tz1)
    
    nodes = []
    if max_of_0 < min_of_1:
        process_sub_node(root, tx0, ty0, tz0, tx1, ty1, tz1, nodes, a)
        
    return nodes

def process_sub_node(node, tx0, ty0, tz0, tx1, ty1, tz1, nodes, a):
    if node is None:
        return
    
    # Ray has exited
    if tx1 < 0 or ty1 < 0 or tz1 < 0:
        return
        
    if node.IsLeaf():
        nodes.append(node)
        return
        
    # Midpoints
    tx_m = 0.5 * (tx0 + tx1)
    ty_m = 0.5 * (ty0 + ty1)
    tz_m = 0.5 * (tz0 + tz1)
    
    # Find first child
    current_node = get_first_node(tx0, ty0, tz0, tx_m, ty_m, tz_m, a)
    
    # Traverse children
    while current_node != 8:
        child_idx = a ^ current_node
        child = node.m_children[child_idx]
        
        # Determine t-bounds for the specific child based on logical index
        if current_node == 0:
            process_sub_node(child, tx0, ty0, tz0, tx_m, ty_m, tz_m, nodes, a)
        elif current_node == 1:
            process_sub_node(child, tx0, ty0, tz_m, tx_m, ty_m, tz1, nodes, a)
        elif current_node == 2:
            process_sub_node(child, tx0, ty_m, tz0, tx_m, ty1, tz_m, nodes, a)
        elif current_node == 3:
            process_sub_node(child, tx0, ty_m, tz_m, tx_m, ty1, tz1, nodes, a)
        elif current_node == 4:
            process_sub_node(child, tx_m, ty0, tz0, tx1, ty_m, tz_m, nodes, a)
        elif current_node == 5:
            process_sub_node(child, tx_m, ty0, tz_m, tx1, ty_m, tz1, nodes, a)
        elif current_node == 6:
            process_sub_node(child, tx_m, ty_m, tz0, tx1, ty1, tz_m, nodes, a)
        elif current_node == 7:
            process_sub_node(child, tx_m, ty_m, tz_m, tx1, ty1, tz1, nodes, a)
            
        current_node = get_next_node(current_node, tx1, ty1, tz1)

def get_first_node(tx0, ty0, tz0, tx_m, ty_m, tz_m, a):
    entry_plane = 0
    if tx0 > ty0:
        if tx0 > tz0:
            if ty_m < tx0: entry_plane |= 2
            if tz_m < tx0: entry_plane |= 1
            return entry_plane
    elif ty0 > tz0:
        if tx_m < ty0: entry_plane |= 4
        if tz_m < ty0: entry_plane |= 1
        return entry_plane
        
    if tx_m < tz0: entry_plane |= 4
    if ty_m < tz0: entry_plane |= 2
    return entry_plane

def get_next_node(current_node, tx1, ty1, tz1):
    # Determine exit plane index: 0 for x, 1 for y, 2 for z
    if tx1 <= ty1 and tx1 <= tz1:
        exit_plane = 0
    elif ty1 <= tz1:
        exit_plane = 1
    else:
        exit_plane = 2

    next_node_table = [
        [4, 2, 1], [5, 3, 8], [6, 8, 3], [7, 8, 8],
        [8, 6, 5], [8, 7, 8], [8, 8, 7], [8, 8, 8]
    ]
    return next_node_table[current_node][exit_plane]
```

**Parameters:**
*   `boxSize`: Size of the cube in the octree level, typically 32 [S1, unofficial].
*   `a`: Global unsigned char flag for negative direction handling [S3, unofficial].
*   `worldInv`: Inverted world-view matrix used to transform ray coordinates into local space [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Direction Transformation:** Using `TransformCoordinate` for directional vectors instead of `TransformNormal` includes translation, causing incorrect results and gaps between cubes [S1, unofficial].
*   **Negative Directions:** Must be handled by flipping direction and reflecting origin; failure to update the `a` flag correctly causes incorrect child indexing [S3, unofficial].
*   **Ray Exit:** The loop terminates when `currentNode` becomes 8, indicating no further children are intersected [S3, unofficial].
*   **Empty Space:** In hybrid approaches, the highest LOD grid has no coarser parent, so empty space cannot be skipped without querying a hash map [S4].

## Subtopics

### Atomic Octree Update
A technique to avoid data races during concurrent write accesses to octree node voxel counts in real-time modifications [S2, unofficial]. It uses HLSL intrinsics `InterlockedAdd` for atomic additions/subtractions on the voxel count variable and declares the `StructuredBuffer` as `globallycoherent` to ensure warp-wide visibility [S2, unofficial].

### Hybrid Raycasting with Voxel Traversal
A top-down parametric raycasting technique that uses a 3D supercover DDA line algorithm to iterate over octants in the highest LOD grid, then recursively raycasts those octants as subtrees [S4]. It accelerates search using child existence masks [S4]. Pitfall: The highest LOD grid requires hash map queries for every octant as no meta-information exists [S4].

## Operating characteristics
*   **Time Complexity:** $O(n)$ in the worst case for dense data, but significantly faster for sparse data by skipping empty nodes [S2, unofficial].
*   **Performance:** Raycasting 1,048,576 spheres takes >65ms with a naive approach, but <0.5ms with an octree (tree depth D=5) [S4].
*   **Memory:** Requires storing voxel counts per node for dynamic updates and activation status [S2, unofficial].
*   **Strengths:** Efficient culling of empty space, scalable with data size [S4].
*   **Limitations:** Requires complex traversal logic, sensitive to precision errors in ray-box intersection [S1, unofficial].
*   **When to use:** Sparse volumetric data, dynamic voxel environments [G].
*   **When not to use:** Dense, uniform grids where uniform traversal is simpler and faster [G].

## Background
The method was implemented by Mohammad Ghabboun in 2014, described in a blog post at codingshuttle.com [S3, unofficial]. It builds on "An Efficient Parametric Algorithm for Octree Traversal" [S1, unofficial]. It is used in real-time voxel rendering and terrain visualization [S2, unofficial][S4].

## Sources
[S1] Raycasting problem, https://gamedev.stackexchange.com/questions/18298, fetched 2026-10-25 (unofficial)
[S2] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S3] ghabboun/OctreeRaycast, https://github.com/ghabboun/OctreeRaycast, fetched 2026-11-16 (unofficial)
[S4] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
