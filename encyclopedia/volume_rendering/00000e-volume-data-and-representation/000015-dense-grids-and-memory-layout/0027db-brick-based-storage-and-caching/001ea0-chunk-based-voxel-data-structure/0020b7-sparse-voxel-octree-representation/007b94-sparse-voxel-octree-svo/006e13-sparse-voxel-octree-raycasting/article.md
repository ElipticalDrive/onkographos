# Sparse Voxel Octree Raycasting

Also called: Hierarchical SVO Ray Traversal, Nav3D Raycaster, Ray Tracing in Octree

## Overview
Sparse Voxel Octree (SVO) Raycasting is a hierarchical traversal algorithm designed to efficiently intersect rays with sparse voxel data structures, primarily for 3D navigation and visibility analysis [S2, unofficial]. Unlike uniform grid raycasting, it skips empty space by traversing only occupied nodes from the highest layer down to the leaves [S1, unofficial][S2, unofficial]. It distinguishes itself by handling arbitrary ray directions through a coordinate reflection technique, ensuring the traversal logic remains consistent regardless of the ray's orientation relative to the world axes [S1, unofficial][S2, unofficial].

## How it works
The method transforms the ray into a canonical positive-direction space, traverses the octree hierarchy, and inverse-transforms the final hit point [S1, unofficial][S2, unofficial]. This avoids complex branching logic for negative direction components during the core traversal loop [S1, unofficial]. The implementation relies on specific structures to manage traversal state and ray bounds [S2, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `RayOrigin`: 3D vector $(O_x, O_y, O_z)$ representing the ray start point [S1, unofficial].
    *   `RayDirection`: 3D vector $(D_x, D_y, D_z)$ representing the ray direction [S1, unofficial].
    *   `VolumeCenter`: 3D vector $(C_x, C_y, C_z)$ defining the center of the navigation volume [S2, unofficial].
    *   `NavigationBounds`: Axis-aligned bounding box (AABB) defined by `Min` and `Max` vectors [S2, unofficial].
    *   `Octree`: The Sparse Voxel Octree structure, accessed via `HighestLayer` and node indices [S2, unofficial].
*   **Outputs**:
    *   `Hit`: Boolean indicating if a valid intersection was found [S1, unofficial].
    *   `ImpactPoint`: 3D vector of the intersection point (if `Hit` is true) [S2, unofficial].
    *   `OccludedVoxelCount`: Integer count of empty voxels traversed (optional metric) [S2, unofficial].

### Data Structures
**FNav3DNodeAddress**
Used to identify nodes within the octree hierarchy [S2, unofficial].
*   `LayerIndex`: `int32` – The depth level in the octree [S2, unofficial].
*   `NodeIndex`: `int32` – The index of the node within the layer [S2, unofficial].
*   `SubNodeIndex`: `int32` – The child index (0-7) within the node [S2, unofficial].

**FOctreeRay**
Represents the ray's intersection interval with the axis-aligned bounding box of the current traversal scope [S2, unofficial]. It stores 6 floats:
*   `tMinX`, `tMaxX`: Entry and exit distances along the X-axis [S2, unofficial].
*   `tMinY`, `tMaxY`: Entry and exit distances along the Y-axis [S2, unofficial].
*   `tMinZ`, `tMaxZ`: Entry and exit distances along the Z-axis [S2, unofficial].

**RayState.A**
A bitmask register storing the transformation state [S2, unofficial].
*   Bit 1 (value 1): X-axis reflection flag [S2, unofficial].
*   Bit 2 (value 2): Y-axis reflection flag [S2, unofficial].
*   Bit 4 (value 4): Z-axis reflection flag [S2, unofficial].

### Parameters
*   `KINDA_SMALL_NUMBER`: Epsilon threshold for clamping near-zero ray direction components to prevent division by zero [S2, unofficial].

### Algorithm Steps

1.  **Ray Direction Normalization and Clamping**:
    Compute the raw direction vector:
    $$ \vec{D} = \vec{O}_{target} - \vec{O}_{start} $$
    Clamp any component $D_i$ where $|D_i| < \text{KINDA\_SMALL\_NUMBER}$ to $\text{KINDA\_SMALL\_NUMBER}$ (preserving sign) to ensure valid inverse calculations [S2, unofficial].

2.  **Coordinate Reflection for Negative Directions**:
    Initialize `RayState.A` to 0. For each axis $i \in \{X, Y, Z\}$:
    *   If $D_i < 0$:
        *   Reflect the origin component: $O_i = 2 \cdot C_i - O_i$ [S2, unofficial].
        *   Negate the direction component: $D_i = -D_i$ [S2, unofficial].
        *   Set the corresponding bit in `RayState.A` (Bit 1 for X, Bit 2 for Y, Bit 4 for Z) [S2, unofficial].

3.  **Inverse Direction Calculation**:
    Compute the inverse direction components:
    $$ \text{Div}_i = \frac{1.0}{D_i} \quad \text{for } i \in \{X, Y, Z\} $$
    [S2, unofficial]

4.  **Ray-Bounds Intersection**:
    Compute the intersection interval $[t_{min}, t_{max}]$ of the ray with the `NavigationBounds` AABB [S2, unofficial].
    For each axis $i$:
    $$ t_{min,i} = (\text{Bounds.Min}_i - O_i) \cdot \text{Div}_i $$
    $$ t_{max,i} = (\text{Bounds.Max}_i - O_i) \cdot \text{Div}_i $$
    If the ray does not intersect the bounds (i.e., $t_{min} > t_{max}$ for any axis, or the intervals do not overlap), terminate and return no hit [S2, unofficial].

5.  **Hierarchical Traversal**:
    Initialize `OccludedVoxelCount = 0` [S2, unofficial].
    Start traversal at `HighestLayer = LayerCount - 1` with `NodeIndex = 0` (root) [S2, unofficial].
    *   Determine which octant the ray origin lies in, repeating until an empty voxel is reached [S1, unofficial].
    *   Compute which internal face of the current octant the ray hits, and update the ray origin to the intersection position [S1, unofficial].
    *   If the space adjacent to the intersected face is another octant of the same parent (sibling nodes), update the current octant and repeat the process [S1, unofficial].
    *   If not a sibling, search up the parent node until sibling nodes are found [S1, unofficial].
    *   If the search reaches the root (no more parent), the ray is considered out of scene [S1, unofficial].
    *   If the ray intersects a leaf node, reproduce the node's color to the pixel [S1, unofficial].
    *   Maintain a stack of nodes for spatial search [S1, unofficial]. When the ray origin's octant is updated, push the previous octant onto the stack [S1, unofficial]. When searching for sibling nodes in the parent, pop the current node from the stack [S1, unofficial].

6.  **Inverse Transformation of Result**:
    If a hit is found at `ImpactPoint`:
    *   If `RayState.A` has Bit 1 set: $ImpactPoint.X = 2 \cdot C_x - ImpactPoint.X$ [S2, unofficial].
    *   If `RayState.A` has Bit 2 set: $ImpactPoint.Y = 2 \cdot C_y - ImpactPoint.Y$ [S2, unofficial].
    *   If `RayState.A` has Bit 4 set: $ImpactPoint.Z = 2 \cdot C_z - ImpactPoint.Z$ [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def svo_raytrace(ray_origin, ray_target, volume_center, nav_bounds_min, nav_bounds_max, octree):
    # 1. Compute direction and clamp near-zero components
    ray_dir = [ray_target[i] - ray_origin[i] for i in range(3)]
    KINDA_SMALL_NUMBER = 1e-6
    for i in range(3):
        if abs(ray_dir[i]) < KINDA_SMALL_NUMBER:
            ray_dir[i] = KINDA_SMALL_NUMBER if ray_dir[i] >= 0 else -KINDA_SMALL_NUMBER

    # 2. Handle negative directions via reflection
    ray_state_a = 0
    for i in range(3):
        if ray_dir[i] < 0:
            ray_origin[i] = 2.0 * volume_center[i] - ray_origin[i]
            ray_dir[i] = -ray_dir[i]
            ray_state_a |= (1 << i)

    # 3. Compute inverse direction
    div = [1.0 / ray_dir[i] for i in range(3)]

    # 4. Compute ray bounds intersection with NavigationBounds
    t_min = [(nav_bounds_min[i] - ray_origin[i]) * div[i] for i in range(3)]
    t_max = [(nav_bounds_max[i] - ray_origin[i]) * div[i] for i in range(3)]
    for i in range(3):
        if t_min[i] > t_max[i]:
            t_min[i], t_max[i] = t_max[i], t_min[i]
    t_enter = max(t_min)
    t_exit = min(t_max)
    if t_enter > t_exit:
        return False, None, 0

    # 5. Initialize traversal
    occluded_count = 0
    stack = []
    current_node = octree.root
    current_layer = octree.layer_count - 1
    node_size = octree.get_size_from_depth(current_layer)
    node_lower = octree.get_lower_corner(current_node)

    # Determine initial octant of ray origin within root
    octant = 0
    for i in range(3):
        if ray_origin[i] >= node_lower[i] + node_size / 2.0:
            octant |= (1 << i)

    while True:
        # Check if leaf
        if current_node.is_leaf:
            hit_point = [ray_origin[i] + t_enter * ray_dir[i] for i in range(3)]
            for i in range(3):
                if ray_state_a & (1 << i):
                    hit_point[i] = 2.0 * volume_center[i] - hit_point[i]
            return True, hit_point, occluded_count

        # Compute intersection with current node's internal faces
        face_t = float('inf')
        hit_face = -1
        for i in range(3):
            boundary = node_lower[i] + node_size
            t_face = (boundary - ray_origin[i]) / ray_dir[i]
            if 0.0 < t_face < face_t:
                face_t = t_face
                hit_face = i

        # Update ray origin to intersection position
        ray_origin = [ray_origin[i] + face_t * ray_dir[i] for i in range(3)]

        # Check if adjacent space is sibling
        next_octant = octant ^ (1 << hit_face)
        if current_node.children[next_octant] is not None:
            octant = next_octant
            stack.append(current_node)
            current_node = current_node.children[next_octant]
            current_layer -= 1
            node_size = octree.get_size_from_depth(current_layer)
            node_lower = octree.get_lower_corner(current_node)
            continue
        else:
            # Search up parent for sibling
            while current_node.parent is not None:
                current_node = current_node.parent
                current_layer -= 1
                node_size = octree.get_size_from_depth(current_layer)
                node_lower = octree.get_lower_corner(current_node)
                sibling_octant = octant ^ (1 << hit_face)
                if current_node.children[sibling_octant] is not None:
                    current_node = current_node.children[sibling_octant]
                    octant = sibling_octant
                    current_layer -= 1
                    node_size = octree.get_size_from_depth(current_layer)
                    node_lower = octree.get_lower_corner(current_node)
                    stack.pop()
                    break
            else:
                # Reached root without finding sibling
                return False, None, occluded_count
            occluded_count += 1
```

### Edge Cases and Pitfalls
*   **Division by Zero**: Near-zero ray direction components cause division by zero or infinite traversal steps [S2, unofficial].
*   **Negative Directions**: Standard positive-axis traversal algorithms fail if the ray direction has negative components [S1, unofficial].
*   **Time Complexity**: Not given in the sources [S1, unofficial][S2, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial][S2, unofficial].

## Subtopics

### [Sparse Voxel Octree Raycasting with Image Warping](21725-sparse-voxel-octree-raycasting-with-image-warping.md)
Accelerates standard SVO raycasting by exploiting temporal coherence between consecutive frames. Instead of raycasting every pixel, it reprojections pixel coordinates from the previous frame to the current frame using the differential view matrix, raycasting only the "holes" (pixels that moved or were occluded) and empty regions. It sets itself apart from standard SVO raycasting [Sparse Voxel Octree Raycasting](21492-sparse-voxel-octree-raycasting.md) by significantly reducing the number of raycasts per frame.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial][S2, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial][S2, unofficial].
*   **Strengths**: Efficiently handles arbitrary ray directions without complex branching logic during traversal [S1, unofficial][S2, unofficial]. Optimized for 3D navigation and visibility analysis in large volumes [S2, unofficial].
*   **Limitations**: The specific traversal performance metrics (e.g., rays per second) are not provided in the sources [S1, unofficial][S2, unofficial].
*   **When to use**: When performing raycasting against a Sparse Voxel Octree for navigation or visibility in 3D space, particularly when ray directions are arbitrary [S1, unofficial][S2, unofficial].

## Background
The method is implemented in the **Nav3D** plugin for Unreal Engine 5, which provides true volumetric pathfinding and tactical reasoning using Sparse Voxel Octrees [S2, unofficial]. The system is based on Daniel Brewer's "3D Flight Navigation Using Sparse Voxel Octrees" from *Game AI Pro 3* [S2, unofficial]. It is used for AI agents navigating in 3D space, including flying units, swimming creatures, and zero-gravity environments [S2, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] darbycostello/Nav3D, https://github.com/darbycostello/Nav3D, fetched 2026-10-26 (unofficial)
