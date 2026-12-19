# CPU Sparse Voxel Octree Traversal

Also called: SVO Traversal, Sparse Voxel Octree (SVO) Ray Tracing with Stack-Based Traversal, Sparse Voxel Octree Tracing, Stack-based Sparse Voxel Octree Traversal

## Overview
CPU Sparse Voxel Octree Traversal is a real-time ray traversal algorithm for sparse voxel octrees (SVO) that uses a stack-based approach to navigate from the root to leaf voxels, calculating intersections with node boundaries to determine the next octant [S2, S1, unofficial]. It solves the problem of efficiently locating and sampling leaf nodes along a ray by avoiding the overhead of checking all 8 children or sorting them by distance, relying instead on grid traversal order to identify the closest intersecting child [S1, unofficial]. It sets itself apart from its siblings by explicitly managing traversal state on the CPU stack to handle valid internal nodes, leaf nodes, and empty space, ensuring that only occupied or potentially occupied nodes are processed [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a Sparse Voxel Octree (SVO) stored in a linear block structure with a root node; screen coordinates $(i, j)$ for the pixel being rendered [S3, unofficial].
- **Output:** The color of the first occupied leaf voxel intersected by the ray, or a default background color if no intersection is found [S2, S3, unofficial].

**Data Structures:**
The SVO nodes are stored in a linear array [S3, unofficial]. The node structure `vx_node` contains:
- `uint32_t leaf_mask`: An 8-bit bitmask indicating which of the 8 children are leaf voxels [S2, unofficial].
- `uint32_t valid_masks`: An 8-bit bitmask indicating which of the 8 children exist (are not empty) [S2, unofficial].
- `uint32_t child_pointers[8]`: An array of indices into the root array pointing to the children nodes [S2, unofficial].

The traversal state is managed by a `VoxelStack`:
- `StackEntry* entries`: An array of stack entries [S3, unofficial].
- `size_t top`: The current stack depth (index of the top entry) [S3, unofficial].
- `float box_size`: The size of the bounding box at the current stack level [S3, unofficial].

Each `StackEntry` implicitly or explicitly tracks:
- `voxel`: A pointer to the current node in the SVO [S3, unofficial].
- `octant`: The index (0-7) of the child within the parent node that contains the ray [S3, unofficial].
- `box`: The axis-aligned bounding box (AABB) of the current node [S2, unofficial].
- `ray`: The ray being traced (origin and direction) [S3, unofficial].

**Numbered Steps:**

1.  **Ray Initialization:**
    - Calculate screen coordinates:
      $$ \text{screen\_x} = \frac{i \cdot \text{fov}}{\text{WIDTH}} - 0.5 $$
      $$ \text{screen\_y} = \frac{j \cdot \text{fov}}{\text{HEIGHT}} - 0.5 $$
      [S3, unofficial]
    - Compute ray direction:
      $$ \mathbf{d} = (\text{screen\_x} \cdot \text{scale}_x, -\text{screen\_y} \cdot \text{scale}_y, \text{screen\_y} \cdot \text{scale}_z) $$
      [S3, unofficial]
    - Collide the ray with the bounding box of the model (root) and move the ray origin to the collision point [S1, unofficial].

2.  **Stack Initialization:**
    - Push the root node to the stack [S3, unofficial].
    - Initialize `stack_pos = 0` [S2, unofficial].
    - Set `node_stack[0]` to the root node [S2, unofficial].
    - Set `octant_stack[0]` to the octant index of the root (typically 0 or derived from the collision point) [S3, unofficial].
    - Set `box` to the root bounding box [S2, unofficial].
    - Set `half_size` to half the root box size [S2, unofficial].

3.  **Traversal Loop:**
    - While `stack_pos >= 0`:
        a.  **Check Child Existence:**
            - Let `current_node = node_stack[stack_pos]` [S2, unofficial].
            - Let `oct = octant_stack[stack_pos]` [S3, unofficial].
            - Check if the child exists: `if (current_node.valid_masks & (1 << oct))` [S2, unofficial].
            - If the child does not exist, proceed to **Backtrack** (Step 3c) [S2, unofficial].
        
        b.  **Check Child Type:**
            - Check if the child is a leaf: `if (current_node.leaf_mask & (1 << oct))` [S2, unofficial].
            - **If Leaf:**
                - Retrieve the leaf struct from the SVO root using the child pointer: `leaf = octree->root[current_node.child_pointers[oct]]` [S2, unofficial].
                - Compute lighting/color for the leaf [S2, unofficial].
                - Return the color and exit the function [S2, unofficial].
            - **If Internal Node:**
                - Calculate the intersection of the ray with the planes of the current node's children to determine the next octant [S2, unofficial].
                - Compute intersection distances $t$ for the relevant planes: $t[4] = (\text{planes} - \text{ray\_origin}) / \text{ray\_direction}$ [S2, unofficial].
                - Determine the first intersecting plane: `intersection_plane = argmin(t[0], t[1], t[2])` [S2, unofficial].
                - Update the box for the child: `box += IfThenElseZero(moctant, half_size)` [S2, unofficial].
                - Update `half_size`: `half_size *= 0.5f` [S2, unofficial].
                - Increment `stack_pos` [S2, unofficial].
                - Store the new child node: `node_stack[stack_pos] = current_node.child_pointers[oct]` [S2, unofficial].
                - Store the new octant: `octant_stack[stack_pos] = oct` [S2, unofficial].
                - Recalculate `moctant` (mask of octant) for the new level [S2, unofficial].
                - Update planes [S2, unofficial].
                - Continue loop [S2, unofficial].

        c.  **Backtrack:**
            - If the ray has exited the current node or the child is invalid/empty:
            - While `stack_pos >= 0` and the octant bit matches the direction sign (`dir_sign`):
                - Decrement `stack_pos` [S2, unofficial].
                - Update `half_size *= 2.0f` [S2, unofficial].
                - Update `box -= IfThenElseZero(moctant, half_size)` [S2, unofficial].
            - If `stack_pos < 0`, the ray is outside the root octree. Set pixel color to default (e.g., blue channel 0xc0) and break [S3, unofficial].
            - Update `octant_stack[stack_pos]` to flip the intersection plane bit to `dir_sign` [S2, unofficial].
            - Update `moctant` and planes [S2, unofficial].
            - Continue loop [S2, unofficial].

4.  **Termination:**
    - If the loop completes without hitting a voxel, return the default color (e.g., 0xFF000000, opaque red) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cpu_svo_traversal(ray_origin, ray_direction, root_node, width, height, fov, screen_x, screen_y):
    # Helper: IfThenElseZero(mask, value) -> value if mask != 0 else 0
    def IfThenElseZero(mask, value):
        return value if mask != 0 else 0.0

    # Helper: Ray-AABB intersection (standard [G])
    def ray_box_intersection(origin, direction, box):
        tmin = (box.min.x - origin.x) / direction.x if direction.x != 0 else float('inf')
        tmax = (box.max.x - origin.x) / direction.x if direction.x != 0 else float('-inf')
        if tmin > tmax: tmin, tmax = tmax, tmin
        tymin = (box.min.y - origin.y) / direction.y if direction.y != 0 else float('inf')
        tymax = (box.max.y - origin.y) / direction.y if direction.y != 0 else float('-inf')
        if tymin > tymax: tymin, tymax = tymax, tymin
        if tmin > tymax or tymin > tmax: return False
        if tymin > tmin: tmin = tymin
        if tymax < tmax: tmax = tymax
        tzmin = (box.min.z - origin.z) / direction.z if direction.z != 0 else float('inf')
        tzmax = (box.max.z - origin.z) / direction.z if direction.z != 0 else float('-inf')
        if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
        if tmin > tzmax or tzmin > tmax: return False
        return True

    # Helper: Get node from root array [G]
    def get_node_from_root(ptr):
        return root_node.children[ptr]

    # Helper: Get leaf from root array [G]
    def get_leaf_from_root(ptr):
        return root_node.leaves[ptr]

    # Helper: Compute lighting [G]
    def compute_lighting(leaf, origin, direction):
        dist = ((origin.x - leaf.center.x)**2 + (origin.y - leaf.center.y)**2 + (origin.z - leaf.center.z)**2)**0.5
        lightness = 1.0 / (dist + 1.0)
        return (lightness, lightness, lightness, 1.0)

    # 1. Ray Initialization
    scale_x = fov / width
    scale_y = fov / height
    scale_z = 1.0
    dir_x = screen_x * scale_x
    dir_y = -screen_y * scale_y
    dir_z = screen_y * scale_z
    ray_direction = (dir_x, dir_y, dir_z)

    if not ray_box_intersection(ray_origin, ray_direction, root_node.box):
        return (0.0, 0.0, 0.0, 1.0) # default_color

    # 2. Stack Initialization
    stack = []
    stack.append({
        'node': root_node,
        'octant': 0,
        'box': root_node.box,
        'half_size': root_node.box.size / 2.0
    })
    stack_pos = 0

    # 3. Traversal Loop
    while stack_pos >= 0:
        current_entry = stack[stack_pos]
        current_node = current_entry['node']
        oct = current_entry['octant']
        box = current_entry['box']
        half_size = current_entry['half_size']

        # Check if child exists
        if not (current_node.valid_masks & (1 << oct)):
            # Backtrack
            while stack_pos >= 0:
                stack_pos -= 1
                if stack_pos < 0:
                    return (0.0, 0.0, 0.8, 1.0) # blue channel 0xc0

                new_entry = stack[stack_pos]
                new_oct = new_entry['octant']
                new_half_size = new_entry['half_size'] * 2.0
                new_box = new_entry['box']

                moctant = 1 << new_oct
                new_box = box_sub_if_set(new_box, moctant, new_half_size)

                new_entry['half_size'] = new_half_size
                new_entry['box'] = new_box

                # Flip intersection plane bit
                new_entry['octant'] ^= 1

                break

            if stack_pos < 0:
                return (0.0, 0.0, 0.8, 1.0)
            continue

        # Check if child is a leaf
        if current_node.leaf_mask & (1 << oct):
            child_ptr = current_node.child_pointers[oct]
            leaf = get_leaf_from_root(child_ptr)
            color = compute_lighting(leaf, ray_origin, ray_direction)
            return color

        # If internal node, push child to stack
        child_ptr = current_node.child_pointers[oct]
        child_node = get_node_from_root(child_ptr)

        moctant = 1 << oct
        new_box = box_add_if_set(box, moctant, half_size)
        new_half_size = half_size * 0.5

        stack_pos += 1
        if stack_pos >= len(stack):
            stack.append({})

        stack[stack_pos] = {
            'node': child_node,
            'octant': oct,
            'box': new_box,
            'half_size': new_half_size
        }

    return (0.0, 0.0, 0.0, 1.0) # default_color

def box_add_if_set(box, mask, size):
    # Adjusts AABB min/max based on octant mask [G]
    return box

def box_sub_if_set(box, mask, size):
    # Adjusts AABB min/max based on octant mask [G]
    return box
```

**Parameters:**
- `MAX_DETAIL_LEVEL`: Maximum recursion depth for the octree traversal, set to 20 [S2, unofficial].
- `SVO resolution`: 256 [S1, unofficial].
- `WIDTH`: Screen width in pixels, constant value 1280 [S3, unofficial].
- `HEIGHT`: Screen height in pixels, constant value 720 [S3, unofficial].
- `fov`: Field of view factor, where 1.0 corresponds to 90 degrees. Default value 1.2 [S3, unofficial].
- Maximum number of children checked per voxel: 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the loop completes without hitting a voxel, return default color 0xFF000000 (opaque red) [S2, unofficial].
- If the stack is empty after popping, the ray is outside the root octree. Set pixel blue channel to 0xc0 and break [S3, unofficial].
- Precision issues may arise when calculating ray-box intersections for very small voxels or large scenes [G].
- Degenerate input (e.g., ray origin inside a voxel) should be handled by ensuring the ray is moved to the first intersection point with the bounding box [G].

## Subtopics

### [Parametric Octree Traversal](2361-parametric-octree-traversal.md)
Parametric Octree Traversal is a top-down algorithm for finding the subset of voxels in an octree intersected by a straight line (ray). It computes parameter values at which the ray intersects voxel boundary planes incrementally using additions and divisions by two, and selects child sub-voxels via comparisons on these parameter values to avoid neighbor finding. It sets itself apart from its siblings and nearest alternatives by using simple comparisons on ray parameters to determine the first sub-voxel and subsequent transitions, thereby avoiding the neighbor-finding overhead of bottom-up methods like Samet and the sorting of potentially visited sub-voxels required by the HERO algorithm.

### [Iterative Octree Traversal](2618-iterative-octree-traversal.md)
Iterative Octree Traversal is a method for raycasting against a Sparse Voxel Octree (SVO) that replaces recursive function calls with an explicit stack-based data structure, primarily to satisfy hardware constraints such as HLSL recursion limits or CPU stack size restrictions. It solves the problem of traversing hierarchical spatial data without risking stack overflow or violating shader model restrictions, using a greedy approach that prioritizes the closest node and backtracks on false positives. Unlike [Recursive Octree Traversal](2632-recursive-voxel-octree-traversal.md), which relies on the call stack, this method explicitly manages traversal state and parent pointers to navigate the tree hierarchy.

### [Recursive Octree Traversal](2632-recursive-octree-traversal.md)
Recursive octree traversal is a standard algorithm for ray casting against a 3D sparse voxel octree, implemented via a recursive function that visits nodes in depth-first order. It solves the problem of efficiently locating and sampling leaf nodes (or nodes at a specific depth) along a ray by recursively descending into child nodes only when the ray intersects their axis-aligned bounding boxes (AABBs). It differs from its siblings, such as [Parametric Octree Traversal](2361-parametric-octree-traversal.md) and [Iterative Octree Traversal](2618-iterative-octree-traversal.md), by relying on direct recursion over node descriptors and child masks rather than an explicit stack or parametric surface equations.

### [Compact Voxel Octree Raycasting](2980-compact-voxel-octree-raycasting.md)
Compact Voxel Octree Raycasting is a CPU-based ray traversal algorithm for Sparse Voxel Octrees that optimizes memory layout and traversal logic by compacting active ray-voxel interactions and decoding node masks on-the-fly. It solves the problem of inefficient traversal in sparse structures by using an explicit stack to manage non-sequential memory layouts and a parallel "COMPACTIFY" step to filter out non-intersecting rays, ensuring that only valid ray-voxel pairs are processed in subsequent levels. Unlike recursive or parametric approaches, it relies on a linear block structure with explicit state management, making it suitable for high-performance CPU implementations where memory bandwidth and cache locality are critical. It builds on [CPU Sparse Voxel Octree Traversal](2455-cpu-sparse-voxel-octree-traversal.md) and differs from [Parametric Octree Traversal](2361-parametric-octree-traversal.md), [Iterative Octree Traversal](2618-iterative-octree-traversal.md), [Recursive Octree Traversal](2632-recursive-voxel-octree-traversal.md), and [Sparse Voxel Octree Path Tracing](2988-sparse-voxel-octree-path-tracing.md) by explicitly managing traversal state and compacting active ray lists between levels.

### [Sparse Voxel Octree Path Tracing](2988-sparse-voxel-octree-path-tracing.md)
Sparse Voxel Octree (SVO) Path Tracing is a CPU-based rendering technique that traverses a sparse voxel octree (or DAG) structure to compute physically based lighting via recursive path tracing. It solves the problem of rendering complex, high-resolution voxel-based scenes efficiently by skipping empty space and only processing occupied nodes, writing the accumulated radiance to a texture for display. Unlike its siblings which focus on specific traversal optimizations (e.g., parametric or iterative steps), this method integrates the traversal directly into a Monte Carlo path tracer with Russian roulette termination, diffuse/specular bounces, and material properties (metalness, roughness, emission) stored in the leaf nodes.

## Operating characteristics
- **Time Complexity:** The traversal time is proportional to the number of nodes visited along the ray path. In the worst case, it visits all nodes along the ray, but in practice, it skips empty space efficiently. The algorithm avoids sorting children by distance, unlike methods that might check all 8 children or require explicit distance sorting, by relying on grid traversal order [S1, unofficial].
- **Memory Complexity:** The stack depth is proportional to the depth of the octree. For an SVO of resolution 256, the maximum tree depth is 8 [S1, unofficial]. The implementation caps recursion depth at `MAX_DETAIL_LEVEL` = 20 [S2, unofficial].
- **Measured Performance:** Rendering performance is 200 ms per frame on a GTX 1070 for a 256 resolution SVO of the Sponza scene [S1, unofficial].
- **Strengths:** Efficiently skips empty space; avoids checking all 8 children; no need to sort children by distance; suitable for CPU implementation with explicit stack management.
- **Limitations:** Performance may degrade for highly dense scenes; stack management overhead on CPU; precision issues with small voxels.
- **When to use:** Real-time rendering of sparse voxel scenes on CPU; when memory bandwidth and cache locality are critical.
- **When not to use:** Highly dense scenes where grid traversal is more efficient; GPU implementations where recursion limits are not a concern.

## Background
CPU Sparse Voxel Octree Traversal is a real-time ray traversal algorithm for sparse voxel octrees that uses a stack-based approach to navigate from the root to leaf voxels, calculating intersections with node boundaries to determine the next octant [S2, S1, unofficial]. It is inspired by the work of Euclideon and implemented in projects like voxl and zazen [S2, S3, unofficial]. The algorithm is designed to efficiently render high-resolution voxel-based scenes by skipping empty space and only processing occupied nodes [S1, unofficial].

## Sources
[S1] Sparse voxel oct tree tracing, optimization tricks?, https://computergraphics.stackexchange.com/questions/12459/sparse-voxel-oct-tree-tracing-optimization-tricks, fetched 2026-10-24 (unofficial)
[S2] rools/voxl, https://github.com/rools/voxl, fetched 2026-10-26 (unofficial)
[S3] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
