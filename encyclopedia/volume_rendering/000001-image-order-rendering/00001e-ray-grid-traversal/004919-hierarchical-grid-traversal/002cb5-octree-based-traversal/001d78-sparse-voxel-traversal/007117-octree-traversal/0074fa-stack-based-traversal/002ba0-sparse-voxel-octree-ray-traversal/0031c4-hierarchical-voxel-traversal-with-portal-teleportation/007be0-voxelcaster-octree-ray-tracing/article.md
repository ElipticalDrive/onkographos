# VoxelCaster Octree Ray Tracing

Also called: GPU Octree Raycast, johnBuffer/VoxelCaster

## Overview
VoxelCaster Octree Ray Tracing is a GPU-based ray traversal algorithm that navigates a sparse voxel octree structure to find surface intersections using a stack-based approach [S1, unofficial]. It differs from linear grid traversal by handling non-linear octree topology via explicit stack management and computes sub-voxel stepping within octree nodes using slab-based logic [S1, unofficial].

## How it works
**Inputs:**
*   `octree`: Array of `OctreeElement` structures representing the sparse voxel octree.
*   `start_position`: Ray origin in world space.
*   `ray_vector`: Normalized ray direction.
*   `max_scale`: Maximum octree depth (typically 10).
*   `max_stack_size`: Maximum recursion depth (typically 11).
*   `max_iter`: Maximum iterations per ray (typically 64).

**Outputs:**
*   `HitPoint`: Structure containing `point` (world position), `normal`, `hit` (boolean), and `debug_color` (for error visualization).

**Data Structures:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct OctreeElement {
    int index;      // Not used in traversal logic in source, kept for compatibility
    int is_leaf;    // 1 if leaf node, 0 otherwise
    int is_empty;   // 1 if empty, 0 if occupied
    int subs[8];    // Indices of child nodes. -1 indicates no child.
};

struct OctreeContext {
    bool advance;   // Flag to force stepping to next sub-cell
    int index;      // Index into octree array
    int scale;      // Current octree level (0 to max_scale-1)
    int sub_index;  // Current sub-cell index (0-7) within the node
    vec3 start_coords; // Local start coordinates for this context
    vec3 current_coords; // Current position in local space
    vec3 abs_coords;     // Absolute world coordinates of the start
    vec3 t_max;          // Distance to next boundary along each axis
    vec3 t_delta;        // Distance between boundaries along each axis
    float t_max_min;     // Minimum t_max value (distance to next step)
};

struct HitPoint {
    vec3 point;
    vec3 normal;
    int iteration;
    vec3 debug_color;
    bool hit;
};
```

**Algorithm Steps:**

1.  **Initialization:**
    *   Compute `inv_ray = 1.0 / ray_vector`.
    *   Compute `step_vec = ivec3(sign(ray_vector))`.
    *   Compute `dir = max(step_vec, 0)`.
    *   Compute `max_size = 1 << (max_scale - 1)`.
    *   Compute `t_delta = abs(vec3(max_size) / inv_ray)`.
    *   Initialize `stack[0]` context:
        *   `index = 0` (root).
        *   `scale = max_scale - 1`.
        *   `start_coords = start_position`.
        *   Call `initialize_context(stack[0], dir, t_delta, inv_ray)`.
    *   Set `current_stack_index = 0`.
    *   Set `iter_counter = 0`.

2.  **Traversal Loop:**
    *   While `iter_counter < max_iter`:
        *   Increment `iter_counter`.
        *   Get `context = stack[current_stack_index]`.
        *   Get `current_elem = octree[context.index]`.
        *   Compute `current_scale = context.scale`.
        *   Compute `current_size = 1 << current_scale`.
        *   Compute `sub_index = context.sub_index`.
        *   Decompose `sub_index` into `sub_x_coord`, `sub_y_coord`, `sub_z_coord`:
            *   `sub_z_coord = sub_index >> 2`
            *   `sub_y_coord = (sub_index >> 1) & 1`
            *   `sub_x_coord = sub_index & 1`

3.  **Step Logic (Empty or Advance):**
    *   If `current_elem.subs[sub_index] == -1` OR `context.advance == true`:
        *   If `context.advance == true`, set `context.advance = false`.
        *   Determine next axis to step: find the axis `k` (x, y, or z) with the minimum `context.t_max[k]`.
        *   Update `sub_coords` along axis `k` by `step_vec[k]`.
        *   Set `context.t_max_min = context.t_max[k]`.
        *   Update `context.t_max[k] += context.t_delta[k]`.
        *   Set `result.normal = -step_vec` (negative direction of stepped axis).
        *   Update `context.current_coords = context.start_coords + context.t_max_min * ray_vector`.
        *   **Boundary Check:**
            *   If new `sub_coords` are within bounds `[-1, 2)`:
                *   Update `sub_index = sub_x_coord + (sub_y_coord << 1) + (sub_z_coord << 2)`.
            *   Else (out of bounds):
                *   Decrement `current_stack_index`.
                *   If `current_stack_index < 0`:
                    *   Set `result.debug_color = vec3(0, 1, 0)` (green).
                    *   Break loop.
                *   Else:
                    *   Set `stack[current_stack_index].advance = true`.
                    *   Continue to next iteration (loop back to step 2).

4.  **Child Node Logic (Valid Sub-node):**
    *   Else (sub-node exists and not advancing):
        *   Get `sub_element = octree[current_elem.subs[sub_index]]`.
        *   If `sub_element.is_leaf == 1` AND `sub_element.is_empty == 0`:
            *   **Hit Found:**
                *   Compute `hit_x = context.abs_coords.x + context.t_max_min * ray_vector.x`.
                *   Compute `hit_y = context.abs_coords.y + context.t_max_min * ray_vector.y`.
                *   Compute `hit_z = context.abs_coords.z + context.t_max_min * ray_vector.z`.
                *   Set `result.point = vec3(hit_x, hit_y, hit_z)`.
                *   Set `result.hit = true`.
                *   Set `result.debug_color = vec3(1, 1, 0)` (yellow).
                *   Break loop.
        *   Else (sub-node is not a leaf or is empty):
            *   Increment `current_stack_index`.
            *   If `current_stack_index > max_stack_size - 1`:
                *   Set `result.debug_color = vec3(0, 0, 0)` (black).
                *   Break loop.
            *   Initialize new context `stack[current_stack_index]`:
                *   `index = current_elem.subs[sub_index]`.
                *   `scale = context.scale - 1`.
                *   `start_coords = context.current_coords`.
                *   Translate `start_coords` by subtracting `sub_coords * current_size`.
                *   Call `initialize_context(stack[current_stack_index], dir, context.t_delta * 0.5, inv_ray)`.
                *   Set `stack[current_stack_index].abs_coords = context.abs_coords + context.t_max_min * ray_vector`.

**Helper: `initialize_context`**
*   Input: `context`, `dir`, `t_delta`, `inv_ray`.
*   Set `context.advance = false`.
*   Set `context.abs_coords = context.start_coords`.
*   Set `context.current_coords = context.start_coords`.
*   Compute `real_size = 1 << context.scale`.
*   Compute `sub_coords = ivec3(context.start_coords) / (real_size + 1)`. [G: Integer division truncates towards zero; ensure coordinates are positive or handle sign correctly if negative coordinates are possible. The source uses integer division directly.]
*   Set `context.sub_index = sub_coords.x + (sub_coords.y << 1) + (sub_coords.z << 2)`.
*   Compute `t_max` based on `start_coords` and `real_size`. [G: The source snippet cuts off the exact formula for `t_max` initialization inside `initialize_context`, but standard DDA logic implies computing distance to the first grid boundary along each axis. Given `t_delta` is passed, `t_max` is likely initialized to the distance to the first slab boundary relative to `start_coords`.]

**Parameters:**
*   `max_scale`: 10. Determines initial cell size as $2^{9} = 512$.
*   `max_stack_size`: 11.
*   `max_iter`: 64.

**Edge Cases and Pitfalls:**
*   **Stack Overflow:** If `current_stack_index` exceeds `max_stack_size - 1`, the raycast terminates with a black debug color [S1, unofficial].
*   **Boundary Exit:** If `sub_coords` go out of bounds `[-1, 2)`, the algorithm backtracks up the stack. If the stack becomes empty, it terminates with a green debug color [S1, unofficial].
*   **Iteration Limit:** If `iter_counter` reaches `max_iter`, the raycast terminates with a blue debug color (0,0,1) [S1, unofficial].
*   **Precision:** The use of integer division for `sub_coords` in `initialize_context` may lead to inaccuracies if `start_coords` are negative or large, as integer division truncates towards zero [G].

## Operating characteristics
*   **Time Complexity:** $O(\log N)$ for tree traversal, where $N$ is the number of voxels, but bounded by `max_iter` and `max_stack_size`. Each step involves constant-time arithmetic and array lookups.
*   **Memory Complexity:** $O(D)$ for the stack, where $D$ is the maximum depth (`max_stack_size`). The octree data is stored externally.
*   **Performance:** Implemented in a compute shader, allowing parallel execution per pixel. Performance depends on the sparsity of the voxel data and the depth of the octree.
*   **Strengths:** Efficient for sparse data; handles arbitrary octree topology; GPU-friendly.
*   **Limitations:** Limited by stack depth and iteration count; may terminate early without finding a hit if the scene is complex or the ray travels far.

## Background
VoxelCaster Octree Ray Tracing is an implementation found in the `johnBuffer/VoxelCaster` GitHub repository [S1, unofficial]. It is designed for real-time rendering of sparse voxel worlds on the GPU using compute shaders. The method builds upon hierarchical voxel traversal techniques, specifically adapting stack-based traversal for octree structures with portal teleportation support (though the core algorithm described here focuses on the traversal itself) [S1, unofficial].

## Sources
[S1] johnBuffer/VoxelCaster, https://github.com/johnBuffer/VoxelCaster, fetched 2026-11-06 (unofficial)
