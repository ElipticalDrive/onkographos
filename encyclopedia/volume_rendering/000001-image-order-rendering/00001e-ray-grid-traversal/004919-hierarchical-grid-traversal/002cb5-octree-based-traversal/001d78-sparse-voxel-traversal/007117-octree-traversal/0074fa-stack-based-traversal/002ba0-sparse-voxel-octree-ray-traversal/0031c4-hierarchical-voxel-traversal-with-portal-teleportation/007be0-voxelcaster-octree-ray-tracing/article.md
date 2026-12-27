# VoxelCaster Octree Ray Tracing

Also called: GPU Octree Raycast, johnBuffer/VoxelCaster

## Overview
VoxelCaster Octree Ray Tracing is a GPU-based ray traversal algorithm that navigates a sparse voxel octree to find surface intersections using a stack-based approach [S1, unofficial]. It differs from linear grid traversal by handling non-linear octree topology via explicit stack management and computes sub-voxel stepping within octree nodes using slab-based logic [S1, unofficial].

## How it works
**Inputs:** `octree` (array of `OctreeElement`), `start_position` (ray origin), `ray_vector` (normalized direction), `max_scale` (maximum octree depth), `max_stack_size` (maximum recursion depth), `max_iter` (maximum iterations per ray) [S1, unofficial].
**Outputs:** `HitPoint` structure containing `point` (world position), `normal`, `hit` (boolean), `debug_color` (error visualization), and `iteration` count [S1, unofficial].

**Data Structures:**
*   `OctreeElement`: `index` (unused in traversal), `is_leaf` (1 if leaf), `is_empty` (1 if empty), `subs[8]` (child indices, -1 for none) [S1, unofficial].
*   `OctreeContext`: `advance` (bool), `index` (octree array index), `scale` (current level), `sub_index` (0-7), `start_coords` (local origin), `current_coords` (local position), `abs_coords` (world origin), `t_max` (distance to next boundary per axis), `t_delta` (boundary spacing per axis), `t_max_min` (minimum `t_max`) [S1, unofficial].
*   `HitPoint`: `point`, `normal`, `iteration`, `debug_color`, `hit` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_caster_octree_raytrace(octree, start_position, ray_vector, max_scale, max_stack_size, max_iter):
    inv_ray = 1.0 / ray_vector
    step_vec = ivec3(sign(ray_vector))
    dir = max(step_vec, 0)
    max_size = 1 << (max_scale - 1)
    t_delta = abs(vec3(max_size) / inv_ray)
    
    stack = [None] * max_stack_size
    stack[0] = OctreeContext()
    stack[0].index = 0
    stack[0].scale = max_scale - 1
    stack[0].start_coords = start_position
    initialize_context(stack[0], dir, t_delta, inv_ray)
    
    current_stack_index = 0
    iter_counter = 0
    result = HitPoint()
    result.hit = False
    result.debug_color = vec3(0, 0, 0)
    
    while iter_counter < max_iter:
        iter_counter += 1
        context = stack[current_stack_index]
        current_elem = octree[context.index]
        current_scale = context.scale
        current_size = 1 << current_scale
        sub_index = context.sub_index
        
        sub_x = sub_index & 1
        sub_y = (sub_index >> 1) & 1
        sub_z = sub_index >> 2
        
        if current_elem.subs[sub_index] == -1 or context.advance:
            if context.advance:
                context.advance = False
            
            # Find axis with minimum t_max
            t_max_min = min(context.t_max.x, context.t_max.y, context.t_max.z)
            axis = 0
            if context.t_max.y < t_max_min:
                axis = 1
                t_max_min = context.t_max.y
            if context.t_max.z < t_max_min:
                axis = 2
                t_max_min = context.t_max.z
            
            # Step sub_coords
            sub_coords = ivec3(context.start_coords) / (current_size + 1)
            sub_coords[axis] += step_vec[axis]
            
            context.t_max_min = t_max_min
            context.t_max[axis] += context.t_delta[axis]
            result.normal = -step_vec
            context.current_coords = context.start_coords + context.t_max_min * ray_vector
            
            if -1 <= sub_coords.x < 2 and -1 <= sub_coords.y < 2 and -1 <= sub_coords.z < 2:
                sub_index = sub_x + (sub_y << 1) + (sub_z << 2)
            else:
                current_stack_index -= 1
                if current_stack_index < 0:
                    result.debug_color = vec3(0, 1, 0)
                    break
                stack[current_stack_index].advance = True
                continue
        else:
            sub_elem = octree[current_elem.subs[sub_index]]
            if sub_elem.is_leaf == 1 and sub_elem.is_empty == 0:
                hit = context.abs_coords + context.t_max_min * ray_vector
                result.point = hit
                result.hit = True
                result.debug_color = vec3(1, 1, 0)
                break
            else:
                current_stack_index += 1
                if current_stack_index > max_stack_size - 1:
                    result.debug_color = vec3(0, 0, 0)
                    break
                stack[current_stack_index].index = current_elem.subs[sub_index]
                stack[current_stack_index].scale = context.scale - 1
                stack[current_stack_index].start_coords = context.current_coords
                stack[current_stack_index].start_coords -= sub_coords * current_size
                initialize_context(stack[current_stack_index], dir, context.t_delta * 0.5, inv_ray)
                stack[current_stack_index].abs_coords = context.abs_coords + context.t_max_min * ray_vector
    
    if iter_counter == max_iter:
        result.debug_color = vec3(0, 0, 1)
    result.iteration = iter_counter
    return result

def initialize_context(context, dir, t_delta, inv_ray):
    context.advance = False
    context.abs_coords = context.start_coords
    context.current_coords = context.start_coords
    real_size = 1 << context.scale
    sub_coords = ivec3(context.start_coords) / (real_size + 1)
    context.sub_index = sub_coords.x + (sub_coords.y << 1) + (sub_coords.z << 2)
    # Sources do not give exact t_max initialization formula; standard DDA computes distance to next grid boundary relative to start_coords. [G]
```

**Parameters:**
*   `max_scale`: 10. Determines initial cell size as $2^{9} = 512$ [S1, unofficial].
*   `max_stack_size`: 11 [S1, unofficial].
*   `max_iter`: 64 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stack Overflow:** If `current_stack_index` exceeds `max_stack_size - 1`, the raycast terminates with a black debug color [S1, unofficial].
*   **Boundary Exit:** If `sub_coords` go out of bounds `[-1, 2)`, the algorithm backtracks up the stack. If the stack becomes empty, it terminates with a green debug color [S1, unofficial].
*   **Iteration Limit:** If `iter_counter` reaches `max_iter`, the raycast terminates with a blue debug color (0,0,1) [S1, unofficial].
*   **Precision:** Integer division truncates towards zero when computing `sub_coords` in `initialize_context`, which may cause inaccuracies for negative or large coordinates [G].

## Operating characteristics
*   **Time Complexity:** $O(\log N)$ for tree traversal where $N$ is the number of voxels, but strictly bounded by `max_iter` and `max_stack_size` [S1, unofficial]. Each step performs constant-time arithmetic and array lookups [S1, unofficial].
*   **Memory Complexity:** $O(D)$ for the stack where $D$ is `max_stack_size`; the octree data resides externally [S1, unofficial].
*   **Performance:** Dispatched per pixel in a compute shader, enabling parallel execution across the screen [S1, unofficial]. Performance scales with voxel sparsity and octree depth [S1, unofficial].
*   **Strengths:** Efficient for sparse data, handles arbitrary octree topology, and is GPU-friendly [S1, unofficial].
*   **Limitations:** Terminates early if stack depth or iteration limits are reached, potentially missing distant or complex geometry [S1, unofficial].

## Background
VoxelCaster Octree Ray Tracing originates from the `johnBuffer/VoxelCaster` repository [S1, unofficial]. It targets real-time rendering of sparse voxel worlds on the GPU using compute shaders [S1, unofficial]. The method builds upon hierarchical voxel traversal techniques, specifically adapting stack-based traversal for octree structures [S1, unofficial].

## Sources
[S1] johnBuffer/VoxelCaster, https://github.com/johnBuffer/VoxelCaster, fetched 2026-11-06 (unofficial)
