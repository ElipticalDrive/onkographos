# Splat Raycasting Implementation

Also called: Ellipsoid raycasting, WASM raycast buffer flush

## Overview
This method executes the actual ray-splat intersection computation by dispatching batches of splat records to a WebAssembly (WASM) module. It bridges the gap between the high-level ray traversal logic (which selects candidate splats) and the low-level geometric intersection math. It differs from pure CPU implementations by offloading the dense vectorized intersection tests to WASM for performance, and from exact ellipsoid tracing by using a specific buffer-flushing strategy to manage memory and compute limits [S1, unofficial].

## How it works
**Inputs:**
- `raycastOrigin`: `Float32Array` of size 3, ray origin in mesh space.
- `raycastDirection`: `Float32Array` of size 3, ray direction in mesh space.
- `minRaycastOpacity`: `number`, threshold for inclusion (default 0.1, must be < 1.0) [S1, unofficial].
- `near`: `number`, near plane distance.
- `far`: `number`, far plane distance.
- `splats`: The collection of 3D Gaussian splats.
- `buffer`: Typed array for splat records.
- `buffer2`: Secondary typed array for splat records.
- `raycastVisibleIndices`: `Uint32Array` mapping buffer slots to original splat indices.

**Outputs:**
- `intersects`: List of hit records containing distance, world point, object reference, and original splat index.

**Data Structures:**
- `raycastVisibleIndices`: Maps the linear index in the processing buffer to the original splat index in the global splat array. Its size is `buffer.length / 4` [S1, unofficial]. It is reallocated if the buffer capacity changes [S1, unofficial].

**Steps:**
1. **Transform Ray:** Convert the ray origin and direction from world space to mesh space using the inverse of `matrixWorld`. Store results in `raycastOrigin` and `raycastDirection` [S1, unofficial].
2. **Iterate Ranges:** Loop through splat ranges using `splats.forEachRaycastRange` [S1, unofficial].
3. **Copy Records:** For each range, copy splat records into `buffer` and `buffer2` using `splats.copySplatRecords`. This step maps the buffer slot indices to original splat indices via `raycastVisibleIndices` [S1, unofficial].
4. **Flush Check:** If the buffer capacity is reached, flush the current batch to the WASM module [S1, unofficial].
5. **WASM Dispatch:** Call `raycast_splat_buffers` with `origin`, `direction`, `minRaycastOpacity`, `near`, `far`, and the count of splats in the buffer [S1, unofficial].
6. **Retrieve Hits:** Get `distances` and `hitIndices` from the WASM module output [S1, unofficial].
7. **Reconstruct World Points:** For each hit:
   - Compute the world point using `ray.at(distance)` [S1, unofficial].
   - Store the distance, world point, object reference, and the original splat index (retrieved via `raycastVisibleIndices` from `hitIndices`) in the `intersects` list [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_raycasting_implementation(ray, splats, matrix_world, options):
    # 1. Transform ray to mesh space
    inv_matrix_world = inverse(matrix_world)
    raycast_origin = transform_point(inv_matrix_world, ray.origin)
    raycast_direction = transform_vector(inv_matrix_world, ray.direction)
    
    # Initialize buffers and index mapping
    buffer = allocate_buffer()
    buffer2 = allocate_buffer()
    raycast_visible_indices = allocate_uint32_array(buffer.length / 4)
    
    intersects = []
    
    # 2. Iterate over splat ranges
    for range in splats.forEachRaycastRange():
        # 3. Copy splat records and map indices
        splats.copySplatRecords(range, buffer, buffer2, raycast_visible_indices)
        
        # 4. Check if buffer is full
        if buffer_is_full(buffer):
            # 5. Flush to WASM
            distances, hit_indices = raycast_splat_buffers(
                origin=raycast_origin,
                direction=raycast_direction,
                min_raycast_opacity=options.get('minRaycastOpacity', 0.1),
                near=ray.near,
                far=ray.far,
                count=buffer.count
            )
            
            # 6 & 7. Process hits
            for i in range(len(distances)):
                distance = distances[i]
                buffer_index = hit_indices[i]
                original_splat_index = raycast_visible_indices[buffer_index]
                
                world_point = ray.at(distance)
                intersects.append({
                    'distance': distance,
                    'point': world_point,
                    'object': splats,
                    'splat_index': original_splat_index
                })
            
            # Reset buffer for next batch
            reset_buffer(buffer)
            reset_buffer(buffer2)
    
    # Flush any remaining splats
    if buffer_has_remaining(buffer):
        distances, hit_indices = raycast_splat_buffers(
            origin=raycast_origin,
            direction=raycast_direction,
            min_raycast_opacity=options.get('minRaycastOpacity', 0.1),
            near=ray.near,
            far=ray.far,
            count=buffer.count
        )
        
        for i in range(len(distances)):
            distance = distances[i]
            buffer_index = hit_indices[i]
            original_splat_index = raycast_visible_indices[buffer_index]
            
            world_point = ray.at(distance)
            intersects.append({
                'distance': distance,
                'point': world_point,
                'object': splats,
                'splat_index': original_splat_index
            })
            
    return intersects
```

**Parameters:**
- `minRaycastOpacity`: Threshold for raycast inclusion. Default is 0.1. Must be strictly less than 1.0 [S1, unofficial].

**Edge Cases:**
- `minRaycastOpacity` must be < 1.0; otherwise, no splats will be considered opaque enough to intersect [S1, unofficial].
- Buffer capacity management is critical to avoid memory overflow or excessive WASM calls [S1, unofficial].

## Subtopics

### [Ellipsoid Ray Tracing with Spherical Harmonics](24767-ellipsoid-ray-tracing-with-spherical-harmonics.md)
This method renders 3D Gaussian splats as exact ellipsoids by tracing rays through a grid acceleration structure, computing the closest intersection and evaluating color via Spherical Harmonics (SH).

## Operating characteristics
- **Performance:** Offloading to WASM allows for SIMD optimizations (e.g., `simd128` feature) which significantly speeds up intersection tests compared to pure JavaScript [S1, unofficial].
- **Memory:** Requires maintaining two buffers (`buffer`, `buffer2`) and an index mapping array. Memory usage scales with the number of splats per batch [S1, unofficial].
- **Limitations:** Dependent on WASM module availability and initialization. The buffer-flushing strategy introduces overhead if the batch size is not optimal [S1, unofficial].

## Background
This implementation is part of the Gaussian Splat Lite project, which aims to provide efficient 3D Gaussian Splatting rendering in web environments using WebAssembly [S1, unofficial]. It builds on [Splat Raycasting Dispatch](6924-splat-raycasting-dispatch.md) by handling the actual geometric computation.

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
