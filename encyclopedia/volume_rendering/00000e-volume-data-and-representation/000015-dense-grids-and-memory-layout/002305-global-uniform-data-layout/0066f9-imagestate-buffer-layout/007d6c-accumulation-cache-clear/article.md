# Accumulation Cache Clear

## Overview
The Accumulation Cache Clear method initializes the per-pixel accumulation state buffers used in GPU-based volume and Gaussian splatting rasterizers [S1, unofficial]. It resets the floating-point sum and integer count values to zero, ensuring a clean slate for subsequent rendering passes [S1, unofficial]. It is distinguished from other initialization methods by its specific handling of separate value and counter caches, whereas variants like Reservoir Cache Clear handle packed multi-component states [S1, unofficial].

## How it works
**Inputs and Outputs:**
* `value_cache`: A CUDA surface object storing the accumulation sum (float) [S1, unofficial].
* `counter_cache`: A CUDA surface object storing the accumulation count (unsigned int) [S1, unofficial].
* `dims`: The dimensions of the cache volume $(T, Z, Y, X)$ [S1, unofficial].

**Data Structures:**
* `value_cache`: Linear memory layout where each element is a `float` (32-bit). Offset for index $x$ is $x \times \text{sizeof(float)}$ [S1, unofficial].
* `counter_cache`: Linear memory layout where each element is an `unsigned int` (32-bit). Offset for index $x$ is $x \times \text{sizeof(unsigned int)}$ [S1, unofficial].

**Algorithm Steps:**
1. Compute global thread indices $(x, y, z)$ from the block and thread IDs [S1, unofficial].
2. Check bounds against `dims`; return if out of bounds [S1, unofficial].
3. Write `0.0` to `value_cache` at the offset corresponding to the global index [S1, unofficial].
4. Write `0` to `counter_cache` at the offset corresponding to the global index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clear_accumulation_cache_kernel(value_cache, counter_cache, dims, thread_id, block_dim, grid_dim):
    # Compute global thread indices from block and thread IDs [G]
    x = grid_dim[0] * block_dim[0] + thread_id[0]
    y = grid_dim[1] * block_dim[1] + thread_id[1]
    z = grid_dim[2] * block_dim[2] + thread_id[2]
    
    # Check bounds against dims; return if out of bounds
    if x >= dims[3] or y >= dims[2] or z >= dims[1]:
        return
    
    # Calculate linear index for the current voxel/pixel
    idx = x + y * dims[3] + z * dims[3] * dims[2]
    
    # Write 0.0 to value_cache at idx * sizeof(float) offset
    value_cache[idx * 4] = 0.0
    
    # Write 0 to counter_cache at idx * sizeof(unsigned int) offset
    counter_cache[idx * 4] = 0
```

**Parameters:**
* Block size: Not given in the sources.

**Edge Cases and Pitfalls:**
* Precision: Standard float32 zero is used [S1, unofficial].
* Boundaries: Threads must check against `dims` to prevent out-of-bounds memory access [S1, unofficial].

## Subtopics

### Reservoir Cache Clear
Resets reservoir voxels to an empty state by setting the $M$ component (stored in the `.w` component of a `float4`) to `0.0` [S1, unofficial]. The reservoir cache stores a `float4` containing value, $W_{sum}$, $w_{selected}$, and $M$ [S1, unofficial]. The kernel computes global thread indices, checks bounds, creates a `float4` with all components `0.0`, and writes it to the cache [S1, unofficial]. A key pitfall is that writing all-zeros sets $M=0.0$, which the device-side `hasValidSample()` test treats as 'empty', causing a full Implicit Neural Representation (INR) evaluation on the next access [S1, unofficial].

## Operating characteristics
Time complexity is linear with respect to the number of voxels/pixels in the cache [S1, unofficial]. Memory complexity is proportional to the size of the `value_cache` and `counter_cache` buffers [S1, unofficial].

## Background
This method is part of the ImageState Buffer Layout infrastructure used in GPU-based volume rendering and Gaussian splatting rasterizers [S1, unofficial]. It is implemented as a CUDA kernel to efficiently initialize state buffers on the device [S1, unofficial].

## Sources
[S1] alpers-git/VIZ-INR, https://github.com/alpers-git/VIZ-INR, fetched 2026-10-31 (unofficial)
