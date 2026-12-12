# Voxel Cascade Skylight Visibility Sweep

Also called: Skylight Sweep

## Overview
The Voxel Cascade Skylight Visibility Sweep is a compute-shader-based algorithm that propagates skylight visibility information from coarser voxel cascades into finer ones [S1, unofficial]. It determines voxel occlusion by sweeping a Bresenham line across a 2D grid of compute threads, sampling visibility targets from an outer cascade and updating the current cascade [S1, unofficial].

## How it works
The method operates on a 2D grid of compute threads, where each thread sweeps a line of voxels through a specific cascade level [S1, unofficial]. It reads visibility data from a target cascade and an outer (coarser) cascade, combining them to update the visibility state of the current cascade [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `SkylightVisibility` buffer: Contains `visibility_targets` (uint) for the outer cascade [S1, unofficial].
    *   `VoxelCascades` buffer: Contains `voxel_targets` (uint) for the current cascade (readonly) [S1, unofficial].
    *   `CommonUBO`: Uniform buffer containing cascade metadata (`cascade_size`, `cascade_mask`, `n_cascades`, `min_voxel_size`, `anchors`) [S1, unofficial].
    *   `InjectUBO`: Uniform buffer containing traversal parameters (`bresenham[64]`, `origin`, `step_a`, `step_b`, `light_direction`, `n_a`, `n_b`, `target_cascade`) [S1, unofficial].
*   **Outputs**:
    *   `VoxelCascades` buffer: Updated `voxel_targets` for the `target_cascade` [S1, unofficial].

### Data Structures
*   **VoxelCascades**: `std430` buffer, set 0, binding 0. Layout: `uint voxel_targets[]` [S1, unofficial].
*   **SkylightVisibility**: `std430` buffer, set 1, binding 0. Layout: `uint visibility_targets[]` [S1, unofficial].
*   **CommonUBO**: `std140` buffer, set 2, binding 0. Fields: `uvec4 cascade_size` (xyz used), `uvec4 cascade_mask`, `uint n_cascades`, `float min_voxel_size`, `vec4 anchors[MAX_CASCADES]` [S1, unofficial].
*   **InjectUBO**: `std140` buffer, set 2, binding 1. Fields: `ivec4 bresenham[64]`, `ivec4 origin`, `ivec4 step_a`, `ivec4 step_b`, `vec4 light_direction`, `uint n_a`, `uint n_b`, `uint target_cascade` [S1, unofficial].

### Algorithm Steps
1.  **Thread Identification**: Each compute thread identifies itself using `gl_GlobalInvocationID.x` [S1, unofficial]. If `global_id >= n_a * n_b`, the thread returns immediately [S1, unofficial].
2.  **Grid Coordinates**: Compute grid coordinates `a` and `b`:
    $$ a = global\_id \pmod{n_a} $$
    $$ b = \lfloor global\_id / n_a \rfloor $$
    [S1, unofficial]
3.  **Root Voxel Position**: Calculate the starting voxel position for the sweep:
    $$ root = (origin + a \cdot step\_a + b \cdot step\_b).xyz $$
    [S1, unofficial]
4.  **Initialization**:
    *   Set `visibility_accumulator = 1.0` [S1, unofficial].
    *   Set `first_entry = true` if `target_cascade + 1 < n_cascades`, otherwise `false` [S1, unofficial].
5.  **Bresenham Sweep Loop**: Iterate `i` from 0 to 63:
    *   Compute current voxel position:
        $$ voxel\_pos = root + bresenham[i].xyz $$
        [S1, unofficial]
    *   **Boundary Check**: If any component of `voxel_pos` is outside the range $[-32, 31]$, skip to the next iteration [S1, unofficial].
    *   **Outer Cascade Sampling**: If `first_entry` is true:
        *   Compute outer voxel position:
            $$ outer\_voxel\_pos = voxel\_pos / 2 $$
            [S1, unofficial]
        *   Compute index in the outer cascade:
            $$ ix = indexFromCascadePos(target\_cascade + 1, outer\_voxel\_pos) $$
            [S1, unofficial]
        *   Read visibility from the outer cascade:
            $$ visibility = visibility\_targets[ix] $$
            [S1, unofficial]
        *   Set `first_entry = false` [S1, unofficial].
    *   **Accumulation**: The source notes imply accumulation but do not specify the exact bitwise or arithmetic operation for combining `visibility` with the current voxel's state [S1, unofficial].
6.  **Write Back**: The source notes do not specify how the final `visibility_accumulator` or updated voxel state is written back to `voxel_targets` at the appropriate index for `target_cascade` [S1, unofficial].

### Parameters
*   `target_cascade`: Index of the voxel cascade currently being written to [S1, unofficial].
*   `n_cascades`: Total number of voxel cascades in the hierarchy [S1, unofficial].
*   `bresenham[64]`: Array of 64 `ivec4` offsets defining the Bresenham line path [S1, unofficial].
*   `origin`: Starting 3D voxel coordinate for the sweep grid [S1, unofficial].
*   `step_a`: Increment vector for the first grid dimension [S1, unofficial].
*   `step_b`: Increment vector for the second grid dimension [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# gl_GlobalInvocationID.x is a standard compute shader built-in variable.
global_id = gl_GlobalInvocationID.x
if global_id >= n_a * n_b:
    return

a = global_id % n_a
b = global_id // n_a  # Integer division

root = (origin + a * step_a + b * step_b).xyz

visibility_accumulator = 1.0
first_entry = (target_cascade + 1 < n_cascades)

for i in range(64):
    voxel_pos = root + bresenham[i].xyz
    
    # Boundary check: hardcoded limits [-32, 31]
    if (voxel_pos.x < -32 or voxel_pos.x > 31 or
        voxel_pos.y < -32 or voxel_pos.y > 31 or
        voxel_pos.z < -32 or voxel_pos.z > 31):
        continue

    if first_entry:
        outer_voxel_pos = voxel_pos // 2  # Integer division
        # indexFromCascadePos is not defined in the source notes. [G]
        ix = indexFromCascadePos(target_cascade + 1, outer_voxel_pos)
        visibility = visibility_targets[ix]
        first_entry = False
        
        # The source notes do not specify how visibility is combined 
        # with voxel_targets or how the result is written back. [G]

# The source notes do not specify the index calculation or write-back operation. [G]
```

### Edge Cases and Pitfalls
*   **Branch Divergence**: When `first_entry` is true, threads enter the outer cascade sampling block at different loop iterations, causing branch divergence [S1, unofficial]. The author suggests precomputing the outer voxel on the CPU or using a DDA intersection test to mitigate this [S1, unofficial].
*   **Boundary Checks**: Hardcoded limits of -32 and 31 are used for voxel coordinates [S1, unofficial]. Vectors outside this range are skipped via `continue`, preventing out-of-bounds buffer access [S1, unofficial].
*   **Index Calculation**: The function `indexFromCascadePos` is used but not defined in the notes [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot 64)$ per dispatch, where $N = n_a \times n_b$ is the number of threads [S1, unofficial].
*   **Memory Complexity**: Matches the buffer layouts defined in the source: `VoxelCascades`, `SkylightVisibility`, `CommonUBO`, and `InjectUBO` [S1, unofficial].
*   **Performance**: The method is efficient for large voxel grids due to its parallel nature and use of Bresenham's algorithm [S1, unofficial]. Branch divergence from `first_entry` can reduce GPU efficiency [S1, unofficial].
*   **Strengths**: Low computational overhead per voxel and efficient use of cache due to spatial coherence [S1, unofficial].
*   **Limitations**: Hardcoded boundary limits of $[-32, 31]$ may not generalize to all scene sizes [S1, unofficial]. The exact visibility combination and write-back logic are not specified in the source [S1, unofficial].

## Background
The Voxel Cascade Skylight Visibility Sweep is part of the voxel cone tracing pipeline, specifically for skylight visibility culling [S1, unofficial]. It was developed as part of the `voxel-cone-tracing` project by Sandalmoth [S1, unofficial]. The method builds on the principles of voxel visibility propagation, extending it to handle skylight occlusion across multiple cascade levels [S1, unofficial].

## Sources
[S1] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
