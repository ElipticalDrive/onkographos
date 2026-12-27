# Voxel Cascade Skylight Visibility Sweep

Also called: Skylight Sweep

## Overview
The Voxel Cascade Skylight Visibility Sweep propagates skylight visibility data from coarser voxel cascades into finer ones using a parallel compute-shader dispatch [S1, unofficial]. Each thread sweeps a fixed 64-step Bresenham line through the voxel grid, sampling an outer cascade only on its first valid entry to initialize visibility [S1, unofficial]. It builds on [Voxel Visibility Propagation](19420-voxel-visibility-propagation.md) by handling multi-level cascade occlusion checks [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**:
    *   `SkylightVisibility` buffer: Contains `visibility_targets` (uint) for the outer cascade [S1, unofficial].
    *   `VoxelCascades` buffer: Contains `voxel_targets` (uint) for the current cascade [S1, unofficial].
    *   `CommonUBO`: Uniform buffer containing cascade metadata (`cascade_size`, `cascade_mask`, `n_cascades`, `min_voxel_size`, `anchors`) [S1, unofficial].
    *   `InjectUBO`: Uniform buffer containing traversal parameters (`bresenham[64]`, `origin`, `step_a`, `step_b`, `light_direction`, `n_a`, `n_b`, `target_cascade`) [S1, unofficial].
*   **Outputs**:
    *   The source notes do not specify the exact write-back index or operation for updating `voxel_targets` [S1, unofficial].

### Data Structures
*   **VoxelCascades**: `std430` buffer, set 0, binding 0, readonly. Layout: `uint voxel_targets[]` [S1, unofficial].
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
def voxel_cascade_skylight_sweep(global_id, n_a, n_b, target_cascade, n_cascades, origin, step_a, step_b, bresenham, visibility_targets):
    if global_id >= n_a * n_b:
        return

    a = global_id % n_a
    b = global_id // n_a

    root = origin + a * step_a + b * step_b
    root = root[:3]  # .xyz component extraction

    visibility_accumulator = 1.0
    first_entry = target_cascade + 1 < n_cascades

    for i in range(64):
        voxel_pos = root + bresenham[i][:3]

        # Boundary check: hardcoded limits [-32, 31]
        if (voxel_pos[0] < -32 or voxel_pos[0] > 31 or
            voxel_pos[1] < -32 or voxel_pos[1] > 31 or
            voxel_pos[2] < -32 or voxel_pos[2] > 31):
            continue

        if first_entry:
            outer_voxel_pos = voxel_pos // 2  # Integer division for voxel coordinates
            # indexFromCascadePos is not defined in the source notes. [G]
            ix = indexFromCascadePos(target_cascade + 1, outer_voxel_pos)
            visibility = visibility_targets[ix]
            first_entry = False

    # The source notes do not specify how visibility_accumulator or visibility is written back to voxel_targets. [G]
```

### Edge Cases and Pitfalls
*   **Branch Divergence**: When `first_entry` is true, threads enter the outer cascade sampling block at different loop iterations, causing branch divergence [S1, unofficial]. The author suggests precomputing the outer voxel on the CPU or using a DDA intersection test to mitigate this [S1, unofficial].
*   **Boundary Checks**: Hardcoded limits of -32 and 31 are used for voxel coordinates [S1, unofficial]. Vectors outside this range are skipped via `continue`, preventing out-of-bounds buffer access [S1, unofficial].
*   **Index Calculation**: The function `indexFromCascadePos` is used but not defined in the notes [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: The dispatch runs $n_a \times n_b$ threads, each executing a fixed 64-iteration loop [S1, unofficial].
*   **Memory Complexity**: Memory usage matches the defined buffer layouts for `VoxelCascades`, `SkylightVisibility`, `CommonUBO`, and `InjectUBO` [S1, unofficial].
*   **Strengths**: High parallelism through per-thread grid dispatch and a fixed iteration count avoids dynamic branching overhead [S1, unofficial].
*   **Limitations**: Hardcoded coordinate bounds may not generalize to all scene sizes, and the undefined index calculation prevents direct implementation [S1, unofficial].

## Background
The method was developed within the `voxel-cone-tracing` project by Sandalmoth [S1, unofficial]. It extends voxel visibility propagation techniques to handle skylight occlusion across a multi-level cascade hierarchy [S1, unofficial].

## Sources
[S1] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
