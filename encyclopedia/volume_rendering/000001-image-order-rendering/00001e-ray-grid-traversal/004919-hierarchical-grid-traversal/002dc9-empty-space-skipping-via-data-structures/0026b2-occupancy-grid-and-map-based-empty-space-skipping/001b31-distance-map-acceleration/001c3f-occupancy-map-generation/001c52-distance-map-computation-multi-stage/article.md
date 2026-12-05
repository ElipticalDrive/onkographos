# Distance Map Computation (Multi-Stage)

Also called: Compute Distance Map, Distance Field Compute, Multi-Stage Distance Map Computation, Occupancy Distance Map

## Overview
Distance Map Computation (Multi-Stage) is a GPU compute shader dispatch routine that computes a distance map from an occupancy map, using a swap buffer for iterative or multi-pass distance calculation [S1, unofficial]. It differs from single-pass distance transforms by sweeping the grid sequentially along each spatial axis to propagate distance values across empty regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `textureOccupancyMap`, a 3D texture containing occupancy data, bound to image unit 1 with `GL_R8UI` format and `GL_READ_WRITE` access [S1, unofficial].
- Output: `textureDistanceMap`, a 3D texture storing computed distances, bound to image unit 0 with `GL_R8UI` format and `GL_READ_WRITE` access [S1, unofficial].
- Auxiliary: `textureSwap`, a temporary 3D texture bound to image unit 1 during stages 2 and 3 [S1, unofficial].
- Uniform Buffer Object (UBO): Bound to binding point 0, size 4 bytes, containing a single `uint` value representing the current computation stage [S1, unofficial].

**Parameters:**
- `sizeOccupancyMap`: Dimensions $(N_x, N_y, N_z)$ of the occupancy map [S1, unofficial].
- Workgroup size: Fixed at 8 along the primary dispatch axis [S1, unofficial].

**Algorithm Steps:**
1. Bind `textureDistanceMap` to image unit 0 and `textureOccupancyMap` to image unit 1 [S1, unofficial].
2. Create a 4-byte UBO, bind it to binding point 0, and map it with `glBindBufferRange` [S1, unofficial].
3. Calculate work group counts using ceiling division: $\text{numWorkGroups}_i = \lceil N_i / 8 \rceil$ for $i \in \{x, y, z\}$ [S1, unofficial].
4. Stage 1: Set UBO stage to 0. Dispatch compute shader with dimensions $(\text{numWorkGroups}_y, \text{numWorkGroups}_z, 1)$ [S1, unofficial]. Issue a memory barrier [S1, unofficial].
5. Stage 2: Bind `textureSwap` to image unit 1 [S1, unofficial]. Set UBO stage to 1. Dispatch compute shader with dimensions $(\text{numWorkGroups}_x, \text{numWorkGroups}_z, 1)$ [S1, unofficial]. Issue a memory barrier [S1, unofficial].
6. Stage 3: Set UBO stage to 2. Dispatch compute shader with dimensions $(\text{numWorkGroups}_x, \text{numWorkGroups}_y, 1)$ [S1, unofficial]. Issue a memory barrier [S1, unofficial].
7. Cleanup: Unbind the UBO and delete the buffer object [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_distance_map_multi_stage(size_occupancy_map):
    # 1. Bind textures and UBO
    # OpenGL: glBindImageTexture(0, textureDistanceMap, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R8UI)
    # OpenGL: glBindImageTexture(1, textureOccupancyMap, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R8UI)
    # OpenGL: Create 4-byte UBO, bind to binding point 0, map with glBindBufferRange
    ubo_stage = 0

    # 2. Calculate work groups (ceiling division by 8)
    nx, ny, nz = size_occupancy_map
    num_work_groups_x = (nx + 7) // 8
    num_work_groups_y = (ny + 7) // 8
    num_work_groups_z = (nz + 7) // 8

    # 3. Stage 1: X-axis sweep
    ubo_stage = 0
    # OpenGL: dispatchCompute(numWorkGroups_y, numWorkGroups_z, 1)
    # OpenGL: glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

    # 4. Stage 2: Y-axis sweep
    # OpenGL: glBindImageTexture(1, textureSwap, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R8UI)
    ubo_stage = 1
    # OpenGL: dispatchCompute(numWorkGroups_x, numWorkGroups_z, 1)
    # OpenGL: glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

    # 5. Stage 3: Z-axis sweep
    ubo_stage = 2
    # OpenGL: dispatchCompute(numWorkGroups_x, numWorkGroups_y, 1)
    # OpenGL: glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

    # 6. Cleanup
    # OpenGL: glBindBuffer(GL_UNIFORM_BUFFER, 0)
    # OpenGL: glDeleteBuffers(1, &ubo_id)
    return "textureDistanceMap"
```

**Edge Cases and Pitfalls:**
- The source does not specify boundary handling or clamping rules for the distance calculation within the compute shader [S1, unofficial].
- The distance map format `GL_R8UI` represents distances as 8-bit unsigned integers [S1, unofficial].

## Subtopics

### [Empty Space Map Generation](1771-empty-space-map-generation.md)
Empty Space Map Generation is a preprocessing technique that creates a boolean map indicating which voxels in a scalar field contain no visible geometry, allowing ray marching to skip empty regions. It reduces the number of density samples and transfer function evaluations by jumping over contiguous blocks of empty space. Unlike Distance Map Computation (Multi-Stage), which computes distances to occupied blocks, this method uses a binary occupancy check based on a transfer function threshold.

### [Distance Field Precomputation](2861-distance-field-precomputation.md)
Distance Field Precomputation calculates distance fields for scalar fields defining fiber surfaces to enable fast intersection detection via the rule of signs. It builds on Distance Map Computation (Multi-Stage) [G]. Unlike Empty Space Map Generation which tracks occupancy, or Distance Transformation (Proximity Clouds) which uses proximity clouds, this method targets geometric boundaries of fiber surfaces for ray-tracing acceleration.

### [Distance Transformation (Proximity Clouds)](5720-distance-transformation-proximity-clouds.md)
Distance Transformation, also known as Proximity Clouds, accelerates ray traversal in regular grids filled with empty zones by pre-calculating distance information to the nearest full element in the grid. It differs from hierarchical structures by storing distance data in a flat 3D volume aligned with the original voxel indices, allowing for $O(1)$ lookup during traversal without tree navigation overhead.

### AADF Exit Plane Calculation
AADF Exit Plane Calculation calculates the exit plane of an empty region defined by an Axis-Aligned Distance Field (AADF) [S2, unofficial]. The AADF stores distances to the nearest occupied voxel in each of the 6 directions [S2, unofficial].
- **Steps:**
  1. Determine the shift for each axis based on the ray direction [S2, unofficial]. If `ray_dir.x < 0`, use shift 0 (-X), else use shift 5 (+X) [S2, unofficial]. Similarly for Y (10/15) and Z (20/25) [S2, unofficial].
  2. Extract the bounds (distances) for each axis from the packed uint, where each distance is 5 bits [S2, unofficial].
  3. Calculate the lower and upper bounds of the empty region in voxel coordinates [S2, unofficial]. The lower bound is `coord - bounds`, clamped to 0 [S2, unofficial]. The upper bound is `coord + 1 + bounds`, clamped to `grid_ext` [S2, unofficial].
  4. Return the exit plane coordinate [S2, unofficial]. For each axis, if `ray_dir` is negative, return the lower bound, else return the upper bound [S2, unofficial].
- **Parameters:**
  - `cell_ext`: The size of the cell in voxel units [S2, unofficial]. For chunks, this is `VX_BRICK_EXT * VX_CHUNK_EXT` [S2, unofficial]. For bricks, `VX_BRICK_EXT` [S2, unofficial]. For voxels, 1 [S2, unofficial].

## Operating characteristics
- **Dispatch Count:** Requires exactly three sequential compute shader dispatches, one per spatial axis [S1, unofficial].
- **Memory Usage:** Requires storage for the occupancy map, distance map, and a single swap buffer, all bound as `GL_R8UI` textures [S1, unofficial].
- **Synchronization:** Requires a memory barrier after each dispatch stage [S1, unofficial].
- **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths and Limitations:** Not given in the sources [S1, unofficial].

## Background
The method is implemented as a GPU compute shader dispatch routine [S1, unofficial].

## Sources
[S1] CalamityMichL/DVR_ESS_PDM, https://github.com/CalamityMichL/DVR_ESS_PDM, fetched 2026-10-26 (unofficial)
[S2] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
