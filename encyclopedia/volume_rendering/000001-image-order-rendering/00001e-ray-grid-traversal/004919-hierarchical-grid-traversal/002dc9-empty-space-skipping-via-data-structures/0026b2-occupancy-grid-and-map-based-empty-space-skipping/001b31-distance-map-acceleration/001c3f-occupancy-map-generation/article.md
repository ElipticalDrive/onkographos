# Occupancy Map Generation
Also called: Compute Occupancy Map, ITF Occupancy Compute
## Overview
Occupancy Map Generation is a GPU compute shader dispatch routine that generates an occupancy map from volume, gradient, and ITF (Intensity Transfer Function) textures using a configurable reduction block size and 2D/3D ITF mode [S1, unofficial]. It serves as a precomputation step for empty space skipping in ray casting volume rendering.
## How it works
### Inputs and Outputs
**Inputs:**
1. **Volume Texture**: Bound to image unit 0, format `GL_R8` or `GL_R16`, access `GL_READ_ONLY` [S1, unofficial].
2. **Gradient Texture**: Bound to image unit 1, format `GL_RGBA8`, access `GL_READ_ONLY` [S1, unofficial].
3. **ITF Texture**: Bound to image unit 2, format `GL_RGBA8`, access `GL_READ_ONLY` [S1, unofficial].
4. **Uniform Buffer**: Bound to binding point 0, size 20 bytes [S1, unofficial].
    * Offset 0 (16 bytes): `reductionBlockSize` packed as `glm::vec4` (4 floats) [S1, unofficial].
    * Offset 16 (4 bytes): `useITF2D` as `int` [S1, unofficial].

**Output:**
1. **Occupancy Map**: Bound to image unit 3, format `GL_R8UI` (unsigned 8-bit integer), access `GL_READ_WRITE` [S1, unofficial].

### Data Structures
The output occupancy map is a 3D texture where each texel corresponds to a voxel in the input volume [S1, unofficial]. The `reductionBlockSize` uniform dictates the workgroup dimensions for the compute shader dispatch [S1, unofficial].

### Steps
1. **Calculate Workgroup Dimensions**: For each axis $i \in \{0, 1, 2\}$, calculate the number of workgroups $W_i$ by dividing the occupancy map size $S_i$ by 8 and rounding up:
   $$ W_i = \lceil S_i / 8 \rceil $$
2. **Dispatch Compute Shader**: Dispatch the compute shader with the calculated 3D workgroup counts $(W_0, W_1, W_2)$ [S1, unofficial].
3. **Memory Barrier**: Issue a full memory barrier to ensure the written occupancy map data is visible to subsequent rendering passes [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_occupancy_map(occupancy_map_size, reduction_block_size, use_itf_2d, volume_tex, gradient_tex, itf_tex, occupancy_map_tex):
    # 1. Calculate workgroup dimensions
    workgroup_dims = []
    for i in range(3):
        # Divide size by 8 and round up
        w = (occupancy_map_size[i] + 7) // 8
        workgroup_dims.append(w)
        
    # 2. Prepare uniform buffer (20 bytes total)
    uniform_buffer = bytearray(20)
    # Offset 0 (16 bytes): reductionBlockSize packed as 4 floats
    uniform_buffer[0:16] = pack_float4(reduction_block_size)
    # Offset 16 (4 bytes): useITF2D as int
    uniform_buffer[16:20] = pack_int(use_itf_2d)
    
    # 3. Bind textures to image units
    # Image unit 0: volume_tex (GL_R8 or GL_R16, GL_READ_ONLY)
    # Image unit 1: gradient_tex (GL_RGBA8, GL_READ_ONLY)
    # Image unit 2: itf_tex (GL_RGBA8, GL_READ_ONLY)
    # Image unit 3: occupancy_map_tex (GL_R8UI, GL_READ_WRITE)
    
    # 4. Dispatch compute shader with calculated workgroup counts (W0, W1, W2)
    # This launches the GPU kernel to process the volume and generate the occupancy map
    
    # 5. Issue a full memory barrier to ensure visibility of written image data
    # This synchronizes GPU memory accesses before subsequent reads
```

### Edge Cases and Pitfalls

## Subtopics

### [Distance Map Computation (Multi-Stage)](1205-distance-map-computation-multi-stage.md)
[Distance Map Computation (Multi-Stage)](1205-distance-map-computation-multi-stage.md)
Distance Map Computation (Multi-Stage) is a GPU compute shader dispatch routine that computes a distance map from an occupancy map, using a swap buffer for iterative or multi-pass distance calculation. It differs from single-pass distance transforms by sweeping the grid sequentially along each spatial axis to propagate distance values across empty regions.

### [Occupancy Mipmap Generation](2700-occupancy-mipmap-generation.md)
[Occupancy Mipmap Generation](2700-occupancy-mipmap-generation.md)
Occupancy Mipmap Generation computes a hierarchical multi-resolution occupancy map from a 3D grid using convolutional downsampling. It generates the hierarchy in a single compute pass using array primitives.

### [Brick Occupancy Recomputation](3976-brick-occupancy-recomputation.md)
[Brick Occupancy Recomputation](3976-brick-occupancy-recomputation.md)
Brick Occupancy Recomputation is a GPU compute shader routine that regenerates the occupancy status of volumetric bricks after dynamic voxel changes, ensuring the hierarchical traversal structure remains consistent with the underlying voxel data. It differs from static generation methods by being designed for frequent, localized updates in interactive simulations, relying on shared memory reduction to avoid atomic operations and global memory contention.

### [NanoMap GPU-Accelerated Occupancy Mapping](20875-nanomap-gpu-accelerated-occupancy-mapping.md)
[NanoMap GPU-Accelerated Occupancy Mapping](20875-nanomap-gpu-accelerated-occupancy-mapping.md)
NanoMap is a probabilistic mapping solution that encodes dense point clouds into OpenVDB data structures by off-loading computationally expensive filtering and ray-casting operations to a CUDA-compatible GPU. It solves the bottleneck of processing tens to hundreds of thousands of points on CPUs, which lack sufficient thread counts for meaningful acceleration. Unlike CPU-based predecessors, NanoMap leverages the parallel compute strength of GPUs and the sparse, steep-branching nature of OpenVDB to provide significant speed advantages for real-time updates in dynamic environments.

### Partitioned Occupancy Map Generation
Partitioned Occupancy Map Generation is a GPU compute shader dispatch routine that generates a partitioned occupancy map from volume, gradient, and partitioned occupancy textures using a reduction block size and intensity partition bounds [S1, unofficial].
**Steps:**
1. Calculate 3D workgroup dimensions by dividing `sizeOccupancyMap[i]` by 8 and rounding up for each axis $i=0,1,2$ [S1, unofficial].
2. Dispatch the compute shader with the calculated workgroup counts [S1, unofficial].
3. Issue a full memory barrier to ensure visibility of written image data [S1, unofficial].
4. Bind the compute shader `shader_compute_partitioned_occupancy` [S1, unofficial].
5. Call the helper function `_ComputePOM` passing the input volume texture, output datatype, texture gradient, output partitioned occupancy map, occupancy map size, reduction block size, and intensity partition boundaries [S1, unofficial].
**Layout:**
* Image unit 0: input volume, bound as `GL_R8` or `GL_R16` with `GL_READ_ONLY` access [S1, unofficial].
* Image unit 1: gradient texture, bound as `GL_RGBA8` with `GL_READ_ONLY` access [S1, unofficial].
* Image unit 2: output partitioned occupancy map, bound as `GL_R8UI` with `GL_READ_WRITE` access [S1, unofficial].
* Uniform buffer (binding 0): 24 bytes total [S1, unofficial].
  * Offset 0: `reductionBlockSize` packed as `glm::vec4` (16 bytes) [S1, unofficial].
  * Offset 16: `partition_intensity_min` (float, 4 bytes) [S1, unofficial].
  * Offset 20: `partition_intensity_max` (float, 4 bytes) [S1, unofficial].

## Operating characteristics
* **Time Complexity**: The generation is a single-pass compute shader dispatch, with complexity proportional to the number of voxels in the occupancy map, $O(N)$, where $N$ is the volume of the grid [S1, unofficial].
* **Memory Complexity**: Requires storage for the input volume, gradient, ITF, and output occupancy map. The occupancy map itself is $O(N)$ bytes if using `GL_R8UI` [S1, unofficial].
* **Performance**: Performance is heavily dependent on the GPU's compute shader throughput and the efficiency of the reduction block size. The use of `GL_R8UI` for the output minimizes memory bandwidth compared to floating-point formats [S1, unofficial].
* **Strengths**: Enables efficient empty space skipping in ray casting, reducing the number of texture fetches and shading calculations [S1, unofficial].
* **Limitations**: Requires precomputation time. Dynamic scenes require recomputation or specialized routines like Brick Occupancy Recomputation [S1, unofficial].

## Background
Occupancy Map Generation is part of the DVR_ESS_PDM project by Michael Rauter, which implements Distance-based Empty Space Skipping (ESS) for Direct Volume Rendering (DVR) [S1, unofficial]. The method is designed to accelerate ray casting by skipping empty regions in the volume, using precomputed occupancy and distance maps [S1, unofficial].

## Sources
[S1] CalamityMichL/DVR_ESS_PDM, https://github.com/CalamityMichL/DVR_ESS_PDM, fetched 2026-10-26 (unofficial)
