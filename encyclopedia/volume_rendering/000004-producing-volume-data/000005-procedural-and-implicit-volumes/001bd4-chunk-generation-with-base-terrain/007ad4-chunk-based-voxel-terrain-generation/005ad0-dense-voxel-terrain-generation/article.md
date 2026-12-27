# Dense Voxel Terrain Generation

Also called: Compute Shader Voxel Generation, Dense 3D Voxel Grid Generation

## Overview
Dense Voxel Terrain Generation is a GPU-accelerated technique that produces a dense 3D voxel grid representing terrain by evaluating mathematical functions to determine if each voxel is empty or full [S1, unofficial]. It differs from sparse or chunk-based storage methods by allocating a contiguous array for every voxel in the chunk, enabling simple linear indexing and direct compute shader dispatch, at the cost of higher memory usage for large volumes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Global invocation ID (`global_invocation_id`) from the compute shader dispatch [S1, unofficial].
- Output: A dense storage buffer `voxels` of type `array<u32>`, where each element is either `VOXEL_EMPTY` (0) or `VOXEL_FULL` (1) [S1, unofficial].

**Data Structures:**
- `voxels`: `array<u32>` of size `NUM_VOXELS = CHUNK_SIZE^3`. Indexed by `linear_index(ix, iy, iz)` [S1, unofficial].
- `CHUNK_SIZE`: `u32 = 128` [S1, unofficial].
- `VOXEL_EMPTY`: `u32 = 0` [S1, unofficial].
- `VOXEL_FULL`: `u32 = 1` [S1, unofficial].
- `freqs`: `array<f32, 8>` with values `(0.1, 0.01, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)` [S1, unofficial].
- `scale`: `array<f32, 8>` with values `(0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.1, 0.1)` [S1, unofficial].
- `threshold`: `f32 = 5.0` [S1, unofficial].

**Steps:**
1. Compute the linear index from the global invocation ID:
   $$i = ix + iy \cdot CHUNK\_SIZE + iz \cdot CHUNK\_SIZE^2$$
   where $(ix, iy, iz)$ are the components of `global_invocation_id` [S1, unofficial].
2. Evaluate the terrain height function. Two variants are described:
   - **`terrain_sin2d`**: Calculate a height $y$ based on $x$ and $z$ using sine waves. If the voxel's $y$ coordinate is less than $y$, return `VOXEL_FULL`; otherwise, return `VOXEL_EMPTY` [S1, unofficial].
   - **`terrain_multisin`**: Calculate a multi-sine function value $a$. Scale it by $threshold^3$ to get $r$. If $r > threshold$, return `VOXEL_FULL`; otherwise, return `VOXEL_EMPTY` [S1, unofficial].
3. The `multi_sin` function computes the value $a$ as follows:
   - Initialize accumulator to 0.0 [S1, unofficial].
   - For each mask from 0 to 7:
     - Compute `monomial(mask, pos * freqs[mask])` [S1, unofficial].
     - Multiply by `scale[mask]` [S1, unofficial].
     - Add to accumulator [S1, unofficial].
   - The `monomial` function for a given mask and vector $v$:
     - Initialize accumulator to 1.0 [S1, unofficial].
     - For $i$ from 0 to 2:
       - If bit $i$ of mask is set, multiply accumulator by $\sin(v[i])$ [S1, unofficial].
     - Return accumulator [S1, unofficial].
4. Write the result (`VOXEL_FULL` or `VOXEL_EMPTY`) to `voxels[i]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
CHUNK_SIZE = 128
VOXEL_EMPTY = 0
VOXEL_FULL = 1
THRESHOLD = 5.0
FREQS = [0.1, 0.01, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
SCALE = [0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.1, 0.1]

def linear_index(ix, iy, iz):
    return ix + iy * CHUNK_SIZE + iz * CHUNK_SIZE * CHUNK_SIZE

def monomial(mask, v):
    accumulator = 1.0
    for i in range(3):
        if (mask & (1 << i)) != 0:
            accumulator *= math.sin(v[i])
    return accumulator

def multi_sin(pos, freqs, scale):
    accumulator = 0.0
    for mask in range(8):
        scaled_pos = [pos[0] * freqs[mask], pos[1] * freqs[mask], pos[2] * freqs[mask]]
        accumulator += monomial(mask, scaled_pos) * scale[mask]
    return accumulator

def compute_terrain_voxel(global_invocation_id, voxels):
    ix, iy, iz = global_invocation_id
    i = linear_index(ix, iy, iz)
    
    pos = [float(ix), float(iy), float(iz)]
    a = multi_sin(pos, FREQS, SCALE)
    r = a * (THRESHOLD ** 3)
    
    if r > THRESHOLD:
        voxels[i] = VOXEL_FULL
    else:
        voxels[i] = VOXEL_EMPTY
```

**Dispatch:**
- Workgroup size: $4 \times 4 \times 4$ [S1, unofficial].
- Dispatch: `CHUNK_SIZE / 4` workgroups in each dimension [S1, unofficial].

## Subtopics

### GPU Voxel Terrain Generation and Culling Pipeline
A real-time rendering pipeline that generates voxel terrain on the GPU, culls occluded voxels, and renders them using indirect instanced drawing [S1, unofficial]. It generates terrain as a giant array of voxels every frame, culls voxels by checking if they have all opaque neighbours, and uses `DrawIndirect` to render voxels [S1, unofficial]. The fragment shader computes vertex locations by adding triangle vertex offsets to base voxel coords, and final shading/ambient occlusion is calculated in the vertex shader [S1, unofficial].

### Voxel Culling and Visibility Computation
A compute shader pass that identifies visible voxels from the dense grid and writes them to a sparse buffer, using an atomic counter to track the number of visible voxels [S1, unofficial]. It clears the count atomic buffer, executes the visibility pass with the same workgroup dispatch as generation, and copies the atomic count to the draw indirect buffer to set the instance count [S1, unofficial]. A voxel is visible if it is on the boundary or has an empty von Neumann neighbour [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N = CHUNK\_SIZE^3$ for generation [S1, unofficial]. Culling iterates over the entire dense grid to check neighbours, so it also runs in $O(N)$ time [S1, unofficial].
- **Memory Complexity**: $O(N)$ for the dense voxel buffer [S1, unofficial]. The culling pass writes visible voxels to a sparse buffer of size $O(V)$, where $V$ is the number of visible voxels [S1, unofficial].
- **Performance**: The source reports frame times but does not provide specific hardware metrics or resolution scaling data beyond the fixed `CHUNK_SIZE` of 128 [S1, unofficial].
- **Strengths**: Simple linear indexing, parallelizable on GPU, real-time generation [S1, unofficial].
- **Limitations**: High memory usage for dense grids, fixed chunk size [S1, unofficial].

## Background
This method is part of a project to learn WGPU, a Rust graphics API, and is not intended for production use [S1, unofficial]. It builds on concepts from the learn WGPU tutorial and gfx-rs/wgpu examples [S1, unofficial].

## Sources
[S1] statusfailed/wgpu-voxel-terrain, https://github.com/statusfailed/wgpu-voxel-terrain, fetched 2026-10-27 (unofficial)
