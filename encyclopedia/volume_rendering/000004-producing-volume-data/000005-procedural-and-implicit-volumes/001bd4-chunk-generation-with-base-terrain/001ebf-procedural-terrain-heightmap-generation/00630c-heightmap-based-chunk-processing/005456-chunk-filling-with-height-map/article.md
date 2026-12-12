# Chunk Filling with Height Map
Also called: FillChunk with HeightMap
## Overview
This method populates a 3D voxel chunk with solid material based on a 2D heightmap, defining the terrain surface within the chunk's local coordinate space [S1, unofficial]. It converts sampled elevation data into a dense volumetric representation suitable for voxel-based rendering [G]. It builds on [Heightmap-based Chunk Processing](18783-heightmap-based-chunk-processing.md) by iterating over chunk coordinates to fill voxels below a height threshold [S1, unofficial].
## How it works
### Inputs and outputs
- **Inputs**:
  - `heights`: A 1D array of height values, either `std::span<const int>` or `std::span<const float>` [S1, unofficial].
  - `chunk_start`: The world-space Y-coordinate of the chunk's origin [S1, unofficial].
  - `chunk_dims`: The dimensions of the chunk in voxels $(N_x, N_y, N_z)$ [G].
  - `func`: A function that returns the voxel content for a given $(x, y, z)$ [S1, unofficial].
  - `height_data` (optional): A structure containing the heightmap span and a valid Y-range (`range.x`, `range.y`) for boundary culling [S1, unofficial].
- **Outputs**:
  - A filled 3D voxel grid or linear buffer [G].

### Data structures
- **Heightmap**: A 2D grid of elevation values flattened to 1D [G]. The index $i$ for local chunk coordinates $(x, z)$ is calculated as:
  $$ i = x \cdot \text{PaddedChunkGrid3D::Dims.z} + z $$
  where $\text{PaddedChunkGrid3D::Dims.z}$ is the stride including padding borders [S1, unofficial].
- **Voxel Grid**: A 3D array or linear buffer of size $N_x \times N_y \times N_z$ [G].

### Steps
1. **Boundary Check**: If `height_data` is provided, check if the chunk's Y-range is completely outside the heightmap's valid Y-range [S1, unofficial]. Condition: `chunk_start.y + PaddedChunkGrid3D::Dims.y <= height_data.range.x` OR `chunk_start.y >= height_data.range.y` [S1, unofficial]. If true, return early without processing [S1, unofficial].
2. **Height Conversion**: If `heights` is `std::span<const float>`, convert each element to an integer using `GetHeight`, store the result in `heights_computed`, and use it for subsequent steps [S1, unofficial].
3. **Voxel Iteration**: Iterate over all voxel coordinates $(x, y, z)$ within the chunk bounds: $x$ from $0$ to $N_x - 1$, $y$ from $0$ to $N_y - 1$, $z$ from $0$ to $N_z - 1$ [S1, unofficial].
4. **Fill Condition**: Calculate the heightmap index $i = x \cdot \text{PaddedChunkGrid3D::Dims.z} + z$ [S1, unofficial]. Retrieve the height value $H = \text{heights}[i]$ [S1, unofficial]. Determine if the voxel is below the terrain surface using:
   $$ y < (H - \text{chunk\_start.y}) $$
   [S1, unofficial].
5. **Voxel Assignment**: If the condition is true, assign the voxel content using the provided function:
   $$ \text{voxel}(x, y, z) = \text{func}(x, y, z) $$
   [S1, unofficial]. Voxels above the surface remain empty or marked as air [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PaddedChunkGrid3D:
    Dims = type('Dims', (), {'z': 0})

def GetHeight(h):
    return int(h)  # Standard truncation [G]

def SetVoxel(grid, x, y, z, value):
    grid[y * grid.stride_y + z * grid.stride_z + x] = value  # Linear indexing [G]

def FillChunk(heights, chunk_start_y, chunk_dims, func, height_data=None, heightmap_stride=None):
    if heightmap_stride is None:
        heightmap_stride = chunk_dims.x  # Fallback for non-padded grids [G]
    PaddedChunkGrid3D.Dims.z = heightmap_stride

    if height_data is not None:
        chunk_max_y = chunk_start_y + chunk_dims.y
        if chunk_max_y <= height_data.range.x or chunk_start_y >= height_data.range.y:
            return  # Early exit [S1, unofficial]

    if isinstance(heights, list) and len(heights) > 0 and isinstance(heights[0], float):
        heights_int = [GetHeight(h) for h in heights]
    else:
        heights_int = heights

    voxel_grid = [None] * (chunk_dims.x * chunk_dims.y * chunk_dims.z)
    stride_y = chunk_dims.x
    stride_z = chunk_dims.x * chunk_dims.y

    for y in range(chunk_dims.y):
        for z in range(chunk_dims.z):
            for x in range(chunk_dims.x):
                i = x * PaddedChunkGrid3D.Dims.z + z
                height_val = heights_int[i]
                if y < (height_val - chunk_start_y):
                    SetVoxel(voxel_grid, x, y, z, func(x, y, z))
    return voxel_grid
```

### Parameters
- `PaddedChunkGrid3D::Dims.z`: The stride of the heightmap, including padding borders [S1, unofficial].
- `GetHeight`: A helper function to convert float heights to integers [S1, unofficial].
- `SEA`: Sea level constant, used in the Shoreline Texture Generation variant [S2, unofficial].

### Edge cases and pitfalls
- **Boundary Culling**: If the chunk's Y-range is completely outside the heightmap's defined range, the function returns early to avoid out-of-bounds access [S1, unofficial].
- **Padding**: The heightmap index calculation assumes a padded grid stride [S1, unofficial].
- **Precision**: Converting float heights to integers may introduce quantization errors; the sources do not specify the rounding method used in `GetHeight` [S1, unofficial].
## Subtopics

### Shoreline Texture Generation
Generates a 1-byte-per-sample texture indicating land (1) fading to water (0) over ~3.5 blocks depth [S2, unofficial]. It is used for visual blending at the waterline rather than voxel filling [G]. Choose this when visual shoreline effects are needed for a heightmap-based chunk [G]. It calculates height `h = floor(gen.heightAt(x0 + i*step + 1, z0 + j*step + 1)) + 1` [S2, unofficial]. If `h > SEA`, set `sh = 1`. Else, set `sh = min(1, max(0, 1 - (SEA - h)/3.5))` [S2, unofficial]. Store `sh * 255` [S2, unofficial]. Formula: $S = \max(0, \min(1, 1 - \frac{SEA - h}{3.5}))$ for $h \le SEA$, else 1 [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N_x \cdot N_y \cdot N_z)$ per chunk, as every voxel is visited [S1, unofficial].
- **Memory Complexity**: $O(N_x \cdot N_y \cdot N_z)$ for the voxel grid, plus $O(N_{\text{heightmap}})$ for the heightmap data [G].
- **Strengths**: Simple implementation and deterministic output [G].
- **Limitations**: High memory usage for large chunks; no inherent culling of empty space above the terrain [G].
## Background
This method is derived from voxel engine implementations that use heightmaps for terrain generation [G]. It is commonly found in voxel renderers and browser-based voxel engines [S1, S2, unofficial].
## Sources
[S1] tonadr1022/vulkan_voxels, https://github.com/tonadr1022/vulkan_voxels, fetched 2026-10-27 (unofficial)
[S2] 12.8B destructible voxels rendered in the browser with Rust WASM custom engine, https://github.com/cktang88/2.5d-experiment, fetched 2026-10-26 (unofficial)
