# Brick Maps

Also called: 3D Mipmaps

## Overview
Brick maps are a multi-resolution storage structure for 3D volume caches, analogous to 2D mipmaps, used to reduce aliasing (jiggle/noise) when rendering distant objects [S1, unofficial]. They provide automatic level-of-detail representation, avoiding the memory overhead of explicit LOD methods that require modeling objects multiple times [S2].

## How it works
**Inputs and Outputs:**
- Input: A base-resolution 3D voxel grid (level 0) with resolution $R_0$ [S1, unofficial].
- Output: An array of grids representing multiple resolution levels, where each level $n$ has resolution $R_n = R_0 / 2^n$ [S1, unofficial].

**Data Structures:**
The structure is an array of grids. Each grid $n$ contains:
- `baseResolution`: The spatial dimension of the grid at this level ($R_n$) [S1, unofficial].
- `densityData`: A 1D array of floats of size $R_n^3$, storing the voxel values [S1, unofficial].

**Steps:**
1. Determine the number of levels. If the base resolution is a power of 2, the number of levels is $\log_2(baseResolution)$ [S1, unofficial]. Some implementations ignore the finest resolutions (e.g., 2x2x2 and 4x4x4) to avoid degenerate cases [S1, unofficial].
2. Load the base resolution data (level 0) into the first grid [S1, unofficial].
3. Iterate through levels $n = 1$ to $numLevels - 2$ [S1, unofficial]:
   a. Halve the base resolution: $R_n = R_{n-1} / 2$ [S1, unofficial].
   b. Allocate memory for the new grid of size $R_n^3$ [S1, unofficial].
   c. For each voxel $(x, y, z)$ in the current level $n$, compute its value by averaging the 8 corresponding voxels from the previous level $n-1$ [S1, unofficial].

**Formula:**
The value of a voxel at level $n$ is the average of 8 voxels from level $n-1$:
$$ V_{n}(x,y,z) = 0.125 \times \sum_{i=0}^{1}\sum_{j=0}^{1}\sum_{k=0}^{1} V_{n-1}(2x+i, 2y+j, 2z+k) $$

**Parameters:**
- `numLevels`: The number of resolution levels, calculated as $\log_2(baseResolution)$ [S1, unofficial].

**Pitfalls:**
- The downsizing process is trivial only if the grid resolution is a power of 2 [S1, unofficial].
- If the camera gets too close (closer than the detail level the data were originally generated at), the finest brick map level is insufficient, and voxel disks become visible [S2]. The solution is to switch to the original geometric primitive [S2].
- Displacement shading on brick maps can result in "torn" geometry if displacements are discontinuous [S2]. Ray tracing of brick maps with displacement shading is not implemented in some renderers (e.g., PRMan), ignoring displacement [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def create_brick_maps(base_resolution: int) -> list:
    """
    Creates a brick map hierarchy from a base resolution.
    Assumes base_resolution is a power of 2.
    Returns a list of grids, where each grid is a dict with 'resolution' and 'data'.
    """
    if base_resolution <= 0 or (base_resolution & (base_resolution - 1)) != 0:
        raise ValueError("Base resolution must be a power of 2")

    num_levels = int(math.log2(base_resolution))
    # Ignore the finest levels (2x2x2 and 4x4x4) as per common practice [S1, unofficial]
    if num_levels < 1:
        return []

    grids = []
    
    # Level 0: Base resolution
    # Sources do not specify base data loading; assume it is provided.
    base_data = [0.0] * (base_resolution ** 3) 
    grids.append({
        'resolution': base_resolution,
        'data': base_data
    })
    
    current_res = base_resolution
    # Loop matches source: n=1 to numLevels-2 (exclusive upper bound in C++ for loop)
    for n in range(1, num_levels - 2):
        current_res //= 2
        if current_res < 2:
            break 
            
        new_data = [0.0] * (current_res ** 3)
        prev_grid = grids[-1]
        prev_res = prev_grid['resolution']
        prev_data = prev_grid['data']
        
        for x in range(current_res):
            for y in range(current_res):
                for z in range(current_res):
                    total = 0.0
                    for i in range(2):
                        for j in range(2):
                            for k in range(2):
                                idx = (2 * x + i) * prev_res * prev_res + (2 * y + j) * prev_res + (2 * z + k)
                                total += prev_data[idx]
                    new_data[x * current_res * current_res + y * current_res + z] = total * 0.125
        
        grids.append({
            'resolution': current_res,
            'data': new_data
        })
        
    # Trim to match source behavior: keep exactly num_levels - 2 grids
    while len(grids) > num_levels - 2:
        grids.pop()
        
    return grids
```

## Subtopics

### Brick Map Level of Detail (LOD)
A technique using brick maps to provide automatic level-of-detail representation, avoiding the memory overhead of explicit LOD methods that require modeling objects multiple times [S2]. PRMan automatically chooses the appropriate level in the brick map based on size on screen or ray differential [S2]. If the object covers only a few pixels, only the top level bricks are read in [S2]. Parameters `detail1` and `detail2` determine at which size the brick map fades out and the original geometry fades in [S2]. The RIB idiom uses `Detail [xmin xmax ymin ymax zmin zmax]` as a ruler, then `DetailRange [0 0 detail1 detail2]` for the brick map and `DetailRange [detail1 detail2 1e38 1e38]` for the original geometry to switch between them [S2]. If the camera gets too close, the finest brick map level is insufficient, and voxel disks become visible; the solution is to switch to the original geometric primitive [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Reduces aliasing and improves rendering performance for distant objects by reading fewer, larger bricks [S1, unofficial].
- **Strengths:** Automatic LOD, reduced memory usage for distant objects, no need for explicit LOD modeling [S2].
- **Limitations:** Requires power-of-2 resolutions for trivial downsizing [S1, unofficial]. Displacement shading is not supported for ray tracing in some renderers [S2]. Voxel disks become visible if the camera gets too close [S2].

## Background
The origin of the term is uncertain, though it is believed to come from the Pixar Renderman team [S1, unofficial]. The idea of having a cache storing multiple resolutions of its data is not particularly new or uncommon [S1, unofficial]. It is supported by production renderers and formats such as OpenVDB [S1, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] The Brick Map Geometric Primitive - smartcg.com, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
